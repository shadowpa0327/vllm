# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for HiDraft in vLLM V1 (MRV2).

K0  keep_queries_mixed  Unified mixed-batch committed target query ring update.
K1  page_mass_paged     Target middle-layer page attention mass scan over vLLM's
                        block-table-indexed KV cache (BF16/FP16 and native FP8).
K2  select_pages        Top-K far page selection within far token budget, sorted
                        ascending by page index.
K4  draft_attend        Online-softmax FlashDecoding draft attention over
                        [selected far pages (constant-delta Re-RoPE)][local window]
                        [draft query block], supporting both two-tier GPU stage
                        and GPU-resident full-KV modes.

All kernels use fixed grids with device-side counts and zero host syncs so they
are safe for CUDA graph capture and side-stream overlap.
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Union

import torch

from vllm.triton_utils import tl, triton

PAGE_SIZE = 64
LOG2E = 1.4426950408889634
SCAN_WAVES = 4


# ---------------------------------------------------------------------------
# KV cache view helpers
# ---------------------------------------------------------------------------


def unpack_vllm_kv_cache(
    kv_cache: torch.Tensor,
    num_kv_heads: int,
    head_size: int,
    kv_cache_dtype: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(key_cache, value_cache)` views of shape
    `[num_blocks, block_size, num_kv_heads, head_size]` from a vLLM KV cache.

    Handles both:
    - Modern unified layout: `[num_blocks, num_kv_heads, block_size, 2 * head_size]`
    - Legacy split layout: `[2, num_blocks, block_size, num_kv_heads, head_size]`
    """
    if kv_cache.ndim == 4:
        # [B, H, N, 2*D] -> [B, N, H, 2*D] -> split last dim
        k_cache, v_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    elif kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
        k_cache, v_cache = kv_cache[0], kv_cache[1]
    else:
        raise ValueError(
            f"Unsupported vLLM KV cache shape for HiDraft: {tuple(kv_cache.shape)}"
        )
    if k_cache.dtype == torch.uint8 or (
        isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("fp8")
    ):
        if k_cache.dtype == torch.uint8:
            k_cache = k_cache.view(torch.float8_e4m3fn)
            v_cache = v_cache.view(torch.float8_e4m3fn)
    assert k_cache.shape[2] == num_kv_heads and k_cache.shape[3] == head_size, (
        f"KV cache shape mismatch: got {tuple(k_cache.shape)}, "
        f"expected (*, *, {num_kv_heads}, {head_size})"
    )
    return k_cache, v_cache


# ---------------------------------------------------------------------------
# RoPE delta tables (fp64 angles -> fp32 cos/sin for long-context accuracy)
# ---------------------------------------------------------------------------

_ROPE_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def extract_rope_inv_freq(rotary_emb: torch.nn.Module) -> torch.Tensor:
    """Extract the exact fp32 inverse frequencies of a vLLM RotaryEmbedding.

    Supports base RotaryEmbedding, Llama3RotaryEmbedding,
    YaRNScalingRotaryEmbedding, Linear/NTK scaling, etc. For YaRN, returns the
    blended `inv_freq` WITHOUT `mscale` because stored post-RoPE keys already
    carry `mscale` and delta re-rotation is a pure unitary rotation.
    """
    from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
        YaRNScalingRotaryEmbedding,
    )

    if isinstance(rotary_emb, YaRNScalingRotaryEmbedding):
        return rotary_emb._compute_inv_freq(rotary_emb.scaling_factor).float()
    if hasattr(rotary_emb, "_compute_inv_freq"):
        return rotary_emb._compute_inv_freq(rotary_emb.base).float()
    raise NotImplementedError(
        f"HiDraft Re-RoPE cannot extract inv_freq from {type(rotary_emb).__name__}"
    )


def build_rope_tables(
    inv_freq: torch.Tensor,
    max_pos: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cached `(cos, sin)` tables of shape `[max_pos, head_dim // 2]` fp32
    computed in fp64 angle precision so `|delta| = 256K` has zero phase drift.
    """
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    inv_cpu = inv_freq.detach().double().cpu()
    key = (str(dev), tuple(inv_cpu.tolist()))
    cached = _ROPE_TABLES.get(key)
    if cached is None or cached[0].shape[0] < max_pos:
        inv_dev = inv_cpu.to(dev)
        t = torch.arange(max_pos, dtype=torch.float64, device=dev)
        ang = t[:, None] * inv_dev[None, :]
        cached = (ang.cos().float().contiguous(), ang.sin().float().contiguous())
        _ROPE_TABLES[key] = cached
    return cached[0][:max_pos], cached[1][:max_pos]


def rope_shift_ref(
    k: torch.Tensor,
    delta: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """PyTorch fp32 reference for NeoX rotate_half key shift by `delta`."""
    head_dim = k.shape[-1]
    ad = delta.abs().long().clamp(max=cos.shape[0] - 1)
    view_shape = (-1, *([1] * (k.ndim - 2)), head_dim // 2)
    c = cos[ad].view(view_shape)
    s = sin[ad].view(view_shape) * torch.where(delta < 0, -1.0, 1.0).view(
        -1, *([1] * (k.ndim - 1))
    )
    kf = k.float()
    k1, k2 = kf[..., : head_dim // 2], kf[..., head_dim // 2 :]
    return torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1)


# ---------------------------------------------------------------------------
# K0: Unified mixed-batch committed target query ring update
# ---------------------------------------------------------------------------


@triton.jit
def _keep_queries_mixed_kernel(
    QBUF,
    POS,
    QSTART,
    IDX_MAP,
    IS_PREFILL,
    QPREV,
    PREV_N,
    PREV_QLEN,
    TQ,
    QPOS,
    NK,
    CUT,
    ACT,
    FETCH_NOW,
    TICK,
    budget,
    local_window,
    refresh_interval,
    max_num_reqs,
    s_qb,
    s_qp_r,
    s_qp_j,
    s_tq_r,
    s_tq_q,
    s_qpos,
    B_MAX: tl.constexpr,
    NQ: tl.constexpr,
    W: tl.constexpr,
    WP: tl.constexpr,
    HAS_PREFILL: tl.constexpr,
):
    """Grid `(num_reqs,)`. Updates per-slot committed query ring `TQ[r, NQ, W]`
    and emits `(NK[b], CUT[b], ACT[b], FETCH_NOW[b])` for mixed prefill+verify
    batches. Graph-safe and zero host sync.
    """
    b = tl.program_id(0)
    r = tl.load(IDX_MAP + b).to(tl.int64)
    if (r < 0) | (r >= max_num_reqs):
        tl.store(NK + b, 0)
        tl.store(CUT + b, 0)
        tl.store(ACT + b, 0)
        tl.store(FETCH_NOW + b, 0)
        return

    q_start = tl.load(QSTART + b).to(tl.int64)
    q_end = tl.load(QSTART + b + 1).to(tl.int64)
    qlen = (q_end - q_start).to(tl.int32)
    if qlen <= 0:
        tl.store(NK + b, 0)
        tl.store(CUT + b, 0)
        tl.store(ACT + b, 0)
        tl.store(FETCH_NOW + b, 0)
        return

    is_pref = qlen > B_MAX
    if HAS_PREFILL:
        is_pref = is_pref | (tl.load(IS_PREFILL + b) != 0)

    w = tl.arange(0, WP)
    wm = w < W

    if is_pref:
        start_j = tl.maximum(0, qlen - NQ)
        for off in tl.static_range(0, NQ):
            j = start_j + off
            if j < qlen:
                row = q_start + j.to(tl.int64)
                pj = tl.load(POS + row).to(tl.int64)
                ring_idx = pj % NQ
                val = tl.load(QBUF + row * s_qb + w, mask=wm)
                tl.store(TQ + r * s_tq_r + ring_idx * s_tq_q + w, val, mask=wm)
                tl.store(QPOS + r * s_qpos + ring_idx, pj.to(tl.int32))
        last_p = tl.load(POS + q_end - 1).to(tl.int32)
        tl.store(PREV_N + r, -1)
        tl.store(PREV_QLEN + r, 0)
        n_comm = last_p + 1
        go = n_comm > budget
        tl.store(NK + b, n_comm)
        tl.store(CUT + b, tl.where(go, n_comm - local_window, 0))
        tl.store(ACT + b, go.to(tl.int8))
        # Prefill draft KV has not been written to DramPageStore yet; K3 runs
        # after precompute_and_store_context_kv in propose().
        tl.store(FETCH_NOW + b, 0)
    else:
        p0 = tl.load(POS + q_start).to(tl.int64)
        n0 = tl.load(PREV_N + r).to(tl.int64)
        pqlen = tl.load(PREV_QLEN + r).to(tl.int64)
        a = p0 - n0
        for j in tl.static_range(1, B_MAX):
            keep = (n0 >= 0) & (j < a) & (a <= pqlen) & (j >= a - NQ)
            if keep:
                val = tl.load(QPREV + r * s_qp_r + j * s_qp_j + w, mask=wm)
                ring_idx = (n0 + j) % NQ
                tl.store(TQ + r * s_tq_r + ring_idx * s_tq_q + w, val, mask=wm)
                tl.store(QPOS + r * s_qpos + ring_idx, (n0 + j).to(tl.int32))
        ring0 = p0 % NQ
        val0 = tl.load(QBUF + q_start * s_qb + w, mask=wm)
        tl.store(TQ + r * s_tq_r + ring0 * s_tq_q + w, val0, mask=wm)
        tl.store(QPOS + r * s_qpos + ring0, p0.to(tl.int32))
        for j in tl.static_range(0, B_MAX):
            if j < qlen:
                valj = tl.load(QBUF + (q_start + j) * s_qb + w, mask=wm)
                tl.store(QPREV + r * s_qp_r + j * s_qp_j + w, valj, mask=wm)
        tl.store(PREV_N + r, p0.to(tl.int32))
        tl.store(PREV_QLEN + r, qlen)
        n_comm = (p0 + 1).to(tl.int32)
        go = n_comm > budget
        if refresh_interval > 1:
            tk = tl.load(TICK + r)
            tl.store(TICK + r, tk + 1)
            go = go & (((tk + r.to(tl.int32)) % refresh_interval) == 0)
        tl.store(NK + b, n_comm)
        tl.store(CUT + b, tl.where(go, n_comm - local_window, 0))
        tl.store(ACT + b, go.to(tl.int8))
        tl.store(FETCH_NOW + b, go.to(tl.int8))


def keep_queries_mixed(
    qbuf: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    qprev: torch.Tensor,
    prev_n: torch.Tensor,
    prev_qlen: torch.Tensor,
    tq: torch.Tensor,
    qpos: torch.Tensor,
    nk: torch.Tensor,
    cut: torch.Tensor,
    act: torch.Tensor,
    fetch_now: torch.Tensor,
    tick: torch.Tensor,
    *,
    num_reqs: int,
    budget: int,
    local_window: int,
    refresh_interval: int = 1,
    is_prefilling: torch.Tensor | None = None,
) -> None:
    """Update committed query rings for all requests in a mixed batch."""
    if num_reqs <= 0:
        return
    max_num_reqs, nq, hq, d = tq.shape
    b_max = qprev.shape[1]
    width = hq * d
    qbuf_2d = qbuf.view(-1, width)
    qprev_3d = qprev.view(max_num_reqs, b_max, width)
    tq_3d = tq.view(max_num_reqs, nq, width)
    assert qbuf_2d.stride(1) == 1 and qprev_3d.stride(2) == 1 and tq_3d.stride(2) == 1
    has_prefill = is_prefilling is not None
    _keep_queries_mixed_kernel[(num_reqs,)](
        qbuf_2d,
        positions,
        query_start_loc,
        idx_mapping,
        is_prefilling if has_prefill else act,
        qprev_3d,
        prev_n,
        prev_qlen,
        tq_3d,
        qpos,
        nk,
        cut,
        act,
        fetch_now,
        tick,
        int(budget),
        int(local_window),
        int(max(1, refresh_interval)),
        int(max_num_reqs),
        qbuf_2d.stride(0),
        qprev_3d.stride(0),
        qprev_3d.stride(1),
        tq_3d.stride(0),
        tq_3d.stride(1),
        qpos.stride(0),
        B_MAX=b_max,
        NQ=nq,
        W=width,
        WP=triton.next_power_of_2(width),
        HAS_PREFILL=has_prefill,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# K1: Block-table-native target page attention mass scan (BF16/FP16 & FP8)
# ---------------------------------------------------------------------------


@triton.jit
def _scan_stats_paged(
    TQ,
    QPOS,
    IDX_MAP,
    NK,
    CUT,
    BT,
    KC,
    KS,
    M,
    L,
    CM,
    CL,
    scale,
    stq_r,
    stq_q,
    stq_h,
    sqp_r,
    s_bt,
    skc_b,
    skc_t,
    skc_h,
    PAGES,
    MAX_BLKS,
    MAX_REQS,
    VLLM_BLK: tl.constexpr,
    SINGLE_VBLK: tl.constexpr,
    NQ: tl.constexpr,
    GROUP: tl.constexpr,
    RG: tl.constexpr,
    D: tl.constexpr,
    HAS_KS: tl.constexpr,
    STAGES: tl.constexpr,
    STREAM_EVICT: tl.constexpr,
):
    """BF16/FP16 target key scan over vLLM's block table."""
    h, c, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kvh, np_ = tl.num_programs(0), tl.num_programs(1)
    slot = tl.load(IDX_MAP + b).to(tl.int64)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    nblk = (n + 63) // 64
    if (slot < 0) | (slot >= MAX_REQS) | (c >= nblk) | (cut <= 0):
        return
    nb_cut = tl.minimum((cut + 63) // 64, PAGES)
    ri = tl.arange(0, RG)
    r = ri // GROUP
    rmask = r < NQ
    d = tl.arange(0, D)
    q = tl.load(
        TQ
        + slot * stq_r
        + r[:, None] * stq_q
        + (h * GROUP + ri % GROUP)[:, None] * stq_h
        + d[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    qpos = tl.load(QPOS + slot * sqp_r + r, mask=rmask, other=-1).to(tl.int32)
    if HAS_KS:
        scale = scale * tl.load(KS).to(tl.float32)
    m_run = tl.full([RG], float("-inf"), tl.float32)
    l_run = tl.zeros([RG], tl.float32)
    base = (b.to(tl.int64) * PAGES * kvh + h) * RG
    i64 = tl.arange(0, 64)
    for blk in tl.range(c, nblk, np_, num_stages=STAGES):
        pos = blk * 64 + i64
        valid = pos < n
        if SINGLE_VBLK:
            vblk_idx = tl.minimum((blk * 64) // VLLM_BLK, MAX_BLKS - 1)
            phys_blk = tl.load(BT + slot * s_bt + vblk_idx).to(tl.int64)
            vblk_off = (blk * 64) % VLLM_BLK + i64
            k_ptr = (
                KC
                + phys_blk * skc_b
                + vblk_off[:, None].to(tl.int64) * skc_t
                + h * skc_h
                + d[None, :]
            )
        else:
            vblk_idx = tl.minimum(pos // VLLM_BLK, MAX_BLKS - 1)
            phys_blk = tl.load(
                BT + slot * s_bt + vblk_idx, mask=valid, other=0
            ).to(tl.int64)
            vblk_off = pos % VLLM_BLK
            k_ptr = (
                KC
                + phys_blk[:, None] * skc_b
                + vblk_off[:, None].to(tl.int64) * skc_t
                + h * skc_h
                + d[None, :]
            )
        if STREAM_EVICT:
            k = tl.load(
                k_ptr, mask=valid[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            k = tl.load(k_ptr, mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k.to(tl.bfloat16)), out_dtype=tl.float32) * scale
        seen = valid[None, :] & (pos[None, :] <= qpos[:, None])
        m_new = tl.maximum(m_run, tl.max(tl.where(seen, s, float("-inf")), 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.where(seen, tl.exp(s - m_safe[:, None]), 0.0)
        l_run = l_run * tl.exp(m_run - m_safe) + tl.sum(p, 1)
        m_run = m_new
        far = tl.sum(tl.where(pos[None, :] < cut, p, 0.0), 1)
        if STREAM_EVICT:
            tl.store(
                M + base + blk * kvh * RG + ri,
                m_new,
                mask=blk < nb_cut,
                eviction_policy="evict_first",
            )
            tl.store(
                L + base + blk * kvh * RG + ri,
                far,
                mask=blk < nb_cut,
                eviction_policy="evict_first",
            )
        else:
            tl.store(M + base + blk * kvh * RG + ri, m_new, mask=blk < nb_cut)
            tl.store(L + base + blk * kvh * RG + ri, far, mask=blk < nb_cut)
    cb = ((b * kvh + h).to(tl.int64) * np_ + c) * RG
    tl.store(CM + cb + ri, m_run)
    tl.store(CL + cb + ri, l_run)


@triton.jit
def _scan_stats_paged_fp8(
    TQ,
    QPOS,
    IDX_MAP,
    NK,
    CUT,
    BT,
    KC,
    KS,
    M,
    L,
    CM,
    CL,
    scale_log2,
    stq_r,
    stq_q,
    stq_h,
    sqp_r,
    s_bt,
    skc_b,
    skc_t,
    skc_h,
    PAGES,
    MAX_BLKS,
    MAX_REQS,
    VLLM_BLK: tl.constexpr,
    SINGLE_VBLK: tl.constexpr,
    NQ: tl.constexpr,
    GROUP: tl.constexpr,
    RG: tl.constexpr,
    D: tl.constexpr,
    HAS_KS: tl.constexpr,
    STAGES: tl.constexpr,
    STREAM_EVICT: tl.constexpr,
):
    """Native FP8 tensor-core target key scan (base-2 log domain, per-row query
    quantization) over vLLM's block table."""
    h, c, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kvh, np_ = tl.num_programs(0), tl.num_programs(1)
    slot = tl.load(IDX_MAP + b).to(tl.int64)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    nblk = (n + 63) // 64
    if (slot < 0) | (slot >= MAX_REQS) | (c >= nblk) | (cut <= 0):
        return
    nb_cut = tl.minimum((cut + 63) // 64, PAGES)
    ri = tl.arange(0, RG)
    r = ri // GROUP
    rmask = r < NQ
    d = tl.arange(0, D)
    q = tl.load(
        TQ
        + slot * stq_r
        + r[:, None] * stq_q
        + (h * GROUP + ri % GROUP)[:, None] * stq_h
        + d[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.float32)
    qpos = tl.load(QPOS + slot * sqp_r + r, mask=rmask, other=-1).to(tl.int32)
    if HAS_KS:
        scale_log2 = scale_log2 * tl.load(KS).to(tl.float32)
    q_abs = tl.maximum(tl.max(tl.abs(q), 1), 1e-6)
    q_scale = q_abs / 448.0
    q_fp8 = (q / q_scale[:, None]).to(tl.float8e4nv)
    row_scale = scale_log2 * q_scale
    m_run = tl.full([RG], float("-inf"), tl.float32)
    l_run = tl.zeros([RG], tl.float32)
    base = (b.to(tl.int64) * PAGES * kvh + h) * RG
    i64 = tl.arange(0, 64)
    for blk in tl.range(c, nblk, np_, num_stages=STAGES):
        pos = blk * 64 + i64
        valid = pos < n
        if SINGLE_VBLK:
            vblk_idx = tl.minimum((blk * 64) // VLLM_BLK, MAX_BLKS - 1)
            phys_blk = tl.load(BT + slot * s_bt + vblk_idx).to(tl.int64)
            vblk_off = (blk * 64) % VLLM_BLK + i64
            k_ptr = (
                KC
                + phys_blk * skc_b
                + vblk_off[:, None].to(tl.int64) * skc_t
                + h * skc_h
                + d[None, :]
            )
        else:
            vblk_idx = tl.minimum(pos // VLLM_BLK, MAX_BLKS - 1)
            phys_blk = tl.load(
                BT + slot * s_bt + vblk_idx, mask=valid, other=0
            ).to(tl.int64)
            vblk_off = pos % VLLM_BLK
            k_ptr = (
                KC
                + phys_blk[:, None] * skc_b
                + vblk_off[:, None].to(tl.int64) * skc_t
                + h * skc_h
                + d[None, :]
            )
        if STREAM_EVICT:
            k = tl.load(
                k_ptr, mask=valid[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            k = tl.load(k_ptr, mask=valid[:, None], other=0.0)
        s = tl.dot(q_fp8, tl.trans(k), out_dtype=tl.float32) * row_scale[:, None]
        seen = valid[None, :] & (pos[None, :] <= qpos[:, None])
        m_new = tl.maximum(m_run, tl.max(tl.where(seen, s, float("-inf")), 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.where(seen, tl.exp2(s - m_safe[:, None]), 0.0)
        l_run = l_run * tl.exp2(m_run - m_safe) + tl.sum(p, 1)
        m_run = m_new
        far = tl.sum(tl.where(pos[None, :] < cut, p, 0.0), 1)
        if STREAM_EVICT:
            tl.store(
                M + base + blk * kvh * RG + ri,
                m_new,
                mask=blk < nb_cut,
                eviction_policy="evict_first",
            )
            tl.store(
                L + base + blk * kvh * RG + ri,
                far,
                mask=blk < nb_cut,
                eviction_policy="evict_first",
            )
        else:
            tl.store(M + base + blk * kvh * RG + ri, m_new, mask=blk < nb_cut)
            tl.store(L + base + blk * kvh * RG + ri, far, mask=blk < nb_cut)
    cb = ((b * kvh + h).to(tl.int64) * np_ + c) * RG
    tl.store(CM + cb + ri, m_run)
    tl.store(CL + cb + ri, l_run)


@triton.jit
def _scan_lse(
    NK,
    CUT,
    CM,
    CL,
    LSE,
    NP,
    KVH: tl.constexpr,
    RG: tl.constexpr,
    CB: tl.constexpr,
    BASE2: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    if cut <= 0:
        return
    npart = tl.minimum((n + 63) // 64, NP)
    ri = tl.arange(0, RG)
    ci = tl.arange(0, CB)
    base = (b * KVH + h).to(tl.int64) * NP * RG
    m = tl.full([RG], float("-inf"), tl.float32)
    l = tl.zeros([RG], tl.float32)
    for c0 in range(0, npart, CB):
        cmask = (c0 + ci) < npart
        off = base + (c0 + ci)[:, None] * RG + ri[None, :]
        cm = tl.load(CM + off, mask=cmask[:, None], other=float("-inf"))
        cl = tl.load(CL + off, mask=cmask[:, None], other=0.0)
        m_new = tl.maximum(m, tl.max(cm, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        if BASE2:
            l = l * tl.exp2(m - m_safe) + tl.sum(cl * tl.exp2(cm - m_safe[None, :]), 0)
        else:
            l = l * tl.exp(m - m_safe) + tl.sum(cl * tl.exp(cm - m_safe[None, :]), 0)
        m = m_new
    if BASE2:
        lse_val = tl.where(l > 0, m + tl.log2(l), float("-inf"))
    else:
        lse_val = tl.where(l > 0, m + tl.log(l), float("-inf"))
    tl.store(LSE + (b * KVH + h) * RG + ri, lse_val)


@triton.jit
def _scan_mass(
    NK,
    CUT,
    M,
    L,
    LSE,
    OUT,
    so_b,
    PAGES,
    KVH: tl.constexpr,
    KP: tl.constexpr,
    RG: tl.constexpr,
    PB: tl.constexpr,
    BASE2: tl.constexpr,
    STREAM_EVICT: tl.constexpr,
):
    b, t = tl.program_id(0), tl.program_id(1)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    pg = t * PB + tl.arange(0, PB)
    if cut <= 0:
        tl.store(OUT + b * so_b + pg, tl.zeros([PB], tl.float32), mask=pg < PAGES)
        return
    nb = tl.minimum((cut + 63) // 64, PAGES)
    acc = tl.zeros([PB], tl.float32)
    if t * PB < nb:
        j = tl.arange(0, KP * RG)
        jm = j < KVH * RG
        lse = tl.load(LSE + b * KVH * RG + j, mask=jm, other=0.0)
        off = (b.to(tl.int64) * PAGES + pg[:, None]) * (KVH * RG) + j[None, :]
        live = (pg < nb)[:, None] & jm[None, :]
        if STREAM_EVICT:
            mm = tl.load(
                M + off, mask=live, other=float("-inf"), eviction_policy="evict_first"
            )
            ll = tl.load(
                L + off, mask=live, other=0.0, eviction_policy="evict_first"
            )
        else:
            mm = tl.load(M + off, mask=live, other=float("-inf"))
            ll = tl.load(L + off, mask=live, other=0.0)
        if BASE2:
            acc = tl.sum(tl.where(ll > 0, ll * tl.exp2(mm - lse[None, :]), 0.0), 1)
        else:
            acc = tl.sum(tl.where(ll > 0, ll * tl.exp(mm - lse[None, :]), 0.0), 1)
    tl.store(OUT + b * so_b + pg, acc, mask=pg < PAGES)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _device_sms(device: torch.device | str) -> int:
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return _num_sms(idx)


def scan_rows(nq: int, hq: int, kvh: int) -> int:
    return max(16, triton.next_power_of_2(nq * (hq // kvh)))


def scan_programs(bs: int, kvh: int, pages: int, rg: int, device) -> int:
    waves = 1 if rg >= 128 else SCAN_WAVES
    return max(1, min(pages, triton.cdiv(waves * _device_sms(device), kvh * max(1, bs))))


class ScanWorkspace:
    """Pre-allocated scratchpad for K1 `page_mass_paged` (CUDA-graph safe)."""

    def __init__(
        self,
        max_bs: int,
        kvh: int,
        rg: int,
        pages: int,
        max_parts: int,
        device: torch.device | str,
    ) -> None:
        self.max_bs = max_bs
        self.kvh = kvh
        self.rg = rg
        self.pages = pages
        self.max_parts = max_parts
        f32 = dict(dtype=torch.float32, device=device)
        self.m = torch.empty((max_bs, pages, kvh, rg), **f32)
        self.l = torch.empty((max_bs, pages, kvh, rg), **f32)
        self.cm = torch.empty((max_parts, rg), **f32)
        self.cl = torch.empty((max_parts, rg), **f32)
        self.lse = torch.empty((max_bs, kvh, rg), **f32)

    @classmethod
    def alloc_for(
        cls,
        max_bs: int,
        kvh: int,
        rg: int,
        pages: int,
        device: torch.device | str,
    ) -> ScanWorkspace:
        waves = 1 if rg >= 128 else SCAN_WAVES
        # Enough partials for any bs in [1, max_bs]
        max_parts = max(
            waves * _device_sms(device) + kvh * max_bs,
            max_bs * kvh * min(pages, 32),
        )
        return cls(max_bs, kvh, rg, pages, max_parts, device)

    def fits(self, bs: int, kvh: int, rg: int, pages: int, parts: int) -> bool:
        return (
            bs <= self.max_bs
            and parts <= self.max_parts
            and (kvh, rg, pages) == (self.kvh, self.rg, self.pages)
        )


def page_mass_paged(
    tq: torch.Tensor,
    qpos: torch.Tensor,
    idx_mapping: torch.Tensor,
    n_keys: torch.Tensor,
    cut: torch.Tensor,
    block_table: torch.Tensor,
    k_cache: torch.Tensor,
    vllm_block_size: int,
    scaling: float,
    k_scale: Union[float, torch.Tensor, None] = None,
    *,
    pages_max: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    ws: Optional[ScanWorkspace] = None,
    programs: Optional[int] = None,
    stages: int = 3,
    stream_evict: bool = True,
) -> torch.Tensor:
    """K1: Compute softmax-normalized target attention mass per 64-token page.

    Args:
        tq: `[R, NQ, HQ_T, D]` bf16/fp16 kept target queries.
        qpos: `[R, NQ]` int32 token positions (`-1` for empty slot).
        idx_mapping: `[bs]` int32/int64 batch row -> request slot `r` (`-1` skip).
        n_keys: `[bs]` int32 number of committed keys per batch row.
        cut: `[bs]` int32 upper token bound for far pages (`0` skips row).
        block_table: `[R, max_num_blocks]` int32 vLLM physical block table.
        k_cache: `[num_blocks, block_size, KVH_T, D]` bf16/fp16/fp8 key cache.
        vllm_block_size: Tokens per vLLM KV block (16, 32, 64, 128, ...).
        scaling: Attention logit scale (`1 / sqrt(D)`).
        k_scale: Optional FP8 key dequant scale (float or 1-elem CUDA tensor).
    Returns:
        `mass`: `[bs, pages_max]` float32 attention mass per 64-token page.
    """
    bs = int(idx_mapping.shape[0])
    max_reqs, nq, hq, d = tq.shape
    _, blk_sz, kvh, kc_d = k_cache.shape
    assert blk_sz == vllm_block_size and kc_d == d and hq % kvh == 0
    assert tq.stride(-1) == 1 and k_cache.stride(-1) == 1
    assert block_table.stride(1) == 1
    if k_cache.dtype == torch.uint8:
        k_cache = k_cache.view(torch.float8_e4m3fn)
    max_blks = block_table.shape[1]
    pages = pages_max or triton.cdiv(max_blks * vllm_block_size, PAGE_SIZE)
    if out is None:
        out = torch.empty((bs, pages), dtype=torch.float32, device=tq.device)
    if bs == 0:
        return out
    assert out.shape == (bs, pages) and out.stride(1) == 1
    rg = scan_rows(nq, hq, kvh)
    np_ = programs or scan_programs(bs, kvh, pages, rg, tq.device)
    if ws is None:
        ws = ScanWorkspace.alloc_for(bs, kvh, rg, pages, tq.device)
    else:
        # Clamp np_ if caller supplied a tighter pre-allocated workspace.
        np_ = min(np_, max(1, ws.max_parts // max(1, bs * kvh)))
    assert ws.fits(bs, kvh, rg, pages, bs * kvh * np_), (
        f"ScanWorkspace mismatch: bs={bs}, kvh={kvh}, rg={rg}, pages={pages}, parts={bs * kvh * np_}"
    )
    has_ks = isinstance(k_scale, torch.Tensor)
    if has_ks:
        assert k_scale.is_cuda and k_scale.numel() == 1
    scale = float(scaling) * (1.0 if has_ks or k_scale is None else float(k_scale))
    use_fp8 = (
        k_cache.dtype == torch.float8_e4m3fn
        and os.environ.get("VLLM_HIDRAFT_FP8_SCAN", "1") == "1"
    )
    single_vblk = (vllm_block_size >= PAGE_SIZE) and (vllm_block_size % PAGE_SIZE == 0)
    kp = triton.next_power_of_2(kvh)
    pb = max(1, 4096 // (kp * rg))
    warps = 8 if rg >= 128 else 4
    eff_stages = stages
    if d >= 256:
        eff_stages = 1 if (rg >= 128 and not use_fp8) else min(stages, 2)

    if use_fp8:
        _scan_stats_paged_fp8[(kvh, np_, bs)](
            tq,
            qpos,
            idx_mapping,
            n_keys,
            cut,
            block_table,
            k_cache,
            k_scale if has_ks else tq,
            ws.m,
            ws.l,
            ws.cm,
            ws.cl,
            scale * LOG2E,
            tq.stride(0),
            tq.stride(1),
            tq.stride(2),
            qpos.stride(0),
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            pages,
            max_blks,
            max_reqs,
            VLLM_BLK=vllm_block_size,
            SINGLE_VBLK=single_vblk,
            NQ=nq,
            GROUP=hq // kvh,
            RG=rg,
            D=d,
            HAS_KS=has_ks,
            STAGES=eff_stages,
            STREAM_EVICT=stream_evict,
            num_warps=warps,
        )
    else:
        _scan_stats_paged[(kvh, np_, bs)](
            tq,
            qpos,
            idx_mapping,
            n_keys,
            cut,
            block_table,
            k_cache,
            k_scale if has_ks else tq,
            ws.m,
            ws.l,
            ws.cm,
            ws.cl,
            scale,
            tq.stride(0),
            tq.stride(1),
            tq.stride(2),
            qpos.stride(0),
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            pages,
            max_blks,
            max_reqs,
            VLLM_BLK=vllm_block_size,
            SINGLE_VBLK=single_vblk,
            NQ=nq,
            GROUP=hq // kvh,
            RG=rg,
            D=d,
            HAS_KS=has_ks,
            STAGES=eff_stages,
            STREAM_EVICT=stream_evict,
            num_warps=warps,
        )
    _scan_lse[(bs, kvh)](
        n_keys,
        cut,
        ws.cm,
        ws.cl,
        ws.lse,
        np_,
        KVH=kvh,
        RG=rg,
        CB=max(1, 8192 // rg),
        BASE2=use_fp8,
        num_warps=8,
    )
    _scan_mass[(bs, triton.cdiv(pages, pb))](
        n_keys,
        cut,
        ws.m,
        ws.l,
        ws.lse,
        out,
        out.stride(0),
        pages,
        KVH=kvh,
        KP=kp,
        RG=rg,
        PB=pb,
        BASE2=use_fp8,
        STREAM_EVICT=stream_evict,
        num_warps=4,
    )
    return out


def page_mass_paged_ref(
    tq: torch.Tensor,
    qpos: torch.Tensor,
    idx_mapping: torch.Tensor,
    n_keys: torch.Tensor,
    cut: torch.Tensor,
    block_table: torch.Tensor,
    k_cache: torch.Tensor,
    vllm_block_size: int,
    scaling: float,
    k_scale: Union[float, torch.Tensor, None] = None,
    pages_max: Optional[int] = None,
) -> torch.Tensor:
    """Exact fp32 PyTorch reference for `page_mass_paged` (used in unit tests)."""
    bs = int(idx_mapping.shape[0])
    _, nq, hq, d = tq.shape
    kvh = k_cache.shape[2]
    pages = pages_max or triton.cdiv(block_table.shape[1] * vllm_block_size, PAGE_SIZE)
    out = torch.zeros((bs, pages), dtype=torch.float32, device=tq.device)
    if k_cache.dtype == torch.uint8:
        k_cache = k_cache.view(torch.float8_e4m3fn)
    ks = 1.0 if k_scale is None else float(k_scale.item() if isinstance(k_scale, torch.Tensor) else k_scale)
    scale = float(scaling) * ks
    for b in range(bs):
        r = int(idx_mapping[b])
        n = int(n_keys[b])
        c = min(int(cut[b]), n)
        if r < 0 or c <= 0:
            continue
        pos = torch.arange(n, device=tq.device)
        b_idx = pos // vllm_block_size
        b_off = pos % vllm_block_size
        phys = block_table[r, b_idx].long()
        K = k_cache[phys, b_off].float()  # [n, kvh, d]
        q = tq[r].float().view(nq, kvh, hq // kvh, d)
        qp = qpos[r].long()
        s = torch.einsum("igrd,ngd->igrn", q, K) * scale
        seen = pos[None] <= qp[:, None]
        s = s.masked_fill(~seen[:, None, None], float("-inf"))
        p = torch.nan_to_num(s.softmax(-1), nan=0.0)
        tok_mass = p.sum((0, 1, 2))[:c]
        np_ = min(triton.cdiv(c, PAGE_SIZE), pages)
        padded = torch.zeros(np_ * PAGE_SIZE, dtype=torch.float32, device=tq.device)
        padded[:c] = tok_mass
        out[b, :np_] = padded.view(np_, PAGE_SIZE).sum(1)
    return out


# ---------------------------------------------------------------------------
# K2: Top-K far page selection (ascending order, greedy budget prefix)
# ---------------------------------------------------------------------------


@triton.jit
def _select_pages_kernel(
    MASS,
    CUT,
    MINPOS,
    IDX_MAP,
    ACT,
    FN,
    FT,
    FP,
    FS,
    FST,
    smass,
    sfp,
    sfs,
    sfst,
    PAGES,
    FAR,
    MAX_REQS,
    NPICK: tl.constexpr,
    PP: tl.constexpr,
    KP: tl.constexpr,
):
    b = tl.program_id(0)
    if tl.load(ACT + b).to(tl.int32) == 0:
        return
    slot = tl.load(IDX_MAP + b).to(tl.int64)
    if (slot < 0) | (slot >= MAX_REQS):
        return
    cut = tl.load(CUT + b).to(tl.int32)
    lo = tl.load(MINPOS + slot).to(tl.int32)
    p = tl.arange(0, PP)
    avail = (p < PAGES) & (p * 64 < cut) & (p * 64 >= lo)
    mass = tl.load(MASS + b * smass + p, mask=avail, other=0.0)
    mass = tl.where(mass > 0, mass, 0.0)
    bits = mass.to(tl.int32, bitcast=True)
    key = tl.where(avail, (bits + 1).to(tl.int64) * PP + (PP - 1 - p), 0)
    idx = tl.arange(0, KP)
    top = tl.zeros([KP], tl.int64)
    for k in range(NPICK):
        mx = tl.max(key, 0)
        top = tl.where(idx == k, mx, top)
        key = tl.where(key == mx, 0, key)
    valid = top > 0
    page = tl.where(valid, PP - 1 - (top % PP), -1).to(tl.int32)
    size = tl.where(valid, tl.minimum(64, cut - 64 * page), 0)
    fits = valid & (tl.cumsum(size, 0) <= FAR) & (idx < NPICK)
    cnt = tl.min(tl.where(fits, KP, idx), 0)
    sel = idx < cnt
    less = sel[None, :] & (page[None, :] < page[:, None])
    rank = tl.sum(less.to(tl.int32), 1)
    start = tl.sum(tl.where(less, size[None, :], 0), 1)
    tok = tl.sum(tl.where(sel, size, 0), 0)
    tail = (idx >= cnt) & (idx < NPICK)
    tl.store(FP + slot * sfp + rank, page, mask=sel)
    tl.store(FS + slot * sfs + rank, size, mask=sel)
    tl.store(FST + slot * sfst + rank, start, mask=sel)
    tl.store(FP + slot * sfp + idx, tl.full([KP], -1, tl.int32), mask=tail)
    tl.store(FS + slot * sfs + idx, tl.zeros([KP], tl.int32), mask=tail)
    tl.store(FST + slot * sfst + idx, tl.zeros([KP], tl.int32) + tok, mask=tail)
    tl.store(FN + slot, cnt)
    tl.store(FT + slot, tok)


def max_picked_pages(far_budget: int) -> int:
    return far_budget // PAGE_SIZE + 1


def select_pages(
    mass: torch.Tensor,
    cut: torch.Tensor,
    min_pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    active: torch.Tensor,
    far_n: torch.Tensor,
    far_tok: torch.Tensor,
    far_page: torch.Tensor,
    far_size: torch.Tensor,
    far_start: torch.Tensor,
    far_budget: int,
) -> None:
    """K2: Select top-K far pages per active batch row into per-slot buffers."""
    bs, pages = mass.shape
    if bs == 0:
        return
    npick = far_page.shape[1]
    max_reqs = far_n.shape[0]
    assert far_budget <= PAGE_SIZE * npick
    _select_pages_kernel[(bs,)](
        mass,
        cut,
        min_pos,
        idx_mapping,
        active,
        far_n,
        far_tok,
        far_page,
        far_size,
        far_start,
        mass.stride(0),
        far_page.stride(0),
        far_size.stride(0),
        far_start.stride(0),
        pages,
        int(far_budget),
        max_reqs,
        NPICK=npick,
        PP=triton.next_power_of_2(max(1, pages)),
        KP=max(16, triton.next_power_of_2(npick)),
        num_warps=8 if pages > 1024 else 4,
    )


def select_pages_ref(
    mass: torch.Tensor, cut: int, far_budget: int, min_pos: int = 0
) -> tuple[list[int], list[int]]:
    """Reference CPU/PyTorch page selector for unit tests."""
    pages = mass.numel()
    avail = [p for p in range(pages) if p * PAGE_SIZE < cut and p * PAGE_SIZE >= min_pos]
    order = sorted(avail, key=lambda p: (-max(float(mass[p]), 0.0), p))[
        : max_picked_pages(far_budget)
    ]
    picked: list[int] = []
    total = 0
    for p in order:
        sz = min(PAGE_SIZE, cut - PAGE_SIZE * p)
        if total + sz > far_budget:
            break
        picked.append(p)
        total += sz
    picked.sort()
    return picked, [min(PAGE_SIZE, cut - PAGE_SIZE * p) for p in picked]


# ---------------------------------------------------------------------------
# K4: HiDraft online-softmax draft attention (staged host-offload & GPU-full)
# ---------------------------------------------------------------------------


@triton.jit
def _online2(sc, v, m_i, l_i, acc):
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(sc - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _pick(vec, jj, k):
    return tl.sum(tl.where(jj == k, vec, 0), 0)


@triton.jit(
    do_not_specialize=[
        "window",
        "recent",
        "maxpos",
        "fcap",
        "nslot",
        "max_blks",
        "max_reqs",
    ]
)
def _hidraft_attn_split(
    Q,
    KB,
    VB,
    DK,
    DV,
    DBT,
    SK,
    SV,
    IDX_MAP,
    N_CTX,
    MINP,
    FN,
    FT,
    FP,
    FS,
    FSZ,
    FST,
    COS,
    SIN,
    SINKS,
    K_SCALE,
    V_SCALE,
    MP,
    LP,
    AP,
    OUT,
    qk_scale,
    window,
    recent,
    maxpos,
    fcap,
    nslot,
    max_blks,
    max_reqs,
    sq_r,
    skb_r,
    svb_r,
    sdk_b,
    sdk_t,
    sdk_h,
    sdv_b,
    sdv_t,
    sdv_h,
    sdbt_r,
    ssk_r,
    ssk_s,
    ssk_t,
    ssk_h,
    ssv_r,
    ssv_s,
    ssv_t,
    ssv_h,
    sf_r,
    so_r,
    VLLM_BLK: tl.constexpr,
    BLK: tl.constexpr,
    BLK_PAD: tl.constexpr,
    REP: tl.constexpr,
    QR_PAD: tl.constexpr,
    HD: tl.constexpr,
    RUN_BLOCK: tl.constexpr,
    FARP: tl.constexpr,
    STAGED: tl.constexpr,
    CAUSAL: tl.constexpr,
    TRUE_POS: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """HiDraft FlashDecoding split kernel reading:
      [far pages (from GPU stage if STAGED else vLLM draft KV cache, delta Re-RoPE)]
      [local window (from vLLM draft KV cache via block table, in place)]
      [current draft block (KB / VB, causal or non-causal)]
    """
    b = tl.program_id(0)
    g = tl.program_id(1)
    sp = tl.program_id(2)
    KVH = tl.num_programs(1)
    SPLITS = tl.num_programs(2)
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HD)
    dh = tl.arange(0, HALF)
    qi = tl.arange(0, QR_PAD)
    qmask = qi < BLK * REP
    t = qi // REP
    qrow = (b * BLK + t).to(tl.int64)
    qp = Q + qrow[:, None] * sq_r + (g * REP + qi % REP)[:, None] * HD
    q1 = tl.load(qp + dh[None, :], mask=qmask[:, None], other=0.0)
    q2 = tl.load(qp + HALF + dh[None, :], mask=qmask[:, None], other=0.0)

    m_i = tl.full([QR_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([QR_PAD], tl.float32)
    acc = tl.zeros([QR_PAD, HD], tl.float32)

    # Current draft block keys (no dependence on request metadata).
    if sp == SPLITS - 1:
        tt = tl.arange(0, BLK_PAD)
        bm = tt < BLK
        brow = (b * BLK + tt).to(tl.int64)
        kbp = KB + brow[:, None] * skb_r + g * HD
        k1 = tl.load(kbp + dh[None, :], mask=bm[:, None], other=0.0).to(q1.dtype)
        k2 = tl.load(kbp + HALF + dh[None, :], mask=bm[:, None], other=0.0).to(q1.dtype)
        v = tl.load(
            VB + brow[:, None] * svb_r + g * HD + d[None, :],
            mask=bm[:, None],
            other=0.0,
        ).to(q1.dtype)
        sc = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        if CAUSAL:
            vis = bm[None, :] & (tt[None, :] <= t[:, None])
        else:
            vis = bm[None, :]
        sc = tl.where(vis, sc * qk_scale, float("-inf"))
        m_i, l_i, acc = _online2(sc, v, m_i, l_i, acc)

        # Optional per-head attention sink logit (virtual key with V=0).
        if HAS_SINKS:
            sink_h = tl.load(
                SINKS + g * REP + (qi % REP), mask=qmask, other=float("-inf")
            ).to(tl.float32) * LOG2E
            m_new = tl.maximum(m_i, sink_h)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.where(qmask, tl.exp2(sink_h - m_safe), 0.0)
            acc = acc * alpha[:, None]
            m_i = m_new

    r = tl.load(IDX_MAP + b).to(tl.int64)
    valid_req = (r >= 0) & (r < max_reqs)
    r_safe = tl.where(valid_req, r, 0)
    n = tl.where(valid_req, tl.load(N_CTX + b).to(tl.int32), 0)
    mpos = tl.where(valid_req, tl.load(MINP + r_safe).to(tl.int32), 0)

    fn_raw = tl.where(valid_req & (n > recent), tl.load(FN + r_safe).to(tl.int32), 0)
    fn = tl.minimum(tl.maximum(fn_raw, 0), fcap)
    fbase = r_safe * sf_r
    jj = tl.arange(0, FARP)
    fm = jj < fn
    f_page = tl.load(FP + fbase + jj, mask=fm, other=0)
    f_size = tl.load(FSZ + fbase + jj, mask=fm, other=0)
    f_start = tl.load(FST + fbase + jj, mask=fm, other=0)
    if STAGED:
        f_slot = tl.minimum(
            tl.maximum(tl.load(FS + fbase + jj, mask=fm, other=0), 0),
            tl.maximum(nslot - 1, 0),
        )
    else:
        f_slot = tl.zeros([FARP], tl.int32)

    ftok = tl.where(fn > 0, tl.load(FT + r_safe).to(tl.int32), 0)
    run = tl.maximum(tl.where(fn > 0, tl.minimum(n - mpos, recent), tl.minimum(n - mpos, window)), 0)
    c0 = n - run - ftok
    c_run = n - run
    if TRUE_POS:
        lim = n + t - tl.where(fn > 0, recent, window)
    else:
        lim = n + t - window

    units = fn + tl.cdiv(run, RUN_BLOCK)
    bps = tl.cdiv(units, SPLITS)
    lo = sp * bps
    hi = tl.minimum(lo + bps, units)
    i64 = tl.arange(0, 64)

    if HAS_KV_SCALE:
        ks_dk = tl.load(K_SCALE).to(tl.float32)
        vs_dv = tl.load(V_SCALE).to(tl.float32)
    else:
        ks_dk = 1.0
        vs_dv = 1.0

    # Far pages loop: one 64-token page per work unit, single constant delta.
    for k in range(lo, tl.minimum(hi, fn)):
        page = _pick(f_page, jj, k)
        st = _pick(f_start, jj, k)
        sz = _pick(f_size, jj, k)
        ok = i64 < sz
        cpos = c0 + st + i64
        delta = c0 + st - page * 64
        if STAGED:
            sl = _pick(f_slot, jj, k).to(tl.int64)
            rows = i64.to(tl.int64)
            kp = SK + r_safe * ssk_r + sl * ssk_s + rows[:, None] * ssk_t + g * ssk_h
            vp = SV + r_safe * ssv_r + sl * ssv_s + rows[:, None] * ssv_t + g * ssv_h
        else:
            opos = page * 64 + i64
            vblk = tl.minimum(opos // VLLM_BLK, max_blks - 1)
            voff = opos % VLLM_BLK
            pblk = tl.load(
                DBT + r_safe * sdbt_r + vblk, mask=ok, other=0
            ).to(tl.int64)
            ok = ok & (pblk != 0)
            kp = DK + pblk[:, None] * sdk_b + voff[:, None].to(tl.int64) * sdk_t + g * sdk_h
            vp = DV + pblk[:, None] * sdv_b + voff[:, None].to(tl.int64) * sdv_t + g * sdv_h

        if TRUE_POS:
            if HAS_KV_SCALE and not STAGED:
                kr1 = (tl.load(kp + dh[None, :], mask=ok[:, None], other=0.0).to(tl.float32) * ks_dk).to(q1.dtype)
                kr2 = (tl.load(kp + HALF + dh[None, :], mask=ok[:, None], other=0.0).to(tl.float32) * ks_dk).to(q1.dtype)
                v = (tl.load(vp + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32) * vs_dv).to(q1.dtype)
            else:
                kr1 = tl.load(kp + dh[None, :], mask=ok[:, None], other=0.0).to(q1.dtype)
                kr2 = tl.load(kp + HALF + dh[None, :], mask=ok[:, None], other=0.0).to(q1.dtype)
                v = tl.load(vp + d[None, :], mask=ok[:, None], other=0.0).to(q1.dtype)
            sc = tl.dot(q1, tl.trans(kr1)) + tl.dot(q2, tl.trans(kr2))
            sc = tl.where(ok[None, :], sc * qk_scale, float("-inf"))
        else:
            f1 = tl.load(kp + dh[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            f2 = tl.load(kp + HALF + dh[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            if HAS_KV_SCALE and not STAGED:
                f1 = f1 * ks_dk
                f2 = f2 * ks_dk
                v = (tl.load(vp + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32) * vs_dv).to(q1.dtype)
            else:
                v = tl.load(vp + d[None, :], mask=ok[:, None], other=0.0).to(q1.dtype)
            ad = tl.maximum(tl.minimum(tl.abs(delta), maxpos - 1), 0).to(tl.int64)
            c = tl.load(COS + ad * HALF + dh)[None, :]
            s = tl.load(SIN + ad * HALF + dh)[None, :]
            s = tl.where(delta < 0, -s, s)
            kr1 = (f1 * c - f2 * s).to(q1.dtype)
            kr2 = (f2 * c + f1 * s).to(q1.dtype)
            sc = tl.dot(q1, tl.trans(kr1)) + tl.dot(q2, tl.trans(kr2))
            sc = tl.where(
                ok[None, :] & (cpos[None, :] >= lim[:, None]),
                sc * qk_scale,
                float("-inf"),
            )
        m_i, l_i, acc = _online2(sc, v, m_i, l_i, acc)

    # Local window loop: read directly from vLLM's draft KV cache via block table.
    for j in range(tl.maximum(lo, fn) - fn, hi - fn):
        e = j * RUN_BLOCK + tl.arange(0, RUN_BLOCK)
        cpos = c_run + e
        ld = (e < run) & (cpos >= mpos) & (cpos < n)
        vblk = tl.minimum(tl.maximum(cpos, 0) // VLLM_BLK, max_blks - 1)
        voff = tl.maximum(cpos, 0) % VLLM_BLK
        pblk = tl.load(
            DBT + r_safe * sdbt_r + vblk, mask=ld, other=0
        ).to(tl.int64)
        ld = ld & (pblk != 0)
        kp = DK + pblk[:, None] * sdk_b + voff[:, None].to(tl.int64) * sdk_t + g * sdk_h
        vp = DV + pblk[:, None] * sdv_b + voff[:, None].to(tl.int64) * sdv_t + g * sdv_h
        if HAS_KV_SCALE:
            k1 = (tl.load(kp + dh[None, :], mask=ld[:, None], other=0.0).to(tl.float32) * ks_dk).to(q1.dtype)
            k2 = (tl.load(kp + HALF + dh[None, :], mask=ld[:, None], other=0.0).to(tl.float32) * ks_dk).to(q1.dtype)
            v = (tl.load(vp + d[None, :], mask=ld[:, None], other=0.0).to(tl.float32) * vs_dv).to(q1.dtype)
        else:
            k1 = tl.load(kp + dh[None, :], mask=ld[:, None], other=0.0).to(q1.dtype)
            k2 = tl.load(kp + HALF + dh[None, :], mask=ld[:, None], other=0.0).to(q1.dtype)
            v = tl.load(vp + d[None, :], mask=ld[:, None], other=0.0).to(q1.dtype)
        sc = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        sc = tl.where(
            ld[None, :] & (cpos[None, :] >= lim[:, None]),
            sc * qk_scale,
            float("-inf"),
        )
        m_i, l_i, acc = _online2(sc, v, m_i, l_i, acc)

    if DIRECT_OUT:
        o_val = (acc / tl.where(qmask & (l_i > 0), l_i, 1.0)[:, None]).to(
            OUT.dtype.element_ty
        )
        op = OUT + qrow[:, None] * so_r + (g * REP + qi % REP)[:, None] * HD
        tl.store(op + d[None, :], o_val, mask=qmask[:, None])
    else:
        base = ((b * KVH + g) * SPLITS + sp).to(tl.int64) * QR_PAD + qi
        tl.store(MP + base, m_i)
        tl.store(LP + base, l_i)
        tl.store(AP + base[:, None] * HD + d[None, :], acc)


@triton.jit
def _hidraft_attn_combine(
    MP,
    LP,
    AP,
    O,
    so_r,
    nsplit,
    BLK: tl.constexpr,
    REP: tl.constexpr,
    REP_PAD: tl.constexpr,
    QR_PAD: tl.constexpr,
    HD: tl.constexpr,
    SP_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    KVH = tl.num_programs(1)
    b = row // BLK
    t = row % BLK
    hh = tl.arange(0, REP_PAD)
    ss = tl.arange(0, SP_PAD)
    d = tl.arange(0, HD)
    msk = (ss[:, None] < nsplit) & (hh[None, :] < REP)
    off = (
        (b * KVH + g).to(tl.int64) * nsplit * QR_PAD
        + ss[:, None] * QR_PAD
        + t * REP
        + hh[None, :]
    )
    m = tl.load(MP + off, mask=msk, other=float("-inf"))
    lsp = tl.load(LP + off, mask=msk, other=0.0)
    a = tl.load(AP + off[:, :, None] * HD + d[None, None, :], mask=msk[:, :, None], other=0.0)
    mx = tl.max(m, 0)
    w = tl.exp2(m - tl.where(mx == float("-inf"), 0.0, mx)[None, :])
    lsum = tl.sum(w * lsp, 0)
    out = tl.sum(w[:, :, None] * a, 0) / tl.where((hh < REP) & (lsum > 0), lsum, 1.0)[:, None]
    tl.store(
        O + row.to(tl.int64) * so_r + (g * REP + hh)[:, None] * HD + d[None, :],
        out.to(O.dtype.element_ty),
        mask=(hh < REP)[:, None],
    )


def _pow2_floor(x: int) -> int:
    return 1 << (max(1, int(x)).bit_length() - 1)


def _default_attn_config(bs: int, kvh: int, qr: int, device) -> dict[str, int]:
    progs = max(1, bs * kvh)
    sms = _device_sms(device)
    splits = max(1, min(16, _pow2_floor(2 * sms // progs)))
    if bs == 1 and splits > 8:
        splits = 8
    return dict(
        run_block=64 if progs < 64 else 128,
        splits=splits,
        num_warps=4 if qr <= 64 else 8,
        num_stages=2,
    )


def draft_attend_hidraft(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    draft_k_cache: torch.Tensor,
    draft_v_cache: torch.Tensor,
    draft_block_table: torch.Tensor,
    draft_block_size: int,
    idx_mapping: torch.Tensor,
    n_ctx: torch.Tensor,
    min_pos: torch.Tensor,
    far_n: torch.Tensor,
    far_tok: torch.Tensor,
    far_page: torch.Tensor,
    far_slot: Optional[torch.Tensor],
    far_size: torch.Tensor,
    far_start: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    scale: float,
    window: int,
    recent: int,
    stage_k: Optional[torch.Tensor] = None,
    stage_v: Optional[torch.Tensor] = None,
    causal: bool = False,
    true_pos: bool = False,
    sinks: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    splits: Optional[int] = None,
) -> torch.Tensor:
    """K4: HiDraft draft attention over `[far pages][local window][draft block]`.

    Args:
        q: `[bs * B, HQ, D]` or `[bs * B, HQ * D]`.
        k_blk, v_blk: `[bs * B, KVH, D]` or `[bs * B, KVH * D]` post-RoPE at
            `n_ctx .. n_ctx + B - 1`.
        draft_k_cache, draft_v_cache: `[num_blocks, draft_block_size, KVH, D]`.
        draft_block_table: `[R, max_num_blocks]` int32.
        idx_mapping: `[bs]` int32/int64 batch row -> request slot `r` (`-1` skip).
        n_ctx: `[bs]` int32 committed context length (position of draft block token 0).
        stage_k, stage_v: Optional `[R, S, 64, KVH, D]` for two-tier host offload.
            When None, reads far pages directly from `draft_k_cache / draft_v_cache`.
    """
    bs = int(idx_mapping.shape[0])
    _, blk_sz, kvh, d = draft_k_cache.shape
    assert blk_sz == draft_block_size
    rows = int(q.shape[0])
    assert rows % bs == 0, f"{rows} query rows for {bs} requests"
    B = rows // bs
    q2 = q.reshape(rows, -1)
    kb2 = k_blk.reshape(rows, -1)
    vb2 = v_blk.reshape(rows, -1)
    hq = q2.shape[1] // d
    assert hq % kvh == 0
    rep = hq // kvh
    assert q2.stride(1) == 1 and kb2.stride(1) == 1 and vb2.stride(1) == 1

    staged = stage_k is not None and stage_v is not None
    if staged:
        assert far_slot is not None
        assert stage_k.shape[2:] == (PAGE_SIZE, kvh, d)
        nslot = stage_k.shape[1]
        sk_t, sv_t = stage_k, stage_v
        fs_t = far_slot
    else:
        nslot = 1
        sk_t, sv_t = draft_k_cache, draft_v_cache
        fs_t = far_page

    max_reqs = far_n.shape[0]
    max_blks = draft_block_table.shape[1]
    farp = max(16, triton.next_power_of_2(far_page.shape[1]))
    qr = max(16, triton.next_power_of_2(B * rep))
    cfg = _default_attn_config(bs, kvh, qr, q.device)
    sp = splits if splits is not None else cfg["splits"]
    dev = q.device

    if out is None:
        out_tensor = torch.empty((rows, hq * d), device=dev, dtype=q.dtype)
        out2 = out_tensor
    else:
        out_tensor = out
        out2 = out.reshape(rows, hq * d)
    assert out2.stride(1) == 1

    has_sinks = sinks is not None
    sinks_t = sinks if has_sinks else q2
    has_kv_scale = k_scale is not None and v_scale is not None
    ks_t = k_scale if has_kv_scale else q2
    vs_t = v_scale if has_kv_scale else q2

    if sp == 1:
        _hidraft_attn_split[(bs, kvh, 1)](
            q2,
            kb2,
            vb2,
            draft_k_cache,
            draft_v_cache,
            draft_block_table,
            sk_t,
            sv_t,
            idx_mapping,
            n_ctx,
            min_pos,
            far_n,
            far_tok,
            far_page,
            fs_t,
            far_size,
            far_start,
            cos,
            sin,
            sinks_t,
            ks_t,
            vs_t,
            out2,
            out2,
            out2,
            out2,
            float(scale) * LOG2E,
            int(window),
            int(recent),
            int(cos.shape[0]),
            int(far_page.shape[1]),
            int(nslot),
            int(max_blks),
            int(max_reqs),
            q2.stride(0),
            kb2.stride(0),
            vb2.stride(0),
            draft_k_cache.stride(0),
            draft_k_cache.stride(1),
            draft_k_cache.stride(2),
            draft_v_cache.stride(0),
            draft_v_cache.stride(1),
            draft_v_cache.stride(2),
            draft_block_table.stride(0),
            sk_t.stride(0),
            sk_t.stride(1),
            sk_t.stride(2),
            sk_t.stride(3) if sk_t.ndim >= 4 else 0,
            sv_t.stride(0),
            sv_t.stride(1),
            sv_t.stride(2),
            sv_t.stride(3) if sv_t.ndim >= 4 else 0,
            far_page.stride(0),
            out2.stride(0),
            VLLM_BLK=draft_block_size,
            BLK=B,
            BLK_PAD=max(16, triton.next_power_of_2(B)),
            REP=rep,
            QR_PAD=qr,
            HD=d,
            RUN_BLOCK=cfg["run_block"],
            FARP=farp,
            STAGED=staged,
            CAUSAL=causal,
            TRUE_POS=true_pos,
            HAS_SINKS=has_sinks,
            HAS_KV_SCALE=has_kv_scale,
            DIRECT_OUT=True,
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
        return out_tensor

    mp = torch.empty((bs, kvh, sp, qr), device=dev, dtype=torch.float32)
    lp = torch.empty_like(mp)
    ap = torch.empty((bs, kvh, sp, qr, d), device=dev, dtype=torch.float32)
    _hidraft_attn_split[(bs, kvh, sp)](
        q2,
        kb2,
        vb2,
        draft_k_cache,
        draft_v_cache,
        draft_block_table,
        sk_t,
        sv_t,
        idx_mapping,
        n_ctx,
        min_pos,
        far_n,
        far_tok,
        far_page,
        fs_t,
        far_size,
        far_start,
        cos,
        sin,
        sinks_t,
        ks_t,
        vs_t,
        mp,
        lp,
        ap,
        out2,
        float(scale) * LOG2E,
        int(window),
        int(recent),
        int(cos.shape[0]),
        int(far_page.shape[1]),
        int(nslot),
        int(max_blks),
        int(max_reqs),
        q2.stride(0),
        kb2.stride(0),
        vb2.stride(0),
        draft_k_cache.stride(0),
        draft_k_cache.stride(1),
        draft_k_cache.stride(2),
        draft_v_cache.stride(0),
        draft_v_cache.stride(1),
        draft_v_cache.stride(2),
        draft_block_table.stride(0),
        sk_t.stride(0),
        sk_t.stride(1),
        sk_t.stride(2),
        sk_t.stride(3) if sk_t.ndim >= 4 else 0,
        sv_t.stride(0),
        sv_t.stride(1),
        sv_t.stride(2),
        sv_t.stride(3) if sv_t.ndim >= 4 else 0,
        far_page.stride(0),
        out2.stride(0),
        VLLM_BLK=draft_block_size,
        BLK=B,
        BLK_PAD=max(16, triton.next_power_of_2(B)),
        REP=rep,
        QR_PAD=qr,
        HD=d,
        RUN_BLOCK=cfg["run_block"],
        FARP=farp,
        STAGED=staged,
        CAUSAL=causal,
        TRUE_POS=true_pos,
        HAS_SINKS=has_sinks,
        HAS_KV_SCALE=has_kv_scale,
        DIRECT_OUT=False,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    _hidraft_attn_combine[(rows, kvh)](
        mp,
        lp,
        ap,
        out2,
        out2.stride(0),
        sp,
        BLK=B,
        REP=rep,
        REP_PAD=triton.next_power_of_2(rep),
        QR_PAD=qr,
        HD=d,
        SP_PAD=triton.next_power_of_2(sp),
        num_warps=4,
    )
    return out_tensor


def draft_attend_ref(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    draft_k_cache: torch.Tensor,
    draft_v_cache: torch.Tensor,
    draft_block_table: torch.Tensor,
    draft_block_size: int,
    idx_mapping: torch.Tensor,
    n_ctx: torch.Tensor,
    min_pos: torch.Tensor,
    far_n: torch.Tensor,
    far_tok: torch.Tensor,
    far_page: torch.Tensor,
    far_slot: Optional[torch.Tensor],
    far_size: torch.Tensor,
    far_start: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    scale: float,
    window: int,
    recent: int,
    stage_k: Optional[torch.Tensor] = None,
    stage_v: Optional[torch.Tensor] = None,
    causal: bool = False,
    true_pos: bool = False,
) -> torch.Tensor:
    """Exact fp32 PyTorch reference for `draft_attend_hidraft`."""
    bs = int(idx_mapping.shape[0])
    _, _, kvh, d = draft_k_cache.shape
    rows = int(q.shape[0])
    B = rows // bs
    hq = q.reshape(rows, -1).shape[1] // d
    rep = hq // kvh
    q3 = q.reshape(bs, B, kvh, rep, d).float()
    kb3 = k_blk.reshape(bs, B, kvh, d).float()
    vb3 = v_blk.reshape(bs, B, kvh, d).float()
    out = torch.zeros((bs, B, kvh, rep, d), dtype=torch.float32, device=q.device)
    staged = stage_k is not None and stage_v is not None

    for b in range(bs):
        r = int(idx_mapping[b])
        n = int(n_ctx[b])
        if r < 0:
            continue
        mpos = int(min_pos[r])
        fn = int(far_n[r]) if n > recent else 0
        ftok = int(far_tok[r]) if fn > 0 else 0
        run = max(0, min(n - mpos, recent if fn > 0 else window))
        c0 = n - run - ftok
        c_run = n - run

        keys_list = []
        vals_list = []
        cpos_list = []

        # Far pages
        for k_idx in range(fn):
            pg = int(far_page[r, k_idx])
            sz = int(far_size[r, k_idx])
            st = int(far_start[r, k_idx])
            if staged:
                assert far_slot is not None
                sl = int(far_slot[r, k_idx])
                fk = stage_k[r, sl, :sz].float()
                fv = stage_v[r, sl, :sz].float()
            else:
                opos = torch.arange(pg * 64, pg * 64 + sz, device=q.device)
                pb = draft_block_table[r, opos // draft_block_size].long()
                po = opos % draft_block_size
                fk = draft_k_cache[pb, po].float()
                fv = draft_v_cache[pb, po].float()
            if not true_pos:
                delta = torch.full((sz,), c0 + st - pg * 64, device=q.device, dtype=torch.int64)
                fk = rope_shift_ref(fk, delta, cos, sin)
            keys_list.append(fk)
            vals_list.append(fv)
            cpos_list.append(torch.arange(c0 + st, c0 + st + sz, device=q.device))

        # Local window
        if run > 0:
            rpos = torch.arange(c_run, n, device=q.device)
            pb = draft_block_table[r, rpos // draft_block_size].long()
            po = rpos % draft_block_size
            keys_list.append(draft_k_cache[pb, po].float())
            vals_list.append(draft_v_cache[pb, po].float())
            cpos_list.append(rpos)

        # Block keys
        keys_list.append(kb3[b])
        vals_list.append(vb3[b])
        cpos_list.append(torch.arange(n, n + B, device=q.device))

        all_k = torch.cat(keys_list, dim=0)  # [T_kv, kvh, d]
        all_v = torch.cat(vals_list, dim=0)
        all_cpos = torch.cat(cpos_list, dim=0)
        n_far_toks = ftok
        n_ctx_toks = n_far_toks + run

        for t_idx in range(B):
            lim = n + t_idx - (recent if (true_pos and fn > 0) else window)
            vis = torch.ones(all_k.shape[0], dtype=torch.bool, device=q.device)
            if true_pos:
                # Far tokens always visible; run tokens >= lim
                if run > 0:
                    vis[n_far_toks:n_ctx_toks] = all_cpos[n_far_toks:n_ctx_toks] >= lim
            else:
                vis[:n_ctx_toks] = all_cpos[:n_ctx_toks] >= lim
            if causal:
                blk_t = torch.arange(B, device=q.device)
                vis[n_ctx_toks:] = blk_t <= t_idx
            scores = torch.einsum("grd,tgd->grt", q3[b, t_idx], all_k) * scale
            scores = scores.masked_fill(~vis[None, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[b, t_idx] = torch.einsum("grt,tgd->grd", probs, all_v)

    return out.reshape(rows, hq * d)
