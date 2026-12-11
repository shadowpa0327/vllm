# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HiDraft kernels, hierarchical host/GPU KV store, and config."""

from __future__ import annotations

import math

import pytest
import torch

from vllm.config.speculative import HiDraftConfig, SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.hidraft.kernels import (
    PAGE_SIZE,
    build_rope_tables,
    draft_attend_hidraft,
    draft_attend_ref,
    keep_queries_mixed,
    max_picked_pages,
    page_mass_paged,
    page_mass_paged_ref,
    rope_shift_ref,
    select_pages,
    select_pages_ref,
    unpack_vllm_kv_cache,
)
from vllm.v1.worker.gpu.spec_decode.hidraft.store import (
    DramPageStore,
    GpuStageCache,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="HiDraft kernels require CUDA"
)


# ---------------------------------------------------------------------------
# 1. Config tests (CPU)
# ---------------------------------------------------------------------------


def test_hidraft_config_validation():
    cfg = HiDraftConfig()
    assert cfg.enabled is True
    assert cfg.page_size == 64
    assert cfg.local_window == 512
    assert cfg.host_offload is True
    assert cfg.async_overlap is True

    with pytest.raises(ValueError):
        HiDraftConfig(page_size=32)

    with pytest.raises(ValueError, match="page_size=64"):
        HiDraftConfig(page_size=128)

    with pytest.raises(ValueError, match="local_window"):
        HiDraftConfig(context_budget=512, local_window=512)

    # Ensure SpeculativeConfig accepts hidraft_config dict coercion & preserves
    # compile_factors stability.
    sc_off = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    sc_on = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=3,
        hidraft_config={"enabled": True, "local_window": 512, "context_budget": 2047},
    )
    assert sc_on.hidraft_config is not None
    assert sc_on.hidraft_config.context_budget == 2047
    assert sc_off.compile_factors() == sc_on.compile_factors()


# ---------------------------------------------------------------------------
# 2. K0: Mixed-batch committed query ring update
# ---------------------------------------------------------------------------


@requires_cuda
def test_keep_queries_mixed_prefill_verify_and_padding():
    device = torch.device("cuda")
    R, NQ, B_MAX, HQ, D = 8, 8, 8, 8, 64
    budget, local_window = 2047, 512

    qprev = torch.zeros((R, B_MAX, HQ, D), dtype=torch.bfloat16, device=device)
    prev_n = torch.full((R,), -1, dtype=torch.int32, device=device)
    prev_qlen = torch.zeros((R,), dtype=torch.int32, device=device)
    tq = torch.zeros((R, NQ, HQ, D), dtype=torch.bfloat16, device=device)
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=device)
    tick = torch.zeros((R,), dtype=torch.int32, device=device)

    # Step 1: Mixed batch:
    #   row 0 (slot 2): prefill of 12 tokens at positions 3000..3011
    #   row 1 (slot 5): verify of 4 tokens at positions 2500..2503 (first verify)
    #   row 2 (slot -1): padded row (0 tokens)
    q_pref = torch.randn((12, HQ, D), dtype=torch.bfloat16, device=device)
    q_ver1 = torch.randn((4, HQ, D), dtype=torch.bfloat16, device=device)
    qbuf = torch.cat([q_pref, q_ver1], dim=0)
    pos = torch.cat(
        [
            torch.arange(3000, 3012, dtype=torch.int64, device=device),
            torch.arange(2500, 2504, dtype=torch.int64, device=device),
        ]
    )
    qstart = torch.tensor([0, 12, 16, 16], dtype=torch.int32, device=device)
    idx_map = torch.tensor([2, 5, -1], dtype=torch.int64, device=device)
    is_pref = torch.tensor([1, 0, 0], dtype=torch.int8, device=device)
    nk = torch.zeros(3, dtype=torch.int32, device=device)
    cut = torch.zeros(3, dtype=torch.int32, device=device)
    act = torch.zeros(3, dtype=torch.int8, device=device)
    fetch_now = torch.zeros(3, dtype=torch.int8, device=device)

    keep_queries_mixed(
        qbuf,
        pos,
        qstart,
        idx_map,
        qprev,
        prev_n,
        prev_qlen,
        tq,
        qpos,
        nk,
        cut,
        act,
        fetch_now,
        tick,
        num_reqs=3,
        budget=budget,
        local_window=local_window,
        refresh_interval=1,
        is_prefilling=is_pref,
    )
    torch.cuda.synchronize()

    # Check prefill slot 2: last 8 tokens (3004..3011) stored, fetch_now == 0!
    assert int(nk[0]) == 3012
    assert int(cut[0]) == 3012 - local_window
    assert int(act[0]) == 1
    assert int(fetch_now[0]) == 0
    for p in range(3004, 3012):
        assert int(qpos[2, p % NQ]) == p
        torch.testing.assert_close(tq[2, p % NQ], q_pref[p - 3000])

    # Check verify slot 5: only row 0 (pos 2500) committed, fetch_now == 1!
    assert int(nk[1]) == 2501
    assert int(cut[1]) == 2501 - local_window
    assert int(act[1]) == 1
    assert int(fetch_now[1]) == 1
    assert int(qpos[5, 2500 % NQ]) == 2500
    torch.testing.assert_close(tq[5, 2500 % NQ], q_ver1[0])
    assert int(prev_n[5]) == 2500 and int(prev_qlen[5]) == 4

    # Check padded row 2: skipped cleanly
    assert int(nk[2]) == 0 and int(act[2]) == 0 and int(fetch_now[2]) == 0

    # Step 2: Slot 5 accepted 3 tokens from previous verify (2500, 2501, 2502),
    # so next verify starts at p0 = 2503!
    q_ver2 = torch.randn((4, HQ, D), dtype=torch.bfloat16, device=device)
    pos2 = torch.arange(2503, 2507, dtype=torch.int64, device=device)
    qstart2 = torch.tensor([0, 4], dtype=torch.int32, device=device)
    idx2 = torch.tensor([5], dtype=torch.int64, device=device)
    nk2 = torch.zeros(1, dtype=torch.int32, device=device)
    cut2 = torch.zeros(1, dtype=torch.int32, device=device)
    act2 = torch.zeros(1, dtype=torch.int8, device=device)
    fetch2 = torch.zeros(1, dtype=torch.int8, device=device)

    keep_queries_mixed(
        q_ver2,
        pos2,
        qstart2,
        idx2,
        qprev,
        prev_n,
        prev_qlen,
        tq,
        qpos,
        nk2,
        cut2,
        act2,
        fetch2,
        tick,
        num_reqs=1,
        budget=budget,
        local_window=local_window,
    )
    torch.cuda.synchronize()

    # Rows 1, 2 of q_ver1 (positions 2501, 2502) AND row 0 of q_ver2 (pos 2503)
    # must now be in the confirmed ring tq[5]!
    for p, expected in [(2500, q_ver1[0]), (2501, q_ver1[1]), (2502, q_ver1[2]), (2503, q_ver2[0])]:
        assert int(qpos[5, p % NQ]) == p
        torch.testing.assert_close(tq[5, p % NQ], expected)


# ---------------------------------------------------------------------------
# 3. K1: Block-table-native page scoring (BF16 & FP8, multiple block sizes)
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("vllm_block_size", [16, 32, 64, 128])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_page_mass_paged_matches_reference(vllm_block_size: int, use_fp8: bool):
    torch.manual_seed(42)
    device = torch.device("cuda")
    R, NQ, HQ, KVH, D = 6, 8, 32, 8, 128
    max_seq = 4096
    max_blks = math.ceil(max_seq / vllm_block_size)
    num_phys_blks = R * max_blks + 16

    # Allocate canonical vLLM unified KV cache [num_blocks, KVH, block_size, 2*D]
    raw_kv_bf16 = torch.randn(
        (num_phys_blks, KVH, vllm_block_size, 2 * D),
        dtype=torch.bfloat16,
        device=device,
    ) * 0.5
    if use_fp8:
        k_scale = torch.tensor([0.05], dtype=torch.float32, device=device)
        raw_kv = (raw_kv_bf16.float() / k_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        kv_dtype_str = "fp8_e4m3"
    else:
        k_scale = None
        raw_kv = raw_kv_bf16
        kv_dtype_str = "auto"

    k_cache, _ = unpack_vllm_kv_cache(raw_kv, KVH, D, kv_dtype_str)

    # Random non-contiguous block table per request (block 0 reserved as null)
    perm = torch.randperm(num_phys_blks - 1, device=device, dtype=torch.int32) + 1
    block_table = perm[: R * max_blks].view(R, max_blks).contiguous()

    tq = torch.randn((R, NQ, HQ, D), dtype=torch.bfloat16, device=device) * 0.5
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=device)
    # 4 batch rows: 2 active long, 1 inactive (cut=0), 1 padded (idx=-1)
    idx_map = torch.tensor([1, 4, 2, -1], dtype=torch.int64, device=device)
    n_keys = torch.tensor([3100, 2600, 1000, 0], dtype=torch.int32, device=device)
    cut = torch.tensor([3100 - 512, 2600 - 512, 0, 0], dtype=torch.int32, device=device)
    for b, (r, n) in enumerate([(1, 3100), (4, 2600), (2, 1000)]):
        for i in range(NQ):
            p = n - NQ + i
            qpos[r, p % NQ] = p

    scaling = D**-0.5
    pages_max = math.ceil(max_seq / PAGE_SIZE)
    mass_triton = page_mass_paged(
        tq,
        qpos,
        idx_map,
        n_keys,
        cut,
        block_table,
        k_cache,
        vllm_block_size,
        scaling,
        k_scale=k_scale,
        pages_max=pages_max,
    )
    mass_ref = page_mass_paged_ref(
        tq,
        qpos,
        idx_map,
        n_keys,
        cut,
        block_table,
        k_cache,
        vllm_block_size,
        scaling,
        k_scale=k_scale,
        pages_max=pages_max,
    )
    torch.cuda.synchronize()

    # Inactive & padded rows must be exact 0
    assert float(mass_triton[2].abs().max()) == 0.0
    assert float(mass_triton[3].abs().max()) == 0.0

    tol = 5e-2 if use_fp8 else 5e-3
    torch.testing.assert_close(mass_triton, mass_ref, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# 4. K2: Top-K far page selection
# ---------------------------------------------------------------------------


@requires_cuda
def test_select_pages_matches_reference():
    torch.manual_seed(123)
    device = torch.device("cuda")
    R, pages = 4, 128
    far_budget = 1535
    npick = max_picked_pages(far_budget)

    mass = torch.rand((2, pages), dtype=torch.float32, device=device)
    cut = torch.tensor([5000, 3100], dtype=torch.int32, device=device)
    min_pos = torch.tensor([0, 640, 0, 0], dtype=torch.int32, device=device)
    idx_map = torch.tensor([1, 3], dtype=torch.int64, device=device)
    active = torch.tensor([1, 1], dtype=torch.int8, device=device)

    far_n = torch.zeros(R, dtype=torch.int32, device=device)
    far_tok = torch.zeros(R, dtype=torch.int32, device=device)
    far_page = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_size = torch.zeros((R, npick), dtype=torch.int32, device=device)
    far_start = torch.zeros((R, npick), dtype=torch.int32, device=device)

    select_pages(
        mass,
        cut,
        min_pos,
        idx_map,
        active,
        far_n,
        far_tok,
        far_page,
        far_size,
        far_start,
        far_budget,
    )
    torch.cuda.synchronize()

    for b, r in enumerate([1, 3]):
        ref_p, ref_sz = select_pages_ref(
            mass[b], int(cut[b]), far_budget, min_pos=int(min_pos[r])
        )
        n = int(far_n[r])
        assert n == len(ref_p)
        assert far_page[r, :n].tolist() == ref_p
        assert far_size[r, :n].tolist() == ref_sz
        assert int(far_tok[r]) == sum(ref_sz) <= far_budget
        # Verify ascending order and exclusive prefix sum far_start
        assert ref_p == sorted(ref_p)
        exp_start = [sum(ref_sz[:i]) for i in range(n)]
        assert far_start[r, :n].tolist() == exp_start
        # Verify min_pos respected
        for pg in ref_p:
            assert pg * PAGE_SIZE >= int(min_pos[r])


# ---------------------------------------------------------------------------
# 5. K3: Two-tier pinned Host DRAM store + GPU stage cache
# ---------------------------------------------------------------------------


@requires_cuda
def test_dram_page_store_and_gpu_stage_cache():
    torch.manual_seed(7)
    device = torch.device("cuda")
    R, P_MAX, L, KVH, D = 4, 32, 3, 4, 64
    num_host_blocks = 64  # block 0 is reserved null_block
    npick = 8
    S = 16  # 2 * npick

    store = DramPageStore(
        num_host_blocks, L, KVH, D, device=device, dtype=torch.bfloat16
    )
    cache = GpuStageCache.alloc(
        R, L, KVH, D, num_slots=S, n_pick=npick, device=device, dtype=torch.bfloat16
    )

    # Non-contiguous physical host block table for slot 1 (pages 0..9 -> hblks 10..19),
    # and slot 2 shares physical prefix host blocks 10..13 (APC prefix hit!).
    host_bt = torch.zeros((R, P_MAX), dtype=torch.int32, device=device)
    host_bt[1, :10] = torch.arange(10, 20, dtype=torch.int32, device=device)
    host_bt[2, :4] = torch.arange(10, 14, dtype=torch.int32, device=device)

    # Write 10 pages (640 tokens) for slot 1 across all L layers in one launch,
    # plus 16 rejected tokens with req_slot == -1 (must not corrupt any block!)
    n_valid = 640
    all_k = torch.randn((L, n_valid + 16, KVH, D), dtype=torch.bfloat16, device=device)
    all_v = torch.randn((L, n_valid + 16, KVH, D), dtype=torch.bfloat16, device=device)
    positions = torch.cat(
        [
            torch.arange(n_valid, dtype=torch.int64, device=device),
            torch.zeros(16, dtype=torch.int64, device=device),
        ]
    )
    req_slots = torch.cat(
        [
            torch.full((n_valid,), 1, dtype=torch.int32, device=device),
            torch.full((16,), -1, dtype=torch.int32, device=device),
        ]
    )
    store.write_all_layers(all_k, all_v, positions, req_slots, host_bt)
    torch.cuda.synchronize()

    # Check host CPU view matches written K/V bit-for-bit at physical hblk
    for pg in [0, 3, 9]:
        hblk = int(host_bt[1, pg])
        for li in range(L):
            expected_k = all_k[li, pg * 64 : (pg + 1) * 64].cpu()
            expected_v = all_v[li, pg * 64 : (pg + 1) * 64].cpu()
            torch.testing.assert_close(store.host[hblk, li, 0], expected_k, atol=0, rtol=0)
            torch.testing.assert_close(store.host[hblk, li, 1], expected_v, atol=0, rtol=0)

    # Plan & gather pages [1, 4, 7, 9] for slot 1
    far_n = torch.tensor([0, 4, 0, 0], dtype=torch.int32, device=device)
    far_page = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_page[1, :4] = torch.tensor([1, 4, 7, 9], dtype=torch.int32, device=device)
    far_slot = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    idx_map = torch.tensor([1], dtype=torch.int64, device=device)
    act = torch.tensor([1], dtype=torch.int8, device=device)

    store.fetch(cache, host_bt, idx_map, far_n, far_page, far_slot, active=act)
    torch.cuda.synchronize()

    assert cache.stats.tolist() == [4, 0, 1]  # 4 fetches, 0 hits, 1 plan
    for i, pg in enumerate([1, 4, 7, 9]):
        sl = int(far_slot[1, i])
        hblk = int(host_bt[1, pg])
        assert 0 <= sl < S
        assert int(cache.resid[1, sl]) == hblk
        torch.testing.assert_close(
            cache.stage[1, sl].cpu(), store.host[hblk], atol=0, rtol=0
        )

    # Second pick with overlap: [1, 4, 8, 9] -> 3 hits, 1 fetch!
    far_page[1, :4] = torch.tensor([1, 4, 8, 9], dtype=torch.int32, device=device)
    store.fetch(cache, host_bt, idx_map, far_n, far_page, far_slot, active=act)
    torch.cuda.synchronize()
    assert cache.stats.tolist() == [5, 3, 2]
    for i, pg in enumerate([1, 4, 8, 9]):
        sl = int(far_slot[1, i])
        hblk = int(host_bt[1, pg])
        torch.testing.assert_close(
            cache.stage[1, sl].cpu(), store.host[hblk], atol=0, rtol=0
        )

    # APC prefix sharing: slot 2 never wrote pages 0..3, but host_bt[2, :4]
    # points to the same physical host blocks 10..13 -> gathers exact KV!
    far_n[2] = 2
    far_page[2, :2] = torch.tensor([0, 3], dtype=torch.int32, device=device)
    store.fetch(
        cache,
        host_bt,
        torch.tensor([2], dtype=torch.int64, device=device),
        far_n,
        far_page,
        far_slot,
        active=act,
    )
    torch.cuda.synchronize()
    for i, pg in enumerate([0, 3]):
        sl = int(far_slot[2, i])
        hblk = int(host_bt[2, pg])
        torch.testing.assert_close(
            cache.stage[2, sl].cpu(), store.host[hblk], atol=0, rtol=0
        )

    # Reset slot clears residency
    cache.reset_slot(1)
    assert bool((cache.resid[1] == -1).all())


# ---------------------------------------------------------------------------
# 6. K4: Draft attention with constant-delta Re-RoPE (staged & GPU-resident)
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("staged", [True, False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("true_pos", [False, True])
@pytest.mark.parametrize("draft_blk_sz", [16, 64])
@pytest.mark.parametrize("splits", [1, 4])
def test_draft_attend_hidraft_matches_reference(
    staged: bool, causal: bool, true_pos: bool, draft_blk_sz: int, splits: int
):
    torch.manual_seed(99)
    device = torch.device("cuda")
    R, bs, B, HQ, KVH, D = 4, 2, 8, 32, 8, 128
    window, recent = 2047, 512
    far_budget = window - recent
    npick = max_picked_pages(far_budget)
    max_seq = 4096
    max_blks = math.ceil(max_seq / draft_blk_sz)
    num_phys = R * max_blks + 16

    raw_kv = torch.randn(
        (num_phys, KVH, draft_blk_sz, 2 * D), dtype=torch.bfloat16, device=device
    ) * 0.4
    dk, dv = unpack_vllm_kv_cache(raw_kv, KVH, D)
    perm = torch.randperm(num_phys - 1, device=device, dtype=torch.int32) + 1
    dbt = perm[: R * max_blks].view(R, max_blks).contiguous()

    # Build RoPE delta table
    theta = 1000000.0
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    cos, sin = build_rope_tables(inv_freq, max_seq + 2 * PAGE_SIZE, device)

    # Request 0 (slot 1): long context n=3500 with 6 far pages (incl. partial last page)
    # Request 1 (slot 3): short context n=400 with 0 far pages (native fallback)
    idx_map = torch.tensor([1, 3], dtype=torch.int64, device=device)
    n_ctx = torch.tensor([3500, 400], dtype=torch.int32, device=device)
    min_pos = torch.zeros(R, dtype=torch.int32, device=device)

    far_n = torch.zeros(R, dtype=torch.int32, device=device)
    far_tok = torch.zeros(R, dtype=torch.int32, device=device)
    far_page = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_slot = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_size = torch.zeros((R, npick), dtype=torch.int32, device=device)
    far_start = torch.zeros((R, npick), dtype=torch.int32, device=device)

    picked_pages = [0, 3, 12, 20, 35, 46]
    picked_sizes = [64, 64, 64, 64, 64, 44]
    far_n[1] = len(picked_pages)
    far_tok[1] = sum(picked_sizes)
    far_page[1, : len(picked_pages)] = torch.tensor(picked_pages, dtype=torch.int32, device=device)
    far_size[1, : len(picked_pages)] = torch.tensor(picked_sizes, dtype=torch.int32, device=device)
    far_start[1, : len(picked_pages)] = torch.tensor(
        [sum(picked_sizes[:i]) for i in range(len(picked_sizes))],
        dtype=torch.int32,
        device=device,
    )

    stage_k = stage_v = None
    if staged:
        S = 16
        stage_k = torch.zeros((R, S, PAGE_SIZE, KVH, D), dtype=torch.bfloat16, device=device)
        stage_v = torch.zeros((R, S, PAGE_SIZE, KVH, D), dtype=torch.bfloat16, device=device)
        for i, (pg, sz) in enumerate(zip(picked_pages, picked_sizes)):
            sl = i * 2 + 1
            far_slot[1, i] = sl
            opos = torch.arange(pg * 64, pg * 64 + sz, device=device)
            pb = dbt[1, opos // draft_blk_sz].long()
            po = opos % draft_blk_sz
            stage_k[1, sl, :sz] = dk[pb, po]
            stage_v[1, sl, :sz] = dv[pb, po]

    q = torch.randn((bs * B, HQ, D), dtype=torch.bfloat16, device=device) * 0.4
    k_blk = torch.randn((bs * B, KVH, D), dtype=torch.bfloat16, device=device) * 0.4
    v_blk = torch.randn((bs * B, KVH, D), dtype=torch.bfloat16, device=device) * 0.4
    scale = D**-0.5

    out_triton = draft_attend_hidraft(
        q,
        k_blk,
        v_blk,
        dk,
        dv,
        dbt,
        draft_blk_sz,
        idx_map,
        n_ctx,
        min_pos,
        far_n,
        far_tok,
        far_page,
        far_slot if staged else None,
        far_size,
        far_start,
        cos,
        sin,
        scale=scale,
        window=window,
        recent=recent,
        stage_k=stage_k,
        stage_v=stage_v,
        causal=causal,
        true_pos=true_pos,
        splits=splits,
    )
    out_ref = draft_attend_ref(
        q,
        k_blk,
        v_blk,
        dk,
        dv,
        dbt,
        draft_blk_sz,
        idx_map,
        n_ctx,
        min_pos,
        far_n,
        far_tok,
        far_page,
        far_slot if staged else None,
        far_size,
        far_start,
        cos,
        sin,
        scale=scale,
        window=window,
        recent=recent,
        stage_k=stage_k,
        stage_v=stage_v,
        causal=causal,
        true_pos=true_pos,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_triton.float(), out_ref, atol=2e-2, rtol=2e-2)


@requires_cuda
def test_rope_delta_equivalence_at_long_context():
    """Verify rotating a post-RoPE key at opos=131000 by delta=cpos-opos matches
    applying RoPE directly at cpos=128 (testing fp64 angle precision)."""
    device = torch.device("cuda")
    D = 128
    theta = 1000000.0
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    cos, sin = build_rope_tables(inv_freq, 132000, device)

    k_raw = torch.randn((16, 8, D), dtype=torch.float32, device=device)
    opos = torch.arange(131000, 131016, device=device)
    cpos = torch.arange(128, 144, device=device)
    k_at_opos = rope_shift_ref(k_raw, opos, cos, sin)
    k_repositioned = rope_shift_ref(k_at_opos, cpos - opos, cos, sin)
    k_direct_cpos = rope_shift_ref(k_raw, cpos, cos, sin)

    torch.testing.assert_close(k_repositioned, k_direct_cpos, atol=1e-4, rtol=1e-4)


@requires_cuda
def test_async_overlap_stream_parity():
    """Verify running K1 + K2 + K3 on a forked side CUDA stream concurrently
    with main-stream compute produces bit-identical staged pages and picks."""
    torch.manual_seed(2026)
    device = torch.device("cuda")
    R, P_MAX, L, NQ, HQ, KVH, D = 4, 64, 2, 8, 16, 4, 64
    vllm_blk = 64
    far_budget = 640
    npick = max_picked_pages(far_budget)
    S = 2 * npick
    max_blks = P_MAX

    raw_kv = torch.randn((R * max_blks + 4, KVH, vllm_blk, 2 * D), dtype=torch.bfloat16, device=device) * 0.4
    k_cache, _ = unpack_vllm_kv_cache(raw_kv, KVH, D)
    bt = (torch.arange(R * max_blks, dtype=torch.int32, device=device) + 1).view(R, max_blks)
    tq = torch.randn((R, NQ, HQ, D), dtype=torch.bfloat16, device=device) * 0.4
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=device)
    n = 3000
    for i in range(NQ):
        qpos[0, (n - NQ + i) % NQ] = n - NQ + i

    num_host_blocks = R * P_MAX + 4
    host_bt = (torch.arange(R * P_MAX, dtype=torch.int32, device=device) + 1).view(R, P_MAX)
    store = DramPageStore(num_host_blocks, L, KVH, D, device=device, dtype=torch.bfloat16)
    all_k = torch.randn((L, n, KVH, D), dtype=torch.bfloat16, device=device)
    all_v = torch.randn((L, n, KVH, D), dtype=torch.bfloat16, device=device)
    store.write_all_layers(
        all_k,
        all_v,
        torch.arange(n, dtype=torch.int64, device=device),
        torch.zeros(n, dtype=torch.int32, device=device),
        host_bt,
    )

    idx_map = torch.tensor([0], dtype=torch.int64, device=device)
    nk = torch.tensor([n], dtype=torch.int32, device=device)
    cut = torch.tensor([n - 512], dtype=torch.int32, device=device)
    act = torch.tensor([1], dtype=torch.int8, device=device)
    min_pos = torch.zeros(R, dtype=torch.int32, device=device)

    def run_pipeline(use_side_stream: bool):
        cache = GpuStageCache.alloc(R, L, KVH, D, num_slots=S, n_pick=npick, device=device)
        far_n = torch.zeros(R, dtype=torch.int32, device=device)
        far_tok = torch.zeros(R, dtype=torch.int32, device=device)
        far_page = torch.full((R, npick), -1, dtype=torch.int32, device=device)
        far_slot = torch.full((R, npick), -1, dtype=torch.int32, device=device)
        far_size = torch.zeros((R, npick), dtype=torch.int32, device=device)
        far_start = torch.zeros((R, npick), dtype=torch.int32, device=device)

        main = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device) if use_side_stream else main
        ev_pick = torch.cuda.Event()
        ev_done = torch.cuda.Event()
        if use_side_stream:
            ev_pick.record(main)
            side.wait_event(ev_pick)
        with torch.cuda.stream(side):
            mass = page_mass_paged(
                tq, qpos, idx_map, nk, cut, bt, k_cache, vllm_blk, D**-0.5, pages_max=P_MAX
            )
            select_pages(
                mass, cut, min_pos, idx_map, act, far_n, far_tok, far_page, far_size, far_start, far_budget
            )
            store.fetch(cache, host_bt, idx_map, far_n, far_page, far_slot, active=act)
        if use_side_stream:
            ev_done.record(side)
            # Simulated remaining target-layer compute on main stream
            dummy = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
            _ = dummy @ dummy
            main.wait_event(ev_done)
        torch.cuda.synchronize()
        return far_n[0].item(), far_page[0].clone(), far_slot[0].clone(), cache.stage[0].clone()

    n_sync, fp_sync, fs_sync, st_sync = run_pipeline(False)
    n_async, fp_async, fs_async, st_async = run_pipeline(True)
    assert n_sync == n_async > 0
    torch.testing.assert_close(fp_async, fp_sync, atol=0, rtol=0)
    torch.testing.assert_close(fs_async, fs_sync, atol=0, rtol=0)
    for k in range(n_sync):
        sl = int(fs_async[k])
        torch.testing.assert_close(st_async[sl], st_sync[sl], atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("use_fp8", [False, True])
def test_k1_page_mass_qwen4_exp_d256_tp2(use_fp8: bool):
    """Verify K1 page_mass_paged for Qwen3.8-Flash-Next TP=2 geometry:
    hq=12, kvh=1, d=256, nq=8 (RG=128, D=256)."""
    torch.manual_seed(777)
    device = torch.device("cuda")
    R, bs, nq, hq, kvh, d = 4, 2, 8, 12, 1, 256
    vllm_blk = 64
    max_blks = 40
    total_blks = R * max_blks + 4

    raw_k = torch.randn((total_blks, vllm_blk, kvh, d), dtype=torch.bfloat16, device=device) * 0.3
    if use_fp8:
        k_scale = torch.tensor(0.25, dtype=torch.float32, device=device)
        k_cache = (raw_k.float() / k_scale).to(torch.float8_e4m3fn)
    else:
        k_scale = None
        k_cache = raw_k

    bt = (torch.arange(R * max_blks, dtype=torch.int32, device=device) + 1).view(R, max_blks)
    tq = torch.randn((R, nq, hq, d), dtype=torch.bfloat16, device=device) * 0.3
    qpos = torch.full((R, nq), -1, dtype=torch.int32, device=device)
    nk = torch.tensor([1600, 1100], dtype=torch.int32, device=device)
    cut = torch.tensor([1088, 588], dtype=torch.int32, device=device)
    idx_map = torch.tensor([0, 2], dtype=torch.int64, device=device)
    for bi in range(bs):
        r = int(idx_map[bi])
        n = int(nk[bi])
        for i in range(nq):
            qpos[r, (n - nq + i) % nq] = n - nq + i

    scaling = d**-0.5
    got = page_mass_paged(
        tq, qpos, idx_map, nk, cut, bt, k_cache, vllm_blk, scaling, k_scale=k_scale
    )
    ref = page_mass_paged_ref(
        tq, qpos, idx_map, nk, cut, bt, k_cache, vllm_blk, scaling, k_scale=k_scale
    )
    torch.cuda.synchronize()
    atol = 0.08 if use_fp8 else 0.02
    torch.testing.assert_close(got, ref, atol=atol, rtol=0.02)


@requires_cuda
def test_k4_draft_attend_fp8_local_kv_scales():
    """Verify K4 draft_attend_hidraft accurately dequantizes FP8 local draft KV
    cache with non-unit k_scale and v_scale while reading BF16 staged far pages."""
    torch.manual_seed(999)
    device = torch.device("cuda")
    R, bs, B, hq, kvh, d = 2, 1, 8, 8, 2, 128
    draft_blk_sz = 64
    window, recent = 1024, 256
    far_budget = window - recent
    npick = max_picked_pages(far_budget)
    S = 2 * npick
    n = 1600
    max_blks = 32
    total_blks = R * max_blks + 4

    dk_bf16 = torch.randn((total_blks, draft_blk_sz, kvh, d), dtype=torch.bfloat16, device=device) * 0.4
    dv_bf16 = torch.randn((total_blks, draft_blk_sz, kvh, d), dtype=torch.bfloat16, device=device) * 0.4
    k_scale = torch.tensor(0.35, dtype=torch.float32, device=device)
    v_scale = torch.tensor(0.45, dtype=torch.float32, device=device)
    dk_fp8 = (dk_bf16.float() / k_scale).to(torch.float8_e4m3fn)
    dv_fp8 = (dv_bf16.float() / v_scale).to(torch.float8_e4m3fn)
    # Reference uses the exact FP8-quantized + rescaled values
    dk_deq = (dk_fp8.float() * k_scale).to(torch.bfloat16)
    dv_deq = (dv_fp8.float() * v_scale).to(torch.bfloat16)

    dbt = (torch.arange(R * max_blks, dtype=torch.int32, device=device) + 1).view(R, max_blks)
    stage_k = torch.randn((R, S, PAGE_SIZE, kvh, d), dtype=torch.bfloat16, device=device) * 0.4
    stage_v = torch.randn((R, S, PAGE_SIZE, kvh, d), dtype=torch.bfloat16, device=device) * 0.4

    q = torch.randn((bs * B, hq, d), dtype=torch.bfloat16, device=device) * 0.4
    k_blk = torch.randn((bs * B, kvh, d), dtype=torch.bfloat16, device=device) * 0.4
    v_blk = torch.randn((bs * B, kvh, d), dtype=torch.bfloat16, device=device) * 0.4
    idx_map = torch.tensor([0], dtype=torch.int64, device=device)
    n_ctx = torch.tensor([n], dtype=torch.int32, device=device)
    min_pos = torch.zeros(R, dtype=torch.int32, device=device)
    far_n = torch.tensor([4, 0], dtype=torch.int32, device=device)
    far_tok = torch.tensor([256, 0], dtype=torch.int32, device=device)
    far_page = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_slot = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_size = torch.zeros((R, npick), dtype=torch.int32, device=device)
    far_start = torch.zeros((R, npick), dtype=torch.int32, device=device)
    for k, pg in enumerate([1, 4, 9, 14]):
        far_page[0, k] = pg
        far_slot[0, k] = k
        far_size[0, k] = PAGE_SIZE
        far_start[0, k] = k * PAGE_SIZE

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    cos, sin = build_rope_tables(inv_freq, 4096, device)
    scale = d**-0.5

    out_fp8 = draft_attend_hidraft(
        q, k_blk, v_blk, dk_fp8, dv_fp8, dbt, draft_blk_sz,
        idx_map, n_ctx, min_pos, far_n, far_tok, far_page, far_slot, far_size, far_start,
        cos, sin, scale=scale, window=window, recent=recent,
        stage_k=stage_k, stage_v=stage_v, causal=False, true_pos=False,
        k_scale=k_scale, v_scale=v_scale, splits=2,
    )
    out_ref = draft_attend_ref(
        q, k_blk, v_blk, dk_deq, dv_deq, dbt, draft_blk_sz,
        idx_map, n_ctx, min_pos, far_n, far_tok, far_page, far_slot, far_size, far_start,
        cos, sin, scale=scale, window=window, recent=recent,
        stage_k=stage_k, stage_v=stage_v, causal=False, true_pos=False,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_fp8.float(), out_ref, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 7. Native vLLM KV-Cache Managers (DFlashHiDraftManager + HostManager + APC)
# ---------------------------------------------------------------------------


def test_dflash_hidraft_managers_and_apc():
    """Verify DFlashHiDraftManager (GPU local window) and DFlashHiDraftHostManager
    (private CPU host block pool, backpressure sentinel, and native APC sharing)."""
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashHiDraftHostManager,
        DFlashHiDraftManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        HiDraftHostPageSpec,
        KVCacheGroup,
    )
    from vllm.v1.request import Request

    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)

    # 1. HiDraftHostPageSpec sizing & no layer views
    host_spec = HiDraftHostPageSpec(
        block_size=64,
        num_layers=8,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
    )
    assert host_spec.has_layer_views is False
    assert host_spec.page_size_bytes == 64 * 2 * 8 * 4 * 128 * 2

    # 2. DFlashHiDraftManager retains local_window=512 on GPU and frees earlier blocks
    gpu_pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=64)
    gpu_spec = AttentionSpec(
        block_size=64, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    gpu_group = KVCacheGroup(
        kv_cache_specs={"draft.layers.0.attn": gpu_spec},
        manager_config=DFlashHiDraftManager.config(
            sliding_window=512, num_speculative_tokens=15, max_in_flight_steps=1
        ),
        block_size=gpu_spec.block_size,
    )
    gpu_mgr = DFlashHiDraftManager(
        kv_cache_group=gpu_group,
        block_pool=gpu_pool,
        kv_cache_group_id=0,
        dcp_world_size=1,
        scheduler_block_size=64,
        enable_caching=True,
    )
    # 2048-token prefill: leading blocks before tail (512 + 15 = 527) are unbacked (null)
    blks = gpu_mgr.allocate_new_blocks("r0", num_tokens=2048, num_tokens_main_model=2048)
    assert len(blks) == 32
    null_prefix = sum(1 for b in blks if b.is_null)
    backed = sum(1 for b in blks if not b.is_null)
    assert null_prefix == (2048 - 527) // 64
    assert backed == 32 - null_prefix
    gpu_mgr.free("r0")

    # 3. DFlashHiDraftHostManager: private CPU pool, admission backpressure, APC hit
    host_group = KVCacheGroup(
        kv_cache_specs={"hidraft.host_kv": host_spec},
        manager_config=DFlashHiDraftHostManager.config(),
        block_size=host_spec.block_size,
        host_resident=True,
        enable_kv_transfer=False,
    )
    host_mgr = DFlashHiDraftHostManager(
        kv_cache_group=host_group,
        block_pool=gpu_pool,
        kv_cache_group_id=1,
        dcp_world_size=1,
        scheduler_block_size=64,
        enable_caching=True,
    )
    host_mgr.bind_host_pool(num_blocks=20)  # 19 usable host blocks + 1 null
    assert host_mgr.block_pool is not gpu_pool
    assert host_mgr.uses_slot_mapping is False
    assert host_mgr.records_new_block_ids is False
    assert host_mgr.take_pending_cow_copies() == []

    # Fits in host pool -> reports 0 GPU blocks needed
    need_gpu = host_mgr.get_num_blocks_to_allocate(
        "r1",
        num_tokens=640,  # 10 host blocks
        new_computed_blocks=[],
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        num_tokens_main_model=640,
    )
    assert need_gpu == 0

    # Exceeds host pool (25 > 19) -> triggers scheduler backpressure sentinel
    too_big = host_mgr.get_num_blocks_to_allocate(
        "r_big",
        num_tokens=25 * 64,
        new_computed_blocks=[],
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        num_tokens_main_model=25 * 64,
    )
    assert too_big == gpu_pool.num_gpu_blocks + 1

    # Allocate & cache 10 host blocks for req1 (640 tokens), then free into host pool
    hasher = get_request_block_hasher(64, hash_fn)
    toks = list(range(640))
    req1 = Request(
        request_id="r1",
        prompt_token_ids=toks,
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_hasher=hasher,
    )
    gpu_free_before = gpu_pool.get_num_free_blocks()
    hblks1 = host_mgr.allocate_new_blocks("r1", num_tokens=640, num_tokens_main_model=640)
    assert len(hblks1) == 10
    assert gpu_pool.get_num_free_blocks() == gpu_free_before  # zero GPU blocks consumed!
    host_mgr.cache_blocks(req1, num_tokens=640, replay_boundaries=(639, 640))
    freed_to_gpu = host_mgr.pop_blocks_for_free("r1")
    assert freed_to_gpu == []
    assert gpu_pool.get_num_free_blocks() == gpu_free_before

    # Turn 2 with same 640-token prefix + 64 new tokens -> APC hits all 10 host blocks!
    req2 = Request(
        request_id="r2",
        prompt_token_ids=toks + list(range(1000, 1064)),
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_hasher=hasher,
    )
    hit_blocks, hit_len = DFlashHiDraftHostManager.find_longest_cache_hit(
        block_hashes=req2.block_hashes,
        max_length=640,
        kv_cache_group_ids=[1],
        block_pool=host_mgr.block_pool,
        block_size=64,
        manager_config=host_mgr.manager_config,
        alignment_tokens=64,
        num_request_tokens=704,
    )
    assert hit_len == 640
    assert [b.block_id for b in hit_blocks[0]] == [b.block_id for b in hblks1]


def test_hidraft_kv_cache_planning_and_coordinator():
    """End-to-end CPU check of vLLM V1 planning -> worker projection ->
    scheduler config -> HybridKVCacheCoordinator with DFlashHiDraftManager +
    DFlashHiDraftHostManager (both APC off and APC on)."""
    from types import SimpleNamespace

    from vllm.config.cache import CacheConfig
    from vllm.config.speculative import HiDraftConfig
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        get_kv_cache_configs,
    )
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config,
        get_max_concurrency_for_kv_cache_config,
        init_none_hash,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashHiDraftHostManager,
        DFlashHiDraftManager,
        FullAttentionManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)

    cache_cfg = CacheConfig(block_size=16, enable_prefix_caching=True)
    cache_cfg.kv_cache_layout = "BLNHC"
    vllm_config = SimpleNamespace(
        cache_config=cache_cfg,
        model_config=SimpleNamespace(
            max_model_len=4096,
            original_max_model_len=4096,
            dtype=torch.bfloat16,
            supports_kv_cache_grouping=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=2048,
            disable_hybrid_kv_cache_manager=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=SimpleNamespace(
            hidraft_config=HiDraftConfig(
                enabled=True,
                context_budget=2047,
                local_window=512,
                host_offload=True,
                host_dram_gib=0.25,
            )
        ),
        kv_transfer_config=None,
        num_lookahead_tokens=7,
        num_reprefillable_tokens=0,
        max_in_flight_tokens=2048,
    )

    tgt_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    dft_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    worker_layers = {
        "model.layers.0.self_attn.attn": FullAttentionManager.layer_config(tgt_spec),
        "model.layers.1.self_attn.attn": FullAttentionManager.layer_config(tgt_spec),
        "draft.layers.0.self_attn.attn": DFlashHiDraftManager.layer_config(
            dft_spec,
            sliding_window=512,
            num_speculative_tokens=7,
            max_in_flight_steps=1,
            num_lookahead_tokens=7,
        ),
    }

    global_groups = get_global_kv_cache_groups(
        vllm_config, [worker_layers, worker_layers]
    )
    assert any(
        g.host_resident and issubclass(g.manager_cls, DFlashHiDraftHostManager)
        for g in global_groups
    )

    kv_configs = get_kv_cache_configs(
        vllm_config,
        [worker_layers, worker_layers],
        [512 * (1 << 20), 512 * (1 << 20)],
        global_groups,
    )
    assert len(kv_configs) == 2
    assert kv_configs[0].hidraft_host_num_blocks is not None
    assert kv_configs[0].hidraft_host_num_blocks == kv_configs[1].hidraft_host_num_blocks
    assert kv_configs[0].pool_num_blocks(1) == kv_configs[0].hidraft_host_num_blocks
    assert get_max_concurrency_for_kv_cache_config(vllm_config, kv_configs[0]) > 0

    sched_cfg = generate_scheduler_kv_cache_config(kv_configs)
    assert sched_cfg.hidraft_host_num_blocks == kv_configs[0].hidraft_host_num_blocks

    sched_bs, hash_bs = resolve_kv_cache_block_sizes(sched_cfg, vllm_config)
    assert sched_bs % 64 == 0 and 64 % hash_bs == 0

    coord = get_kv_cache_coordinator(
        kv_cache_config=sched_cfg,
        max_model_len=4096,
        max_in_flight_tokens=2048,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
    )
    host_mgrs = [
        m for m in coord.single_type_managers if isinstance(m, DFlashHiDraftHostManager)
    ]
    assert len(host_mgrs) == 1
    assert host_mgrs[0].block_pool is not coord.block_pool
    assert host_mgrs[0].block_pool.num_gpu_blocks == sched_cfg.hidraft_host_num_blocks

    # Full coordinator APC round-trip across target + GPU local draft + host draft
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    hasher = get_request_block_hasher(hash_bs, hash_fn)
    prompt = list(range(1024))
    req1 = Request(
        request_id="c1",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_hasher=hasher,
    )
    coord.allocate_new_blocks("c1", num_tokens=1024, num_tokens_main_model=1024)
    coord.cache_blocks(req1, num_computed_tokens=1024)
    host_gid = next(
        i
        for i, m in enumerate(coord.single_type_managers)
        if isinstance(m, DFlashHiDraftHostManager)
    )
    req1_host_ids = [b.block_id for b in coord.single_type_managers[host_gid].req_to_blocks["c1"]]
    coord.free(req1)

    req2 = Request(
        request_id="c2",
        prompt_token_ids=prompt + list(range(2000, 2128)),
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_hasher=hasher,
    )
    hit_blocks, hit_len, _ = coord.find_longest_cache_hit(
        req2.block_hashes, max_cache_hit_length=1024, num_request_tokens=1152
    )
    assert hit_len == 1024
    assert [b.block_id for b in hit_blocks[host_gid]] == req1_host_ids


@requires_cuda
def test_mid_context_continuity_local_window_to_budget():
    """Verify local_window < n <= budget (512 < 1000 <= 2047) with GPU draft
    blocks before n - 512 unbacked (null=0) matches full-context attention
    bit-accurately using pooled host DRAM + GpuStageCache with delta = 0."""
    torch.manual_seed(314)
    device = torch.device("cuda")
    R, L, B, HQ, KVH, D = 2, 1, 8, 16, 4, 64
    window, recent = 2047, 512
    far_budget = window - recent
    npick = max_picked_pages(far_budget)
    S = 2 * npick
    n = 1000  # strictly between local_window (512) and budget (2047)
    draft_blk_sz = 64
    max_blks = 32

    # Full ground-truth context KV for [0, n)
    full_k = torch.randn((L, n, KVH, D), dtype=torch.bfloat16, device=device) * 0.4
    full_v = torch.randn((L, n, KVH, D), dtype=torch.bfloat16, device=device) * 0.4

    # Host pooled DramPageStore holds ALL [0, n) pages
    num_host_blocks = 32
    host_bt = torch.zeros((R, max_blks), dtype=torch.int32, device=device)
    host_bt[0, :16] = torch.arange(1, 17, dtype=torch.int32, device=device)
    store = DramPageStore(num_host_blocks, L, KVH, D, device=device, dtype=torch.bfloat16)
    cache = GpuStageCache.alloc(
        R, L, KVH, D, num_slots=S, n_pick=npick, device=device, dtype=torch.bfloat16
    )
    store.write_all_layers(
        full_k,
        full_v,
        torch.arange(n, dtype=torch.int64, device=device),
        torch.zeros(n, dtype=torch.int32, device=device),
        host_bt,
    )

    # GPU draft KV cache: populate ONLY trailing local_window blocks (simulating
    # DFlashHiDraftManager leaving blocks < (n - 512) // 64 as null_block = 0!)
    dk_gpu = torch.zeros((32, draft_blk_sz, KVH, D), dtype=torch.bfloat16, device=device)
    dv_gpu = torch.zeros((32, draft_blk_sz, KVH, D), dtype=torch.bfloat16, device=device)
    dbt_gpu = torch.zeros((R, max_blks), dtype=torch.int32, device=device)
    dbt_full = torch.zeros((R, max_blks), dtype=torch.int32, device=device)
    dk_full = torch.zeros((32, draft_blk_sz, KVH, D), dtype=torch.bfloat16, device=device)
    dv_full = torch.zeros((32, draft_blk_sz, KVH, D), dtype=torch.bfloat16, device=device)
    first_gpu_blk = (n - recent) // draft_blk_sz  # 488 // 64 = 7
    for blk in range(16):
        pblk = blk + 1
        t0, t1 = blk * draft_blk_sz, min(n, (blk + 1) * draft_blk_sz)
        dbt_full[0, blk] = pblk
        dk_full[pblk, : t1 - t0] = full_k[0, t0:t1]
        dv_full[pblk, : t1 - t0] = full_v[0, t0:t1]
        if blk >= first_gpu_blk:
            dbt_gpu[0, blk] = pblk
            dk_gpu[pblk, : t1 - t0] = full_k[0, t0:t1]
            dv_gpu[pblk, : t1 - t0] = full_v[0, t0:t1]

    # K2 selects ALL far pages in [0, cut = n - 512 = 488) since 488 <= far_budget
    mass = torch.ones((1, max_blks), dtype=torch.float32, device=device)
    cut = torch.tensor([n - recent], dtype=torch.int32, device=device)
    min_pos = torch.zeros(R, dtype=torch.int32, device=device)
    idx_map = torch.tensor([0], dtype=torch.int64, device=device)
    act = torch.tensor([1], dtype=torch.int8, device=device)
    far_n = torch.zeros(R, dtype=torch.int32, device=device)
    far_tok = torch.zeros(R, dtype=torch.int32, device=device)
    far_page = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_slot = torch.full((R, npick), -1, dtype=torch.int32, device=device)
    far_size = torch.zeros((R, npick), dtype=torch.int32, device=device)
    far_start = torch.zeros((R, npick), dtype=torch.int32, device=device)

    select_pages(
        mass, cut, min_pos, idx_map, act, far_n, far_tok, far_page, far_size, far_start, far_budget
    )
    store.fetch(cache, host_bt, idx_map, far_n, far_page, far_slot, active=act)
    torch.cuda.synchronize()
    assert int(far_tok[0]) == n - recent  # all 488 far tokens selected!

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    cos, sin = build_rope_tables(inv_freq, 4096, device)
    q = torch.randn((B, HQ, D), dtype=torch.bfloat16, device=device) * 0.4
    k_blk = torch.randn((B, KVH, D), dtype=torch.bfloat16, device=device) * 0.4
    v_blk = torch.randn((B, KVH, D), dtype=torch.bfloat16, device=device) * 0.4
    n_ctx = torch.tensor([n], dtype=torch.int32, device=device)

    # HiDraft output (GPU local 512 + staged host [0..488) with delta=0)
    out_hidraft = draft_attend_hidraft(
        q, k_blk, v_blk, dk_gpu, dv_gpu, dbt_gpu, draft_blk_sz,
        idx_map, n_ctx, min_pos, far_n, far_tok, far_page, far_slot, far_size, far_start,
        cos, sin, scale=D**-0.5, window=window, recent=recent,
        stage_k=cache.stage[:, :, 0, 0], stage_v=cache.stage[:, :, 0, 1],
        causal=False, true_pos=False, splits=2,
    )
    # Full-context ground truth (all [0..1000) in GPU cache, far_n = 0)
    out_full = draft_attend_ref(
        q, k_blk, v_blk, dk_full, dv_full, dbt_full, draft_blk_sz,
        idx_map, n_ctx, min_pos,
        torch.zeros_like(far_n), torch.zeros_like(far_tok),
        far_page, None, far_size, far_start,
        cos, sin, scale=D**-0.5, window=window, recent=recent,
        causal=False, true_pos=False,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_hidraft.float(), out_full, atol=2e-2, rtol=2e-2)
