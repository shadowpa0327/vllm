# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiDraft runtime controller for vLLM V1 (GPUModelRunner / MRV2).

Coordinates:
  1. Target middle-layer scoring hook (`on_target_scoring_layer`) invoked from
     `unified_attention_with_output` on the target's middle full-attention layer.
  2. Dedicated side CUDA stream (`hidraft_stream`) running K0 (query ring update),
     K1 (block-table-native page attention mass scan), optional TP reduction,
     K2 (top-K far page selection), and K3 (LRU stage plan + persistent UVA
     host-to-GPU page gather) overlapped with target layers `L_score+1 .. L-1`.
  3. Draft context K/V write-through to the pooled pinned host-DRAM page store
     (`on_dflash_context_kv`), indexed by `DFlashHiDraftHostManager`'s host
     block table so every committed 64-token page is retained off-GPU and
     natively participates in Automatic Prefix Caching (APC).
  4. Draft attention interception (`on_draft_attention`) invoking K4
     (`draft_attend_hidraft`) over `[far pages + delta Re-RoPE][local window][block]`.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.models.utils import extract_layer_index
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core.single_type_kv_cache_manager import DFlashHiDraftHostManager
from vllm.v1.worker.gpu.spec_decode.hidraft.kernels import (
    PAGE_SIZE,
    ScanWorkspace,
    build_rope_tables,
    draft_attend_hidraft,
    extract_rope_inv_freq,
    keep_queries_mixed,
    max_picked_pages,
    page_mass_paged,
    select_pages,
    unpack_vllm_kv_cache,
)
from vllm.v1.worker.gpu.spec_decode.hidraft.store import (
    DramPageStore,
    GpuStageCache,
)

if TYPE_CHECKING:
    from vllm.config.speculative import HiDraftConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Small helper Triton kernels (zero host sync, CUDA-graph safe)
# ---------------------------------------------------------------------------


@triton.jit
def _fill_ctx_req_slots_kernel(
    QSTART,
    IDX_MAP,
    NUM_REJ,
    OUT_SLOTS,
    num_reqs,
    max_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    """Map every valid committed target token in `[q_start, q_end - num_rej)` to
    its `req_state_idx`, and rejected / trailing tokens to `-1`."""
    b = tl.program_id(0)
    if b == num_reqs:
        total = tl.load(QSTART + num_reqs)
        for i in range(total, max_tokens, BLOCK_SIZE):
            off = i + tl.arange(0, BLOCK_SIZE)
            tl.store(OUT_SLOTS + off, -1, mask=off < max_tokens)
        return
    r = tl.load(IDX_MAP + b).to(tl.int32)
    q_start = tl.load(QSTART + b)
    q_end = tl.load(QSTART + b + 1)
    n_rej = tl.load(NUM_REJ + b)
    valid_end = tl.maximum(q_start, q_end - n_rej)
    for i in range(q_start, q_end, BLOCK_SIZE):
        off = i + tl.arange(0, BLOCK_SIZE)
        m = off < q_end
        val = tl.where(off < valid_end, r, -1)
        tl.store(OUT_SLOTS + off, val, mask=m)


@triton.jit
def _stamp_timer_kernel(BUF, STEP, n_rows, point, NEXT: tl.constexpr):
    t = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )
    s = tl.load(STEP)
    if NEXT:
        s = s + 1
        tl.store(STEP, s)
    row = s % n_rows
    tl.store(BUF + row * 8 + point, t)


class _TimelineStamps:
    """Device-side %globaltimer timestamps for overlap verification."""

    POINTS = 8  # 0:fwd_start, 1:pick_layer, 2:side_start, 3:scan_done,
    #             4:select_done, 5:fetch_done, 6:fwd_end_pre_join, 7:post_join

    def __init__(self, n_rows: int, device: torch.device) -> None:
        self.buf = torch.zeros((n_rows, self.POINTS), dtype=torch.int64, device=device)
        self.step = torch.zeros(1, dtype=torch.int64, device=device)
        self.n_rows = n_rows

    def record(self, point: int, *, next_step: bool = False) -> None:
        _stamp_timer_kernel[(1,)](
            self.buf, self.step, self.n_rows, point, NEXT=next_step, num_warps=1
        )

    def summary_ms(self) -> dict[str, float]:
        torch.cuda.synchronize()
        s = int(self.step.item())
        if s <= 0:
            return {}
        n = min(s, self.n_rows)
        rows = self.buf[1 : n + 1].cpu().double() if s < self.n_rows else self.buf.cpu().double()
        valid = (rows[:, 7] > rows[:, 0]) & (rows[:, 5] > rows[:, 2])
        if not bool(valid.any()):
            return {}
        r = rows[valid]
        return {
            "steps": int(r.shape[0]),
            "target_fwd_ms": float(((r[:, 7] - r[:, 0]) / 1e6).mean()),
            "second_half_target_ms": float(((r[:, 6] - r[:, 1]) / 1e6).mean()),
            "side_total_ms": float(((r[:, 5] - r[:, 2]) / 1e6).mean()),
            "side_scan_ms": float(((r[:, 3] - r[:, 2]) / 1e6).mean()),
            "side_select_ms": float(((r[:, 4] - r[:, 3]) / 1e6).mean()),
            "side_fetch_ms": float(((r[:, 5] - r[:, 4]) / 1e6).mean()),
            "join_stall_ms": float(((r[:, 7] - r[:, 6]) / 1e6).mean()),
        }


# ---------------------------------------------------------------------------
# Scoring layer & draft layer discovery
# ---------------------------------------------------------------------------


def _is_full_target_attn_layer(mod: Any) -> bool:
    """Return True for full-attention target decoder layers (standard `Attention`
    or custom full-attention owners like `Qwen4ExpQSAAttention`), excluding
    sliding-window, Mamba/GDN, and indexer-only auxiliary caches."""
    if isinstance(mod, Attention):
        return mod.sliding_window is None and mod.attn_type == AttentionType.DECODER
    if not isinstance(mod, AttentionLayerBase):
        return False
    if getattr(mod, "sliding_window", None) is not None:
        return False
    if getattr(mod, "attn_type", None) != AttentionType.DECODER:
        return False
    impl = getattr(mod, "impl", None)
    return (
        hasattr(mod, "num_heads")
        and hasattr(mod, "num_kv_heads")
        and hasattr(mod, "kv_cache")
        and impl is not None
        and hasattr(impl, "scale")
    )


def _find_target_scoring_and_join_layers(
    vllm_config: VllmConfig,
    draft_attn_layer_names: set[str],
    scoring_layer_idx: int,
) -> tuple[str, Any, str | None, Any | None]:
    """Select the target model's scoring layer (middle full-attention layer by
    default, skipping linear/GDN/Mamba/sliding-window layers) and the last
    full-attention layer strictly after it (for in-graph fork-join)."""
    static_ctx = vllm_config.compilation_config.static_forward_context
    candidates: list[tuple[int, str, Any]] = []
    for name, mod in static_ctx.items():
        if name in draft_attn_layer_names:
            continue
        if not _is_full_target_attn_layer(mod):
            continue
        try:
            idx = extract_layer_index(name)
        except Exception:
            idx = len(candidates)
        candidates.append((idx, name, mod))
    if not candidates:
        raise RuntimeError(
            "HiDraft could not find any full-attention target attention layer in "
            "static_forward_context."
        )
    candidates.sort(key=lambda x: x[0])
    chosen_pos: int | None = None
    if scoring_layer_idx >= 0:
        for pos, (idx, _, _) in enumerate(candidates):
            if idx == scoring_layer_idx:
                chosen_pos = pos
                break
        if chosen_pos is None:
            avail = [idx for idx, _, _ in candidates]
            raise ValueError(
                f"HiDraft scoring_layer={scoring_layer_idx} not found among target "
                f"full-attention layers {avail}."
            )
    else:
        chosen_pos = len(candidates) // 2
    _, score_name, score_mod = candidates[chosen_pos]
    if chosen_pos < len(candidates) - 1:
        _, join_name, join_mod = candidates[-1]
    else:
        join_name, join_mod = None, None
    return score_name, score_mod, join_name, join_mod


def _find_draft_attn_modules(
    speculator: DraftModelSpeculator,
    vllm_config: VllmConfig,
) -> tuple[list[tuple[str, Attention]], list[torch.nn.Module]]:
    """Return ordered `(layer_name, Attention)` list and their parent attention
    wrappers (which carry `.rotary_emb` and `.causal`)."""
    static_ctx = vllm_config.compilation_config.static_forward_context
    draft_names = speculator.draft_attn_layer_names
    attn_list: list[tuple[int, str, Attention]] = []
    for name in draft_names:
        mod = static_ctx.get(name)
        if isinstance(mod, Attention):
            try:
                idx = extract_layer_index(name)
            except Exception:
                idx = len(attn_list)
            attn_list.append((idx, name, mod))
    attn_list.sort(key=lambda x: x[0])
    ordered = [(name, mod) for _, name, mod in attn_list]

    # Locate parent modules holding `rotary_emb` for each Attention instance.
    attn_ids = {id(mod): i for i, (_, mod) in enumerate(ordered)}
    parents: list[torch.nn.Module | None] = [None] * len(ordered)
    for mod in speculator.model.modules():
        inner = getattr(mod, "attn", None)
        if inner is not None and id(inner) in attn_ids:
            parents[attn_ids[id(inner)]] = mod
    return ordered, [p for p in parents if p is not None]


# ---------------------------------------------------------------------------
# HiDraftRuntime
# ---------------------------------------------------------------------------


class HiDraftRuntime:
    """Per-worker HiDraft runtime owned by `GPUModelRunner`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        hidraft_config: HiDraftConfig,
        speculator: DraftModelSpeculator,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        device: torch.device,
        input_buffers: InputBuffers | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.vllm_config = vllm_config
        self.cfg = hidraft_config
        self.speculator = speculator
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.device = device
        self.input_buffers = input_buffers
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.pmax = triton.cdiv(self.max_model_len, PAGE_SIZE)

        # ---- 1. Target scoring & join layer discovery ----
        (
            self.scoring_layer_name,
            self.scoring_layer,
            self.join_layer_name,
            self.join_layer,
        ) = _find_target_scoring_and_join_layers(
            vllm_config,
            speculator.draft_attn_layer_names,
            hidraft_config.scoring_layer,
        )
        self.target_kv_group_id = self._find_kv_group_id(self.scoring_layer_name)
        self.target_block_size = block_tables.block_sizes[self.target_kv_group_id]
        self.hq_t = int(self.scoring_layer.num_heads)
        self.kvh_t = int(self.scoring_layer.num_kv_heads)
        self.d_t = int(
            getattr(
                self.scoring_layer,
                "head_size",
                getattr(self.scoring_layer, "head_dim", 0),
            )
        )
        self.scaling_t = float(self.scoring_layer.impl.scale)

        # ---- 2. Draft attention layers discovery ----
        self.draft_layers, self.draft_parents = _find_draft_attn_modules(
            speculator, vllm_config
        )
        if not self.draft_layers:
            raise RuntimeError("HiDraft found no draft Attention layers.")
        self.L_d = len(self.draft_layers)
        self.draft_layer_idx_by_name = {
            name: i for i, (name, _) in enumerate(self.draft_layers)
        }
        a0 = self.draft_layers[0][1]
        self.hq_d = a0.num_heads
        self.kvh_d = a0.num_kv_heads
        self.d_d = a0.head_size
        self.draft_dtype = a0.kv_cache_torch_dtype
        if self.draft_dtype not in (torch.bfloat16, torch.float16):
            self.draft_dtype = vllm_config.model_config.dtype
        self.draft_kv_group_ids = [
            self._find_kv_group_id(name) for name, _ in self.draft_layers
        ]
        self.draft_block_sizes = [
            block_tables.block_sizes[gid] for gid in self.draft_kv_group_ids
        ]
        self.draft_layer_causal = [
            bool(getattr(p, "causal", True)) for p in self.draft_parents
        ] if len(self.draft_parents) == self.L_d else [False] * self.L_d

        # ---- 3. Budget / window / Re-RoPE geometry ----
        draft_sw = a0.sliding_window
        self.draft_window = (
            int(draft_sw) - 1 if draft_sw is not None else 2047
        )
        self.budget = (
            int(hidraft_config.context_budget)
            if hidraft_config.context_budget > 0
            else self.draft_window
        )
        self.local_window = int(hidraft_config.local_window)
        self.far_budget = self.budget - self.local_window
        if not (PAGE_SIZE <= self.local_window < self.budget):
            raise ValueError(
                f"HiDraft requires page_size ({PAGE_SIZE}) <= local_window "
                f"({self.local_window}) < context_budget ({self.budget})."
            )
        self.npick = max_picked_pages(self.far_budget)
        self.nq = int(hidraft_config.num_queries)
        self.refresh_interval = int(hidraft_config.refresh_interval)
        self.reposition = bool(hidraft_config.reposition)
        self.host_offload = bool(hidraft_config.host_offload)
        self.async_overlap = bool(hidraft_config.async_overlap)
        self.tp_pick_scope = hidraft_config.tp_pick_scope
        # When host_offload is enabled, DFlashHiDraftManager retains only
        # `local_window` tokens on GPU, so far-page staging must activate as
        # soon as committed length exceeds `local_window` (for local_window <
        # n <= budget, K2 selects all far pages with delta=0 for exact context).
        self.trigger_len = self.local_window if self.host_offload else self.budget

        # For full-attention drafters (no native sliding window), allow all
        # selected far pages + local window + draft block to be visible.
        self.attn_window = (
            self.draft_window
            if draft_sw is not None
            else self.budget + speculator.num_query_per_req + 1
        )

        # Build fp64-angle -> fp32 Re-RoPE tables from draft rotary_emb
        if self.reposition:
            rot = getattr(self.draft_parents[0], "rotary_emb", None) if self.draft_parents else None
            if rot is None:
                raise RuntimeError(
                    "HiDraft reposition=True requires draft attention layers with rotary_emb."
                )
            if not getattr(rot, "is_neox_style", True) or getattr(rot, "rotary_dim", self.d_d) != self.d_d:
                raise RuntimeError(
                    f"HiDraft Re-RoPE requires full NeoX RoPE (got is_neox_style="
                    f"{getattr(rot, 'is_neox_style', None)}, rotary_dim="
                    f"{getattr(rot, 'rotary_dim', None)}, head_dim={self.d_d})."
                )
            inv_freq = extract_rope_inv_freq(rot)
            self.cos, self.sin = build_rope_tables(
                inv_freq, self.max_model_len + 2 * PAGE_SIZE, device
            )
        else:
            self.cos = torch.ones((1, self.d_d // 2), dtype=torch.float32, device=device)
            self.sin = torch.zeros((1, self.d_d // 2), dtype=torch.float32, device=device)

        # ---- 4. Pre-allocate static device buffers (CUDA-graph safe) ----
        R = self.max_num_reqs
        i32 = dict(dtype=torch.int32, device=device)
        q_dtype = vllm_config.model_config.dtype
        self.b_max = max(2, vllm_config.num_speculative_tokens + 2)
        self.qbuf = torch.zeros(
            (self.max_num_tokens, self.hq_t, self.d_t), dtype=q_dtype, device=device
        )
        self.qprev = torch.zeros(
            (R, self.b_max, self.hq_t, self.d_t), dtype=q_dtype, device=device
        )
        self.prev_n = torch.full((R,), -1, **i32)
        self.prev_qlen = torch.zeros((R,), **i32)
        self.tq = torch.zeros(
            (R, self.nq, self.hq_t, self.d_t), dtype=q_dtype, device=device
        )
        self.qpos = torch.full((R, self.nq), -1, **i32)
        self.tick = torch.zeros((R,), **i32)
        self.min_pos = torch.zeros((R,), **i32)

        # Per-batch scratch buffers
        self.nk = torch.zeros((R,), **i32)
        self.cut = torch.zeros((R,), **i32)
        self.act = torch.zeros((R,), dtype=torch.int8, device=device)
        self.fetch_now = torch.zeros((R,), dtype=torch.int8, device=device)
        self.is_prefilling_gpu = torch.zeros((R,), dtype=torch.int8, device=device)
        self.mass = torch.zeros((R, self.pmax), dtype=torch.float32, device=device)

        # Per-slot selection results
        self.far_n = torch.zeros((R,), **i32)
        self.far_tok = torch.zeros((R,), **i32)
        self.far_page = torch.full((R, self.npick), -1, **i32)
        self.far_slot = torch.full((R, self.npick), -1, **i32)
        self.far_size = torch.zeros((R, self.npick), **i32)
        self.far_start = torch.zeros((R, self.npick), **i32)

        # Context KV write-through slot map & static FULL-graph target/draft metadata
        self.ctx_req_slots = torch.full((self.max_num_tokens,), -1, **i32)
        self.target_idx_mapping = torch.full((R,), -1, dtype=torch.int64, device=device)
        self.draft_n_ctx = torch.zeros((R,), **i32)
        self.draft_idx_mapping = torch.full((R,), -1, dtype=torch.int64, device=device)

        # K1 scan workspace (pre-allocated for up to max_num_reqs)
        from vllm.v1.worker.gpu.spec_decode.hidraft.kernels import scan_rows

        rg = scan_rows(self.nq, self.hq_t, self.kvh_t)
        self.scan_ws = ScanWorkspace.alloc_for(R, self.kvh_t, rg, self.pmax, device)

        # ---- 5. Two-tier pooled Host DRAM store & bounded GPU Stage Cache ----
        self.host_kv_group_id: int | None = self._find_hidraft_host_kv_group_id()
        self.host_block_table: torch.Tensor | None = None
        self.store: DramPageStore | None = None
        self.stage_cache: GpuStageCache | None = None
        if self.host_offload:
            if (
                self.host_kv_group_id is None
                or kv_cache_config.hidraft_host_num_blocks is None
            ):
                raise RuntimeError(
                    "HiDraft host_offload=True requires a DFlashHiDraftHostManager "
                    "host-resident KV cache group."
                )
            self.host_block_table = self.block_tables.block_tables[
                self.host_kv_group_id
            ].gpu
            num_stage_slots = (
                int(hidraft_config.gpu_stage_slots)
                if hidraft_config.gpu_stage_slots > 0
                else max(2 * self.npick, 4 * self.npick)
            )
            self.stage_cache = GpuStageCache.alloc(
                R,
                self.L_d,
                self.kvh_d,
                self.d_d,
                num_slots=num_stage_slots,
                n_pick=self.npick,
                device=device,
                dtype=self.draft_dtype,
            )
            self.store = DramPageStore(
                kv_cache_config.hidraft_host_num_blocks,
                self.L_d,
                self.kvh_d,
                self.d_d,
                device=device,
                dtype=self.draft_dtype,
                gather_programs=int(hidraft_config.gather_programs),
                stream_evict=True,
            )

        # ---- 6. Side stream, events, TP & diagnostics ----
        self.tp_group = get_tp_group()
        self.tp_size = self.tp_group.world_size
        self.side_stream = torch.cuda.Stream(device=device)
        self.ev_pick = torch.cuda.Event()
        self.ev_done = torch.cuda.Event()
        self._pending_mode: str | None = None
        self._pending_tp_stage_b: tuple[int, torch.Tensor, bool] | None = None
        self._captured_pending_join: bool = False
        self._captured_tp_stage_b: tuple[int, torch.Tensor, bool] | None = None
        self._pending_prefill_fetch: bool = False
        self._target_batch: InputBatch | None = None
        self._target_dummy: bool = True
        self._target_num_reqs: int = 0
        self._target_num_tokens: int = 0

        self._draft_active: bool = False
        self._draft_num_reqs: int = 0

        self.counts = torch.zeros(4, dtype=torch.int64, device=device)
        # [0: draft_rows, 1: draft_rows_with_far, 2: target_picks, 3: target_rounds]
        self.stamps = (
            _TimelineStamps(4096, device) if hidraft_config.enable_timing else None
        )

        # ---- 7. Attach zero-overhead hooks onto scoring + join + draft layers ----
        self.scoring_layer.hidraft_scoring_hook = self.on_target_scoring_layer
        if self.join_layer is not None:
            self.join_layer.hidraft_join_hook = self.on_target_join_layer
        for _, attn_layer in self.draft_layers:
            attn_layer.hidraft_draft_hook = self.on_draft_attention

        stage_desc = (
            f"GPU stage {self.stage_cache.nbytes / (1 << 20):.1f} MiB "
            f"({self.stage_cache.stage.shape[1]} slots/req), {self.store.describe()}"
            if self.stage_cache is not None and self.store is not None
            else "GPU-resident (no host offload)"
        )
        logger.info(
            "HiDraft initialized in %.2fs: scoring_layer=%s (join=%s, grp=%d, blk=%d, "
            "%d/%d heads x %d), draft_layers=%d (%d/%d heads x %d), "
            "budget=%d (far=%d + local=%d, npick=%d), %s, overlap=%s, reposition=%s",
            time.perf_counter() - t0,
            self.scoring_layer_name,
            self.join_layer_name,
            self.target_kv_group_id,
            self.target_block_size,
            self.hq_t,
            self.kvh_t,
            self.d_t,
            self.L_d,
            self.hq_d,
            self.kvh_d,
            self.d_d,
            self.budget,
            self.far_budget,
            self.local_window,
            self.npick,
            stage_desc,
            self.async_overlap,
            self.reposition,
        )

    def _find_kv_group_id(self, layer_name: str) -> int:
        for gid, grp in enumerate(self.kv_cache_config.kv_cache_groups):
            if layer_name in grp.layer_names:
                return gid
        raise RuntimeError(
            f"HiDraft layer {layer_name!r} not found in kv_cache_config groups."
        )

    def _find_hidraft_host_kv_group_id(self) -> int | None:
        for gid, grp in enumerate(self.kv_cache_config.kv_cache_groups):
            if grp.host_resident and issubclass(
                grp.manager_cls, DFlashHiDraftHostManager
            ):
                return gid
        return None

    # ---- Request lifecycle hooks ----

    def on_add_request(self, req_index: int) -> None:
        self.far_n[req_index] = 0
        self.far_tok[req_index] = 0
        self.far_page[req_index].fill_(-1)
        self.far_slot[req_index].fill_(-1)
        self.qpos[req_index].fill_(-1)
        self.prev_n[req_index] = -1
        self.prev_qlen[req_index] = 0
        self.tick[req_index] = 0
        self.min_pos[req_index] = 0
        if self.stage_cache is not None:
            self.stage_cache.reset_slot(req_index)

    def on_remove_request(self, req_index: int) -> None:
        self.far_n[req_index] = 0
        self.far_tok[req_index] = 0
        self.prev_n[req_index] = -1
        self.prev_qlen[req_index] = 0
        if self.stage_cache is not None:
            self.stage_cache.reset_slot(req_index)

    # ---- Target forward hooks ----

    def on_target_forward_start(
        self, input_batch: InputBatch, *, dummy_run: bool = False
    ) -> None:
        self._target_batch = input_batch
        self._target_dummy = dummy_run
        self._pending_mode = None
        self._pending_prefill_fetch = False
        if dummy_run or input_batch.num_reqs == 0:
            self._target_num_reqs = 0
            self._target_num_tokens = 0
            self.target_idx_mapping.fill_(-1)
            self.is_prefilling_gpu.zero_()
            return
        bs = input_batch.num_reqs
        bs_pad = input_batch.num_reqs_after_padding
        self._target_num_reqs = bs
        self._target_num_tokens = input_batch.num_tokens
        self.target_idx_mapping[:bs].copy_(input_batch.idx_mapping[:bs])
        if bs_pad > bs:
            self.target_idx_mapping[bs:bs_pad].fill_(-1)
        if input_batch.has_prefill:
            is_pref_cpu = torch.from_numpy(
                input_batch.is_prefilling_np[:bs].astype("int8", copy=False)
            )
            self.is_prefilling_gpu[:bs].copy_(is_pref_cpu, non_blocking=True)
            if bs_pad > bs:
                self.is_prefilling_gpu[bs:bs_pad].zero_()
            self._pending_prefill_fetch = self.host_offload
        else:
            self.is_prefilling_gpu[:bs_pad].zero_()
        if self.stamps is not None and not input_batch.has_prefill:
            self.stamps.record(0, next_step=True)

    def _needs_tp_reduce(self) -> bool:
        return self.tp_size > 1 and self.tp_pick_scope == "all"

    def _run_scoring_stage_a(
        self,
        stream: torch.cuda.Stream,
        *,
        bs: int,
        ntok: int,
        idx_map: torch.Tensor,
        positions: torch.Tensor,
        qstart: torch.Tensor,
        is_pref: torch.Tensor | None,
        record_stamps: bool,
    ) -> None:
        """K0 (query ring update) + K1 (key scan) -> `self.mass[:bs]`."""
        nk = self.nk[:bs]
        cut = self.cut[:bs]
        act = self.act[:bs]
        fetch_now = self.fetch_now[:bs]

        with torch.cuda.stream(stream):
            if record_stamps and self.stamps is not None:
                self.stamps.record(2)
            keep_queries_mixed(
                self.qbuf[:ntok],
                positions,
                qstart,
                idx_map,
                self.qprev,
                self.prev_n,
                self.prev_qlen,
                self.tq,
                self.qpos,
                nk,
                cut,
                act,
                fetch_now,
                self.tick,
                num_reqs=bs,
                budget=self.trigger_len,
                local_window=self.local_window,
                refresh_interval=self.refresh_interval,
                is_prefilling=is_pref,
            )
            k_cache, _ = unpack_vllm_kv_cache(
                self.scoring_layer.kv_cache,
                self.kvh_t,
                self.d_t,
                self.scoring_layer.kv_cache_dtype,
            )
            k_scale = (
                self.scoring_layer._k_scale
                if self.scoring_layer.kv_cache_dtype.startswith("fp8")
                else None
            )
            target_bt = self.block_tables.block_tables[self.target_kv_group_id].gpu
            page_mass_paged(
                self.tq,
                self.qpos,
                idx_map,
                nk,
                cut,
                target_bt,
                k_cache,
                self.target_block_size,
                self.scaling_t,
                k_scale=k_scale,
                pages_max=self.pmax,
                out=self.mass[:bs],
                ws=self.scan_ws,
                stream_evict=True,
            )
            if record_stamps and self.stamps is not None:
                self.stamps.record(3)

    def _run_scoring_stage_b(
        self,
        stream: torch.cuda.Stream,
        *,
        bs: int,
        idx_map: torch.Tensor,
        record_stamps: bool,
        do_tp_reduce: bool,
    ) -> None:
        """Optional TP all_reduce(mass) + K2 (select_pages) + K3 (stage fetch)."""
        cut = self.cut[:bs]
        act = self.act[:bs]
        fetch_now = self.fetch_now[:bs]
        mass = self.mass[:bs]
        with torch.cuda.stream(stream):
            if do_tp_reduce:
                reduced = self.tp_group.all_reduce(mass)
                if reduced is not mass:
                    mass.copy_(reduced)
            select_pages(
                mass,
                cut,
                self.min_pos,
                idx_map,
                act,
                self.far_n,
                self.far_tok,
                self.far_page,
                self.far_size,
                self.far_start,
                self.far_budget,
            )
            if record_stamps and self.stamps is not None:
                self.stamps.record(4)
            if (
                self.store is not None
                and self.stage_cache is not None
                and self.host_block_table is not None
            ):
                self.store.fetch(
                    self.stage_cache,
                    self.host_block_table,
                    idx_map,
                    self.far_n,
                    self.far_page,
                    self.far_slot,
                    active=fetch_now,
                )
            if record_stamps and self.stamps is not None:
                self.stamps.record(5)
            self.counts[2] += act.to(torch.int64).sum()
            self.counts[3] += 1

    def _run_scoring_pipeline_tensors(
        self,
        stream: torch.cuda.Stream,
        *,
        bs: int,
        ntok: int,
        idx_map: torch.Tensor,
        positions: torch.Tensor,
        qstart: torch.Tensor,
        is_pref: torch.Tensor | None,
        record_stamps: bool,
    ) -> None:
        self._run_scoring_stage_a(
            stream,
            bs=bs,
            ntok=ntok,
            idx_map=idx_map,
            positions=positions,
            qstart=qstart,
            is_pref=is_pref,
            record_stamps=record_stamps,
        )
        self._run_scoring_stage_b(
            stream,
            bs=bs,
            idx_map=idx_map,
            record_stamps=record_stamps,
            do_tp_reduce=self._needs_tp_reduce(),
        )

    def _run_scoring_pipeline(self, stream: torch.cuda.Stream) -> None:
        ib = self._target_batch
        bs = self._target_num_reqs
        if ib is None or bs <= 0:
            return
        self._run_scoring_pipeline_tensors(
            stream,
            bs=bs,
            ntok=self._target_num_tokens,
            idx_map=ib.idx_mapping[:bs],
            positions=ib.positions[: self._target_num_tokens],
            qstart=ib.query_start_loc[: bs + 1],
            is_pref=self.is_prefilling_gpu[:bs] if ib.has_prefill else None,
            record_stamps=self.stamps is not None and not ib.has_prefill,
        )

    def _copy_queries_to_qbuf(self, layer: Any, query: torch.Tensor, ntok: int) -> None:
        q_slice = query[:ntok]
        if q_slice.dtype != self.qbuf.dtype:
            # Handle FP8 pre-quantized queries (dequantize via layer._q_scale).
            q_scale = getattr(layer, "_q_scale", None)
            if q_scale is not None and str(q_slice.dtype).startswith("torch.float8"):
                self.qbuf[:ntok].copy_(
                    (q_slice.float() * q_scale.float()).to(self.qbuf.dtype)
                )
            else:
                self.qbuf[:ntok].copy_(q_slice.to(self.qbuf.dtype))
        else:
            self.qbuf[:ntok].copy_(q_slice)

    def on_target_scoring_layer(
        self,
        layer: Any,
        query: torch.Tensor,
        attn_metadata: Any,
    ) -> None:
        """Called inside attention right after the middle full-attention target
        layer runs (both eager/piecewise and FULL CUDA graph capture)."""
        if attn_metadata is None:
            return
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            if self.input_buffers is None:
                return
            bt = getattr(attn_metadata, "block_table", None)
            if bt is None:
                return
            bs = min(int(bt.shape[0]), self.max_num_reqs)
            ntok = min(int(query.shape[0]), self.max_num_tokens)
            if bs <= 0 or ntok <= 0:
                return
            record_stamps = self.stamps is not None
            if record_stamps:
                self.stamps.record(1)
            self._copy_queries_to_qbuf(layer, query, ntok)
            cur = torch.cuda.current_stream(self.device)
            idx_map = self.target_idx_mapping[:bs]
            positions = self.input_buffers.positions[:ntok]
            qstart = self.input_buffers.query_start_loc[: bs + 1]
            # In FULL CUDA graph capture, fork onto side_stream only when a
            # later join_layer will close the fork-join DAG inside the graph.
            use_side = self.async_overlap and self.join_layer is not None
            if use_side:
                self.ev_pick.record(cur)
                self.side_stream.wait_event(self.ev_pick)
                if self._needs_tp_reduce():
                    # Keep NCCL all_reduce strictly on main_stream (after join)
                    # so it never collides with target layers' TP all_reduces.
                    self._run_scoring_stage_a(
                        self.side_stream,
                        bs=bs,
                        ntok=ntok,
                        idx_map=idx_map,
                        positions=positions,
                        qstart=qstart,
                        is_pref=None,
                        record_stamps=record_stamps,
                    )
                    self._captured_tp_stage_b = (bs, idx_map, record_stamps)
                else:
                    self._run_scoring_pipeline_tensors(
                        self.side_stream,
                        bs=bs,
                        ntok=ntok,
                        idx_map=idx_map,
                        positions=positions,
                        qstart=qstart,
                        is_pref=None,
                        record_stamps=record_stamps,
                    )
                    self._captured_tp_stage_b = None
                self.ev_done.record(self.side_stream)
                self._captured_pending_join = True
            else:
                self._run_scoring_pipeline_tensors(
                    cur,
                    bs=bs,
                    ntok=ntok,
                    idx_map=idx_map,
                    positions=positions,
                    qstart=qstart,
                    is_pref=None,
                    record_stamps=record_stamps,
                )
                self._captured_pending_join = False
                self._captured_tp_stage_b = None
            return

        if self._target_dummy or self._target_num_reqs <= 0:
            return
        ntok = min(self._target_num_tokens, int(query.shape[0]))
        if ntok <= 0:
            return
        ib = self._target_batch
        if ib is None:
            return
        record_stamps = self.stamps is not None and not ib.has_prefill
        if record_stamps:
            self.stamps.record(1)
        self._copy_queries_to_qbuf(layer, query, ntok)

        if not self.async_overlap:
            self._pending_mode = "late"
            self._pending_tp_stage_b = None
            return
        cur = torch.cuda.current_stream(self.device)
        self.ev_pick.record(cur)
        self.side_stream.wait_event(self.ev_pick)
        bs = self._target_num_reqs
        idx_map = ib.idx_mapping[:bs]
        if self._needs_tp_reduce():
            self._run_scoring_stage_a(
                self.side_stream,
                bs=bs,
                ntok=ntok,
                idx_map=idx_map,
                positions=ib.positions[:ntok],
                qstart=ib.query_start_loc[: bs + 1],
                is_pref=self.is_prefilling_gpu[:bs] if ib.has_prefill else None,
                record_stamps=record_stamps,
            )
            self._pending_tp_stage_b = (bs, idx_map, record_stamps)
        else:
            self._run_scoring_pipeline(self.side_stream)
            self._pending_tp_stage_b = None
        self.ev_done.record(self.side_stream)
        self._pending_mode = "join"

    def on_target_join_layer(self) -> None:
        """Called at the last full-attention target layer to close the side-stream
        fork-join DAG inside FULL CUDA graph capture (and eager/piecewise)."""
        if torch.cuda.is_current_stream_capturing():
            if not self._captured_pending_join:
                return
            self._captured_pending_join = False
            stage_b = self._captured_tp_stage_b
            self._captured_tp_stage_b = None
            if self.stamps is not None:
                self.stamps.record(6)
            cur = torch.cuda.current_stream(self.device)
            cur.wait_event(self.ev_done)
            if stage_b is not None:
                bs, idx_map, record_stamps = stage_b
                self._run_scoring_stage_b(
                    cur,
                    bs=bs,
                    idx_map=idx_map,
                    record_stamps=record_stamps,
                    do_tp_reduce=True,
                )
            if self.stamps is not None:
                self.stamps.record(7)
            return
        if self._pending_mode == "join":
            self.on_target_forward_end()

    def on_target_forward_end(self) -> None:
        """Join side stream (or execute deferred scoring if overlap=False)."""
        mode = self._pending_mode
        stage_b = self._pending_tp_stage_b
        self._pending_mode = None
        self._pending_tp_stage_b = None
        if mode is None:
            return
        ib = self._target_batch
        record_stamps = self.stamps is not None and ib is not None and not ib.has_prefill
        if record_stamps:
            self.stamps.record(6)
        cur = torch.cuda.current_stream(self.device)
        if mode == "join":
            cur.wait_event(self.ev_done)
            if stage_b is not None:
                bs, idx_map, rec = stage_b
                self._run_scoring_stage_b(
                    cur,
                    bs=bs,
                    idx_map=idx_map,
                    record_stamps=rec,
                    do_tp_reduce=True,
                )
        elif mode == "late":
            self._run_scoring_pipeline(cur)
        if record_stamps:
            self.stamps.record(7)

    # ---- Draft context KV write-through & prefill fetch ----

    def on_dflash_prepare_inputs(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        *,
        dummy_run: bool = False,
    ) -> None:
        """Build `ctx_req_slots[num_target_tokens]` mapping each committed token
        to its request slot (and rejected tokens to -1)."""
        if dummy_run or not self.host_offload:
            return
        bs = input_batch.num_reqs
        ntok = input_batch.num_tokens
        if bs <= 0 or ntok <= 0:
            return
        _fill_ctx_req_slots_kernel[(bs + 1,)](
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            num_rejected,
            self.ctx_req_slots,
            bs,
            ntok,
            BLOCK_SIZE=256,
        )

    def on_dflash_context_kv(
        self,
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        context_positions: torch.Tensor,
        start_offset: int = 0,
    ) -> None:
        """Write-through ALL committed DFlash2 context K/V tokens to the
        pooled pinned host-DRAM page store via `DFlashHiDraftHostManager`'s
        host block table (including tokens outside the GPU local window)."""
        if self.store is None or self.host_block_table is None:
            return
        ntok = int(all_k.shape[1])
        if ntok == 0:
            return
        req_slots = self.ctx_req_slots[start_offset : start_offset + ntok]
        self.store.write_all_layers(
            all_k, all_v, context_positions, req_slots, self.host_block_table
        )

    def flush_pending_prefill_fetch(self) -> None:
        """After prefill/chunked-prefill context KV is written to Host DRAM,
        stage the selected far pages for prefilling requests into GPU stage."""
        if not self._pending_prefill_fetch:
            return
        self._pending_prefill_fetch = False
        if (
            self.store is None
            or self.stage_cache is None
            or self.host_block_table is None
        ):
            return
        ib = self._target_batch
        bs = self._target_num_reqs
        if ib is None or bs <= 0:
            return
        # Fetch for active prefill rows (act & is_prefilling)
        pref_act = (self.act[:bs] != 0) & (self.is_prefilling_gpu[:bs] != 0)
        self.store.fetch(
            self.stage_cache,
            self.host_block_table,
            ib.idx_mapping[:bs],
            self.far_n,
            self.far_page,
            self.far_slot,
            active=pref_act.to(torch.int8),
        )

    # ---- Draft attention dispatch ----

    def begin_draft_forward(
        self,
        idx_mapping: torch.Tensor,
        positions: torch.Tensor,
        num_reqs: int,
        num_query_per_req: int,
        *,
        num_reqs_padded: int | None = None,
        dummy_run: bool = False,
    ) -> None:
        """Publish active draft batch metadata before running the draft model."""
        n_pad = num_reqs if num_reqs_padded is None else num_reqs_padded
        if dummy_run or num_reqs <= 0 or n_pad <= 0:
            self._draft_active = False
            self._draft_num_reqs = 0
            return
        self._draft_active = True
        self._draft_num_reqs = n_pad
        self.draft_idx_mapping[:num_reqs].copy_(idx_mapping[:num_reqs])
        if n_pad > num_reqs:
            self.draft_idx_mapping[num_reqs:n_pad].fill_(-1)
            self.draft_n_ctx[num_reqs:n_pad].zero_()
        # Position of query token 0 of each request == committed context length n_ctx.
        self.draft_n_ctx[:num_reqs].copy_(
            positions[: num_reqs * num_query_per_req : num_query_per_req].to(torch.int32)
        )

    def end_draft_forward(self) -> None:
        self._draft_active = False
        self._draft_num_reqs = 0

    def on_draft_attention(
        self,
        layer: Attention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: Any,
    ) -> bool:
        """Intercept draft Attention layer forward inside
        `unified_attention_with_output`. Returns True if handled by HiDraft."""
        if not self._draft_active or attn_metadata is None:
            return False
        bs = self._draft_num_reqs
        if bs <= 0 or query.shape[0] % bs != 0:
            return False
        layer_idx = self.draft_layer_idx_by_name.get(layer.layer_name)
        if layer_idx is None:
            return False

        draft_gid = self.draft_kv_group_ids[layer_idx]
        draft_blk_sz = self.draft_block_sizes[layer_idx]
        draft_bt = self.block_tables.block_tables[draft_gid].gpu
        draft_k, draft_v = unpack_vllm_kv_cache(
            layer.kv_cache,
            self.kvh_d,
            self.d_d,
            layer.kv_cache_dtype,
        )

        if self.stage_cache is not None:
            stage_k = self.stage_cache.stage[:, :, layer_idx, 0]
            stage_v = self.stage_cache.stage[:, :, layer_idx, 1]
            far_slot = self.far_slot
        else:
            stage_k = stage_v = None
            far_slot = None

        causal = self.draft_layer_causal[layer_idx]
        sinks = getattr(layer.impl, "sinks", None)
        is_fp8_draft_kv = layer.kv_cache_dtype.startswith("fp8")
        k_scale = layer._k_scale if is_fp8_draft_kv else None
        v_scale = layer._v_scale if is_fp8_draft_kv else None
        q_in = query
        if str(q_in.dtype).startswith("torch.float8"):
            q_scale = getattr(layer, "_q_scale", None)
            if q_scale is not None:
                q_in = (q_in.float() * q_scale.float()).to(self.draft_dtype)
            else:
                q_in = q_in.to(self.draft_dtype)

        draft_attend_hidraft(
            q_in,
            key,
            value,
            draft_k,
            draft_v,
            draft_bt,
            draft_blk_sz,
            self.draft_idx_mapping[:bs],
            self.draft_n_ctx[:bs],
            self.min_pos,
            self.far_n,
            self.far_tok,
            self.far_page,
            far_slot,
            self.far_size,
            self.far_start,
            self.cos,
            self.sin,
            scale=float(layer.impl.scale),
            window=self.attn_window,
            recent=self.local_window,
            stage_k=stage_k,
            stage_v=stage_v,
            causal=causal,
            true_pos=not self.reposition,
            sinks=sinks,
            k_scale=k_scale,
            v_scale=v_scale,
            out=output,
        )
        if layer_idx == 0:
            self.counts[0] += bs
            idx_live = self.draft_idx_mapping[:bs].clamp(min=0)
            has_far = (self.far_n.index_select(0, idx_live) > 0) & (
                self.draft_n_ctx[:bs] > self.trigger_len
            )
            self.counts[1] += has_far.to(torch.int64).sum()
        return True

    # ---- Diagnostics & teardown ----

    def get_stats(self) -> dict[str, Any]:
        c = self.counts.tolist()
        out: dict[str, Any] = {
            "scoring_layer": self.scoring_layer_name,
            "budget": self.budget,
            "local_window": self.local_window,
            "far_budget": self.far_budget,
            "host_offload": self.host_offload,
            "async_overlap": self.async_overlap,
            "reposition": self.reposition,
            "draft_rows": c[0],
            "draft_rows_with_far": c[1],
            "target_picks": c[2],
            "target_rounds": c[3],
        }
        if self.stage_cache is not None and self.store is not None:
            sc = self.stage_cache.stats.tolist()
            out.update(
                gpu_stage_mib=round(self.stage_cache.nbytes / (1 << 20), 2),
                host_store_gib=round(self.store.nbytes / (1 << 30), 3),
                stage_fetches=sc[0],
                stage_hits=sc[1],
                stage_plans=sc[2],
            )
        if self.stamps is not None:
            out["timeline_ms"] = self.stamps.summary_ms()
        return out

    def shutdown(self) -> None:
        try:
            logger.info("HiDraft final stats: %s", self.get_stats())
        except Exception:
            pass
        self.scoring_layer.hidraft_scoring_hook = None
        if self.join_layer is not None:
            self.join_layer.hidraft_join_hook = None
        for _, attn_layer in self.draft_layers:
            attn_layer.hidraft_draft_hook = None


def maybe_create_hidraft_runtime(
    vllm_config: VllmConfig,
    speculator: Any,
    kv_cache_config: KVCacheConfig,
    block_tables: BlockTables,
    device: torch.device,
    input_buffers: InputBuffers | None = None,
) -> HiDraftRuntime | None:
    """Instantiate `HiDraftRuntime` when `speculative_config.hidraft_config` is
    enabled and the speculator is DFlash2."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    spec_cfg = vllm_config.speculative_config
    if spec_cfg is None:
        return None
    hidraft_cfg = spec_cfg.hidraft_config
    if hidraft_cfg is None or not hidraft_cfg.enabled:
        return None
    if not isinstance(speculator, DFlash2Speculator):
        raise ValueError(
            "HiDraft currently supports DFlash2Speculator only, "
            f"got {type(speculator).__name__}."
        )
    return HiDraftRuntime(
        vllm_config=vllm_config,
        hidraft_config=hidraft_cfg,
        speculator=speculator,
        kv_cache_config=kv_cache_config,
        block_tables=block_tables,
        device=device,
        input_buffers=input_buffers,
    )
