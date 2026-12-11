# HiDraft: Hierarchical Drafter KV for DFlash2 in vLLM V1 (MRv2)

Status: experimental (DFlash2-only, MRv2)

Reference: *HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV* (Chen, Chan, Chang et al., 2026).

---

## The short version

Sliding-window DFlash2 drafters bound GPU KV memory and draft latency to a fixed window (typically 2,048 tokens), but lose 15–43% acceptance length ($\tau$) on long-context workloads once relevant context leaves the window. HiDraft restores long-context $\tau$ losslessly while reducing GPU drafter KV memory by **4×**:

1. **`DFlashHiDraftManager` (GPU local tier)** retains only `local_window` (default `512` instead of `2,048`) plus speculative lookahead on GPU, leaving older blocks unbacked (`null_block`).
2. **`DFlashHiDraftHostManager` (Host pooled tier)** owns a private CPU `SharedEventQueueBlockPool(medium=MEDIUM_CPU)` (`host_resident=True`, `uses_slot_mapping=False`), managing full-history 64-token drafter KV pages with scheduler admission backpressure and **native Automatic Prefix Caching (APC)**—with zero changes to `scheduler.py`, `kv_cache_manager.py`, or `block_table.py`.
3. **`HiDraftRuntime` (MRv2 worker controller)** scores 64-token far pages from the target model's middle full-attention layer (`L_score`) on a side CUDA stream overlapped with target layers `L_score+1 .. L_join`, stages missed physical host blocks from pooled UVA `DramPageStore` into a bounded `GpuStageCache`, and runs re-positioned draft attention (`K4`) over `[far pages + delta Re-RoPE][local 512][draft block]`.

```text
vLLM V1 Scheduler & HybridKVCacheCoordinator (native APC, 0 scheduler edits)
  ├── Target Managers (Full / GDN)  ──► target_bt  ──► Target GPU KV (BF16 / FP8)
  ├── DFlashHiDraftManager          ──► draft_bt   ──► GPU local window (512 + lookahead)
  └── DFlashHiDraftHostManager      ──► host_bt    ──► Pooled UVA DramPageStore [num_host_blocks, ...]
                                                            │
                                          K3 UVA gather     ▼ (missing physical host_block_id only)
  Target L_score ─(ev_pick)─► K0/K1 ─► K2 top-K ──► GpuStageCache [R, S, L_d, 2, 64, KVH_d, D_d]
                                                            │
                                                            ▼
  DFlash2Speculator ──► K4 draft_attend_hidraft ([Far + delta Re-RoPE][Local 512][Draft Block])
```

---

## Nomenclature

| Term | Meaning |
| --- | --- |
| `DFlashHiDraftManager` | `DFlashSlidingWindowManager` subclass retaining `local_window` (default 512) + speculative lookahead on GPU. |
| `DFlashHiDraftHostManager` | `FullAttentionManager` subclass owning a private CPU `SharedEventQueueBlockPool` (`host_resident=True`, `uses_slot_mapping=False`, `supports_fine_grained_hash_lookup=False`). |
| `HiDraftHostPageSpec` | `KVCacheSpec` (`has_layer_views=False`) sizing one 64-token host page across all `L_d` draft layers (`[L_d, 2, 64, KVH_d, D_d]`). |
| `DramPageStore` | Contiguous pinned UVA host allocation `[num_host_blocks, L_d, 2, 64, KVH_d, D_d]` backed by `DFlashHiDraftHostManager`'s pool (block `0` = `null_block`). |
| `GpuStageCache` | Bounded GPU L1 cache `[R, S, L_d, 2, 64, KVH_d, D_d]` (`S = 4 * npick`, default 96 slots/req) with `resid[r, s]` tagged by physical `host_block_id`. |
| `L_score` / `L_join` | Auto-discovered middle full-attention target layer (fork point) and last full-attention target layer (join point) for intra-graph fork-join. |
| `K0`–`K4` | Graph-safe, zero-host-sync Triton kernels: `K0` query ring update, `K1` block-table page mass scan, `K2` top-$K$ page select, `K3` LRU stage plan + persistent low-SM UVA gather, `K4` split-K Re-RoPE draft attention. |

---

## Configuration

`HiDraftConfig` is attached to `SpeculativeConfig.hidraft_config` (`vllm/config/speculative.py`):

| Field | Default | Description |
| --- | --- | --- |
| `enabled` | `True` | Enable HiDraft when `hidraft_config` is supplied (requires `DFlash2Speculator`). |
| `context_budget` | `0` | Total drafter attention budget in tokens (`0` = draft `sliding_window - 1`, or `2047`). |
| `local_window` | `512` | Trailing tokens kept on GPU by `DFlashHiDraftManager` and read in place. |
| `page_size` | `64` | Logical host page size in tokens (currently fixed at 64). |
| `num_queries` | `8` | Depth of the per-request committed target query ring (`tq`, `qpos`). |
| `scoring_layer` | `-1` | Target full-attention layer index (`-1` = auto middle full-attention layer). |
| `host_offload` | `True` | Use two-tier `DramPageStore` + `GpuStageCache` (`False` = GPU-resident ablation). |
| `host_dram_gib` | `0.0` | Pinned host DRAM budget per TP rank in GiB (`0` = deterministic auto-size, capped at 16 GiB/rank). |
| `async_overlap` | `True` | Fork `K0`+`K1` onto `hidraft_stream` overlapped with target layers `L_score+1 .. L_join`. |
| `gpu_stage_slots` | `0` | GPU stage slots per request (`0` = `4 * npick`, must be `>= 2 * npick`). |
| `refresh_interval` | `1` | Re-score every `k`-th verification step per request. |
| `tp_pick_scope` | `"all"` | `"all"` reduces page mass across TP ranks (`all_reduce`); `"rank"` scores locally. |
| `reposition` | `True` | Constant per-page fp64→fp32 delta Re-RoPE compaction into the drafter's trained range. |
| `gather_programs` | `16` | Persistent SM count for `K3` UVA gather during overlap. |
| `enable_timing` | `False` | Record device-side `%globaltimer` overlap statistics. |

---

## Code Layout & Wiring

All HiDraft runtime, store, and kernel logic lives under `vllm/v1/worker/gpu/spec_decode/hidraft/`:

```text
vllm/v1/worker/gpu/spec_decode/hidraft/
├── __init__.py   # Exports HiDraftRuntime, maybe_create_hidraft_runtime
├── kernels.py    # K0 (_keep_queries_mixed), K1 (page_mass BF16+FP8), K2 (select_pages),
│                 # K4 (draft_attend_hidraft), fp64->fp32 RoPE table builder
├── store.py      # Pooled DramPageStore (pinned UVA + _host_write) & GpuStageCache (K3)
└── runtime.py    # HiDraftRuntime (DFlash2-only lifecycle, scoring/join hooks, overlap, stats)
```

### Touchpoints in Existing vLLM Files

| File | Responsibility | Disabled Cost |
| --- | --- | --- |
| `vllm/config/speculative.py` | `HiDraftConfig` + `SpeculativeConfig.hidraft_config` | `None` |
| `vllm/v1/kv_cache_interface.py` | `HiDraftHostPageSpec`, `KVCacheConfig.hidraft_host_num_blocks` | Unused |
| `vllm/v1/core/single_type_kv_cache_manager.py` | `DFlashHiDraftManager`, `DFlashHiDraftHostManager` | Unused |
| `vllm/v1/core/{kv_cache_planning,kv_cache_coordinator,kv_cache_utils}.py` | Append `host_resident=True` group, deterministic host block sizing, bind CPU pool | Unused |
| `vllm/v1/worker/utils.py` | Skip `host_resident` tensors in GPU `allocate_kv_cache` | No-op |
| `vllm/model_executor/layers/attention/attention.py` | Route DFlash2 host-offload draft layers to `DFlashHiDraftManager`; hook dispatch in `unified_attention_with_output` | `is not None` check |
| `vllm/v1/worker/gpu/model_runner.py` | Initialize `hidraft_runtime`, forward request/step lifecycle hooks | `None` check |
| `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` & `vllm/model_executor/models/qwen3_dflash.py` | Filter rejected tokens (`ctx_req_slots`), write-through committed K/V to `DramPageStore`, `flush_pending_prefill_fetch` | `None` check |

---

## Execution & KV Lifecycle

### 1. Per-Step Overlap & FULL CUDA Graph Capture

```mermaid
sequenceDiagram
    participant Main as Main Stream (Target + Draft)
    participant Side as hidraft_stream
    participant Host as Pooled UVA DramPageStore

    Note over Main: Target layers 0 .. L_score
    Main->>Main: Copy scoring queries -> qbuf
    Main-->>Side: ev_pick.record(main) / side.wait_event(ev_pick)
    par Overlapped inside FULL CUDA Graph
        Main->>Main: Target layers L_score+1 .. L_join
    and
        Side->>Side: Stage A: K0 (query ring) + K1 (BF16/FP8 page mass scan)
    end
    Side-->>Main: ev_done.record(side)
    Main->>Main: At L_join: main.wait_event(ev_done)
    Main->>Host: Stage B: TP all_reduce(mass) + K2 (top-K) + K3 (missing UVA gather)
    Main->>Main: Target sampling & rejection sampling (untouched, lossless)
    Main->>Host: DFlash2 write-through committed K/V via host_block_table
    Main->>Main: K4 draft_attend_hidraft ([stage far + Re-RoPE][local 512][block])
```

- **Zero host syncs & static addresses:** All HiDraft buffers and `ScanWorkspace` are pre-allocated in `HiDraftRuntime.__init__()` before `capture_model()`. Padded rows carry `idx_mapping == -1` and are guarded in every kernel.
- **TP-safe reduction:** When `tp_size > 1` and `tp_pick_scope == "all"`, Stage A (`K0 + K1`, ~95%+ of scan work, zero NCCL) overlaps on `hidraft_stream`, while Stage B (`tp_group.all_reduce(mass) + K2 + K3`) runs on `main_stream` at `L_join` so NCCL collectives never collide with target TP all-reduces.

### 2. Mid-Context Continuity (`local_window < n <= context_budget`)

Because `DFlashHiDraftManager` retains only `local_window` (`512`) tokens on GPU, `K0` activates far-page selection once committed length exceeds `trigger_len = local_window` (`512`). For `512 < n <= 2047`, `cut = n - 512 <= far_budget = 1535`, so `K2` selects **every** page in `[0, n - 512)` with `c0 = 0` and `delta = 0`—reconstructing exact full-context `[0, n)` attention seamlessly across GPU local blocks and staged host pages.

### 3. Native Automatic Prefix Caching (APC)

- `DFlashHiDraftHostManager` hashes only complete 64-token host pages (never partial tail blocks), so shared host blocks are immutable and never require CoW.
- On a shared-prefix or multi-turn request, `HybridKVCacheCoordinator.find_longest_cache_hit()` reconciles hits across target layers, `DFlashHiDraftManager` (GPU 512-token tail), and `DFlashHiDraftHostManager` (64-token host pages), populating `host_block_table[req_idx, :hit_pages]` with the cached physical `host_block_id`s.
- Because `GpuStageCache.resid` is keyed by physical `host_block_id` and `min_pos[req_idx] = 0`, Turn 2 skips target and draft prefill on the cached prefix while preserving full HiDraft acceptance length ($\tau$).

### 4. Memory Sizing

For a 5-layer DFlash2 drafter (`L=5, KVH=4/rank at TP=2, D=128, BF16`), one 64-token host page is `640 KiB`:
- **GPU Stage Cache (context-length independent):** `S = 96` slots/req = `60 MiB/req/rank` (`240 MiB/GPU` at `max_num_seqs=4`), plus `4×` smaller GPU draft KV (`local_window=512` vs `2048`).
- **Host DRAM Pool:** Deterministically sized from `host_dram_gib` (or total host RAM, capped at `16 GiB/rank`) so all TP ranks agree on `hidraft_host_num_blocks` (e.g., `2,565` blocks = `1.57 GiB/GPU` for `max_num_seqs=4, max_model_len=40960`).

---

## Verification Summary (NVIDIA H100 80GB)

### 1. `Qwen3.8-Flash-Next-NVFP4 + DFlash2` (`TP=2`, FULL CUDA Graphs, MRCR v2 ~30K)

4 MRCR v2 prompts (`114,603` prompt tokens, `max_tokens=1024`, `1,440` generated tokens, `num_speculative_tokens=7`, greedy `temperature=0.0`, 100% lossless exact match against target-only):

| Mode | Arm | Mean $\tau$ | Accept Rate | Decode tok/s | vs Stock DFlash2 | vs Target-only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **B=1 (Seq)** | Target-only | 1.00 | — | 157.4 | 0.38× | 1.00× |
| **B=1 (Seq)** | Stock DFlash2 (2K SWA) | 3.98 | 42.5% | 415.0 | 1.00× | 2.64× |
| **B=1 (Seq)** | **HiDraft (`overlap=True`)** | **6.60** | **80.0%** | **663.4** | **1.60×** | **4.22×** |
| **B=1 (Seq)** | HiDraft (`overlap=False`) | 6.51 | 78.7% | 627.8 | 1.51× | 3.99× |
| **B=4 (Batch)** | Target-only | 1.00 | — | 284.2 | 0.39× | 1.00× |
| **B=4 (Batch)** | Stock DFlash2 (2K SWA) | 4.00 | 42.8% | 726.1 | 1.00× | 2.56× |
| **B=4 (Batch)** | **HiDraft (`overlap=True`)** | **6.61** | **80.1%** | **977.4** | **1.35×** | **3.44×** |
| **B=4 (Batch)** | **HiDraft (`overlap=False`)** | **6.57** | **79.5%** | **1,062.3** | **1.46×** | **3.74×** |

- **Overlap (`%globaltimer`, `B=1`):** `second_half_target = 4.58 ms`, `side_scan (K0+K1) = 0.056 ms` (100% hidden), `join_stall = 0.139 ms` (`side_fetch = 0.084 ms`), GPU stage hit rate **`88.0%`**.

### 2. Native APC Verification (`enable_prefix_caching=True`, `TP=2`, FULL CUDA Graphs)

2-turn shared-prefix MRCR v2 prompt (`31,648` prompt tokens, `751` generated tokens):

| Turn | Cached Tokens | Elapsed (s) | E2E tok/s | Drafts / Accepted | Mean $\tau$ | Greedy Match |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Turn 1 (Cold) | 0 (0.0%) | 2.482 | 302.6 | 119 / 632 | **6.3109** | Reference |
| **Turn 2 (APC Hit)** | **31,616 (99.90%)** | **1.221 (2.03×)** | **615.3** | **119 / 632** | **6.3109** | **100% bit-exact** |

- GPU stage hit rate: **`93.7%`** (`5,456 hits / 367 fetches`).

### 3. `Qwen3.8-27B-NVFP4 + DFlash2` (`TP=1`, Eager, FP8 Target KV)

2 MRCR v2 ~30K prompts (`max_tokens=256`, scoring layer `layers.35`): Stock DFlash2 $\tau = 4.11$ (`16.86` e2e tok/s) vs **HiDraft $\tau = 7.56$ (`33.35` e2e tok/s, 1.98×)**, `join_stall = 0.039 ms` (`99.6%` hidden).

### 4. Unit Tests

`tests/v1/spec_decode/test_hidraft.py` (**52 / 52 passing** on H100): `HiDraftConfig` validation, `K0`–`K4` numerical parity vs fp32 reference (block sizes `{16, 32, 64, 128}`, BF16 + FP8, `D=128/256`, causal/non-causal, Re-RoPE at 131K delta), pooled `DramPageStore` + APC sharing, `DFlashHiDraftManager` / `DFlashHiDraftHostManager`, end-to-end `get_kv_cache_configs` + `HybridKVCacheCoordinator` APC round-trip, mid-context `512 < n <= 2047` continuity, and async stream parity.
