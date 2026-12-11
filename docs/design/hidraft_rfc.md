# [RFC] HiDraft: Long-Context Speculative Decoding with Hierarchical Drafter KV in vLLM (V1 / MRV2)

- **Status:** Proposed & Reference Implementation Included
- **Target Architecture:** vLLM V1 Engine / GPU Model Runner V2 (`vllm/v1/worker/gpu/`)
- **Supported Drafter:** DFlash2 (`DFlash2Speculator`)
- **Reference Paper:** *HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV* (Chen, Chan, Chang et al., 2026)

---

## 1. Summary & Motivation

Speculative decoding accelerates autoregressive decoding without altering the target model's output distribution, with speedup governed by the mean acceptance length $\tau$ and per-step drafting overhead. At long contexts (32K–256K tokens), speculative drafters currently face an unresolved trade-off in vLLM:

1. **Full-attention drafters (`dspark`, `eagle3`, `mtp`, `draft_model`)** keep full-context drafter KV on GPU. Both drafter KV memory and draft-step attention latency grow linearly with context length—crowding out target KV blocks under concurrent serving and degrading speedup at long context. Additionally, drafters trained at short contexts (e.g., 2K-trained EAGLE-3) suffer severe acceptance-length collapse past their training horizon.
2. **Sliding-window drafters (`dflash2`, windowed `dflash`, windowed MTP)**—supported in vLLM via `DFlashSlidingWindowManager` (`vllm/v1/core/single_type_kv_cache_manager.py`)—bound GPU KV footprint and drafting time to a fixed window $W$ (typically 2,048 tokens). However, once relevant context leaves the window, the drafter can no longer attend to distant tokens that the target attends to directly, causing $\tau$ to drop by **15–43%** on long-context retrieval and agentic workloads.

**HiDraft** breaks this trade-off with a training-free, lossless algorithm–system co-design:
- **Target-Guided Page Selection:** At every verification step, the target model's middle full-attention layer scores fixed-size $P$-token pages ($P = 64$) of far context using the softmax-normalized attention mass of the last $n_q$ committed target queries ($n_q = 8$). The highest-scoring far pages fill the drafter's far budget ($B - R$, e.g., $2047 - 512 = 1535$ tokens), paired with the newest $R$ local-window tokens ($R = 512$).
- **Compact Slot Re-Positioning (Re-RoPE):** Selected far pages are read in ascending original order and re-positioned contiguously immediately before the local window, keeping all relative distances inside the drafter's trained range via constant per-page $\Delta$-rotation inside the attention kernel (zero KV copies).
- **Two-Tier Hierarchical Drafter KV:** Every committed page of drafter KV is written through to a pinned, UVA-mapped **host-DRAM page store**, while the GPU keeps only a bounded **L1 stage / paged KV pool** sized by concurrency ($O(\text{max\_num\_seqs} \times B)$), completely independent of context length.
- **Middle-Layer Verification Overlap:** Because page scores are extracted from the target's middle full-attention layer $L_{\text{score}}$, the target key scan, top-$K$ selection, and asynchronous host-to-GPU page fetches run on a dedicated side CUDA stream concurrently with the remaining target layers $L_{\text{score}}+1 \dots L-1$, hiding offload latency behind target verification.

---

## 2. Goals & Non-Goals

### Goals
- **Lossless:** Never modify target logits, target KV cache, or rejection sampling (`GPUModelRunner.sample()`). Output distribution is mathematically identical to stock vLLM.
- **Training-free & Native to DFlash2:** Work with existing `DFlash2DraftModel` checkpoints (`DFlash2Speculator`) without modifying target model weights or rejection sampling.
- **Native to vLLM V1 (MRV2) KV Cache Management:**
  - Follow vLLM V1's existing two-tier KV manager pattern (`DFlashSlidingWindowManager` + `HiSparseHostManager`):
    - `DFlashHiDraftManager(DFlashSlidingWindowManager)` retains only `local_window` (e.g., 512 instead of 2048) + speculative lookahead on GPU—cutting GPU draft KV footprint by **4×**.
    - `DFlashHiDraftHostManager(FullAttentionManager)` + `HiDraftHostPageSpec` (`host_resident=True`, `has_layer_views=False`) owns a private `SharedEventQueueBlockPool(medium=MEDIUM_CPU)` for pooled 64-token host DRAM pages with scheduler admission backpressure and **native Automatic Prefix Caching (APC)**—requiring **zero edits** to `scheduler.py`, `kv_cache_manager.py`, or `block_table.py`.
  - Read target keys directly through vLLM's existing `BlockTables` (`[max_num_reqs, max_num_blocks]`) and canonical `[num_blocks, num_kv_heads, block_size, 2 * head_size]` KV cache layout.
  - Handle vLLM's **unified mixed batches** (variable `query_start_loc` combining prefill/chunked-prefill and verify requests in the same forward pass).
  - Support both **BF16/FP16** and **FP8 (`fp8_e4m3`)** target KV caches (including `layer._k_scale` and pre-quantized queries `layer._q_scale`).
  - Support arbitrary vLLM target `block_size` (16, 32, 64, 128, or hybrid GDN/QSA block sizes) cleanly decoupled from HiDraft's logical page size $P=64$.
  - Preserve **zero overhead when disabled**, and maintain **CUDA-graph capturability** (`CUDAGraphMode.FULL`, `PIECEWISE`, `NONE`) via fixed-grid, zero-host-sync Triton kernels and intra-graph stream fork-join.

### Non-Goals
- Non-DFlash2 drafters (AR EAGLE/MTP/standalone draft models) — scoped strictly to `DFlash2Speculator`.
- Lossy target KV compression or modifying target attention sparsity.
- Non-RoPE positional encodings (e.g., ALiBi) for drafter re-positioning (supported only with `reposition=False`).

---

## 3. System Architecture & Execution Timeline

### 3.1 Per-Step Verification-to-Draft Pipeline

```mermaid
sequenceDiagram
    participant Main as Main Compute Stream (Target + Draft)
    participant Side as HiDraft Side Stream (hidraft_stream)
    participant Host as Pinned Host DRAM Page Store (UVA)

    Note over Main: Target layers 0 .. L_score - 1
    Main->>Main: Target layer L_score: unified_kv_cache_update + attention
    Main->>Main: Copy scoring queries q -> qbuf (~2 us)
    Main-->>Side: Record ev_pick / side.wait_event(ev_pick)
    par Concurrent Execution
        Main->>Main: Target layers L_score + 1 .. L - 1
    and
        Side->>Side: K0: _keep_queries_mixed (update committed query ring tq/qpos)
        Side->>Side: K1: page_mass (scan target block_table K cache, BF16 or FP8)
        Side->>Side: Optional TP mass reduction (all-reduce / symm-mem)
        Side->>Side: K2: select (top-K far pages <= far_budget, sort ascending)
        Side->>Host: K3: _plan + persistent low-SM _gather (missing pages Host -> GPU stage)
    end
    Side-->>Main: Record ev_done
    Main->>Main: Target forward end: main.wait_event(ev_done)
    Main->>Main: sample_tokens() + rejection sampling (untouched, lossless)
    Main->>Main: Speculator propose():
    Main->>Host: Write-through new committed draft K/V -> Host Store (UVA _host_write)
    Main->>Main: K4: HiDraft draft_attend ([GPU stage far + delta Re-RoPE][local window][draft block])
```

### 3.2 Two-Tier Drafter KV Memory Hierarchy

```mermaid
flowchart LR
    subgraph TargetGPU["Target GPU Memory (Existing vLLM)"]
        TBT["BlockTables[target_gid]<br/>[max_num_reqs, max_num_blocks]"]
        TKV["Target Layer L_score KV Cache<br/>[num_blocks, kvh_t, blk_sz, 2*d_t]"]
    end

    subgraph DraftGPU["Bounded Draft GPU Memory O(R * B)"]
        DKV["DFlashHiDraftManager GPU KV<br/>(local_window=512 + lookahead)"]
        Stage["HiDraft GPU Stage Pool<br/>[R, S, L_d, 2, 64, kvh_d, d_d]<br/>(resid tagged by physical host_block_id)"]
        HBT["host_block_table = BlockTables[host_gid].gpu<br/>(DFlashHiDraftHostManager, native APC)"]
        Meta["Per-Slot Selection & LRU Metadata<br/>far_page / far_slot / resid / age / work"]
    end

    subgraph HostDRAM["Pooled Host DRAM Tier (Pinned UVA)"]
        HStore["DramPageStore<br/>[num_host_blocks, L_d, 2, 64, kvh_d, d_d]<br/>(SharedEventQueueBlockPool, MEDIUM_CPU)"]
    end

    TBT -->|"K1: page_mass"| Meta
    TKV -->|"K1: page_mass (evict_first)"| Meta
    Meta -->|"K2: select + K3: plan"| Stage
    HBT -->|"physical host_block_id"| Stage
    HStore -->|"K3: persistent UVA gather<br/>(missing host blocks only, overlapped)"| Stage
    DraftGPU -->|"Write-through committed K/V<br/>(_host_write via host_block_table)"| HStore
    Stage -->|"K4: far pages + delta Re-RoPE"| Out["Draft Attention Output"]
    DKV -->|"K4: local window (in-place)"| Out
```

---

## 4. Concrete vLLM V1 Component Design & Wiring

### 4.1 Configuration Surface (`vllm/config/speculative.py`)

We add a typed `HiDraftConfig` dataclass embedded on `SpeculativeConfig`:

```python
@config
@dataclass
class HiDraftConfig:
    enabled: bool = True
    context_budget: int = 0          # 0 => auto (draft sliding_window - 1, or 2047)
    local_window: int = 512          # R: newest tokens read locally
    page_size: int = 64              # P: logical page size (tokens/page)
    num_queries: int = 8             # n_q: committed target query ring depth
    scoring_layer: int = -1          # -1 => auto middle full-attention target layer
    host_offload: bool = True        # True => pinned host DRAM + GPU stage; False => GPU-resident
    async_overlap: bool = True       # True => side-stream overlap with layers L_score+1..L-1
    gpu_stage_slots: int = 0         # S per request (0 => auto 4 * ceil(far/P), >= 2 * npick)
    refresh_interval: int = 1        # k: re-score every k-th verify step per request
    tp_pick_scope: Literal["all", "rank"] = "all"
    reposition: bool = True          # True => constant-delta Re-RoPE; False => true positions (MTP)
    host_dram_gib: float = 0.0       # Host DRAM budget per TP rank in GiB (0 = deterministic auto-size)
    gather_programs: int = 16        # Persistent SM count for UVA gather during overlap
    enable_timing: bool = False      # Optional device-side %globaltimer timeline profiling
```

On `SpeculativeConfig`:
- Add `hidraft_config: HiDraftConfig | None = None` (plus support for passing `hidraft_config` as a dict in `--speculative-config '{...}'` via Pydantic coercion).
- Validation in `SpeculativeConfig.__post_init__` / `HiDraftConfig.__post_init__`:
  - `page_size == 64` (power-of-2; extensible to 32/128), `local_window >= page_size`, `num_queries >= 1`, `refresh_interval >= 1`.
  - Include HiDraft fields in `SpeculativeConfig.compile_factors` so torch.compile artifacts never collide between HiDraft-on and HiDraft-off runs.

### 4.2 Module Layout

All HiDraft implementation lives cleanly in a dedicated, self-contained package under vLLM V1's GPU spec-decode tree:

```
vllm/v1/worker/gpu/spec_decode/hidraft/
├── __init__.py          # Exports HiDraftRuntime, maybe_create_hidraft_runtime
├── kernels.py           # K0 (_keep_queries), K1 (page_mass BF16+FP8), K2 (select),
│                        # K4 (draft_attend_hidraft) + fp64->fp32 RoPE tables
├── store.py             # Pooled DramPageStore (pinned UVA + _host_write via host_block_table),
│                        # GpuStageCache (_plan keyed by host_block_id + persistent _gather)
└── runtime.py           # HiDraftRuntime controller (DFlash2-only lifecycle, scoring/join hooks,
                         # overlap sync, draft write-through, draft attention dispatch, stats)
```

### 4.3 Exact Wiring Points into Existing vLLM Files

HiDraft integrates cleanly via vLLM V1's native KV-cache manager and MRV2 worker hooks, with **zero changes** to `scheduler.py`, `kv_cache_manager.py`, or `block_table.py`:

| Existing vLLM File | Touchpoint | Behavior When HiDraft Disabled |
|---|---|---|
| `vllm/config/speculative.py` | Add `HiDraftConfig` + `SpeculativeConfig.hidraft_config` | `None` (no-op) |
| `vllm/v1/kv_cache_interface.py` & `vllm/v1/core/single_type_kv_cache_manager.py` | Add `HiDraftHostPageSpec` (`has_layer_views=False`), `DFlashHiDraftManager(DFlashSlidingWindowManager)` (GPU `local_window=512`), and `DFlashHiDraftHostManager(FullAttentionManager)` (private `SharedEventQueueBlockPool(MEDIUM_CPU)`, `uses_slot_mapping=False`, native APC) | Unused |
| `vllm/v1/core/{kv_cache_planning,kv_cache_coordinator,kv_cache_utils}.py` & `vllm/v1/worker/utils.py` | Append `host_resident=True` `DFlashHiDraftHostManager` group during planning, deterministically size `hidraft_host_num_blocks` across TP ranks, bind its CPU pool in `KVCacheCoordinator`, and skip `host_resident` tensors in GPU `allocate_kv_cache` | Untouched |
| `vllm/model_executor/layers/attention/attention.py` | Route DFlash2 host-offload draft layers to `DFlashHiDraftManager`; add optional `hidraft_scoring_hook`, `hidraft_join_hook`, and `hidraft_draft_hook` in `unified_attention_with_output` | Single `is not None` check (zero overhead) |
| `vllm/v1/worker/gpu/model_runner.py` | Create `self.hidraft_runtime` in `initialize_kv_cache()` after `init_kv_cache()`; call `on_add_request` / `on_remove_request` and `on_target_forward_start` / `on_target_forward_end` | `None` check (no-op) |
| `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` & `vllm/model_executor/models/qwen3_dflash.py` | Build `ctx_req_slots` (filtering rejected tokens) and invoke `hidraft_runtime.on_dflash_context_kv` inside `precompute_and_store_context_kv`, followed by `flush_pending_prefill_fetch()` | Single `is not None` check (no-op) |

### 4.4 Detailed Design of Each Stage

#### Stage A: Auto-Selecting the Middle Full-Attention Scoring Layer (`L_score`)
Modern hybrid models (e.g., Qwen3.5/3.8 with 3:1 GatedDeltaNet linear attention + full attention, Gemma with interleaved SWA + full attention) interleave non-full-attention layers with full-attention layers. HiDraft inspects `vllm_config.compilation_config.static_forward_context`:
1. Filter layers `name -> layer` where `isinstance(layer, Attention)` (excluding `draft_attn_layer_names`, excluding `MLAAttention` unless MLA scoring is enabled, excluding `layer.sliding_window is not None`, and excluding non-decoder layers).
2. Sort by parsed layer index (`extract_layer_index(name)`).
3. If `hidraft_config.scoring_layer >= 0`, locate that exact layer index; otherwise pick `full_attn_layers[len(full_attn_layers) // 2]` (middle full-attention layer).
   - Example on **Qwen3.8-27B** (64 layers, full attention at `3, 7, 11, ..., 63`, 16 layers total): index `16 // 2 = 8` selects **layer 35**—matching the paper's Table 5 (`35 / 64`) automatically!
   - Example on **Llama-3.1-8B** (32 full-attention layers): selects **layer 16 / 32** automatically!
4. Identify the target KV cache group ID `target_kv_group_id` owning `scoring_layer_name`, giving direct access to:
   - `self.target_block_table = block_tables.block_tables[target_kv_group_id].gpu` (`[max_num_reqs, max_num_blocks]`, int32)
   - `self.target_block_size = block_tables.block_sizes[target_kv_group_id]`
   - `self.target_kv_cache = scoring_layer.kv_cache` (`[num_blocks, kvh_t, block_size, 2 * head_size]` or `[2, num_blocks, block_size, kvh_t, head_size]`)
   - `self.target_k_scale = scoring_layer._k_scale` and `self.target_q_scale = scoring_layer._q_scale`

#### Stage B: Unified Mixed-Batch Query Ring Update (`K0: _keep_queries_mixed`)
Unlike engines that strictly separate prefill and decode batches, vLLM V1 schedules mixed batches with arbitrary per-request `query_start_loc[b] .. query_start_loc[b+1]`.

Our fused, graph-capturable Triton kernel `_keep_queries_mixed` launches grid `(num_reqs,)` on `hidraft_stream` and handles **both prefill/chunked-prefill rows and speculative verification rows uniformly**:
- For request batch row `b` with `req_idx = idx_mapping[b]` (skip if `req_idx < 0` or `qlen == 0`):
  - Let `q_start = query_start_loc[b]`, `q_end = query_start_loc[b + 1]`, `qlen = q_end - q_start`.
  - Let `p0 = positions[q_start]` (position of row 0 in this forward pass).
  - **Case 1 — Decode / Speculative Verification (`is_prefill[b] == 0` and `qlen <= B_max`):**
    - Row 0 at `p0` is the newly committed token from the previous step!
    - The previous verify step started at `n0 = prev_n[req_idx]` with `prev_qlen[req_idx]` tokens.
    - The number of tokens committed from that previous verify step is `a = p0 - n0`.
    - If `n0 >= 0` and `1 < a <= prev_qlen[req_idx]`, copy `qprev[req_idx, j]` for `j in [max(1, a - NQ), a)` into `tq[req_idx, (n0 + j) % NQ]` with `qpos = n0 + j`.
    - Store current row 0 `qbuf[q_start]` into `tq[req_idx, p0 % NQ]` with `qpos = p0`.
    - Save all `qlen` rows `qbuf[q_start : q_end]` into `qprev[req_idx, :qlen]` and update `prev_n[req_idx] = p0`, `prev_qlen[req_idx] = qlen`.
    - Set `n_keys[b] = p0 + 1` (committed length through `p0`), `active[b] = (p0 + 1 > budget) & cadence_due`, `cut[b] = (p0 + 1 - local_window)` if active else `0`.
  - **Case 2 — Prefill / Chunked Prefill (`is_prefill[b] != 0` or `qlen > B_max`):**
    - Every token in `[q_start, q_end)` is a prompt token and is committed!
    - Copy the last `min(qlen, NQ)` rows (`j in [max(0, qlen - NQ), qlen)`) into `tq[req_idx, (p0 + j) % NQ]` with `qpos = p0 + j`.
    - Set `prev_n[req_idx] = -1` (next step's row 0 will start cleanly without double-committing).
    - Set `n_keys[b] = p0 + qlen`, `active[b] = (p0 + qlen > budget)`, `cut[b] = (p0 + qlen - local_window)` if active else `0`.

**Why this matters:** A single kernel handles pure prefill, chunked prefill, mixed prefill+verify batches, and uniform FULL CUDA-graph verify batches with zero host syncs and zero branches on host metadata!

#### Stage C: Block-Table-Native Target Page Scoring (`K1: page_mass`)
Given `tq[R, NQ, HQ_T, D_T]`, `qpos[R, NQ]`, `idx_mapping[bs]`, `n_keys[bs]`, `cut[bs]`, vLLM's `block_table[R, max_num_blocks]`, `block_size`, and the scoring layer's `k_cache`:
- For any logical token position `pos` inside 64-token page `blk`:
  - `vllm_blk_idx = pos // block_size`, `vllm_blk_off = pos % block_size`
  - `phys_blk = block_table[req_idx, vllm_blk_idx]`
  - Load `k` directly from `k_cache` at `(phys_blk, vllm_blk_off, kv_head, :)` using explicit tensor strides `(s_blk, s_tok, s_h)` and `eviction_policy="evict_first"` (preventing L2 thrashing of target weights/activations during overlap!).
- Three fixed-grid Triton launches (zero host sync, CUDA-graph safe):
  1. `_scan_stats` (grid `(KVH_T, NP, bs)`): streams 64-token pages across `NP` persistent programs per `(req, kv_head)`, maintaining online softmax `(m_run, l_run)` over ALL visible keys `pos <= qpos` (including the local window so the softmax denominator is exact!) and storing per-page `(M, L_far)` for pages below `cut`. Includes a dedicated **native FP8 (`float8e4nv`) tensor-core variant** when target KV cache is `fp8_e4m3`, folding `k_scale` and per-row `q_scale` into `scale * log2(e)`.
  2. `_scan_lse` (grid `(bs, KVH_T)`): reduces the `NP` partials into exact per-query-row `LSE`.
  3. `_scan_mass` (grid `(bs, cdiv(pages, PB))`): computes $s_b = \sum_{h, q} L_{b,h,q} \exp(M_{b,h,q} - \text{LSE}_{h,q})$ for every page $p < \lceil \text{cut}/64 \rceil$, zeroing pages past `cut`.

#### Stage D: Top-$K$ Page Selection (`K2: select`)
Single launch `_select_kernel` (grid `(bs,)`):
- For each active row (`act[b] != 0`), encodes each candidate page `p < ceil(cut / 64)` as an `int64` sort key `(bitcast_i32(max(mass, 0)) + 1) * PP + (PP - 1 - p)` (monotone in float32 mass, deterministic tie-breaking to lower page index).
- Extracts top `NPICK = far // 64 + 1` pages, takes the longest prefix whose token counts (`min(64, cut - 64*p)`) sum to `<= far`, sorts selected pages in **ascending order**, and writes `(far_n, far_tok, far_page, far_size, far_start)` for slot `req_idx`.

#### Stage E: Pooled Two-Tier Hierarchical Drafter KV Store (`K3: DramPageStore + GpuStageCache`)
- **Native vLLM Host Pool (`DFlashHiDraftHostManager` + `DramPageStore`)**:
  - `DFlashHiDraftHostManager(FullAttentionManager)` owns a private `SharedEventQueueBlockPool(num_gpu_blocks=hidraft_host_num_blocks, medium=MEDIUM_CPU)` (`host_resident=True`, `uses_slot_mapping=False`, `supports_fine_grained_hash_lookup=False`). It returns `0` GPU blocks required when host blocks are available (and `_device_pool.num_gpu_blocks + 1` as scheduler backpressure when exhausted), and frees host blocks strictly back into its private CPU pool.
  - `DramPageStore` backs this pool with a single contiguous pinned UVA allocation `[num_host_blocks, L_d, 2, 64, KVH_d, D_d]` (block `0` is `null_block`), indexed via vLLM's existing `host_block_table = block_tables.block_tables[host_kv_group_id].gpu`.
  - **Write-through (`_host_write_all_layers_kernel`)**: Called during `DFlashQwen3Model.precompute_and_store_context_kv`. Maps `(req_slot, pos // 64) -> hblk = host_block_table[req_slot, pos // 64]` (skipping `hblk == 0` and rejected tokens) and scatters committed `(K, V)` across all `L_d` draft layers directly into `host_dev[hblk, layer, 0/1, pos % 64, :, :]`.
- **GPU Stage Cache (`GpuStageCache`)**:
  - Layout: `[max_num_reqs, S, L_d, 2, 64, KVH_d, D_d]` on GPU, with `S = 4 * NPICK` (default 96 slots/req).
  - `_plan_stage_kernel` (grid `(bs,)`): Resolves each picked logical page `far_page[r, k]` to its physical host block `hblk = host_block_table[r, far_page]` and matches against `resid[r, :S]` (tagged by physical `hblk`). Hits keep their GPU slot (88–94% hit rate in practice); misses allocate empty or LRU slots and append `(hblk, r * S + mslot)` to `work`.
  - `_gather_pages_kernel` (persistent grid `(G,)`, default `G = 16`): Copies only missed physical host blocks from `host_dev[hblk]` to `stage[r, mslot]` in 8-byte vectorized words with `eviction_policy="evict_first"`, saturating PCIe bandwidth while leaving ~88% of H100 SMs available for target layers `L_score+1 .. L-1`.
- **Seamless Continuity for `local_window < n <= context_budget` (`512 < n <= 2047`):**
  - Because `DFlashHiDraftManager` retains only `local_window=512` tokens on GPU (4× GPU KV reduction), K0 triggers far-page selection at `n_comm > local_window` when `host_offload=True`. When `512 < n <= 2047`, `cut = n - 512 <= far_budget = 1535`, so K2 selects **all** pages in `[0, n - 512)`, `c0 = 0`, and `delta = 0`—producing exact full-context attention with zero rotation.

#### Stage F: Re-Positioned Draft Attention (`K4: draft_attend_hidraft`)
Inside DFlash2 draft attention layers (`DFlashQwen3Attention`), `unified_attention_with_output` dispatches to `HiDraftRuntime.on_draft_attention(...)`:
- **Query block:** `B = num_query_per_req` tokens per request (e.g., `8` for DFlash2), post-RoPE at positions `n .. n + B - 1`.
- **Key/Value sources (two modes):**
  1. **Two-tier Staged Mode (`host_offload=True`, default):**
     - **Far pages** (`k = 0 .. far_n - 1`): Read from `stage[req_idx, far_slot[req_idx, k], layer, 0/1, :far_size[k], g, :]`. Every token in far page `k` shares a single constant rotation delta $\Delta_k = c_0 + \text{far\_start}_k - 64 \cdot \text{far\_page}_k$, where $c_0 = n - \text{run} - \text{far\_tok}$. One `(cos[|delta|], sin[|delta|])` load per 64-token page re-rotates the keys in registers via NeoX `rotate_half`.
     - **Local window** (`run = local_window` when `far_n > 0`, else `min(n, window)`): Read in place from `DFlashHiDraftManager`'s GPU draft `kv_cache` via `draft_block_table[req_idx, pos // draft_block_size]` (zero rotation needed).
     - **Draft block keys** (`k_blk, v_blk`): Read directly from the current layer's projected `k, v` tensors (non-causal for DFlash2).
  2. **GPU-Resident Mode (`host_offload=False`):**
     - Identical split-K online-softmax kernel, reading far pages directly from vLLM's draft `kv_cache` via `draft_block_table` (useful for ablations).
- **RoPE Table Construction (`fp64` -> `fp32`):**
  - Extracts exact `inv_freq` from vLLM's `rotary_emb` (`RotaryEmbedding`, `Llama3RotaryEmbedding`, `YaRNScalingRotaryEmbedding`—specifically excluding `mscale` on delta re-rotation so magnitude scaling is never applied twice!).
  - Computes `ang = arange(max_pos, float64)[:, None] * inv_freq.double()[None]` and casts `cos(ang), sin(ang)` to `float32`, eliminating phase drift even at $|\Delta| = 256\text{K}$.

---

## 5. Production Integration Concerns in vLLM V1

### 5.1 CUDA Graph Compatibility (`FULL` / `PIECEWISE` / `NONE`)
- **Pre-allocated static addresses:** Every HiDraft buffer (`qbuf`, `target_idx_mapping`, `tq`, `qpos`, `qprev`, `prev_n`, `mass`, `ScanWorkspace`, `far_*`, `stage`, `resid`, `age`, `work`, `count`, `cos`, `sin`) is allocated once in `HiDraftRuntime.__init__()` during `initialize_kv_cache()`, strictly BEFORE `capture_model()`.
- **Self-contained intra-graph fork-join (`scoring_layer` -> `join_layer`):** Both `Attention` (`unified_attention_with_output`) and custom full-attention layers like `Qwen4ExpQSAAttention` (`_run_qsa`) expose lightweight `hidraft_scoring_hook` and `hidraft_join_hook` attributes. Inside `ModelCudaGraphManager`'s FULL capture closure:
  1. Target forward runs layers `0 .. L_score` on `main_stream`.
  2. At `L_score` (`scoring_layer`), `ev_pick.record(main_stream)` -> `hidraft_stream.wait_event(ev_pick)` -> fixed-grid K0 + K1 (and K2 + K3 when `tp_size == 1` or `tp_pick_scope == "rank"`) on `hidraft_stream` -> `ev_done.record(hidraft_stream)`.
  3. Target layers `L_score+1 .. L_join` run on `main_stream` concurrently with `hidraft_stream`.
  4. At the last full-attention layer (`join_layer`, e.g., layer 47/48 on Qwen3.8-Flash-Next or layer 63/64 on Qwen3.8-27B), `main_stream.wait_event(ev_done)` closes the fork-join DAG **strictly inside the captured FULL CUDA graph** (with `on_target_forward_end()` as fallback when no later attention layer exists).
- **Padded batch rows:** Padded rows in FULL CUDA graphs carry `target_idx_mapping == -1` (set on `on_target_forward_start` and initialized to `-1` during capture). Every kernel (`K0`, `K1`, `K2`, `K3`, `K4`) guards against `req_idx < 0`, `req_idx >= max_num_reqs`, and `n <= 0` so padded rows never corrupt live slots or perform out-of-bounds UVA memory accesses.
- **Draft FULL CUDA graphs (`DFlashCudaGraphManager`):** K4 uses a fixed grid `(num_reqs_padded, KVH, splits)` reading `far_n` / `seq_lens` from device memory with zero host sync, so DFlash/DFlash2/DSpark draft steps remain captured in FULL CUDA graphs (`need_eager` only on prefill steps with `_pending_prefill_fetch`).

### 5.2 Parallelism (TP, PP, DP, PCP/DCP)
- **Tensor Parallelism (TP):**
  - `tp_pick_scope="all"` (default): Each TP rank computes partial page masses over its local KV heads (`KVH_T / TP`). Because softmax is normalized per head, total mass is additive across ranks: `mass_total = sum_r mass_r`. To avoid concurrent NCCL communicator contention/deadlock between `hidraft_stream` and target TP `all_reduce` collectives on `main_stream` during FULL CUDA graph execution, the pipeline splits cleanly into **Stage A** (`K0 + K1` on `hidraft_stream`, ~95%+ of work, zero NCCL) overlapped with target layers `L_score+1 .. L_join`, followed by **Stage B** (`tp_group.all_reduce(mass)` + `K2 + K3` on `main_stream` immediately after `wait_event(ev_done)` at `join_layer`, ~0.14 ms total).
  - `tp_pick_scope="rank"`: Zero cross-rank communication; each rank runs `K0 + K1 + K2 + K3` on `hidraft_stream` using its local target heads.
- **Custom Target Attention Owners (`Qwen4ExpQSAAttention`, etc.):**
  - `_find_target_scoring_and_join_layers` discovers any full-attention `AttentionLayerBase` decoder layer registered in `static_forward_context` (supporting both standard `Attention` and `Qwen4ExpQSAAttention`). For `Qwen4ExpForConditionalGeneration` (`Qwen3.8-Flash-Next`), we also wire `SupportsEagle3` hyper-connection stream-mean auxiliary hidden-state capture so DFlash2 drafters run natively on `Qwen4Exp`.
- **Pipeline Parallelism (PP):**
  - Target scoring runs on the PP stage containing `L_score`. Selected page indices (`far_n`, `far_page`, `far_size` — ~100 bytes/req) attach to `IntermediateTensors` and travel to the last PP stage where the speculator runs `plan_and_gather` + `propose`.
- **Data Parallelism (DP):** Fully independent per DP rank; DP padding batches (`dummy_run=True`) are skipped cleanly.
- **Context Parallelism (PCP/DCP):** Phase 1 enforces `draft_decode_context_parallel_size == 1` (already the vLLM default for windowed DFlash drafts).

### 5.3 Memory Sizing & Host DRAM Accounting
For a typical 5-layer DFlash2 drafter (`L=5, KVH=8, D=128, BF16`), one 64-token page is:
$$\text{page\_bytes} = 5 \times 2 \times 64 \times 8 \times 128 \times 2\text{ B} = 1.25\text{ MiB}$$
- **GPU Stage Overhead (constant in context length):**
  - With `S = 96` stage slots per request (`4 * NPICK`), GPU stage = $120\text{ MiB/req}$ (or $60\text{ MiB/req/rank}$ at TP=2). With `S = 48` (`2 * NPICK`), $60\text{ MiB/req}$ (or $30\text{ MiB/req/rank}$ at TP=2).
  - By comparison, full-attention drafter KV at 256K tokens is **$5.0\text{ GiB/req}$** ($40\text{ GiB}$ for 8 concurrent requests)—a **40x–80x GPU memory reduction**!
- **Host DRAM Footprint (Dynamically Pooled):**
  - Pooled across all active and prefix-cached requests via `DFlashHiDraftHostManager`'s private `SharedEventQueueBlockPool`, deterministically sized across TP ranks via `host_dram_gib` (or auto-sized from total host RAM, capped at 16 GiB/rank).
  - For example, with `max_num_seqs=4, max_model_len=40960` at TP=2 on `Qwen3.8-Flash-Next-DFlash2`: `2,565` pooled 64-token host blocks = **`1.57 GiB`/rank**.

### 5.4 Automatic Prefix Caching (APC) — Native Integration
Because `DFlashHiDraftHostManager` is a first-class `FullAttentionManager` subclass with its own `SharedEventQueueBlockPool(medium=MEDIUM_CPU)`:
- Complete 64-token host pages are hashed and cached in `DFlashHiDraftHostManager.block_pool` via vLLM's standard `HybridKVCacheCoordinator.cache_blocks()` (partial tail blocks are skipped so immutable shared host pages never require CoW).
- On a multi-turn or shared-prefix request, `HybridKVCacheCoordinator.find_longest_cache_hit()` reconciles hits across target attention, GDN/Mamba, `DFlashHiDraftManager` (GPU 512-token tail), and `DFlashHiDraftHostManager` (full 64-token host pages), populating `host_block_table[req_idx, :hit_pages]` with the exact cached physical `host_block_id`s.
- Turn 2 skips target + draft prefill on the cached prefix **and** immediately retrieves cached far pages from `DramPageStore` with `min_pos = 0`—preserving full HiDraft $\tau$ alongside instant APC TTFT!

---

## 6. Phased Rollout & Verification Plan

| Phase | Scope | Acceptance Criteria |
|---|---|---|
| **Phase 1 (Implemented & Verified)** | `HiDraftConfig`, `HiDraftHostPageSpec`, `DFlashHiDraftManager` + `DFlashHiDraftHostManager` (pooled CPU block pool + native APC), `K0`–`K4` Triton kernels (BF16 + FP8 scan & draft KV scaling, `D=128/256`, RoPE/YaRN/Llama3 Re-RoPE), pooled `DramPageStore` + `GpuStageCache`, `HiDraftRuntime` async side-stream overlap + FULL CUDA graph fork-join (`scoring_layer` -> `join_layer`), TP-safe Stage-A/Stage-B reduction, wired strictly for `DFlash2Speculator` on MRV2 | 1. 52/52 unit tests pass (`K0`–`K4`, pooled `DramPageStore` + APC sharing, `DFlashHiDraftManager` / `DFlashHiDraftHostManager`, planning + `HybridKVCacheCoordinator` APC round-trip, mid-context `512 < n <= 2047` continuity, async overlap parity).<br>2. End-to-end lossless greedy parity on H100 (`Qwen3.8-Flash-Next-NVFP4 + DFlash2` TP=2 FULL CUDA graphs).<br>3. Native APC 2-turn verification (`99.9%` prefix hit, `2.03×` faster e2e, identical $\tau$, exact greedy match). |
| **Phase 2** | Symmetric-memory TP mass reduction on `hidraft_stream`, adaptive K1 SM budget for overlapped `B > 1` batches, PP metadata relay across stages | Zero SM contention at `B >= 4`; PP>1 parity and scaling. |

---

## 7. Measured H100 Verification Results

All measurements below were collected on NVIDIA H100 80GB HBM3 GPUs with `vllm` (`hidraft` branch), greedy decoding (`temperature=0.0`), `enable_prefix_caching=False`, `context_budget=2047`, `local_window=512`, `num_queries=8`, `host_offload=True`, `reposition=True`.

### 7.1 `Qwen3.8-Flash-Next-NVFP4` + `Qwen3.8-Flash-Next-DFlash2` (`TP=2`, FULL CUDA Graphs)
- **Workload:** 4 real MRCR v2 ~30K-token prompts (`114,603` total prompt tokens, `max_tokens=1024`, `1,440` generated tokens, `num_speculative_tokens=7`).
- **Scoring / Join layers:** Auto-discovered `language_model.model.layers.27.self_attn.attn` (`Qwen4ExpQSAAttention`, `blk=832`, `12/1` heads × `256` per TP rank) -> `layers.47.self_attn.attn`.
- **Lossless Greedy Equivalence:** 100% exact token-count and prefix match against `Target-only` across all 4 prompts in both sequential (`B=1`) and concurrent (`B=4`) serving modes.

**Sequential (`B=1`):**

| Arm | Mean $\tau$ | Accept Rate | Verify Steps | Prefill (s) | Decode (s) | Decode tok/s | ms/step | vs Stock DFlash2 | vs Target-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Target-only | 1.00 | — | — | 3.58 | 9.12 | 157.4 | — | 0.38× | 1.00× |
| Stock DFlash2 (2K SWA) | 3.98 | 42.5% | 362 | 3.56 | 3.46 | 415.0 | 9.56 | 1.00× | 2.64× |
| **HiDraft (`overlap=True`)** | **6.60** | **80.0%** | **218** | 3.65 | **2.17** | **663.4** | **9.93** | **1.60×** | **4.22×** |
| HiDraft (`overlap=False`) | 6.51 | 78.7% | 221 | 3.63 | 2.29 | 627.8 | 10.35 | 1.51× | 3.99× |

**Concurrent Serving (`B=4` simultaneous 32K requests):**

| Arm | Mean $\tau$ | Accept Rate | Verify Steps | Prefill (s) | Decode (s) | Decode tok/s | ms/step | vs Stock DFlash2 | vs Target-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Target-only | 1.00 | — | — | 3.47 | 5.05 | 284.2 | — | 0.39× | 1.00× |
| Stock DFlash2 (2K SWA) | 4.00 | 42.8% | 360 | 3.48 | 1.98 | 726.1 | 5.49 | 1.00× | 2.56× |
| **HiDraft (`overlap=True`)** | **6.61** | **80.1%** | **218** | 3.60 | **1.47** | **977.4** | 6.74 | **1.35×** | **3.44×** |
| **HiDraft (`overlap=False`)** | **6.57** | **79.5%** | **219** | 3.59 | **1.35** | **1,062.3** | 6.17 | **1.46×** | **3.74×** |

- **Memory & Cache Stats (per GPU at `TP=2`, `max_num_seqs=4`, `max_model_len=40960`):**
  - Bounded GPU Stage Cache: **`240.0 MiB`/GPU** (`96` slots/req, constant in context length)
  - Pinned Host DRAM Store: **`1.562 GiB`/GPU**
  - GPU Stage Cache Hit Rate: **`88.0%`** (`9,896 hits / 1,356 fetches`)
  - Prefill write-through overhead: `+0.09s` (`+2.5%` across 114.6K tokens)
- **Device `%globaltimer` Overlap Profile (`overlap=True`, TP0 / TP1):**
  - `target_fwd_ms`: `11.33 ms`, `second_half_target_ms`: `4.58 ms`
  - `side_scan_ms` (K0+K1 on `hidraft_stream`): **`0.056 ms`** (completely hidden behind `4.58 ms` target second half)
  - `join_stall_ms` (`wait_event` + TP2 `all_reduce(mass)` + K2 + K3): **`0.139 ms`** (incl. `side_fetch_ms = 0.084 ms`)
  - **System observation:** At `B=1`, async overlap cuts per-step overhead in half (`+0.37 ms` vs `+0.79 ms`, lifting speedup from `1.51×` to **`1.60×`**). At `B=4`, `overlap=False` reaches **`1.46×`** (`1,062 tok/s`) because K1 currently launches 1 wave across all 132 SMs, creating mild L2/SM contention with batched MoE layers during overlap—capping K1's SM budget at `B > 1` is tracked for Phase 2.

### 7.2 Automatic Prefix Caching (APC) Verification (`Qwen3.8-Flash-Next-NVFP4 + DFlash2`, `TP=2`, FULL CUDA Graphs)
- **Workload:** 2-turn exact shared-prefix MRCR v2 prompt (`31,648` prompt tokens, `max_tokens=1024`, `751` generated tokens, `enable_prefix_caching=True`).

| Turn | Prompt Tokens | Cached Tokens (APC Hit) | Elapsed (s) | E2E tok/s | Drafts | Accepted | Mean $\tau$ | Exact Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Turn 1 (Cold) | 31,648 | 0 (0.0%) | 2.482 | 302.6 | 119 | 632 | **6.3109** | Reference |
| **Turn 2 (APC Hit)** | 31,648 | **31,616 (99.90%)** | **1.221 (2.03×)** | **615.3** | **119** | **632** | **6.3109** | **100% bit-exact** |

- `DFlashHiDraftHostManager` served all cached 64-token host draft pages straight into `host_block_table` with `93.7%` GPU stage hit rate (`5,456 hits / 367 fetches`), keeping Turn 2 acceptance length **identical to 4 decimal places** (`6.3109` vs `6.3109`) while cutting end-to-end latency in half.

### 7.3 `Qwen3.8-27B-NVFP4` + `Qwen3.8-27B-DFlash2` (`TP=1`, Eager Mode)
- **Workload:** 2 MRCR v2 ~30K prompts (`max_tokens=256`, FP8 target KV cache, scoring layer `layers.35.self_attn.attn`).
- **Results:**
  - Stock DFlash2 (2K SWA): $\tau = 4.11$ (44.5% accept rate), `16.86` e2e gen tok/s
  - **HiDraft (`overlap=True`)**: **$\tau = 7.56$** (93.7% accept rate), **`33.35` e2e gen tok/s** (**1.98×** faster)
  - **Memory & Overlap (`%globaltimer`):** `480.0 MiB` GPU stage cache (`84.3%` hit rate), `3.125 GiB` pinned Host DRAM; `second_half_target_ms = 35.01 ms`, `side_total_ms = 9.02 ms`, **`join_stall_ms = 0.039 ms`** (**99.6% hidden**).

### 7.4 Unit Test Coverage
- [test_hidraft.py](file:///home/ccchang/vllm/tests/v1/spec_decode/test_hidraft.py): **52 / 52 tests passing** on H100 (`HiDraftConfig` validation, K0 mixed prefill+verify+padding, K1 BF16 & FP8 across vLLM block sizes `{16, 32, 64, 128}` and `D=256` TP=2 geometry, K2 top-K & `min_pos`, K3 pooled `DramPageStore` + APC prefix sharing + `GpuStageCache` LRU & UVA gather, K4 staged & GPU-resident + causal/non-causal + Re-RoPE/true-pos + FP8 draft KV scales + splits `{1, 4}`, fp64 Re-RoPE at 131K delta, async side-stream overlap parity, `DFlashHiDraftManager` / `DFlashHiDraftHostManager` private pool & backpressure, full `get_kv_cache_configs` + `HybridKVCacheCoordinator` APC round-trip, and `local_window < n <= budget` mid-context continuity).
