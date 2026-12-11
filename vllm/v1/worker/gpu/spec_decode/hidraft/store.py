# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-tier hierarchical drafter KV store for HiDraft in vLLM V1.

Tier 2 (Host DRAM): `DramPageStore` keeps every committed page of every active
request in pinned host memory mapped into the GPU's address space via UVA
(`cudaHostRegister` + `__cuda_array_interface__`). Both write-through
(`write_all_layers` / `write_layer`) and persistent low-SM PCIe gathers
(`GpuStageCache.plan_and_gather`) are fixed-grid, zero-host-sync, and
CUDA-graph capturable.

Tier 1 (GPU Stage): `GpuStageCache` holds a bounded `[R, S, L, 2, 64, KVH, D]`
LRU staging pool on GPU (`S >= 2 * npick`, default `4 * npick`) so drafter GPU
memory stays strictly O(R * budget) regardless of context length.
"""

from __future__ import annotations

import ctypes
import mmap
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.hidraft.kernels import PAGE_SIZE

logger = init_logger(__name__)

GATHER_CHUNKS = 160
GATHER_BLOCK = 512
GATHER_WARPS = 4
GATHER_PROGRAMS_DEFAULT = 16
REGISTER_MIN_BYTES = 256 << 20  # 256 MiB: use mmap + cudaHostRegister

_CUDART = None


def _cudart():
    global _CUDART
    if _CUDART is None:
        major = (torch.version.cuda or "13").split(".")[0]
        for name in (f"libcudart.so.{major}", "libcudart.so"):
            try:
                _CUDART = ctypes.CDLL(name)
                break
            except OSError:
                continue
    return _CUDART


def _device_pointer(ptr: int) -> int | None:
    lib = _cudart()
    if lib is None:
        return None
    out = ctypes.c_void_p()
    err = lib.cudaHostGetDevicePointer(ctypes.byref(out), ctypes.c_void_p(ptr), 0)
    if err != 0:
        lib.cudaGetLastError()
        raise RuntimeError(
            f"cudaHostGetDevicePointer failed ({err}): host memory is not pinned/mapped"
        )
    return out.value


class _PinnedMap(mmap.mmap):
    """Anonymous mmap pinned with `cudaHostRegister(Portable | Mapped)`."""

    ptr: int | None = None

    def __del__(self):
        if self.ptr is not None:
            try:
                torch.cuda.cudart().cudaHostUnregister(self.ptr)
            except Exception:
                pass


def alloc_pinned_host(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    register: bool | None = None,
) -> torch.Tensor:
    """Allocate a pinned host tensor, using mmap + THP + cudaHostRegister for
    large allocations to avoid PyTorch's power-of-two caching overhead."""
    numel = 1
    for dim in shape:
        numel *= dim
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_size
    if register is None:
        register = nbytes >= REGISTER_MIN_BYTES
    if not register:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    mm = _PinnedMap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        mm.madvise(mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    flat = torch.frombuffer(mm, dtype=torch.uint8)
    err = torch.cuda.cudart().cudaHostRegister(flat.data_ptr(), nbytes, 3)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister({nbytes} bytes) failed: {err}")
    mm.ptr = flat.data_ptr()
    return flat.view(dtype).view(shape)


class _CudaArray:
    """Expose a UVA host pointer as a CUDA tensor via `__cuda_array_interface__`."""

    def __init__(self, ptr: int, nbytes: int, keep: torch.Tensor):
        self.keep = keep
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }


def uva_view(host: torch.Tensor, device: torch.device | str | None = None) -> torch.Tensor:
    """Return a CUDA tensor aliasing pinned host memory via UVA."""
    if not host.is_pinned():
        raise ValueError("uva_view requires pinned host memory")
    storage = host.untyped_storage()
    base = storage.data_ptr()
    dptr = _device_pointer(base)
    if dptr is not None and dptr != base:
        raise RuntimeError(
            f"Device pointer {dptr:#x} != host pointer {base:#x}: UVA unavailable"
        )
    dev = device if device is not None else torch.cuda.current_device()
    with torch.cuda.device(dev):
        flat = torch.as_tensor(_CudaArray(base, storage.nbytes(), host), device="cuda")
    return flat.view(host.dtype).as_strided(
        host.shape, host.stride(), host.storage_offset()
    )


# ---------------------------------------------------------------------------
# Triton kernels for UVA host write-through, LRU stage planning & PCIe gather
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["s_k", "s_v", "layer", "R", "P_MAX"])
def _host_write_layer_kernel(
    K,
    V,
    POS,
    SLOT,
    HOST,
    s_k,
    s_v,
    layer,
    R,
    P_MAX,
    L: tl.constexpr,
    ROW: tl.constexpr,
    ROW_PAD: tl.constexpr,
):
    """Grid `(N,)`. Scatter one layer's K/V rows into `HOST[r, pos//64, layer, 0/1, pos%64]`."""
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(SLOT + i).to(tl.int64)
    pos = tl.load(POS + i).to(tl.int64)
    if (r >= 0) & (r < R) & (pos >= 0) & (pos < P_MAX * 64):
        base = (((r * P_MAX + (pos // 64)) * L + layer) * 2 * 64 + (pos % 64)) * ROW
        o = tl.arange(0, ROW_PAD)
        m = o < ROW
        tl.store(HOST + base + o, tl.load(K + i * s_k + o, mask=m), mask=m)
        tl.store(
            HOST + base + 64 * ROW + o,
            tl.load(V + i * s_v + o, mask=m),
            mask=m,
        )


@triton.jit(do_not_specialize=["s_kl", "s_kt", "s_vl", "s_vt", "R", "P_MAX"])
def _host_write_all_layers_kernel(
    ALL_K,
    ALL_V,
    POS,
    SLOT,
    HOST,
    s_kl,
    s_kt,
    s_vl,
    s_vt,
    R,
    P_MAX,
    L: tl.constexpr,
    ROW: tl.constexpr,
    ROW_PAD: tl.constexpr,
):
    """Grid `(N, L)`. Scatter ALL `L` draft layers' K/V rows in one launch."""
    i = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    r = tl.load(SLOT + i).to(tl.int64)
    pos = tl.load(POS + i).to(tl.int64)
    if (r >= 0) & (r < R) & (pos >= 0) & (pos < P_MAX * 64):
        base = (((r * P_MAX + (pos // 64)) * L + layer) * 2 * 64 + (pos % 64)) * ROW
        o = tl.arange(0, ROW_PAD)
        m = o < ROW
        k_val = tl.load(ALL_K + layer * s_kl + i * s_kt + o, mask=m)
        v_val = tl.load(ALL_V + layer * s_vl + i * s_vt + o, mask=m)
        tl.store(HOST + base + o, k_val, mask=m)
        tl.store(HOST + base + 64 * ROW + o, v_val, mask=m)


@triton.jit(do_not_specialize=["R", "P_MAX"])
def _plan_stage_kernel(
    IDX_MAP,
    ACT,
    FAR_N,
    FAR_PAGE,
    FAR_SLOT,
    RESID,
    AGE,
    WORK,
    COUNT,
    STATS,
    s_fp,
    s_fs,
    s_res,
    s_age,
    R,
    P_MAX,
    CAP,
    NPK: tl.constexpr,
    NP_PAD: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    HAS_ACT: tl.constexpr,
):
    """Grid `(bs,)`. Match each active request's newly picked far pages against
    its GPU stage `RESID[r, S]`. Hits keep their slot; misses allocate empty or
    LRU slots and append `(host_page_id, stage_slot_id)` to `WORK`."""
    b = tl.program_id(0)
    r = tl.load(IDX_MAP + b).to(tl.int64)
    go = (r >= 0) & (r < R)
    if HAS_ACT:
        go = go & (tl.load(ACT + b) != 0)
    if go:
        k = tl.arange(0, NP_PAD)
        s = tl.arange(0, S_PAD)
        kin = k < NPK
        n = tl.load(FAR_N + r)
        pk = kin & (k < n)
        page = tl.load(FAR_PAGE + r * s_fp + k, mask=pk, other=-2)
        sin = s < S
        res = tl.load(RESID + r * s_res + s, mask=sin, other=-1)
        age = tl.load(AGE + r * s_age + s, mask=sin, other=0)
        match = (
            (page[:, None] == res[None, :])
            & pk[:, None]
            & sin[None, :]
            & (res[None, :] >= 0)
        )
        hit_slot = tl.max(tl.where(match, s[None, :], -1), axis=1)
        hit = hit_slot >= 0
        used = tl.max(match.to(tl.int32), axis=0)
        free = sin & (used == 0)
        key = tl.where(res < 0, -1, age).to(tl.int64) * S_PAD + s
        frank = tl.sum(((key[None, :] < key[:, None]) & free[None, :]).to(tl.int32), axis=1)
        miss = pk & (hit_slot < 0)
        mi = miss.to(tl.int32)
        mrank = tl.cumsum(mi, axis=0) - mi
        take = (frank[None, :] == mrank[:, None]) & free[None, :] & miss[:, None]
        mslot = tl.max(tl.where(take, s[None, :], -1), axis=1)
        slot = tl.where(hit, hit_slot, tl.where(miss, mslot, -1))
        tl.store(FAR_SLOT + r * s_fs + k, slot, mask=kin)
        tl.store(RESID + r * s_res + mslot, page, mask=miss & (mslot >= 0))
        stamp = tl.max(tl.where(sin, age, 0), axis=0) + 1
        tl.store(
            AGE + r * s_age + slot,
            tl.full([NP_PAD], 0, tl.int32) + stamp,
            mask=slot >= 0,
        )
        fetch = miss & (mslot >= 0) & (page >= 0) & (page < P_MAX)
        fi = fetch.to(tl.int32)
        w = tl.atomic_add(COUNT, tl.sum(fi, axis=0), sem="relaxed") + tl.cumsum(fi, axis=0) - fi
        wm = fetch & (w < CAP)
        tl.store(WORK + 2 * w, r * P_MAX + page, mask=wm)
        tl.store(WORK + 2 * w + 1, r * S + mslot, mask=wm)
        tl.atomic_add(STATS + 0, tl.sum(fetch.to(tl.int64), axis=0), sem="relaxed")
        tl.atomic_add(STATS + 1, tl.sum(hit.to(tl.int64), axis=0), sem="relaxed")
        tl.atomic_add(STATS + 2, tl.full([], 1, tl.int64), sem="relaxed")


@triton.jit
def _gather_pages_kernel(
    WORK,
    COUNT,
    HOST,
    STAGE,
    CAP,
    CPP: tl.constexpr,
    PAGE_W: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    STREAM_EVICT: tl.constexpr,
):
    """Persistent low-SM PCIe gather from UVA pinned host store to GPU stage."""
    pid = tl.program_id(0)
    total = tl.minimum(tl.load(COUNT), CAP) * CPP
    hbase = HOST.to(tl.pointer_type(tl.int64))
    sbase = STAGE.to(tl.pointer_type(tl.int64))
    for it in range(pid, total, tl.num_programs(0)):
        w = it // CPP
        c0 = (it % CPP).to(tl.int64) * CHUNK
        src = hbase + tl.load(WORK + 2 * w) * PAGE_W + c0
        dst = sbase + tl.load(WORK + 2 * w + 1) * PAGE_W + c0
        for i in range(0, CHUNK, BLOCK):
            o = i + tl.arange(0, BLOCK)
            if EVEN:
                if STREAM_EVICT:
                    tl.store(
                        dst + o,
                        tl.load(src + o, eviction_policy="evict_first"),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(dst + o, tl.load(src + o))
            else:
                m = c0 + o < PAGE_W
                if STREAM_EVICT:
                    tl.store(
                        dst + o,
                        tl.load(src + o, mask=m, eviction_policy="evict_first"),
                        mask=m,
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(dst + o, tl.load(src + o, mask=m), mask=m)


# ---------------------------------------------------------------------------
# High-level PageStore & GpuStageCache abstractions
# ---------------------------------------------------------------------------


class PageStore(ABC):
    """Abstract backing store for full-history drafter KV pages."""

    @abstractmethod
    def write_layer(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        layer_idx: int,
    ) -> None: ...

    @abstractmethod
    def write_all_layers(
        self,
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
    ) -> None: ...

    @abstractmethod
    def fetch(
        self,
        stage_cache: GpuStageCache,
        idx_mapping: torch.Tensor,
        far_n: torch.Tensor,
        far_page: torch.Tensor,
        far_slot: torch.Tensor,
        active: torch.Tensor | None = None,
    ) -> None: ...

    def reset_slot(self, req_idx: int) -> None:
        return

    @abstractmethod
    def describe(self) -> str: ...

    def close(self) -> None:
        return


class DramPageStore(PageStore):
    """Pinned host DRAM drafter KV page store accessed via UVA."""

    def __init__(
        self,
        max_num_reqs: int,
        max_pages: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        gather_programs: int = GATHER_PROGRAMS_DEFAULT,
        stream_evict: bool = True,
    ) -> None:
        self.R = max_num_reqs
        self.P_MAX = max_pages
        self.L = num_layers
        self.KVH = num_kv_heads
        self.D = head_dim
        self.dtype = dtype
        self.gather_programs = gather_programs
        self.stream_evict = stream_evict
        shape = (max_num_reqs, max_pages, num_layers, 2, PAGE_SIZE, num_kv_heads, head_dim)
        self.host = alloc_pinned_host(shape, dtype=dtype)
        self.host_dev = uva_view(self.host, device)

    def write_layer(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        layer_idx: int,
    ) -> None:
        n = int(k.shape[0])
        if n == 0:
            return
        row = self.KVH * self.D
        k2 = k.reshape(n, row)
        v2 = v.reshape(n, row)
        if k2.dtype != self.dtype:
            k2 = k2.to(self.dtype)
        if v2.dtype != self.dtype:
            v2 = v2.to(self.dtype)
        if k2.stride(1) != 1:
            k2 = k2.contiguous()
        if v2.stride(1) != 1:
            v2 = v2.contiguous()
        _host_write_layer_kernel[(n,)](
            k2,
            v2,
            positions,
            req_slots,
            self.host_dev,
            k2.stride(0),
            v2.stride(0),
            layer_idx,
            self.R,
            self.P_MAX,
            L=self.L,
            ROW=row,
            ROW_PAD=triton.next_power_of_2(row),
            num_warps=4,
        )

    def write_all_layers(
        self,
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
    ) -> None:
        """Scatter `[L, N, KVH, D]` context K/V into host DRAM in one launch."""
        num_layers, n = int(all_k.shape[0]), int(all_k.shape[1])
        if n == 0:
            return
        assert num_layers == self.L
        row = self.KVH * self.D
        k3 = all_k.reshape(num_layers, n, row)
        v3 = all_v.reshape(num_layers, n, row)
        if k3.dtype != self.dtype:
            k3 = k3.to(self.dtype)
        if v3.dtype != self.dtype:
            v3 = v3.to(self.dtype)
        if k3.stride(2) != 1:
            k3 = k3.contiguous()
        if v3.stride(2) != 1:
            v3 = v3.contiguous()
        _host_write_all_layers_kernel[(n, num_layers)](
            k3,
            v3,
            positions,
            req_slots,
            self.host_dev,
            k3.stride(0),
            k3.stride(1),
            v3.stride(0),
            v3.stride(1),
            self.R,
            self.P_MAX,
            L=self.L,
            ROW=row,
            ROW_PAD=triton.next_power_of_2(row),
            num_warps=4,
        )

    def fetch(
        self,
        stage_cache: GpuStageCache,
        idx_mapping: torch.Tensor,
        far_n: torch.Tensor,
        far_page: torch.Tensor,
        far_slot: torch.Tensor,
        active: torch.Tensor | None = None,
    ) -> None:
        stage_cache.plan_and_gather(
            self.host_dev,
            idx_mapping,
            far_n,
            far_page,
            far_slot,
            active=active,
            programs=self.gather_programs,
            stream_evict=self.stream_evict,
        )

    @property
    def nbytes(self) -> int:
        return self.host.numel() * self.host.element_size()

    def describe(self) -> str:
        return (
            f"dram {self.nbytes / (1 << 30):.2f} GiB pinned "
            f"(R={self.R}, P_max={self.P_MAX}, L={self.L})"
        )


@dataclass
class GpuStageCache:
    """Bounded GPU staging pool `[R, S, L, 2, 64, KVH, D]` for picked far pages."""

    stage: torch.Tensor
    resid: torch.Tensor
    age: torch.Tensor
    work: torch.Tensor
    count: torch.Tensor
    stats: torch.Tensor  # [pages_fetched, pages_hit, picks_planned]

    @classmethod
    def alloc(
        cls,
        max_num_reqs: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_slots: int,
        n_pick: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> GpuStageCache:
        assert num_slots >= n_pick, f"Stage slots ({num_slots}) must be >= npick ({n_pick})"
        return cls(
            stage=torch.empty(
                (max_num_reqs, num_slots, num_layers, 2, PAGE_SIZE, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            ),
            resid=torch.full(
                (max_num_reqs, num_slots), -1, dtype=torch.int32, device=device
            ),
            age=torch.zeros(
                (max_num_reqs, num_slots), dtype=torch.int32, device=device
            ),
            work=torch.zeros(
                (max(1, max_num_reqs * n_pick), 2), dtype=torch.int64, device=device
            ),
            count=torch.zeros(1, dtype=torch.int32, device=device),
            stats=torch.zeros(3, dtype=torch.int64, device=device),
        )

    def reset_slot(self, req_idx: int) -> None:
        self.resid[req_idx].fill_(-1)
        self.age[req_idx].zero_()

    @property
    def nbytes(self) -> int:
        return self.stage.numel() * self.stage.element_size()

    def plan_and_gather(
        self,
        host_dev: torch.Tensor,
        idx_mapping: torch.Tensor,
        far_n: torch.Tensor,
        far_page: torch.Tensor,
        far_slot: torch.Tensor,
        *,
        active: torch.Tensor | None = None,
        chunks: int = GATHER_CHUNKS,
        block: int = GATHER_BLOCK,
        num_warps: int = GATHER_WARPS,
        programs: int = GATHER_PROGRAMS_DEFAULT,
        stream_evict: bool = True,
    ) -> None:
        bs = int(idx_mapping.shape[0])
        if bs == 0:
            return
        R, P_MAX = host_dev.shape[:2]
        S = self.stage.shape[1]
        npk = far_page.shape[1]
        page_bytes = self.stage[0, 0].numel() * self.stage.element_size()
        assert (
            page_bytes % 16 == 0
            and host_dev.data_ptr() % 16 == 0
            and self.stage.data_ptr() % 16 == 0
        )
        page_w = page_bytes // 8
        chunk = triton.cdiv(triton.cdiv(page_w, chunks), block) * block
        cpp = triton.cdiv(page_w, chunk)
        has_act = active is not None
        self.count.zero_()
        _plan_stage_kernel[(bs,)](
            idx_mapping,
            active if has_act else idx_mapping,
            far_n,
            far_page,
            far_slot,
            self.resid,
            self.age,
            self.work,
            self.count,
            self.stats,
            far_page.stride(0),
            far_slot.stride(0),
            self.resid.stride(0),
            self.age.stride(0),
            R,
            P_MAX,
            self.work.shape[0],
            NPK=npk,
            NP_PAD=triton.next_power_of_2(npk),
            S=S,
            S_PAD=triton.next_power_of_2(S),
            HAS_ACT=has_act,
            num_warps=8,
        )
        _gather_pages_kernel[(programs,)](
            self.work,
            self.count,
            host_dev,
            self.stage,
            self.work.shape[0],
            CPP=cpp,
            PAGE_W=page_w,
            CHUNK=chunk,
            BLOCK=block,
            EVEN=(page_w % chunk == 0),
            STREAM_EVICT=stream_evict,
            num_warps=num_warps,
        )
