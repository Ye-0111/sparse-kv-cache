"""Stage P4 Unified Prefix-Aware Single-Layer Sparse + 3-Tier Offload Engine.

Fuses Stage P2 (`KVConnectorBase_V1` cross-request prefix caching across HBM <->
4 KiB-aligned Pinned DDR <-> Flat `O_DIRECT` NVMe SSD with `Ref-LRU` & Async
Clean-Evict) and Stage P3 (`Hybrid-2` dense-first-2 + 34 sparse layers sharing a
global single-layer Exact-LRU hot pool `P_hot` + `4x16` affine INT8 sub-block
summary index + 64-token tail query warm-up + 1-layer deterministic lookahead)
into a single unified `vLLM V1` engine (`enable_prefix_caching=True`).
"""

from __future__ import annotations

import atexit
import json
import os
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tiered_kv.block_meta import compute_prefix_hash
from tiered_kv.vllm_ext.flat_ssd_io import (
    AsyncIOHandle,
    FlatSSDBlockStore,
    allocate_aligned_pinned_bytes,
)
from tiered_kv.vllm_ext.hygon_ck_attn_backend import gather_paged_kv_to_hnd, run_ck_hnd_attention
from tiered_kv.vllm_ext.subblock_summary import SubBlockSummaryIndex
from vllm.attention.utils.fa_utils import reshape_and_cache_cuda
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger

try:
    import flash_attn_2_cuda as _fa2_cuda
except ImportError:  # pragma: no cover
    _fa2_cuda = None

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

_ACTIVE_TAIL_TS = 1 << 58
_HUB_LOCK = threading.Lock()
_UNIFIED_HUB_REGISTRY: Dict[str, "UnifiedTieredSparseHub"] = {}


def parse_p4_env_config() -> Dict[str, Any]:
    """Read Stage P4 unified prefix-sparse engine settings from environment variables."""
    slice_bytes = 262144  # 2 * 8 * 64 * 128 * 2B
    ddr_gib = float(os.environ.get("HYGON_P4_DDR_GIB", os.environ.get("HYGON_P3_DDR_GIB", "26.0")))
    ssd_gib = float(os.environ.get("HYGON_P4_SSD_GIB", os.environ.get("HYGON_P3_SSD_GIB", "62.0")))
    return {
        "enabled": os.environ.get("HYGON_P4_UNIFIED_ENABLE", "0") == "1",
        "dense_first_k": int(os.environ.get("HYGON_P4_DENSE_LAYERS", "2")),
        "max_virtual_blocks": int(os.environ.get("HYGON_P4_VIRTUAL_BLOCKS", "4096")),
        "hot_pool_slots_override": int(os.environ.get("HYGON_P4_HOT_SLOTS", "0")),
        "k_budget": int(os.environ.get("HYGON_P4_K_BUDGET", "80")),
        "sparse_prefix_prefill_k": int(os.environ.get("HYGON_P4_PREFILL_K_BUDGET", "0")),
        "sink_blocks": int(os.environ.get("HYGON_P4_SINK_BLOCKS", "2")),
        "recent_blocks": int(os.environ.get("HYGON_P4_RECENT_BLOCKS", "16")),
        "tail_warmup_tokens": int(os.environ.get("HYGON_P4_TAIL_WARMUP", "64")),
        "decode_select_stride": max(1, int(os.environ.get("HYGON_P4_DECODE_SELECT_STRIDE", "1"))),
        "enable_lookahead_prefetch": os.environ.get("HYGON_P4_LOOKAHEAD", "1") == "1",
        "ddr_max_slots": int((ddr_gib * (1024 ** 3)) // slice_bytes),
        "ssd_max_slots": int((ssd_gib * (1024 ** 3)) // slice_bytes),
        "ssd_cache_dir": os.environ.get("HYGON_P4_SSD_DIR", "/workspace/logs/p4_ssd_cache"),
        "ssd_queue_depth": int(os.environ.get("HYGON_P4_SSD_QD", "8")),
        "ssd_io_mode": os.environ.get("HYGON_P4_SSD_IO_MODE", "o_direct"),
        "eviction_policy": os.environ.get("HYGON_P4_EVICTION", "ref_lru"),
        "async_clean_ssd": os.environ.get("HYGON_P4_ASYNC_CLEAN_SSD", "1") == "1",
        "stats_out_path": os.environ.get("HYGON_P4_STATS_OUT") or None,
        "headroom_gib": float(os.environ.get("HYGON_P4_HEADROOM_GIB", "1.5")),
        "slab_bytes": int(float(os.environ.get("HYGON_P4_SLAB_GIB", "1.0")) * (1024 ** 3)),
    }


def is_persistent_hash_key(key: Optional[str]) -> bool:
    return bool(key) and not str(key).startswith("__ephem_")


class UnifiedBlockRecord:
    """Control-plane record for one logical 64-token block (36 single-layer slices + 34L INT8 summary)."""

    __slots__ = (
        "block_hash",
        "rec_idx",
        "is_persistent",
        "num_layers",
        "num_sparse_layers",
        "ddr_slots",
        "ssd_slots",
        "ssd_write_handles",
        "layers_populated",
        "populated_count",
        "ref_count",
        "is_shared_prefix",
        "active_req_count",
        "in_flight_refs",
        "last_access_step",
        "sum_valid",
        "k_min_q",
        "k_max_q",
        "k_min_scale",
        "k_min_offset",
        "k_max_scale",
        "k_max_offset",
    )

    def __init__(
        self,
        *,
        block_hash: str,
        rec_idx: int,
        is_persistent: bool,
        num_layers: int,
        num_sparse_layers: int,
        last_access_step: int,
        is_shared_prefix: bool = False,
    ) -> None:
        self.block_hash = block_hash
        self.rec_idx = int(rec_idx)
        self.is_persistent = bool(is_persistent)
        self.num_layers = int(num_layers)
        self.num_sparse_layers = int(num_sparse_layers)
        self.ddr_slots: List[int] = [-1] * self.num_layers
        self.ssd_slots: List[int] = [-1] * self.num_layers
        self.ssd_write_handles: List[Optional[AsyncIOHandle]] = [None] * self.num_layers
        self.layers_populated: List[bool] = [False] * self.num_layers
        self.populated_count: int = 0
        self.ref_count: int = 2 if is_shared_prefix else 1
        self.is_shared_prefix: bool = bool(is_shared_prefix)
        self.active_req_count: int = 0
        self.in_flight_refs: int = 0
        self.last_access_step: int = int(last_access_step)

        self.sum_valid: Optional[np.ndarray] = None
        self.k_min_q: Optional[np.ndarray] = None
        self.k_max_q: Optional[np.ndarray] = None
        self.k_min_scale: Optional[np.ndarray] = None
        self.k_min_offset: Optional[np.ndarray] = None
        self.k_max_scale: Optional[np.ndarray] = None
        self.k_max_offset: Optional[np.ndarray] = None

    def ensure_summary_arrays(self, num_sub_blocks: int, num_kv_heads: int, head_dim: int) -> None:
        if self.sum_valid is not None:
            return
        ns = self.num_sparse_layers
        self.sum_valid = np.zeros((ns,), dtype=bool)
        self.k_min_q = np.zeros((ns, num_sub_blocks, num_kv_heads, head_dim), dtype=np.int8)
        self.k_max_q = np.zeros((ns, num_sub_blocks, num_kv_heads, head_dim), dtype=np.int8)
        self.k_min_scale = np.ones((ns, num_sub_blocks, num_kv_heads), dtype=np.float16)
        self.k_min_offset = np.zeros((ns, num_sub_blocks, num_kv_heads), dtype=np.float16)
        self.k_max_scale = np.ones((ns, num_sub_blocks, num_kv_heads), dtype=np.float16)
        self.k_max_offset = np.zeros((ns, num_sub_blocks, num_kv_heads), dtype=np.float16)

    def has_any_slice(self) -> bool:
        for l_idx in range(self.num_layers):
            if self.ddr_slots[l_idx] >= 0 or self.ssd_slots[l_idx] >= 0:
                return True
        return False

    def is_ready_for_load(self) -> bool:
        if self.populated_count < self.num_layers:
            return False
        for l_idx in range(self.num_layers):
            if self.ddr_slots[l_idx] < 0 and self.ssd_slots[l_idx] < 0:
                return False
        return True

    def has_full_summary(self) -> bool:
        return self.sum_valid is not None and bool(np.all(self.sum_valid))


class UnifiedTieredSparseHub:
    """Unified Tier-1 (4K-aligned Lazy Pinned DDR) + Tier-2 (Flat O_DIRECT SSD) single-layer hub."""

    def __init__(
        self,
        *,
        hub_key: str,
        num_layers: int = 36,
        dense_first_k: int = 2,
        layer_slice_bytes: int = 262144,
        dtype: torch.dtype = torch.bfloat16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        sub_block_size: int = 16,
        block_size: int = 64,
        ddr_max_slots: int = 106496,
        ssd_max_slots: int = 253952,
        ssd_cache_dir: str | Path = "/workspace/logs/p4_ssd_cache",
        ssd_queue_depth: int = 8,
        ssd_max_coalesce_bytes: int = 4 * 1024 * 1024,
        ssd_io_mode: str = "o_direct",
        eviction_policy: str = "ref_lru",
        async_clean_ssd: bool = True,
        slab_bytes: int = 1 * 1024 ** 3,
        max_batch_blocks: int = 576,
        stats_out_path: Optional[str | Path] = None,
        cleanup_ssd_on_close: bool = True,
    ) -> None:
        if num_layers <= 0 or layer_slice_bytes <= 0:
            raise ValueError("num_layers and layer_slice_bytes must be positive")
        if eviction_policy not in ("lru", "ref_lru"):
            raise ValueError(f"Unsupported eviction_policy={eviction_policy!r}")
        if ddr_max_slots < 0 or ssd_max_slots < 0:
            raise ValueError("ddr_max_slots and ssd_max_slots must be >= 0")

        self.hub_key = hub_key
        self.num_layers = int(num_layers)
        self.dense_first_k = min(max(1, int(dense_first_k)), self.num_layers)
        self.num_sparse_layers = self.num_layers - self.dense_first_k
        self.layer_slice_bytes = int(layer_slice_bytes)
        self.dtype = dtype
        self.elem_bytes = int(torch.tensor([], dtype=dtype).element_size())
        self.half_elems = self.layer_slice_bytes // (2 * self.elem_bytes)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.sub_block_size = int(sub_block_size)
        self.num_sub_blocks = self.block_size // self.sub_block_size

        self.ddr_max_slots = int(ddr_max_slots)
        self.ssd_max_slots = int(ssd_max_slots)
        self.eviction_policy = eviction_policy
        self.async_clean_ssd = bool(async_clean_ssd)
        self.staging_ring_layers = max(1, min(2, self.dense_first_k))
        self.max_batch_blocks = max(1, int(max_batch_blocks))
        self.stats_out_path = Path(stats_out_path) if stats_out_path else None

        self.lock = threading.RLock()
        self.step: int = 0
        self._closed: bool = False
        self.records: Dict[str, UnifiedBlockRecord] = {}
        self._rec_by_idx: List[Optional[UnifiedBlockRecord]] = []
        self._free_rec_indices: Deque[int] = deque()
        self._req_pinned: Dict[str, set[str]] = {}
        self._planner: Any = None

        # Vectorized Tier-1 Pinned DDR tracking (single-layer slice granularity)
        self._ddr_owner_rec: np.ndarray = np.full(max(1, self.ddr_max_slots), -1, dtype=np.int32)
        self._ddr_owner_layer: np.ndarray = np.full(max(1, self.ddr_max_slots), -1, dtype=np.int16)
        self._ddr_clock: np.ndarray = np.zeros(max(1, self.ddr_max_slots), dtype=np.int64)
        self._ddr_has_ssd: np.ndarray = np.zeros(max(1, self.ddr_max_slots), dtype=np.bool_)
        self._free_ddr_slots: Deque[int] = deque(range(self.ddr_max_slots))
        self._clock: int = 0

        slots_per_slab = max(1, int(slab_bytes) // self.layer_slice_bytes)
        self._slab_slots = min(max(1, self.ddr_max_slots), slots_per_slab) if self.ddr_max_slots > 0 else 1
        self._num_slabs = (
            (self.ddr_max_slots + self._slab_slots - 1) // self._slab_slots
            if self.ddr_max_slots > 0
            else 0
        )
        self._slabs: List[Optional[Tuple[torch.Tensor, torch.Tensor, int]]] = [None] * self._num_slabs

        # Separate 4K-aligned Pinned staging buffers + CUDA event guards against CPU/DMA races
        self._save_stage: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        self._save_stage_cap: int = 0
        self._load_stage: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        self._load_stage_cap: int = 0
        self._pf_stage: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        self._pf_stage_cap: int = 0
        self._load_stage_done_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if torch.cuda.is_available() else None
        )
        self._pf_stage_done_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if torch.cuda.is_available() else None
        )
        self._load_stage_pending_sync: bool = False
        self._pf_stage_pending_sync: bool = False

        # Dense-layer staging rings for async SSD <-> GPU streaming (when ddr_max_slots == 0 or SSD load)
        self._load_ring_backing: Optional[torch.Tensor] = None
        self.load_ring: Optional[torch.Tensor] = None
        self._load_ring_ptr: int = 0
        self._save_ring_backing: Optional[torch.Tensor] = None
        self.save_ring: Optional[torch.Tensor] = None
        self._save_ring_ptr: int = 0
        self._ring_cap: int = 0
        self.ensure_ring_capacity(self.max_batch_blocks)

        safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in hub_key)[:40]
        self.ssd_store: Optional[FlatSSDBlockStore] = None
        if self.ssd_max_slots > 0:
            self.ssd_store = FlatSSDBlockStore(
                cache_dir=ssd_cache_dir,
                slot_bytes=self.layer_slice_bytes,
                max_slots=self.ssd_max_slots,
                queue_depth=ssd_queue_depth,
                max_coalesce_bytes=ssd_max_coalesce_bytes,
                io_mode=ssd_io_mode,
                filename=f"flat_p4_{safe_tag}_{os.getpid()}.bin",
                cleanup_on_close=cleanup_ssd_on_close,
            )

        self.stats: Dict[str, Any] = {
            "blocks_saved": 0,
            "slices_archived": 0,
            "ddr_fetches": 0,
            "ssd_fetches": 0,
            "ssd_to_ddr_promotions": 0,
            "ddr_evictions": 0,
            "clean_evict_drops": 0,
            "dirty_evict_spills": 0,
            "ssd_evictions": 0,
            "d2h_bytes": 0,
            "h2d_bytes": 0,
            "ssd_write_bytes": 0,
            "ssd_read_bytes": 0,
            "dense_load_calls": 0,
            "dense_save_calls": 0,
        }
        atexit.register(self.close)

    def bind_planner(self, planner: Any) -> None:
        self._planner = planner

    def ensure_ring_capacity(self, needed_blocks: int) -> None:
        if needed_blocks <= self._ring_cap:
            return
        cap = max(int(needed_blocks), self.max_batch_blocks)
        load_bytes = self.staging_ring_layers * cap * self.layer_slice_bytes
        self._load_ring_backing, aligned_lr, self._load_ring_ptr = allocate_aligned_pinned_bytes(
            load_bytes, pin_memory=True
        )
        self.load_ring = aligned_lr.view(self.dtype).view(
            self.staging_ring_layers, cap, 2, self.half_elems
        )
        save_bytes = 2 * cap * self.layer_slice_bytes
        self._save_ring_backing, aligned_sr, self._save_ring_ptr = allocate_aligned_pinned_bytes(
            save_bytes, pin_memory=True
        )
        self.save_ring = aligned_sr.view(self.dtype).view(2, cap, 2, self.half_elems)
        self._ring_cap = cap

    def load_ring_ptr(self, ring_idx: int, pos: int) -> int:
        return self._load_ring_ptr + (ring_idx * self._ring_cap + pos) * self.layer_slice_bytes

    def save_ring_ptr(self, buf_idx: int, pos: int) -> int:
        return self._save_ring_ptr + (buf_idx * self._ring_cap + pos) * self.layer_slice_bytes

    def _ensure_slab(self, slab_idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        entry = self._slabs[slab_idx]
        if entry is not None:
            return entry
        start = slab_idx * self._slab_slots
        end = min(self.ddr_max_slots, start + self._slab_slots)
        n_slots = end - start
        backing, aligned_u8, base_ptr = allocate_aligned_pinned_bytes(
            n_slots * self.layer_slice_bytes, pin_memory=True
        )
        view = aligned_u8.view(self.dtype).view(n_slots, 2, self.half_elems)
        entry = (backing, view, base_ptr)
        self._slabs[slab_idx] = entry
        return entry

    def ddr_ptr(self, d_slot: int) -> int:
        slab_idx = d_slot // self._slab_slots
        local_slot = d_slot % self._slab_slots
        _, _, base_ptr = self._ensure_slab(slab_idx)
        return base_ptr + local_slot * self.layer_slice_bytes

    def _wait_stage_event(self, kind: str) -> None:
        if kind == "load" and self._load_stage_pending_sync:
            if self._load_stage_done_event is not None:
                self._load_stage_done_event.synchronize()
            self._load_stage_pending_sync = False
        elif kind == "prefetch" and self._pf_stage_pending_sync:
            if self._pf_stage_done_event is not None:
                self._pf_stage_done_event.synchronize()
            self._pf_stage_pending_sync = False

    def _ensure_stage(self, kind: str, needed: int) -> Tuple[torch.Tensor, int]:
        cap_needed = max(64, int(needed))
        if kind == "save":
            if self._save_stage is None or cap_needed > self._save_stage_cap:
                b, u8, ptr = allocate_aligned_pinned_bytes(
                    cap_needed * self.layer_slice_bytes, pin_memory=True
                )
                view = u8.view(self.dtype).view(cap_needed, 2, self.half_elems)
                self._save_stage = (b, view, ptr)
                self._save_stage_cap = cap_needed
            return self._save_stage[1], self._save_stage[2]
        if kind == "load":
            if self._load_stage is None or cap_needed > self._load_stage_cap:
                self._wait_stage_event("load")
                b, u8, ptr = allocate_aligned_pinned_bytes(
                    cap_needed * self.layer_slice_bytes, pin_memory=True
                )
                view = u8.view(self.dtype).view(cap_needed, 2, self.half_elems)
                self._load_stage = (b, view, ptr)
                self._load_stage_cap = cap_needed
            return self._load_stage[1], self._load_stage[2]
        if self._pf_stage is None or cap_needed > self._pf_stage_cap:
            self._wait_stage_event("prefetch")
            b, u8, ptr = allocate_aligned_pinned_bytes(
                cap_needed * self.layer_slice_bytes, pin_memory=True
            )
            view = u8.view(self.dtype).view(cap_needed, 2, self.half_elems)
            self._pf_stage = (b, view, ptr)
            self._pf_stage_cap = cap_needed
        return self._pf_stage[1], self._pf_stage[2]

    def get_or_create_record_locked(
        self,
        block_hash: str,
        *,
        is_persistent: bool,
        is_shared_prefix: bool = False,
    ) -> UnifiedBlockRecord:
        rec = self.records.get(block_hash)
        if rec is not None:
            rec.last_access_step = self.step
            return rec
        if self._free_rec_indices:
            idx = self._free_rec_indices.popleft()
        else:
            idx = len(self._rec_by_idx)
            self._rec_by_idx.append(None)
        rec = UnifiedBlockRecord(
            block_hash=block_hash,
            rec_idx=idx,
            is_persistent=is_persistent,
            num_layers=self.num_layers,
            num_sparse_layers=self.num_sparse_layers,
            last_access_step=self.step,
            is_shared_prefix=is_shared_prefix,
        )
        self.records[block_hash] = rec
        self._rec_by_idx[idx] = rec
        return rec

    def _retire_record_if_empty_locked(self, rec: UnifiedBlockRecord) -> None:
        if rec.active_req_count > 0 or rec.in_flight_refs > 0 or rec.has_any_slice():
            return
        if self.records.get(rec.block_hash) is rec:
            self.records.pop(rec.block_hash, None)
        if 0 <= rec.rec_idx < len(self._rec_by_idx) and self._rec_by_idx[rec.rec_idx] is rec:
            self._rec_by_idx[rec.rec_idx] = None
            self._free_rec_indices.append(rec.rec_idx)

    def pin_blocks_for_request(self, req_id: str, block_hashes: Sequence[str], *, increment_reuse: bool = False) -> None:
        if not block_hashes:
            return
        with self.lock:
            pinned = self._req_pinned.setdefault(req_id, set())
            for h in block_hashes:
                if not h or not is_persistent_hash_key(h):
                    continue
                rec = self.records.get(h)
                if rec is None:
                    continue
                if h not in pinned:
                    pinned.add(h)
                    rec.active_req_count += 1
                    if increment_reuse:
                        rec.ref_count += 1
                        rec.is_shared_prefix = rec.ref_count >= 2
                rec.last_access_step = self.step

    def unpin_request(self, req_id: str) -> None:
        with self.lock:
            pinned = self._req_pinned.pop(req_id, None)
            if not pinned:
                return
            for h in pinned:
                rec = self.records.get(h)
                if rec is not None:
                    rec.active_req_count = max(0, rec.active_req_count - 1)

    def delete_ephemeral_record(self, key: str) -> int:
        if is_persistent_hash_key(key):
            return 0
        freed_ssd: List[int] = []
        reclaimed = 0
        with self.lock:
            rec = self.records.get(key)
            if rec is None:
                return 0
            for l_idx in range(self.num_layers):
                h = rec.ssd_write_handles[l_idx]
                if h is not None:
                    h.wait()
                    rec.ssd_write_handles[l_idx] = None
                d_slot = rec.ddr_slots[l_idx]
                if d_slot >= 0:
                    rec.ddr_slots[l_idx] = -1
                    self._ddr_owner_rec[d_slot] = -1
                    self._ddr_owner_layer[d_slot] = -1
                    self._ddr_clock[d_slot] = 0
                    self._ddr_has_ssd[d_slot] = False
                    self._free_ddr_slots.append(d_slot)
                    reclaimed += 1
                s_slot = rec.ssd_slots[l_idx]
                if s_slot >= 0:
                    rec.ssd_slots[l_idx] = -1
                    freed_ssd.append(s_slot)
                    reclaimed += 1
            if freed_ssd and self.ssd_store is not None:
                self.ssd_store.free_slots(freed_ssd)
            rec.active_req_count = 0
            rec.in_flight_refs = 0
            self._retire_record_if_empty_locked(rec)
        return reclaimed

    def _evict_cold_ssd_record_locked(self) -> None:
        assert self.ssd_store is not None
        cands = [
            r
            for r in self.records.values()
            if r.active_req_count == 0
            and r.in_flight_refs == 0
            and any(s >= 0 for s in r.ssd_slots)
        ]
        if not cands:
            raise RuntimeError("FlatSSDBlockStore exhausted and all SSD blocks are actively pinned")
        if self.eviction_policy == "ref_lru":
            victim = min(
                cands,
                key=lambda r: (
                    1 if (r.is_shared_prefix or r.ref_count >= 2) else 0,
                    int(r.ref_count),
                    int(r.last_access_step),
                ),
            )
        else:
            victim = min(cands, key=lambda r: int(r.last_access_step))

        to_free: List[int] = []
        for l_idx in range(self.num_layers):
            h = victim.ssd_write_handles[l_idx]
            if h is not None:
                h.wait()
                victim.ssd_write_handles[l_idx] = None
            s_slot = victim.ssd_slots[l_idx]
            if s_slot >= 0:
                to_free.append(s_slot)
                victim.ssd_slots[l_idx] = -1
                if victim.ddr_slots[l_idx] >= 0:
                    self._ddr_has_ssd[victim.ddr_slots[l_idx]] = False
        if to_free:
            self.ssd_store.free_slots(to_free)
            self.stats["ssd_evictions"] += len(to_free)
        self._retire_record_if_empty_locked(victim)

    def _allocate_ssd_extent_locked(self, count: int) -> List[int]:
        assert self.ssd_store is not None
        for _ in range(len(self.records) + 2):
            try:
                return self.ssd_store.allocate_extent(count)
            except RuntimeError:
                self._evict_cold_ssd_record_locked()
        return self.ssd_store.allocate_extent(count)

    def _evict_ddr_slots_locked(self, min_free_needed: int) -> None:
        occupied_idx = np.flatnonzero(self._ddr_owner_rec[: self.ddr_max_slots] >= 0)
        if occupied_idx.size < min_free_needed:
            raise RuntimeError(
                f"Cannot free {min_free_needed} DDR slots (occupied={occupied_idx.size})"
            )

        # Build fast vectorized Ref-LRU priority key over eligible (non in-flight) DDR slots
        n_recs = len(self._rec_by_idx)
        r_arr = self._ddr_owner_rec[occupied_idx].astype(np.int64, copy=False)
        l_arr = self._ddr_owner_layer[occupied_idx].astype(np.int64, copy=False)
        c_arr = self._ddr_clock[occupied_idx].astype(np.int64, copy=False)

        if n_recs > 0:
            rec_valid = np.fromiter((r is not None for r in self._rec_by_idx), dtype=np.bool_, count=n_recs)
            rec_in_flight = np.fromiter(
                (0 if r is None else int(r.in_flight_refs) for r in self._rec_by_idx),
                dtype=np.int32,
                count=n_recs,
            )
            valid_idx = (r_arr >= 0) & (r_arr < n_recs)
            valid_rec = np.zeros_like(valid_idx)
            if bool(valid_idx.any()):
                valid_rec[valid_idx] = rec_valid[r_arr[valid_idx]]
        else:
            rec_in_flight = np.zeros(0, dtype=np.int32)
            valid_rec = np.zeros(occupied_idx.shape[0], dtype=np.bool_)

        if not bool(valid_rec.all()):
            stale_slots = occupied_idx[~valid_rec]
            for d_raw in stale_slots:
                d_slot = int(d_raw)
                self._ddr_owner_rec[d_slot] = -1
                self._ddr_owner_layer[d_slot] = -1
                self._ddr_clock[d_slot] = 0
                self._ddr_has_ssd[d_slot] = False
                self._free_ddr_slots.append(d_slot)
            min_free_needed = max(0, min_free_needed - int(stale_slots.size))

        if min_free_needed <= 0:
            return

        elig_mask = valid_rec.copy()
        if n_recs > 0 and bool(valid_rec.any()):
            elig_mask[valid_rec] = rec_in_flight[r_arr[valid_rec]] == 0

        elig_arr = occupied_idx[elig_mask]
        n_elig = int(elig_arr.size)
        if n_elig < min_free_needed:
            raise RuntimeError(
                f"DDR pool exhausted while all eligible slices are pinned in-flight (need={min_free_needed}, eligible={n_elig})"
            )

        er = r_arr[elig_mask]
        el = l_arr[elig_mask]
        ec = c_arr[elig_mask]
        ranks_arr = (ec & ((1 << 50) - 1)).astype(np.int64, copy=False)
        if self.eviction_policy == "ref_lru" and n_recs > 0:
            rec_shared = np.fromiter(
                (
                    False if r is None else bool(r.is_shared_prefix or r.ref_count >= 2)
                    for r in self._rec_by_idx
                ),
                dtype=np.bool_,
                count=n_recs,
            )
            ranks_arr = ranks_arr | (rec_shared[er].astype(np.int64) << 56)
        ranks_arr = ranks_arr | ((el < self.dense_first_k).astype(np.int64) << 54)

        amortized = min(2048, max(1, self.ddr_max_slots // 16))
        batch_n = min(n_elig, max(min_free_needed, amortized))
        part = np.argpartition(ranks_arr, batch_n - 1)[:batch_n]
        victim_pos = part[np.argsort(ranks_arr[part])]
        victim_d_slots = elig_arr[victim_pos]

        dirty_victims: List[Tuple[int, UnifiedBlockRecord, int]] = []
        handles_to_wait: List[Tuple[UnifiedBlockRecord, int, AsyncIOHandle]] = []

        for d_raw in victim_d_slots:
            d_slot = int(d_raw)
            r_idx = int(self._ddr_owner_rec[d_slot])
            l_idx = int(self._ddr_owner_layer[d_slot])
            rec = self._rec_by_idx[r_idx]
            if rec is None:
                self._ddr_owner_rec[d_slot] = -1
                self._ddr_owner_layer[d_slot] = -1
                self._ddr_clock[d_slot] = 0
                self._free_ddr_slots.append(d_slot)
                continue

            h = rec.ssd_write_handles[l_idx]
            if h is not None and not h.is_done():
                handles_to_wait.append((rec, l_idx, h))
            if rec.ssd_slots[l_idx] >= 0:
                self.stats["clean_evict_drops"] += 1
            elif self.ssd_store is not None:
                dirty_victims.append((d_slot, rec, l_idx))
            else:
                self.stats["clean_evict_drops"] += 1

        for rec, l_idx, h in handles_to_wait:
            h.wait()
            rec.ssd_write_handles[l_idx] = None

        if dirty_victims:
            assert self.ssd_store is not None
            ext_slots = self._allocate_ssd_extent_locked(len(dirty_victims))
            items = [(ext_slots[i], self.ddr_ptr(dirty_victims[i][0])) for i in range(len(dirty_victims))]
            self.ssd_store.write_batch(items, coalesce=True)
            for i, (_, rec, l_idx) in enumerate(dirty_victims):
                rec.ssd_slots[l_idx] = int(ext_slots[i])
            self.stats["dirty_evict_spills"] += len(dirty_victims)
            self.stats["ssd_write_bytes"] += len(dirty_victims) * self.layer_slice_bytes

        for d_raw in victim_d_slots:
            d_slot = int(d_raw)
            r_idx = int(self._ddr_owner_rec[d_slot])
            l_idx = int(self._ddr_owner_layer[d_slot])
            rec = self._rec_by_idx[r_idx] if r_idx >= 0 else None
            if rec is not None:
                rec.ddr_slots[l_idx] = -1
                self._retire_record_if_empty_locked(rec)
            self._ddr_owner_rec[d_slot] = -1
            self._ddr_owner_layer[d_slot] = -1
            self._ddr_clock[d_slot] = 0
            self._ddr_has_ssd[d_slot] = False
            self._free_ddr_slots.append(d_slot)
            self.stats["ddr_evictions"] += 1

    def _reserve_ddr_slots_locked(self, count: int) -> List[int]:
        if count <= 0:
            return []
        if count > self.ddr_max_slots:
            raise RuntimeError(f"Requested {count} DDR slots > ddr_max_slots={self.ddr_max_slots}")
        deficit = count - len(self._free_ddr_slots)
        if deficit > 0:
            self._evict_ddr_slots_locked(deficit)
        return [self._free_ddr_slots.popleft() for _ in range(count)]

    def _scatter_staging_to_ddr_locked(self, staging: torch.Tensor, d_slots: Sequence[int]) -> None:
        n = len(d_slots)
        pos = 0
        while pos < n:
            d0 = int(d_slots[pos])
            slab_idx = d0 // self._slab_slots
            loc0 = d0 % self._slab_slots
            cnt = 1
            while pos + cnt < n:
                dn = int(d_slots[pos + cnt])
                if dn // self._slab_slots != slab_idx or (dn % self._slab_slots) != loc0 + cnt:
                    break
                cnt += 1
            _, slab_view, _ = self._ensure_slab(slab_idx)
            slab_view[loc0 : loc0 + cnt].copy_(staging[pos : pos + cnt])
            pos += cnt

    def _gather_ddr_to_staging_locked(self, items: Sequence[Tuple[int, int]], staging: torch.Tensor) -> None:
        n = len(items)
        idx = 0
        while idx < n:
            pos0, d0 = items[idx]
            slab_idx = d0 // self._slab_slots
            loc0 = d0 % self._slab_slots
            cnt = 1
            while idx + cnt < n:
                posn, dn = items[idx + cnt]
                if (
                    posn != pos0 + cnt
                    or dn // self._slab_slots != slab_idx
                    or (dn % self._slab_slots) != loc0 + cnt
                ):
                    break
                cnt += 1
            _, slab_view, _ = self._ensure_slab(slab_idx)
            staging[pos0 : pos0 + cnt].copy_(slab_view[loc0 : loc0 + cnt])
            idx += cnt

    def _schedule_async_clean_ssd_for_layer_locked(
        self, l_idx: int, recs: Sequence[UnifiedBlockRecord]
    ) -> Optional[AsyncIOHandle]:
        if not self.async_clean_ssd or self.ssd_store is None or not recs:
            return None
        targets = [r for r in recs if r.is_persistent and r.ddr_slots[l_idx] >= 0 and r.ssd_slots[l_idx] < 0]
        if not targets:
            return None
        ext_slots = self._allocate_ssd_extent_locked(len(targets))
        items: List[Tuple[int, int]] = []
        for j, rec in enumerate(targets):
            s_slot = int(ext_slots[j])
            rec.ssd_slots[l_idx] = s_slot
            if rec.ddr_slots[l_idx] >= 0:
                self._ddr_has_ssd[rec.ddr_slots[l_idx]] = True
            items.append((s_slot, self.ddr_ptr(rec.ddr_slots[l_idx])))
        handle = self.ssd_store.issue_write_batch(items, coalesce=True)
        for rec in targets:
            rec.ssd_write_handles[l_idx] = handle
        self.stats["ssd_write_bytes"] += len(targets) * self.layer_slice_bytes
        return handle

    def archive_layer_from_gpu(
        self,
        l_idx: int,
        block_keys: Sequence[str],
        src_k_gpu: torch.Tensor,
        src_v_gpu: torch.Tensor,
        *,
        is_persistent_flags: Optional[Sequence[bool]] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Archive `[m, ...]` single-layer K/V slices from GPU into Tier-1 DDR + async Clean-Evict SSD."""
        m = len(block_keys)
        if m == 0:
            return

        keep_pos: List[int] = []
        keep_recs: List[UnifiedBlockRecord] = []
        seen: set[str] = set()
        with self.lock:
            for pos, key in enumerate(block_keys):
                if key in seen:
                    continue
                is_pers = (
                    bool(is_persistent_flags[pos])
                    if is_persistent_flags is not None
                    else is_persistent_hash_key(key)
                )
                rec = self.get_or_create_record_locked(key, is_persistent=is_pers)
                if rec.ddr_slots[l_idx] >= 0 or rec.ssd_slots[l_idx] >= 0:
                    if not rec.layers_populated[l_idx]:
                        rec.layers_populated[l_idx] = True
                        rec.populated_count += 1
                    continue
                seen.add(key)
                keep_pos.append(pos)
                keep_recs.append(rec)

            if not keep_recs:
                return

            n = len(keep_recs)
            if n == m:
                k_flat = src_k_gpu[:m].reshape(m, self.half_elems)
                v_flat = src_v_gpu[:m].reshape(m, self.half_elems)
            else:
                sel_t = torch.tensor(keep_pos, dtype=torch.long, device=src_k_gpu.device)
                k_flat = src_k_gpu[:m].reshape(m, self.half_elems)[sel_t]
                v_flat = src_v_gpu[:m].reshape(m, self.half_elems)[sel_t]

            if self.ddr_max_slots >= n:
                stage_view, _ = self._ensure_stage("save", n)
                if stream is not None:
                    with torch.cuda.stream(stream):
                        stage_view[:n, 0].copy_(k_flat, non_blocking=True)
                        stage_view[:n, 1].copy_(v_flat, non_blocking=True)
                    stream.synchronize()
                else:
                    stage_view[:n, 0].copy_(k_flat, non_blocking=False)
                    stage_view[:n, 1].copy_(v_flat, non_blocking=False)

                d_slots = self._reserve_ddr_slots_locked(n)
                self._scatter_staging_to_ddr_locked(stage_view[:n], d_slots)
                for rec, d_slot in zip(keep_recs, d_slots):
                    self._clock += 1
                    rec.ddr_slots[l_idx] = d_slot
                    if not rec.layers_populated[l_idx]:
                        rec.layers_populated[l_idx] = True
                        rec.populated_count += 1
                    self._ddr_owner_rec[d_slot] = rec.rec_idx
                    self._ddr_owner_layer[d_slot] = l_idx
                    self._ddr_clock[d_slot] = self._clock
                    self._ddr_has_ssd[d_slot] = rec.ssd_slots[l_idx] >= 0

                # Async Clean-Evict right per layer so adjacent prefix blocks sit contiguous on SSD LBA
                # and DDR evictions stay zero-stall even under Full-Prefill exceeding small DDR capacity.
                self._schedule_async_clean_ssd_for_layer_locked(l_idx, keep_recs)
            else:
                assert self.ssd_store is not None
                stage_view, stage_ptr = self._ensure_stage("save", n)
                stage_view[:n, 0].copy_(k_flat, non_blocking=False)
                stage_view[:n, 1].copy_(v_flat, non_blocking=False)
                ssd_slots = self._allocate_ssd_extent_locked(n)
                items = [(ssd_slots[i], stage_ptr + i * self.layer_slice_bytes) for i in range(n)]
                self.ssd_store.write_batch(items, coalesce=True)
                for rec, ss in zip(keep_recs, ssd_slots):
                    rec.ssd_slots[l_idx] = int(ss)
                    if not rec.layers_populated[l_idx]:
                        rec.layers_populated[l_idx] = True
                        rec.populated_count += 1
                self.stats["ssd_write_bytes"] += n * self.layer_slice_bytes

            self.stats["slices_archived"] += n
            self.stats["d2h_bytes"] += n * self.layer_slice_bytes

    def has_ddr_slice(self, l_idx: int, block_key: str) -> bool:
        rec = self.records.get(block_key)
        return rec is not None and rec.ddr_slots[l_idx] >= 0

    def has_slice(self, l_idx: int, block_key: str) -> bool:
        rec = self.records.get(block_key)
        return rec is not None and (rec.ddr_slots[l_idx] >= 0 or rec.ssd_slots[l_idx] >= 0)

    def _promote_ssd_reads_to_ddr_locked(
        self,
        l_idx: int,
        ssd_rec_items: Sequence[Tuple[int, UnifiedBlockRecord]],
        stage_view: torch.Tensor,
    ) -> None:
        """Promote clean persistent SSD-fetched slices into Tier-1 DDR without dirty spills."""
        if self.ddr_max_slots <= 0 or not ssd_rec_items:
            return
        seen_keys: set[str] = set()
        cands: List[Tuple[int, UnifiedBlockRecord]] = []
        for pos, rec in ssd_rec_items:
            if (
                rec.block_hash not in seen_keys
                and rec.is_persistent
                and rec.ddr_slots[l_idx] < 0
                and rec.ssd_slots[l_idx] >= 0
            ):
                seen_keys.add(rec.block_hash)
                cands.append((pos, rec))
        if not cands:
            return

        free_now = len(self._free_ddr_slots)
        if len(cands) > free_now:
            occupied_idx = np.flatnonzero(self._ddr_owner_rec[: self.ddr_max_slots] >= 0)
            n_recs = len(self._rec_by_idx)
            r_arr = self._ddr_owner_rec[occupied_idx].astype(np.int64, copy=False)
            l_arr = self._ddr_owner_layer[occupied_idx].astype(np.int64, copy=False)
            c_arr = self._ddr_clock[occupied_idx].astype(np.int64, copy=False)

            if n_recs > 0 and occupied_idx.size > 0:
                rec_valid = np.fromiter((r is not None for r in self._rec_by_idx), dtype=np.bool_, count=n_recs)
                rec_in_flight = np.fromiter(
                    (0 if r is None else int(r.in_flight_refs) for r in self._rec_by_idx),
                    dtype=np.int32,
                    count=n_recs,
                )
                valid_idx = (r_arr >= 0) & (r_arr < n_recs)
                valid_rec = np.zeros_like(valid_idx)
                if bool(valid_idx.any()):
                    valid_rec[valid_idx] = rec_valid[r_arr[valid_idx]]
            else:
                rec_in_flight = np.zeros(0, dtype=np.int32)
                valid_rec = np.zeros(occupied_idx.shape[0], dtype=np.bool_)

            if occupied_idx.size > 0 and not bool(valid_rec.all()):
                for d_raw in occupied_idx[~valid_rec]:
                    d_slot = int(d_raw)
                    self._ddr_owner_rec[d_slot] = -1
                    self._ddr_owner_layer[d_slot] = -1
                    self._ddr_clock[d_slot] = 0
                    self._ddr_has_ssd[d_slot] = False
                    self._free_ddr_slots.append(d_slot)

            clean_mask = valid_rec & self._ddr_has_ssd[occupied_idx]
            if n_recs > 0 and bool(clean_mask.any()):
                cm_idx = np.flatnonzero(clean_mask)
                clean_mask[cm_idx] = rec_in_flight[r_arr[cm_idx]] == 0

            c_arr_s = occupied_idx[clean_mask]
            n_clean = int(c_arr_s.size)

            free_now = len(self._free_ddr_slots)
            max_prom = min(len(cands), free_now + n_clean, self.ddr_max_slots)
            if max_prom <= 0:
                return
            if max_prom > free_now:
                er = r_arr[clean_mask]
                el = l_arr[clean_mask]
                ec = c_arr[clean_mask]
                r_ranks = (ec & ((1 << 50) - 1)).astype(np.int64, copy=False)
                if self.eviction_policy == "ref_lru" and n_recs > 0:
                    rec_shared = np.fromiter(
                        (
                            False if r is None else bool(r.is_shared_prefix or r.ref_count >= 2)
                            for r in self._rec_by_idx
                        ),
                        dtype=np.bool_,
                        count=n_recs,
                    )
                    r_ranks = r_ranks | (rec_shared[er].astype(np.int64) << 56)
                r_ranks = r_ranks | ((el < self.dense_first_k).astype(np.int64) << 54)

                need_evict = max_prom - free_now
                amortized = min(2048, max(1, self.ddr_max_slots // 16))
                evict_n = min(n_clean, max(need_evict, amortized))
                part = np.argpartition(r_ranks, evict_n - 1)[:evict_n]
                v_pos = part[np.argsort(r_ranks[part])]
                for d_raw in c_arr_s[v_pos]:
                    d_slot = int(d_raw)
                    r_idx = int(self._ddr_owner_rec[d_slot])
                    lay = int(self._ddr_owner_layer[d_slot])
                    rec = self._rec_by_idx[r_idx]
                    if rec is not None:
                        h = rec.ssd_write_handles[lay]
                        if h is not None:
                            if not h.is_done():
                                h.wait()
                            rec.ssd_write_handles[lay] = None
                        rec.ddr_slots[lay] = -1
                        self._retire_record_if_empty_locked(rec)
                    self._ddr_owner_rec[d_slot] = -1
                    self._ddr_owner_layer[d_slot] = -1
                    self._ddr_clock[d_slot] = 0
                    self._ddr_has_ssd[d_slot] = False
                    self._free_ddr_slots.append(d_slot)
                    self.stats["clean_evict_drops"] += 1
                    self.stats["ddr_evictions"] += 1
            cands = cands[-max_prom:]

        d_slots = [self._free_ddr_slots.popleft() for _ in range(len(cands))]
        for (pos, rec), d_slot in zip(cands, d_slots):
            slab_idx = d_slot // self._slab_slots
            loc = d_slot % self._slab_slots
            _, slab_view, _ = self._ensure_slab(slab_idx)
            slab_view[loc].copy_(stage_view[pos])
            self._clock += 1
            rec.ddr_slots[l_idx] = d_slot
            self._ddr_owner_rec[d_slot] = rec.rec_idx
            self._ddr_owner_layer[d_slot] = l_idx
            self._ddr_clock[d_slot] = self._clock
            self._ddr_has_ssd[d_slot] = True
        self.stats["ssd_to_ddr_promotions"] += len(cands)

    def fetch_layer_to_gpu_slots(
        self,
        l_idx: int,
        block_keys: Sequence[str],
        dst_slots_gpu: torch.Tensor,
        hot_k_flat: torch.Tensor,
        hot_v_flat: torch.Tensor,
        gpu_stage_buf: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        for_prefetch: bool = False,
        record_event: Optional[torch.cuda.Event] = None,
    ) -> Tuple[int, int]:
        m = len(block_keys)
        if m == 0:
            return 0, 0
        stage_kind = "prefetch" if for_prefetch else "load"
        self._wait_stage_event(stage_kind)
        stage_view, stage_ptr = self._ensure_stage(stage_kind, m)
        ddr_items: List[Tuple[int, int]] = []
        ssd_items: List[Tuple[int, int]] = []
        ssd_rec_items: List[Tuple[int, UnifiedBlockRecord]] = []
        pending_writes: List[Tuple[UnifiedBlockRecord, int, AsyncIOHandle]] = []

        with self.lock:
            self._clock += 1
            clk = self._clock
            for pos, key in enumerate(block_keys):
                rec = self.records.get(key)
                if rec is None:
                    raise RuntimeError(f"Missing UnifiedBlockRecord key={key[:24]} for layer={l_idx}")
                rec.last_access_step = self.step
                d_slot = rec.ddr_slots[l_idx]
                if d_slot >= 0:
                    self._ddr_clock[d_slot] = clk
                    ddr_items.append((pos, d_slot))
                else:
                    s_slot = rec.ssd_slots[l_idx]
                    if s_slot < 0:
                        raise RuntimeError(f"Missing slice key={key[:24]} layer={l_idx} in both DDR & SSD")
                    h = rec.ssd_write_handles[l_idx]
                    if h is not None and not h.is_done():
                        pending_writes.append((rec, l_idx, h))
                    ssd_items.append((pos, s_slot))
                    ssd_rec_items.append((pos, rec))

            for rec, li, h in pending_writes:
                h.wait()
                rec.ssd_write_handles[li] = None

            if ddr_items:
                self._gather_ddr_to_staging_locked(ddr_items, stage_view)
            if ssd_items:
                assert self.ssd_store is not None
                read_req = [
                    (s_slot, stage_ptr + pos * self.layer_slice_bytes) for pos, s_slot in ssd_items
                ]
                self.ssd_store.read_batch(read_req, coalesce=True)
                if len(self._free_ddr_slots) > 0 or self.ddr_max_slots >= 16384:
                    self._promote_ssd_reads_to_ddr_locked(l_idx, ssd_rec_items, stage_view)

            self.stats["ddr_fetches"] += len(ddr_items)
            self.stats["ssd_fetches"] += len(ssd_items)
            self.stats["ssd_read_bytes"] += len(ssd_items) * self.layer_slice_bytes
            self.stats["h2d_bytes"] += m * self.layer_slice_bytes

        dst_buf = gpu_stage_buf[:m]

        def _h2d_scatter() -> None:
            dst_buf.copy_(stage_view[:m], non_blocking=True)
            active_stream = torch.cuda.current_stream()
            if stage_kind == "prefetch" and self._pf_stage_done_event is not None:
                self._pf_stage_done_event.record(active_stream)
                self._pf_stage_pending_sync = True
            elif stage_kind == "load" and self._load_stage_done_event is not None:
                self._load_stage_done_event.record(active_stream)
                self._load_stage_pending_sync = True
            hot_k_flat.index_copy_(0, dst_slots_gpu, dst_buf[:, 0, :].contiguous())
            hot_v_flat.index_copy_(0, dst_slots_gpu, dst_buf[:, 1, :].contiguous())
            if record_event is not None:
                record_event.record(active_stream)

        if stream is not None:
            with torch.cuda.stream(stream):
                _h2d_scatter()
        else:
            _h2d_scatter()
        return len(ddr_items), len(ssd_items)

    def fetch_layer_to_contiguous_gpu(
        self,
        l_idx: int,
        block_keys: Sequence[str],
        dst_kv_gpu: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> Tuple[int, int]:
        m = len(block_keys)
        if m == 0:
            return 0, 0
        self._wait_stage_event("load")
        stage_view, stage_ptr = self._ensure_stage("load", m)
        ddr_items: List[Tuple[int, int]] = []
        ssd_items: List[Tuple[int, int]] = []
        ssd_rec_items: List[Tuple[int, UnifiedBlockRecord]] = []
        pending_writes: List[Tuple[UnifiedBlockRecord, int, AsyncIOHandle]] = []

        with self.lock:
            self._clock += 1
            clk = self._clock
            for pos, key in enumerate(block_keys):
                rec = self.records.get(key)
                if rec is None:
                    raise RuntimeError(f"Missing UnifiedBlockRecord key={key[:24]} for layer={l_idx}")
                rec.last_access_step = self.step
                d_slot = rec.ddr_slots[l_idx]
                if d_slot >= 0:
                    self._ddr_clock[d_slot] = clk
                    ddr_items.append((pos, d_slot))
                else:
                    s_slot = rec.ssd_slots[l_idx]
                    if s_slot < 0:
                        raise RuntimeError(f"Missing slice key={key[:24]} layer={l_idx} in both DDR & SSD")
                    h = rec.ssd_write_handles[l_idx]
                    if h is not None and not h.is_done():
                        pending_writes.append((rec, l_idx, h))
                    ssd_items.append((pos, s_slot))
                    ssd_rec_items.append((pos, rec))

            for rec, li, h in pending_writes:
                h.wait()
                rec.ssd_write_handles[li] = None

            if ddr_items:
                self._gather_ddr_to_staging_locked(ddr_items, stage_view)
            if ssd_items:
                assert self.ssd_store is not None
                read_req = [
                    (s_slot, stage_ptr + pos * self.layer_slice_bytes) for pos, s_slot in ssd_items
                ]
                self.ssd_store.read_batch(read_req, coalesce=True)
                self._promote_ssd_reads_to_ddr_locked(l_idx, ssd_rec_items, stage_view)

            self.stats["ddr_fetches"] += len(ddr_items)
            self.stats["ssd_fetches"] += len(ssd_items)
            self.stats["ssd_read_bytes"] += len(ssd_items) * self.layer_slice_bytes
            self.stats["h2d_bytes"] += m * self.layer_slice_bytes

        if stream is not None:
            with torch.cuda.stream(stream):
                dst_kv_gpu[:m].copy_(stage_view[:m], non_blocking=True)
            stream.synchronize()
        else:
            dst_kv_gpu[:m].copy_(stage_view[:m], non_blocking=False)
        return len(ddr_items), len(ssd_items)

    def evict_all_ddr_to_ssd(self) -> int:
        """Flush all pending async writes and evict all DDR slices to SSD (test helper)."""
        with self.lock:
            count = 0
            for rec in list(self.records.values()):
                for l_idx in range(self.num_layers):
                    h = rec.ssd_write_handles[l_idx]
                    if h is not None:
                        h.wait()
                        rec.ssd_write_handles[l_idx] = None
                    d_slot = rec.ddr_slots[l_idx]
                    if d_slot >= 0:
                        if rec.ssd_slots[l_idx] < 0 and self.ssd_store is not None:
                            ss = self._allocate_ssd_extent_locked(1)[0]
                            self.ssd_store.write_batch([(ss, self.ddr_ptr(d_slot))], coalesce=False)
                            rec.ssd_slots[l_idx] = ss
                            self.stats["ssd_write_bytes"] += self.layer_slice_bytes
                        rec.ddr_slots[l_idx] = -1
                        self._ddr_owner_rec[d_slot] = -1
                        self._ddr_owner_layer[d_slot] = -1
                        self._ddr_clock[d_slot] = 0
                        self._ddr_has_ssd[d_slot] = False
                        self._free_ddr_slots.append(d_slot)
                        self.stats["ddr_evictions"] += 1
                        count += 1
                        self._retire_record_if_empty_locked(rec)
            self.write_stats_snapshot(force=True)
            return count

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            ddr_used = self.ddr_max_slots - len(self._free_ddr_slots)
            ssd_snap = self.ssd_store.get_stats() if self.ssd_store is not None else None
            persistent_recs = sum(1 for r in self.records.values() if r.is_persistent)
            shared_recs = sum(1 for r in self.records.values() if r.is_shared_prefix)
            snap: Dict[str, Any] = {
                **self.stats,
                "num_tracked_records": len(self.records),
                "persistent_records": persistent_recs,
                "shared_prefix_records": shared_recs,
                "ddr_used_slots": ddr_used,
                "ddr_max_slots": self.ddr_max_slots,
                "ddr_used_gib": round(ddr_used * self.layer_slice_bytes / (1024 ** 3), 4),
                "allocated_slabs": sum(1 for s in self._slabs if s is not None),
                "ssd_used_slots": int(ssd_snap["used_slots"]) if ssd_snap is not None else 0,
                "ssd_max_slots": self.ssd_max_slots,
                "ssd_write_gib": round(self.stats["ssd_write_bytes"] / (1024 ** 3), 4),
                "ssd_read_gib": round(self.stats["ssd_read_bytes"] / (1024 ** 3), 4),
                "d2h_gib": round(self.stats["d2h_bytes"] / (1024 ** 3), 4),
                "h2d_gib": round(self.stats["h2d_bytes"] / (1024 ** 3), 4),
                "eviction_policy": self.eviction_policy,
            }
            if ssd_snap is not None:
                snap["ssd_store"] = ssd_snap
        if self._planner is not None:
            snap["planner"] = self._planner.get_stats(include_hub=False)
        return snap

    def write_stats_snapshot(self, force: bool = False) -> None:
        if self.stats_out_path is None:
            return
        try:
            self.stats_out_path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(self.get_stats(), indent=2) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=".p4_stats_", suffix=".json", dir=str(self.stats_out_path.parent)
            )
            try:
                os.write(fd, data.encode("utf-8"))
            finally:
                os.close(fd)
            os.replace(tmp_name, self.stats_out_path)
        except OSError:
            pass

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            for rec in self.records.values():
                for l_idx in range(self.num_layers):
                    h = rec.ssd_write_handles[l_idx]
                    if h is not None:
                        try:
                            h.wait()
                        except Exception:
                            pass
                        rec.ssd_write_handles[l_idx] = None
            if self.ssd_store is not None:
                self.ssd_store.close()
            self._slabs = []
            self.write_stats_snapshot(force=True)


def get_or_create_unified_hub(vllm_config: "VllmConfig") -> UnifiedTieredSparseHub:
    """Resolve singleton `UnifiedTieredSparseHub` shared by Scheduler, Worker, and Planner."""
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    mc = vllm_config.model_config
    cc = vllm_config.cache_config
    pc = vllm_config.parallel_config
    cfg = parse_p4_env_config()

    num_layers = int(mc.get_num_layers(pc))
    num_kv_heads = int(mc.get_num_kv_heads(pc))
    head_size = int(mc.get_head_size())
    block_size = int(cc.block_size)
    dtype = mc.dtype
    elem_bytes = int(torch.tensor([], dtype=dtype).element_size())
    layer_slice_bytes = 2 * num_kv_heads * block_size * head_size * elem_bytes

    extra = dict(getattr(ktc, "kv_connector_extra_config", {}) or {}) if ktc is not None else {}
    hub_key = str(
        extra.get("hub_id")
        or (getattr(ktc, "engine_id", None) if ktc is not None else None)
        or "p4_unified"
    )
    ddr_max_slots = (
        int(extra["ddr_max_slots"])
        if "ddr_max_slots" in extra
        else int(extra["ddr_max_blocks"]) * num_layers
        if "ddr_max_blocks" in extra
        else cfg["ddr_max_slots"]
    )
    ssd_max_slots = (
        int(extra["ssd_max_slots"])
        if "ssd_max_slots" in extra
        else int(extra["ssd_max_blocks"]) * num_layers
        if "ssd_max_blocks" in extra
        else cfg["ssd_max_slots"]
    )

    with _HUB_LOCK:
        hub = _UNIFIED_HUB_REGISTRY.get(hub_key)
        if hub is None or hub._closed:
            hub = UnifiedTieredSparseHub(
                hub_key=hub_key,
                num_layers=num_layers,
                dense_first_k=int(extra.get("dense_first_k", cfg["dense_first_k"])),
                layer_slice_bytes=layer_slice_bytes,
                dtype=dtype,
                num_kv_heads=num_kv_heads,
                head_dim=head_size,
                block_size=block_size,
                ddr_max_slots=ddr_max_slots,
                ssd_max_slots=ssd_max_slots,
                ssd_cache_dir=str(extra.get("ssd_cache_dir", cfg["ssd_cache_dir"])),
                ssd_queue_depth=int(extra.get("ssd_queue_depth", cfg["ssd_queue_depth"])),
                ssd_max_coalesce_bytes=int(extra.get("ssd_max_coalesce_bytes", 4 * 1024 * 1024)),
                ssd_io_mode=str(extra.get("ssd_io_mode", cfg["ssd_io_mode"])),
                eviction_policy=str(extra.get("eviction_policy", cfg["eviction_policy"])),
                async_clean_ssd=bool(extra.get("async_clean_ssd", cfg["async_clean_ssd"])),
                slab_bytes=int(extra.get("slab_bytes", cfg["slab_bytes"])),
                max_batch_blocks=int(extra.get("max_batch_blocks", 576)),
                stats_out_path=extra.get("stats_out_path", cfg["stats_out_path"]),
                cleanup_ssd_on_close=bool(extra.get("cleanup_ssd_on_close", True)),
            )
            _UNIFIED_HUB_REGISTRY[hub_key] = hub
        return hub


def clear_unified_hubs() -> None:
    """Close and clear all registered unified Stage P4 hubs."""
    with _HUB_LOCK:
        for hub in _UNIFIED_HUB_REGISTRY.values():
            hub.close()
        _UNIFIED_HUB_REGISTRY.clear()


@dataclass
class HygonUnifiedConnectorMetadata(KVConnectorMetadata):
    """Per-step scheduler plan connecting prefix-cache matching with unified P4 sparse runtime."""

    load_blocks: List[Tuple[str, int]] = field(default_factory=list)  # (b_hash, dst_vblk)
    bind_blocks: List[Tuple[int, str]] = field(default_factory=list)  # (v_blk, b_hash)
    unbind_blocks: List[int] = field(default_factory=list)
    save_blocks: List[Tuple[str, int, bool]] = field(default_factory=list)  # (b_hash, src_vblk, is_shared)
    req_sealed_hashes: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return (
            not self.load_blocks
            and not self.bind_blocks
            and not self.unbind_blocks
            and not self.save_blocks
            and not self.req_sealed_hashes
        )


class UnifiedPrefixSparsePlanner:
    """Unified Hybrid-2 sparse planner backed by `UnifiedTieredSparseHub`."""

    def __init__(
        self,
        *,
        hub: UnifiedTieredSparseHub,
        num_layers: int = 36,
        dense_first_k: int = 2,
        max_virtual_blocks: int = 4096,
        hot_pool_slots: int = 24000,
        block_size: int = 64,
        sub_block_size: int = 16,
        num_kv_heads: int = 8,
        num_q_heads: int = 32,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device,
        k_budget: int = 80,
        sparse_prefix_prefill_k: int = 0,
        sink_blocks: int = 2,
        recent_blocks: int = 16,
        tail_warmup_tokens: int = 64,
        decode_select_stride: int = 1,
        enable_lookahead_prefetch: bool = True,
        max_num_reqs: int = 32,
        max_prefill_blocks: int = 576,
        min_ck_qlen: int = 128,
        pa_zero_maxk_threshold: int = 8192,
    ) -> None:
        self.hub = hub
        self.num_layers = int(num_layers)
        self.dense_first_k = int(dense_first_k)
        self.num_sparse_layers = self.num_layers - self.dense_first_k
        self.max_virtual_blocks = int(max_virtual_blocks)
        self.hot_pool_slots = int(hot_pool_slots)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads = int(num_q_heads)
        self.num_queries_per_kv = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device

        self.k_budget = int(k_budget)
        self.sparse_prefix_prefill_k = int(sparse_prefix_prefill_k)
        self.sink_blocks = int(sink_blocks)
        self.recent_blocks = int(recent_blocks)
        self.tail_warmup_tokens = int(tail_warmup_tokens)
        self.decode_select_stride = max(1, int(decode_select_stride))
        self.enable_lookahead_prefetch = bool(enable_lookahead_prefetch)
        self.min_ck_qlen = int(min_ck_qlen)
        self.pa_zero_maxk_threshold = int(pa_zero_maxk_threshold)

        self.elem_bytes = int(torch.tensor([], dtype=dtype).element_size())
        self.layer_slice_bytes = 2 * self.num_kv_heads * self.block_size * self.head_dim * self.elem_bytes
        self.half_elems = self.layer_slice_bytes // (2 * self.elem_bytes)

        self.summary_index = SubBlockSummaryIndex(
            num_sparse_layers=self.num_sparse_layers,
            max_virtual_blocks=self.max_virtual_blocks,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            device=self.device,
            block_size=self.block_size,
            sub_block_size=sub_block_size,
        )

        # Virtual block <-> storage key binding table (prevents crosstalk across BlockPool recycling)
        self._vblk_hash: List[Optional[str]] = [None] * self.max_virtual_blocks
        self._req_block_hashes: Dict[str, List[str]] = {}
        self._ephem_counter: int = 0

        self.v2p = torch.full(
            (self.num_sparse_layers, self.max_virtual_blocks),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.vblk_gen = torch.zeros((self.max_virtual_blocks,), dtype=torch.int32, device=self.device)
        self.slot_last_used = torch.zeros((self.hot_pool_slots,), dtype=torch.int64, device=self.device)
        self.slot_pin_epoch = torch.full((self.hot_pool_slots,), -1, dtype=torch.int64, device=self.device)
        self.slot_owner_layer = torch.full((self.hot_pool_slots,), -1, dtype=torch.int32, device=self.device)
        self.slot_owner_vblk = torch.full((self.hot_pool_slots,), -1, dtype=torch.int32, device=self.device)
        self._tick: int = 1
        self._layer_epoch: int = 0

        self._vblk_refcount = np.zeros((self.max_virtual_blocks,), dtype=np.int32)
        self._req_registered_vblks: Dict[str, List[int]] = {}
        self._req_prompt_len: Dict[str, int] = {}
        self._req_initial_matched_blocks: Dict[str, int] = {}
        self._req_is_step1: set[Tuple[str, int]] = set()
        self._req_step1_counted: set[str] = set()
        self._req_decode_steps: Dict[str, int] = {}
        self._req_cached_sel: Dict[str, List[Optional[torch.Tensor]]] = {}
        self._req_last_sel: Dict[str, List[Optional[torch.Tensor]]] = {}
        self._req_cached_n_sealed: Dict[str, int] = {}
        self._req_cached_v2p_gen: Dict[str, List[int]] = {}
        self._req_prefill_prefix_sel: Dict[str, List[Optional[torch.Tensor]]] = {}
        self._req_prefill_tail_q: Dict[str, List[Optional[torch.Tensor]]] = {}
        self._v2p_invalidate_gen: int = 0
        self._allocated_tail_vblks: List[set[int]] = [set() for _ in range(self.num_sparse_layers)]

        self._scratch_cap = 0
        self._scratch_k: Optional[torch.Tensor] = None
        self._scratch_v: Optional[torch.Tensor] = None
        self._ensure_scratch(max(64, int(max_prefill_blocks)))

        self._gpu_load_cap = 0
        self._gpu_load_buf: Optional[torch.Tensor] = None
        self._ensure_gpu_load_buf(max(256, max_num_reqs * max(1, k_budget)))

        self._gpu_pf_cap = 0
        self._gpu_pf_buf: Optional[torch.Tensor] = None
        self._ensure_gpu_pf_buf(max(256, max_num_reqs * max(1, k_budget)))

        self._max_reqs_cap = max(8, int(max_num_reqs))
        self._bt_cols = max(2, int(k_budget) + 2)
        self._dec_bt_flat = torch.zeros(
            (self._max_reqs_cap * self._bt_cols,), dtype=torch.int32, device=self.device
        )
        self._dec_seq_gpu = torch.zeros((self._max_reqs_cap,), dtype=torch.int32, device=self.device)
        self._dec_slot_map_gpu = torch.zeros((self._max_reqs_cap,), dtype=torch.int64, device=self.device)
        self._cand_ts_buf = torch.empty((self.hot_pool_slots,), dtype=torch.int64, device=self.device)
        self._dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=self.device)

        self._prefetch_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._prefetch_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self.device.type == "cuda" else None
        )
        self._prefetch_target_layer: int = -1
        self._prefetched_by_layer: List[set[int]] = [set() for _ in range(self.num_sparse_layers)]
        self._hot_kv_ref: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._last_snap_ts: float = 0.0

        self.stats: Dict[str, Any] = {
            "step1_queries": 0,
            "step1_block_accesses": 0,
            "step1_hbm_hits": 0,
            "step1_hbm_misses": 0,
            "steady_block_accesses": 0,
            "steady_hbm_hits": 0,
            "steady_hbm_misses": 0,
            "lookahead_prefetched_blocks": 0,
            "lookahead_hit_blocks": 0,
            "lookahead_false_positives": 0,
            "decode_h2d_bytes": 0,
            "decode_d2h_bytes": 0,
            "prefill_archive_d2h_bytes": 0,
            "prefill_gather_h2d_bytes": 0,
            "sparse_prefix_skipped_blocks": 0,
            "tail_warmup_blocks": 0,
            "tail_warmup_reqs": 0,
            "hbm_evictions": 0,
            "gen_releases": 0,
            "vblk_rebinds": 0,
            "vblk_unbinds": 0,
            "peak_active_requests": 0,
            "decode_calls": 0,
            "decode_stride_reused_calls": 0,
            "decode_zero_sync_calls": 0,
            "prefill_calls": 0,
        }
        self.hub.bind_planner(self)

    def bind_hot_kv_cache(self, hot_kv: Tuple[torch.Tensor, torch.Tensor]) -> None:
        self._hot_kv_ref = hot_kv

    def _ensure_scratch(self, needed_blocks: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._scratch_k is None or self._scratch_v is None or needed_blocks > self._scratch_cap:
            cap = max(int(needed_blocks), 64)
            self._scratch_k = torch.zeros(
                (cap, self.num_kv_heads, self.block_size, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            self._scratch_v = torch.zeros(
                (cap, self.num_kv_heads, self.head_dim, self.block_size),
                dtype=self.dtype,
                device=self.device,
            )
            self._scratch_cap = cap
        assert self._scratch_k is not None and self._scratch_v is not None
        return self._scratch_k, self._scratch_v

    def _ensure_gpu_load_buf(self, needed: int) -> torch.Tensor:
        if self._gpu_load_buf is None or needed > self._gpu_load_cap:
            cap = max(int(needed), 256)
            self._gpu_load_buf = torch.empty((cap, 2, self.half_elems), dtype=self.dtype, device=self.device)
            self._gpu_load_cap = cap
        assert self._gpu_load_buf is not None
        return self._gpu_load_buf

    def _ensure_gpu_pf_buf(self, needed: int) -> torch.Tensor:
        if self._gpu_pf_buf is None or needed > self._gpu_pf_cap:
            cap = max(int(needed), 256)
            self._gpu_pf_buf = torch.empty((cap, 2, self.half_elems), dtype=self.dtype, device=self.device)
            self._gpu_pf_cap = cap
        assert self._gpu_pf_buf is not None
        return self._gpu_pf_buf

    def _ensure_decode_gpu_tables(self, batch_size: int, min_cols: int = 0) -> None:
        needed_elems = max(1, int(batch_size)) * max(1, int(min_cols), self._bt_cols)
        if batch_size <= self._max_reqs_cap and needed_elems <= int(self._dec_bt_flat.numel()):
            return
        new_cap = max(batch_size, self._max_reqs_cap)
        if batch_size > self._max_reqs_cap:
            new_cap = max(batch_size, self._max_reqs_cap * 2)
        new_cols = max(int(min_cols), self._bt_cols)
        new_elems = max(needed_elems, new_cap * new_cols)
        if new_elems > int(self._dec_bt_flat.numel()):
            self._dec_bt_flat = torch.zeros((new_elems,), dtype=torch.int32, device=self.device)
        if new_cap != self._max_reqs_cap:
            self._dec_seq_gpu = torch.zeros((new_cap,), dtype=torch.int32, device=self.device)
            self._dec_slot_map_gpu = torch.zeros((new_cap,), dtype=torch.int64, device=self.device)
        self._max_reqs_cap = new_cap
        self._bt_cols = new_cols

    def _select_sparse_prefix_blocks(
        self,
        s_idx: int,
        q_req: torch.Tensor,
        prefix_vblks_dev: torch.Tensor,
        num_sealed: int,
        k_budget: int,
    ) -> torch.Tensor:
        """Select prefix blocks splitting dynamic budget between final token and z-normalized query window."""
        if num_sealed <= 0:
            return prefix_vblks_dev[:0]
        sealed_vblks = prefix_vblks_dev[:num_sealed]
        if num_sealed <= k_budget or q_req.shape[0] <= 1:
            return self.summary_index.select_blocks_for_query(
                s_idx,
                q_req[-1],
                sealed_vblks,
                num_sealed=num_sealed,
                k_budget=k_budget,
                sink_blocks=self.sink_blocks,
                recent_blocks=self.recent_blocks,
            )

        mand_mask = self.summary_index._mandatory_mask(
            num_sealed,
            sink_blocks=self.sink_blocks,
            recent_blocks=self.recent_blocks,
            k_budget=k_budget,
            device=sealed_vblks.device,
        )
        n_mand = int(mand_mask.sum().item())
        k_pick = min(int(k_budget) - n_mand, num_sealed - n_mand)
        if k_pick <= 0:
            return sealed_vblks[mand_mask]

        q_win = q_req[-min(int(q_req.shape[0]), 64) :]
        scores = self.summary_index.score_queries(s_idx, q_win, sealed_vblks)  # [W, M]
        chosen_mask = mand_mask.clone()

        k_last = k_pick // 2
        if k_last > 0:
            last_scores = scores[-1].masked_fill(chosen_mask, -float("inf"))
            _, top_last = torch.topk(last_scores, k=k_last, largest=True)
            chosen_mask[top_last] = True

        k_rem = k_pick - k_last
        if k_rem > 0:
            non_mand = scores[:, ~mand_mask]
            mu = non_mand.mean(dim=1, keepdim=True)
            sigma = non_mand.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-5)
            z_max = ((scores - mu) / sigma).amax(dim=0)
            z_max = z_max.masked_fill(chosen_mask, -float("inf"))
            _, top_rem = torch.topk(z_max, k=k_rem, largest=True)
            chosen_mask[top_rem] = True

        return sealed_vblks[chosen_mask]

    def _sync_pending_prefetch(self) -> None:
        if self._prefetch_target_layer >= 0:
            if self._prefetch_event is not None and self.device.type == "cuda":
                torch.cuda.current_stream().wait_event(self._prefetch_event)
            self._prefetch_target_layer = -1

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _clear_vblk_hot_slots(self, vblks: Sequence[int]) -> None:
        if not vblks:
            return
        vb_dev = torch.tensor(vblks, dtype=torch.long, device=self.device)
        phys_sub = self.v2p[:, vb_dev]
        freed_phys = phys_sub[phys_sub >= 0].long()
        if freed_phys.numel() > 0:
            self.slot_last_used[freed_phys] = 0
            self.slot_pin_epoch[freed_phys] = -1
            self.slot_owner_layer[freed_phys] = -1
            self.slot_owner_vblk[freed_phys] = -1
        self.v2p[:, vb_dev] = -1
        self._v2p_invalidate_gen += 1
        self.vblk_gen[vb_dev] += 1
        self.summary_index.invalidate_blocks(vb_dev)
        for s_i in range(self.num_sparse_layers):
            self._allocated_tail_vblks[s_i].difference_update(vblks)
        for pf_set in self._prefetched_by_layer:
            if pf_set:
                pf_set.difference_update(vblks)

    def unbind_virtual_blocks(self, vblks: Sequence[int]) -> None:
        """Clear stale P_hot / summary bindings on newly allocated unmatched virtual blocks."""
        to_clear = [
            int(v)
            for v in vblks
            if 0 <= int(v) < self.max_virtual_blocks and self._vblk_hash[int(v)] is not None
        ]
        if not to_clear:
            # Still clear any orphaned unsealed hot slots if present
            any_v = [int(v) for v in vblks if 0 <= int(v) < self.max_virtual_blocks]
            if any_v:
                vb_dev = torch.tensor(any_v, dtype=torch.long, device=self.device)
                if bool((self.v2p[:, vb_dev] >= 0).any().item()):
                    self._clear_vblk_hot_slots(any_v)
            return
        self._sync_pending_prefetch()
        self._clear_vblk_hot_slots(to_clear)
        for v in to_clear:
            self._vblk_hash[v] = None
        self.stats["vblk_unbinds"] += len(to_clear)

    def rebind_virtual_blocks(self, pairs: Sequence[Tuple[int, str]]) -> None:
        """Bind `(v_blk, b_hash)` with O(1) fast reuse when unchanged, or batched summary upload."""
        if not pairs:
            return
        to_rebind: List[Tuple[int, str, UnifiedBlockRecord]] = []
        for v_raw, b_hash in pairs:
            v_blk = int(v_raw)
            if v_blk < 0 or v_blk >= self.max_virtual_blocks:
                continue
            if self._vblk_hash[v_blk] == b_hash:
                continue
            rec = self.hub.records.get(b_hash)
            if rec is None:
                continue
            to_rebind.append((v_blk, b_hash, rec))

        if not to_rebind:
            return

        self._sync_pending_prefetch()
        rebind_vblks = [v for v, _, _ in to_rebind]
        self._clear_vblk_hot_slots(rebind_vblks)
        for v_blk, b_hash, _ in to_rebind:
            self._vblk_hash[v_blk] = b_hash
        self.stats["vblk_rebinds"] += len(to_rebind)

        # Batched H2D upload of cached 4x16 INT8 sub-block summaries from host RAM
        with_sum = [(v, rec) for v, _, rec in to_rebind if rec.sum_valid is not None]
        if not with_sum:
            return

        idx_t = torch.tensor([v for v, _ in with_sum], dtype=torch.long, device=self.device)
        k_min_q = torch.from_numpy(np.stack([rec.k_min_q for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)
        k_max_q = torch.from_numpy(np.stack([rec.k_max_q for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)
        k_min_s = torch.from_numpy(np.stack([rec.k_min_scale for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)
        k_min_o = torch.from_numpy(np.stack([rec.k_min_offset for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)
        k_max_s = torch.from_numpy(np.stack([rec.k_max_scale for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)
        k_max_o = torch.from_numpy(np.stack([rec.k_max_offset for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)
        s_valid = torch.from_numpy(np.stack([rec.sum_valid for _, rec in with_sum], axis=0)).to(self.device).transpose(0, 1)

        self.summary_index.k_min_q[:, idx_t] = k_min_q
        self.summary_index.k_max_q[:, idx_t] = k_max_q
        self.summary_index.k_min_scale[:, idx_t] = k_min_s
        self.summary_index.k_min_offset[:, idx_t] = k_min_o
        self.summary_index.k_max_scale[:, idx_t] = k_max_s
        self.summary_index.k_max_offset[:, idx_t] = k_max_o
        self.summary_index.valid_mask[:, idx_t] = s_valid

    def apply_step_connector_meta(self, meta: HygonUnifiedConnectorMetadata) -> None:
        """Synchronize block bindings and request hashes at the start of a step before Layer 0."""
        if meta.unbind_blocks:
            self.unbind_virtual_blocks(meta.unbind_blocks)
        bind_pairs: List[Tuple[int, str]] = list(meta.bind_blocks)
        for b_hash, dst_vblk in meta.load_blocks:
            bind_pairs.append((int(dst_vblk), b_hash))
        if bind_pairs:
            self.rebind_virtual_blocks(bind_pairs)
        for b_hash, src_vblk, _ in meta.save_blocks:
            v_i = int(src_vblk)
            if 0 <= v_i < self.max_virtual_blocks:
                self._vblk_hash[v_i] = b_hash
        for req_id, hashes in meta.req_sealed_hashes.items():
            self._req_block_hashes[req_id] = list(hashes)

    def _resolve_block_key(self, req_id: str, block_pos: Optional[int], v_blk: int) -> str:
        if 0 <= v_blk < self.max_virtual_blocks and self._vblk_hash[v_blk] is not None:
            return str(self._vblk_hash[v_blk])
        if block_pos is not None:
            hashes = self._req_block_hashes.get(req_id)
            if hashes is not None and 0 <= block_pos < len(hashes):
                h = hashes[block_pos]
                self._vblk_hash[v_blk] = h
                return h
        self._ephem_counter += 1
        key = f"__ephem_{req_id}_{v_blk}_{self._ephem_counter}"
        self._vblk_hash[v_blk] = key
        return key

    def _save_summary_layer_to_hub(
        self,
        s_idx: int,
        vblks_dev: torch.Tensor,
        keys: Sequence[str],
    ) -> None:
        m = int(vblks_dev.numel())
        if m == 0:
            return
        idx = vblks_dev.to(device=self.device, dtype=torch.long)
        q_pair_np = torch.stack(
            (self.summary_index.k_min_q[s_idx, idx], self.summary_index.k_max_q[s_idx, idx]),
            dim=0,
        ).cpu().numpy()
        so_quad_np = torch.stack(
            (
                self.summary_index.k_min_scale[s_idx, idx],
                self.summary_index.k_min_offset[s_idx, idx],
                self.summary_index.k_max_scale[s_idx, idx],
                self.summary_index.k_max_offset[s_idx, idx],
            ),
            dim=0,
        ).cpu().numpy()
        k_min_q_np, k_max_q_np = q_pair_np[0], q_pair_np[1]
        k_min_s_np, k_min_o_np, k_max_s_np, k_max_o_np = (
            so_quad_np[0],
            so_quad_np[1],
            so_quad_np[2],
            so_quad_np[3],
        )

        with self.hub.lock:
            for i, key in enumerate(keys):
                if not is_persistent_hash_key(key):
                    continue
                rec = self.hub.get_or_create_record_locked(key, is_persistent=True)
                rec.ensure_summary_arrays(
                    self.summary_index.num_sub_blocks, self.num_kv_heads, self.head_dim
                )
                assert rec.sum_valid is not None
                assert rec.k_min_q is not None and rec.k_max_q is not None
                assert rec.k_min_scale is not None and rec.k_min_offset is not None
                assert rec.k_max_scale is not None and rec.k_max_offset is not None
                rec.k_min_q[s_idx] = k_min_q_np[i]
                rec.k_max_q[s_idx] = k_max_q_np[i]
                rec.k_min_scale[s_idx] = k_min_s_np[i]
                rec.k_min_offset[s_idx] = k_min_o_np[i]
                rec.k_max_scale[s_idx] = k_max_s_np[i]
                rec.k_max_offset[s_idx] = k_max_o_np[i]
                rec.sum_valid[s_idx] = True

    def allocate_hot_slots(
        self,
        s_idx: int,
        target_vblks: torch.Tensor,
        *,
        is_tail: bool = False,
        pin_epoch: int = -1,
        min_keep_epoch: int = 0,
    ) -> torch.Tensor:
        n = int(target_vblks.numel())
        if n == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        if n > self.hot_pool_slots:
            raise RuntimeError(f"Requested {n} hot slots > hot_pool_slots={self.hot_pool_slots}")

        eligible = (self.slot_last_used < _ACTIVE_TAIL_TS) & (self.slot_pin_epoch < min_keep_epoch)
        self._cand_ts_buf.copy_(self.slot_last_used)
        self._cand_ts_buf.masked_fill_(~eligible, _ACTIVE_TAIL_TS + 1)
        top_vals, victim_slots = torch.topk(self._cand_ts_buf, k=n, largest=False)
        if int(top_vals.max().item()) >= _ACTIVE_TAIL_TS:
            eligible = self.slot_last_used < _ACTIVE_TAIL_TS
            self._cand_ts_buf.copy_(self.slot_last_used)
            self._cand_ts_buf.masked_fill_(~eligible, _ACTIVE_TAIL_TS + 1)
            top_vals, victim_slots = torch.topk(self._cand_ts_buf, k=n, largest=False)
            if int(top_vals.max().item()) >= _ACTIVE_TAIL_TS:
                n_avail = int(eligible.sum().item())
                raise RuntimeError(
                    f"Only {n_avail} non-tail hot slots available for {n} allocations (P_hot={self.hot_pool_slots})"
                )

        old_l = self.slot_owner_layer[victim_slots]
        old_v = self.slot_owner_vblk[victim_slots]
        occ = old_l >= 0
        n_occ = int(occ.sum().item())
        if n_occ > 0:
            self.v2p[old_l[occ].long(), old_v[occ].long()] = -1
            self._v2p_invalidate_gen += 1
            self.stats["hbm_evictions"] += n_occ

        vb_i32 = target_vblks.to(device=self.device, dtype=torch.int32)
        vb_i64 = vb_i32.long()
        ts = _ACTIVE_TAIL_TS if is_tail else self._next_tick()
        self.v2p[s_idx, vb_i64] = victim_slots.to(torch.int32)
        self.slot_owner_layer[victim_slots] = int(s_idx)
        self.slot_owner_vblk[victim_slots] = vb_i32
        self.slot_last_used[victim_slots] = ts
        self.slot_pin_epoch[victim_slots] = int(pin_epoch)
        return victim_slots

    def sync_request_vblks(self, req_id: str, cur_vblks: Sequence[int]) -> None:
        prev = self._req_registered_vblks.get(req_id)
        if prev is None:
            new_list = [int(b) for b in cur_vblks]
            for b in new_list:
                self._vblk_refcount[b] += 1
            self._req_registered_vblks[req_id] = new_list
            return

        if len(cur_vblks) > len(prev) and cur_vblks[: len(prev)] == prev:
            for b in cur_vblks[len(prev) :]:
                bi = int(b)
                self._vblk_refcount[bi] += 1
                prev.append(bi)
            return

        old_set = list(prev)
        new_list = [int(b) for b in cur_vblks]
        for b in new_list:
            self._vblk_refcount[b] += 1
        self._req_registered_vblks[req_id] = new_list
        to_free: List[int] = []
        for b in old_set:
            self._vblk_refcount[b] = max(0, self._vblk_refcount[b] - 1)
            if self._vblk_refcount[b] == 0:
                to_free.append(b)
        if to_free:
            self._reclaim_zero_ref_blocks(to_free)

    def sync_request_vblks_np(self, req_id: str, row_np: np.ndarray, n_total: int) -> None:
        prev = self._req_registered_vblks.get(req_id)
        if prev is not None:
            prev_len = len(prev)
            if n_total == prev_len and (
                n_total == 0 or (prev[-1] == int(row_np[n_total - 1]) and prev[0] == int(row_np[0]))
            ):
                return
            if n_total == prev_len + 1 and (
                prev_len == 0 or (prev[-1] == int(row_np[n_total - 2]) and prev[0] == int(row_np[0]))
            ):
                bi = int(row_np[n_total - 1])
                self._vblk_refcount[bi] += 1
                prev.append(bi)
                return
        self.sync_request_vblks(req_id, row_np[:n_total].tolist())

    def _reclaim_zero_ref_blocks(self, zero_vblks: Sequence[int]) -> int:
        if not zero_vblks:
            return 0
        self._sync_pending_prefetch()
        uniq = sorted(set(int(b) for b in zero_vblks if 0 <= int(b) < self.max_virtual_blocks))
        if not uniq:
            return 0

        ephem_vblks: List[int] = []
        pers_vblks: List[int] = []
        for vb in uniq:
            key = self._vblk_hash[vb]
            if is_persistent_hash_key(key):
                pers_vblks.append(vb)
            else:
                ephem_vblks.append(vb)
                if key is not None:
                    self.hub.delete_ephemeral_record(key)
                self._vblk_hash[vb] = None

        # Always clear active tail timestamps and pin epochs so hot_pool_tail_slots returns to 0
        # while keeping persistent sealed blocks warm & reusable in P_hot until BlockPool recycles them.
        if pers_vblks:
            p_dev = torch.tensor(pers_vblks, dtype=torch.long, device=self.device)
            phys_sub = self.v2p[:, p_dev]
            valid_mask = phys_sub >= 0
            if bool(valid_mask.any().item()):
                phys_flat = phys_sub[valid_mask].long()
                tail_mask = self.slot_last_used[phys_flat] >= _ACTIVE_TAIL_TS
                if bool(tail_mask.any().item()):
                    tail_phys = phys_flat[tail_mask]
                    lay_idx, v_pos = torch.nonzero(valid_mask, as_tuple=True)
                    tail_lays = lay_idx[tail_mask]
                    tail_v = p_dev[v_pos[tail_mask]]
                    self.v2p[tail_lays, tail_v] = -1
                    self._v2p_invalidate_gen += 1
                    self.slot_last_used[tail_phys] = 0
                    self.slot_owner_layer[tail_phys] = -1
                    self.slot_owner_vblk[tail_phys] = -1
                self.slot_pin_epoch[phys_flat] = -1
                for s_i in range(self.num_sparse_layers):
                    self._allocated_tail_vblks[s_i].difference_update(pers_vblks)
                for pf_set in self._prefetched_by_layer:
                    if pf_set:
                        pf_set.difference_update(pers_vblks)

        if ephem_vblks:
            self._clear_vblk_hot_slots(ephem_vblks)

        self.stats["gen_releases"] += len(uniq)
        return len(uniq)

    def release_request(self, req_id: str, extra_vblks: Optional[Sequence[int]] = None) -> int:
        self._req_prompt_len.pop(req_id, None)
        self._req_initial_matched_blocks.pop(req_id, None)
        self._req_block_hashes.pop(req_id, None)
        self._req_step1_counted.discard(req_id)
        self._req_decode_steps.pop(req_id, None)
        self._req_cached_sel.pop(req_id, None)
        self._req_last_sel.pop(req_id, None)
        self._req_cached_n_sealed.pop(req_id, None)
        self._req_cached_v2p_gen.pop(req_id, None)
        self._req_prefill_prefix_sel.pop(req_id, None)
        self._req_prefill_tail_q.pop(req_id, None)
        for s_idx in range(self.num_sparse_layers):
            self._req_is_step1.discard((req_id, s_idx))
        self.hub.unpin_request(req_id)

        reg = self._req_registered_vblks.pop(req_id, None)
        if reg is None:
            if extra_vblks:
                cand = [int(b) for b in extra_vblks if self._vblk_refcount[int(b)] == 0]
                return self._reclaim_zero_ref_blocks(cand)
            return 0

        to_free: List[int] = []
        for b in reg:
            self._vblk_refcount[b] = max(0, self._vblk_refcount[b] - 1)
            if self._vblk_refcount[b] == 0:
                to_free.append(b)
        reclaimed = self._reclaim_zero_ref_blocks(to_free)
        self.hub.write_stats_snapshot(force=True)
        return reclaimed

    def update_peak_active_requests(self, active_count: int) -> None:
        if active_count > self.stats["peak_active_requests"]:
            self.stats["peak_active_requests"] = int(active_count)

    def _copy_from_hot_or_hub_to_scratch(
        self,
        s_idx: int,
        req_id: str,
        v_blks_cpu: Sequence[int],
        block_positions: Sequence[Optional[int]],
        scratch_k: torch.Tensor,
        scratch_v: torch.Tensor,
    ) -> None:
        m = len(v_blks_cpu)
        if m == 0 or self._hot_kv_ref is None:
            return
        hot_k, hot_v = self._hot_kv_ref
        vb_dev = torch.tensor(v_blks_cpu, dtype=torch.long, device=self.device)
        phys = self.v2p[s_idx, vb_dev]
        hit_mask = phys >= 0

        if bool(hit_mask.any().item()):
            hit_pos = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
            hit_phys = phys[hit_pos].long()
            scratch_k[hit_pos] = hot_k[hit_phys]
            scratch_v[hit_pos] = hot_v[hit_phys]

        miss_mask = ~hit_mask
        if bool(miss_mask.any().item()):
            miss_pos = torch.nonzero(miss_mask, as_tuple=False).squeeze(-1).cpu().tolist()
            miss_keys = [
                self._resolve_block_key(req_id, block_positions[p], int(v_blks_cpu[p]))
                for p in miss_pos
            ]
            temp_buf = self._ensure_gpu_load_buf(len(miss_pos))[: len(miss_pos)]
            self.hub.fetch_layer_to_contiguous_gpu(
                self.dense_first_k + s_idx, miss_keys, temp_buf
            )
            self.stats["prefill_gather_h2d_bytes"] += len(miss_pos) * self.layer_slice_bytes
            t_k = temp_buf[:, 0, :].view(len(miss_pos), self.num_kv_heads, self.block_size, self.head_dim)
            t_v = temp_buf[:, 1, :].view(len(miss_pos), self.num_kv_heads, self.head_dim, self.block_size)
            miss_pos_dev = torch.tensor(miss_pos, dtype=torch.long, device=self.device)
            scratch_k[miss_pos_dev] = t_k
            scratch_v[miss_pos_dev] = t_v

    def _run_prefill_layer_one(
        self,
        *,
        s_idx: int,
        req_id: str,
        req_vblks_cpu: List[int],
        num_prev: int,
        q_req: torch.Tensor,
        k_req: torch.Tensor,
        v_req: torch.Tensor,
        hot_k: torch.Tensor,
        hot_v: torch.Tensor,
        scale: float,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        is_final_prompt_chunk: bool,
    ) -> torch.Tensor:
        self.stats["prefill_calls"] += 1
        if s_idx == 0:
            self._req_decode_steps.pop(req_id, None)
            self._req_cached_sel.pop(req_id, None)
            self._req_cached_n_sealed.pop(req_id, None)
            self._req_cached_v2p_gen.pop(req_id, None)
            if num_prev == 0:
                self._req_prefill_prefix_sel.pop(req_id, None)
                self._req_prefill_tail_q.pop(req_id, None)
        q_len = int(q_req.shape[0])
        s_len = int(num_prev) + q_len
        n_total_blks = (s_len + self.block_size - 1) // self.block_size
        n_prev_blks = (num_prev + self.block_size - 1) // self.block_size if num_prev > 0 else 0
        n_sealed_before = num_prev // self.block_size
        n_sealed_after = s_len // self.block_size
        tail_after = s_len % self.block_size

        used_vblks = req_vblks_cpu[:n_total_blks]
        self.sync_request_vblks(req_id, used_vblks)
        req_vblks_dev = torch.tensor(used_vblks, dtype=torch.long, device=self.device)

        init_matched = self._req_initial_matched_blocks.get(req_id)
        if init_matched is None:
            init_matched = int(num_prev) // self.block_size
            self._req_initial_matched_blocks[req_id] = init_matched

        use_sparse_prefix = (
            self.sparse_prefix_prefill_k > 0
            and init_matched > self.sparse_prefix_prefill_k
            and n_sealed_before >= init_matched
            and bool(self.summary_index.valid_mask[s_idx, req_vblks_dev[:init_matched]].all().item())
        )

        if use_sparse_prefix:
            # Build effective question query window across chunked suffixes (e.g. 1023 + 1 split).
            prev_tq_row = self._req_prefill_tail_q.get(req_id)
            prev_tq = prev_tq_row[s_idx] if prev_tq_row is not None else None
            if prev_tq is not None and q_len < 64:
                q_eff = torch.cat([prev_tq, q_req], dim=0)[-64:]
            else:
                q_eff = q_req[-min(q_len, 64) :]

            # Sparse-Prefix Selective Restore: score effective question window against 4x16 INT8
            # summaries and restore only K_pf selected initially-matched prefix blocks (+ suffix sealed blocks).
            cached_pf_row = self._req_prefill_prefix_sel.get(req_id)
            if q_len < 16 and cached_pf_row is not None and cached_pf_row[s_idx] is not None:
                sel_prefix_vblks = cached_pf_row[s_idx]
                assert sel_prefix_vblks is not None
            else:
                sel_prefix_vblks = self._select_sparse_prefix_blocks(
                    s_idx,
                    q_eff,
                    req_vblks_dev[:init_matched],
                    num_sealed=init_matched,
                    k_budget=self.sparse_prefix_prefill_k,
                )
                if q_len >= 16 and not is_final_prompt_chunk:
                    if cached_pf_row is None:
                        cached_pf_row = [None] * self.num_sparse_layers
                        self._req_prefill_prefix_sel[req_id] = cached_pf_row
                    cached_pf_row[s_idx] = sel_prefix_vblks
            sel_prefix_list = [int(x) for x in sel_prefix_vblks.cpu().tolist()]
            v_to_pos = {int(used_vblks[p]): p for p in range(init_matched)}
            sel_positions = [v_to_pos[vb] for vb in sel_prefix_list]
            self.stats["sparse_prefix_skipped_blocks"] += (init_matched - len(sel_positions))

            mid_positions = list(range(init_matched, n_sealed_before))
            mid_vblks = used_vblks[init_matched:n_sealed_before]
            fetch_positions: List[Optional[int]] = list(sel_positions) + mid_positions
            fetch_vblks: List[int] = list(sel_prefix_list) + list(mid_vblks)
            k_pf = len(fetch_positions)

            has_partial_prev = (num_prev % self.block_size) != 0
            if has_partial_prev:
                fetch_positions.append(n_sealed_before)
                fetch_vblks.append(used_vblks[n_sealed_before])

            n_new_blks = n_total_blks - n_sealed_before
            compact_total_blks = k_pf + n_new_blks
            compact_kv_len = k_pf * self.block_size + (num_prev % self.block_size) + q_len
            scratch_k, scratch_v = self._ensure_scratch(compact_total_blks)

            self._copy_from_hot_or_hub_to_scratch(
                s_idx, req_id, fetch_vblks, fetch_positions, scratch_k, scratch_v
            )
            start_tok = k_pf * self.block_size + (num_prev % self.block_size)
            slot_map = torch.arange(start_tok, start_tok + q_len, dtype=torch.int64, device=self.device)
            reshape_and_cache_cuda(
                k_req,
                v_req,
                scratch_k[:compact_total_blks],
                scratch_v[:compact_total_blks],
                slot_map,
                kv_cache_dtype,
                k_scale,
                v_scale,
            )

            bt_ident = torch.arange(compact_total_blks, dtype=torch.int32, device=self.device)
            k_hnd, v_hnd = gather_paged_kv_to_hnd(
                scratch_k[:compact_total_blks],
                scratch_v[:compact_total_blks],
                bt_ident,
                seq_len=compact_kv_len,
                num_queries_per_kv=self.num_queries_per_kv,
            )
            out_req = run_ck_hnd_attention(q_req, k_hnd, v_hnd, scale)

            # Archive newly sealed suffix blocks [n_sealed_before .. n_sealed_after - 1]
            new_sealed_cnt = n_sealed_after - n_sealed_before
            if new_sealed_cnt > 0:
                new_sealed_vblks = req_vblks_dev[n_sealed_before:n_sealed_after]
                new_sealed_keys = [
                    self._resolve_block_key(req_id, p, int(used_vblks[p]))
                    for p in range(n_sealed_before, n_sealed_after)
                ]
                self.summary_index.update_from_paged_4d(
                    s_idx, new_sealed_vblks, scratch_k[k_pf : k_pf + new_sealed_cnt]
                )
                self._save_summary_layer_to_hub(s_idx, new_sealed_vblks, new_sealed_keys)
                self.hub.archive_layer_from_gpu(
                    self.dense_first_k + s_idx,
                    new_sealed_keys,
                    scratch_k[k_pf : k_pf + new_sealed_cnt],
                    scratch_v[k_pf : k_pf + new_sealed_cnt],
                )
                self.stats["prefill_archive_d2h_bytes"] += new_sealed_cnt * self.layer_slice_bytes

                if has_partial_prev:
                    self._allocated_tail_vblks[s_idx].discard(int(used_vblks[n_sealed_before]))
                    old_tail_v = req_vblks_dev[n_sealed_before]
                    old_p = int(self.v2p[s_idx, old_tail_v].item())
                    if old_p >= 0:
                        hot_k[old_p] = scratch_k[k_pf]
                        hot_v[old_p] = scratch_v[k_pf]
                        self.slot_last_used[old_p] = self._next_tick()
                        self.slot_pin_epoch[old_p] = self._layer_epoch

            if tail_after > 0:
                v_tail = req_vblks_dev[n_sealed_after]
                p_tail = int(self.v2p[s_idx, v_tail].item())
                if p_tail < 0:
                    p_tail = int(
                        self.allocate_hot_slots(
                            s_idx,
                            v_tail.unsqueeze(0),
                            is_tail=True,
                            pin_epoch=self._layer_epoch,
                            min_keep_epoch=self._layer_epoch,
                        )[0].item()
                    )
                tail_scratch_idx = compact_total_blks - 1
                hot_k[p_tail] = scratch_k[tail_scratch_idx]
                hot_v[p_tail] = scratch_v[tail_scratch_idx]
                self.slot_last_used[p_tail] = _ACTIVE_TAIL_TS
                self.slot_pin_epoch[p_tail] = self._layer_epoch
                self._allocated_tail_vblks[s_idx].add(int(used_vblks[n_sealed_after]))

            if is_final_prompt_chunk:
                self._req_is_step1.add((req_id, s_idx))
                if self.tail_warmup_tokens > 0:
                    sealed_in_scratch_v = (
                        list(sel_prefix_list)
                        + list(mid_vblks)
                        + used_vblks[n_sealed_before:n_sealed_after]
                    )
                    if sealed_in_scratch_v:
                        w_toks = max(1, min(int(q_eff.shape[0]), self.tail_warmup_tokens))
                        sv_dev = torch.tensor(sealed_in_scratch_v, dtype=torch.long, device=self.device)
                        warm_vblks = self._select_sparse_prefix_blocks(
                            s_idx,
                            q_eff[-w_toks:],
                            sv_dev,
                            num_sealed=len(sealed_in_scratch_v),
                            k_budget=min(self.k_budget, len(sealed_in_scratch_v)),
                        )
                        self._promote_warm_blocks_from_scratch(
                            s_idx, warm_vblks, sv_dev, scratch_k, scratch_v
                        )
                    if s_idx == 0:
                        self.stats["tail_warmup_reqs"] += 1
                if s_idx == self.num_sparse_layers - 1:
                    self._req_prefill_prefix_sel.pop(req_id, None)
                    self._req_prefill_tail_q.pop(req_id, None)
            else:
                tq_row = self._req_prefill_tail_q.get(req_id)
                if tq_row is None:
                    tq_row = [None] * self.num_sparse_layers
                    self._req_prefill_tail_q[req_id] = tq_row
                tq_row[s_idx] = q_eff[-min(int(q_eff.shape[0]), 64) :].detach()
                sealed_in_scratch_v = (
                    list(sel_prefix_list)
                    + list(mid_vblks)
                    + used_vblks[n_sealed_before:n_sealed_after]
                )
                if sealed_in_scratch_v and (
                    min(self.k_budget, len(sealed_in_scratch_v)) * self.num_sparse_layers * 2
                    <= self.hot_pool_slots
                ):
                    sv_dev = torch.tensor(sealed_in_scratch_v, dtype=torch.long, device=self.device)
                    w_chunk = max(1, min(int(q_eff.shape[0]), self.tail_warmup_tokens or 64))
                    warm_chunk = self._select_sparse_prefix_blocks(
                        s_idx,
                        q_eff[-w_chunk:],
                        sv_dev,
                        num_sealed=len(sealed_in_scratch_v),
                        k_budget=min(self.k_budget, len(sealed_in_scratch_v)),
                    )
                    self._promote_warm_blocks_from_scratch(
                        s_idx, warm_chunk, sv_dev, scratch_k, scratch_v
                    )
            return out_req

        # Exact-Prefix Stream Mode (`sparse_prefix_prefill_k == 0` or short context)
        scratch_k, scratch_v = self._ensure_scratch(n_total_blks)
        if n_prev_blks > 0:
            self._copy_from_hot_or_hub_to_scratch(
                s_idx,
                req_id,
                used_vblks[:n_prev_blks],
                list(range(n_prev_blks)),
                scratch_k,
                scratch_v,
            )

        slot_map = torch.arange(num_prev, s_len, dtype=torch.int64, device=self.device)
        reshape_and_cache_cuda(
            k_req,
            v_req,
            scratch_k[:n_total_blks],
            scratch_v[:n_total_blks],
            slot_map,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

        if num_prev == 0:
            k_hnd = k_req.transpose(0, 1).unsqueeze(0)
            v_hnd = v_req.transpose(0, 1).unsqueeze(0)
            if self.num_queries_per_kv > 1:
                k_hnd = k_hnd.repeat_interleave(self.num_queries_per_kv, dim=1)
                v_hnd = v_hnd.repeat_interleave(self.num_queries_per_kv, dim=1)
            out_req = run_ck_hnd_attention(q_req, k_hnd.contiguous(), v_hnd.contiguous(), scale)
        else:
            bt_ident = torch.arange(n_total_blks, dtype=torch.int32, device=self.device)
            k_hnd, v_hnd = gather_paged_kv_to_hnd(
                scratch_k[:n_total_blks],
                scratch_v[:n_total_blks],
                bt_ident,
                seq_len=s_len,
                num_queries_per_kv=self.num_queries_per_kv,
            )
            out_req = run_ck_hnd_attention(q_req, k_hnd, v_hnd, scale)

        if n_sealed_after > n_sealed_before:
            new_sealed_vblks = req_vblks_dev[n_sealed_before:n_sealed_after]
            new_sealed_keys = [
                self._resolve_block_key(req_id, p, int(used_vblks[p]))
                for p in range(n_sealed_before, n_sealed_after)
            ]
            self.summary_index.update_from_paged_4d(
                s_idx, new_sealed_vblks, scratch_k[n_sealed_before:n_sealed_after]
            )
            self._save_summary_layer_to_hub(s_idx, new_sealed_vblks, new_sealed_keys)
            self.hub.archive_layer_from_gpu(
                self.dense_first_k + s_idx,
                new_sealed_keys,
                scratch_k[n_sealed_before:n_sealed_after],
                scratch_v[n_sealed_before:n_sealed_after],
            )
            self.stats["prefill_archive_d2h_bytes"] += (
                (n_sealed_after - n_sealed_before) * self.layer_slice_bytes
            )

            if num_prev % self.block_size != 0:
                self._allocated_tail_vblks[s_idx].discard(int(used_vblks[n_sealed_before]))
                old_tail_v = req_vblks_dev[n_sealed_before]
                old_p = int(self.v2p[s_idx, old_tail_v].item())
                if old_p >= 0:
                    hot_k[old_p] = scratch_k[n_sealed_before]
                    hot_v[old_p] = scratch_v[n_sealed_before]
                    self.slot_last_used[old_p] = self._next_tick()
                    self.slot_pin_epoch[old_p] = self._layer_epoch

        if tail_after > 0:
            v_tail = req_vblks_dev[n_sealed_after]
            p_tail = int(self.v2p[s_idx, v_tail].item())
            if p_tail < 0:
                p_tail = int(
                    self.allocate_hot_slots(
                        s_idx,
                        v_tail.unsqueeze(0),
                        is_tail=True,
                        pin_epoch=self._layer_epoch,
                        min_keep_epoch=self._layer_epoch,
                    )[0].item()
                )
            hot_k[p_tail] = scratch_k[n_sealed_after]
            hot_v[p_tail] = scratch_v[n_sealed_after]
            self.slot_last_used[p_tail] = _ACTIVE_TAIL_TS
            self.slot_pin_epoch[p_tail] = self._layer_epoch
            self._allocated_tail_vblks[s_idx].add(int(used_vblks[n_sealed_after]))

        if is_final_prompt_chunk:
            self._req_is_step1.add((req_id, s_idx))
            if self.tail_warmup_tokens > 0 and n_sealed_after > 0:
                w_toks = min(q_len, self.tail_warmup_tokens)
                warm_vblks = self.summary_index.select_tail_warmup_blocks(
                    s_idx,
                    q_req[-w_toks:],
                    req_vblks_dev[:n_sealed_after],
                    num_sealed=n_sealed_after,
                    k_budget=self.k_budget,
                    sink_blocks=self.sink_blocks,
                    recent_blocks=self.recent_blocks,
                )
                self._promote_warm_blocks_from_scratch(
                    s_idx, warm_vblks, req_vblks_dev[:n_sealed_after], scratch_k, scratch_v
                )
            if s_idx == 0:
                self.stats["tail_warmup_reqs"] += 1

        return out_req

    def _promote_warm_blocks_from_scratch(
        self,
        s_idx: int,
        warm_vblks: torch.Tensor,
        scratch_vblks_dev: torch.Tensor,
        scratch_k: torch.Tensor,
        scratch_v: torch.Tensor,
    ) -> None:
        if warm_vblks.numel() == 0 or self._hot_kv_ref is None:
            return
        hot_k, hot_v = self._hot_kv_ref
        cur_p = self.v2p[s_idx, warm_vblks]
        miss_mask = cur_p < 0
        hit_mask = ~miss_mask
        if bool(hit_mask.any().item()):
            hit_p = cur_p[hit_mask].long()
            self.slot_last_used[hit_p] = self._next_tick()
            self.slot_pin_epoch[hit_p] = self._layer_epoch
        if bool(miss_mask.any().item()):
            miss_vblks = warm_vblks[miss_mask]
            eq = scratch_vblks_dev.unsqueeze(0) == miss_vblks.unsqueeze(1)
            log_pos = eq.to(torch.int64).argmax(dim=1)
            dst_slots = self.allocate_hot_slots(
                s_idx,
                miss_vblks,
                is_tail=False,
                pin_epoch=self._layer_epoch,
                min_keep_epoch=self._layer_epoch,
            )
            hot_k[dst_slots] = scratch_k[log_pos]
            hot_v[dst_slots] = scratch_v[log_pos]
            self.stats["tail_warmup_blocks"] += int(miss_vblks.numel())

    def _cleanup_unhit_prefetches(self, s_idx: int) -> None:
        pf_set = self._prefetched_by_layer[s_idx]
        if not pf_set:
            return
        unhit_dev = torch.tensor(list(pf_set), dtype=torch.long, device=self.device)
        unhit_phys = self.v2p[s_idx, unhit_dev]
        valid_phys = unhit_phys[unhit_phys >= 0].long()
        if valid_phys.numel() > 0:
            non_tail = valid_phys[self.slot_last_used[valid_phys] < _ACTIVE_TAIL_TS]
            if non_tail.numel() > 0:
                self.slot_pin_epoch[non_tail] = -1
                self.slot_last_used[non_tail] = 1
        self.stats["lookahead_false_positives"] += len(pf_set)
        pf_set.clear()

    def _schedule_lookahead_prefetch(
        self,
        next_s: int,
        next_epoch: int,
        min_keep_epoch: int,
        hot_k_flat: torch.Tensor,
        hot_v_flat: torch.Tensor,
        block_table_np: np.ndarray,
        req_indices: Sequence[int],
        req_ids: Sequence[str],
        n_prev_sealed_list: Sequence[int],
    ) -> None:
        if not self.enable_lookahead_prefetch or next_s >= self.num_sparse_layers:
            return

        n_sk_cfg = min(max(0, self.sink_blocks), self.k_budget)
        n_rc_cfg = (
            min(max(0, self.recent_blocks), max(0, self.k_budget - n_sk_cfg))
            if self.recent_blocks > 0
            else 0
        )
        next_l = self.dense_first_k + next_s
        mand_vblks: List[int] = []
        tier1_pos: Dict[int, Tuple[str, int]] = {}
        prev_tensors: List[torch.Tensor] = []

        for b_idx, ns in zip(req_indices, n_prev_sealed_list):
            if ns <= 0:
                continue
            row_np = block_table_np[b_idx]
            rid = req_ids[b_idx]
            if ns <= self.k_budget:
                pos_iter: Sequence[int] = range(ns)
            else:
                rc_start = max(n_sk_cfg, ns - n_rc_cfg)
                pos_iter = list(range(min(n_sk_cfg, ns))) + list(range(rc_start, ns))
                cached_row = self._req_cached_sel.get(rid)
                prev_t = cached_row[next_s] if cached_row is not None else None
                if prev_t is None:
                    last_row = self._req_last_sel.get(rid)
                    prev_t = last_row[next_s] if last_row is not None else None
                if prev_t is not None and int(prev_t.numel()) > 0:
                    prev_tensors.append(prev_t)
            for pos in pos_iter:
                vb = int(row_np[pos])
                mand_vblks.append(vb)
                if vb not in tier1_pos:
                    tier1_pos[vb] = (rid, pos)

        cand_parts: List[torch.Tensor] = []
        if mand_vblks:
            cand_parts.append(torch.tensor(mand_vblks, dtype=torch.long, device=self.device))
        if prev_tensors:
            cand_parts.extend(prev_tensors)
        if not cand_parts:
            return

        raw_cand_dev = cand_parts[0] if len(cand_parts) == 1 else torch.cat(cand_parts, dim=0)
        raw_miss_mask = self.v2p[next_s, raw_cand_dev] < 0
        if not bool(raw_miss_mask.any().item()):
            return

        raw_miss_cpu = [int(x) for x in raw_cand_dev[raw_miss_mask].cpu().tolist()]
        if prev_tensors:
            valid_vb_to_req_pos: Dict[int, Tuple[str, int]] = {}
            for b_idx, ns in zip(req_indices, n_prev_sealed_list):
                if ns <= 0:
                    continue
                row_np = block_table_np[b_idx]
                rid = req_ids[b_idx]
                for pos in range(ns):
                    vb = int(row_np[pos])
                    if vb not in valid_vb_to_req_pos:
                        valid_vb_to_req_pos[vb] = (rid, pos)
        else:
            valid_vb_to_req_pos = tier1_pos

        has_ddr = self.hub.has_ddr_slice
        miss_pairs: List[Tuple[int, str]] = []
        seen_vb: set[int] = set()
        for vb in raw_miss_cpu:
            if vb in seen_vb:
                continue
            rp = valid_vb_to_req_pos.get(vb)
            if rp is None:
                continue
            seen_vb.add(vb)
            key = self._resolve_block_key(rp[0], rp[1], vb)
            if has_ddr(next_l, key):
                miss_pairs.append((vb, key))

        if not miss_pairs:
            return

        eligible_cnt = int(
            ((self.slot_last_used < _ACTIVE_TAIL_TS) & (self.slot_pin_epoch < min_keep_epoch))
            .sum()
            .item()
        )
        max_pf = max(0, eligible_cnt - len(req_indices))
        if max_pf <= 0:
            return
        if len(miss_pairs) > max_pf:
            miss_pairs = miss_pairs[:max_pf]

        miss_dev = torch.tensor([vb for vb, _ in miss_pairs], dtype=torch.long, device=self.device)
        miss_keys = [k for _, k in miss_pairs]
        dst_slots = self.allocate_hot_slots(
            next_s,
            miss_dev,
            is_tail=False,
            pin_epoch=next_epoch,
            min_keep_epoch=min_keep_epoch,
        )
        pf_buf = self._ensure_gpu_pf_buf(len(miss_pairs))
        if self._prefetch_stream is not None and self.device.type == "cuda":
            self._prefetch_stream.wait_stream(torch.cuda.current_stream())
        self.hub.fetch_layer_to_gpu_slots(
            next_l,
            miss_keys,
            dst_slots,
            hot_k_flat,
            hot_v_flat,
            pf_buf,
            stream=self._prefetch_stream,
            for_prefetch=True,
            record_event=self._prefetch_event,
        )
        self._prefetch_target_layer = next_s
        self.stats["lookahead_prefetched_blocks"] += len(miss_pairs)
        self._prefetched_by_layer[next_s].update(vb for vb, _ in miss_pairs)

    def _run_decode_layer_batch(
        self,
        *,
        s_idx: int,
        req_indices: Sequence[int],
        req_ids: Sequence[str],
        q_dec: torch.Tensor,
        k_dec: torch.Tensor,
        v_dec: torch.Tensor,
        out_dec: torch.Tensor,
        hot_k: torch.Tensor,
        hot_v: torch.Tensor,
        block_table_np: np.ndarray,
        seq_lens_np: np.ndarray,
        scale: float,
        alibi_slopes: Optional[torch.Tensor],
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        attn_metadata: Any = None,
    ) -> None:
        assert _fa2_cuda is not None
        self.stats["decode_calls"] += 1
        bsz = len(req_indices)
        self._ensure_decode_gpu_tables(bsz)

        self._layer_epoch += 1
        cur_epoch = self._layer_epoch
        min_keep_epoch = cur_epoch

        if self._prefetch_target_layer == s_idx:
            if self._prefetch_event is not None and self.device.type == "cuda":
                torch.cuda.current_stream().wait_event(self._prefetch_event)
            self._prefetch_target_layer = -1

        hot_k_flat = hot_k.reshape(self.hot_pool_slots, self.half_elems)
        hot_v_flat = hot_v.reshape(self.hot_pool_slots, self.half_elems)

        step_key = (tuple(req_indices), tuple(int(seq_lens_np[i]) for i in req_indices))
        step_cache = (
            getattr(attn_metadata, "_hygon_p4_step_cache", None)
            if attn_metadata is not None
            else None
        )
        if step_cache is None or step_cache.get("key") != step_key:
            tail_vblks_c: List[int] = []
            tail_offsets_c: List[int] = []
            tail_valids_c: List[int] = []
            n_prev_sealed_c: List[int] = []
            n_sel_c: List[int] = []
            newly_sealed_indices_c: List[int] = []
            newly_sealed_bpos_c: List[int] = []
            newly_sealed_rids_c: List[str] = []

            for r_pos, b_idx in enumerate(req_indices):
                s_len = int(seq_lens_np[b_idx])
                n_total = (s_len + self.block_size - 1) // self.block_size
                row_np = block_table_np[b_idx]
                rid = req_ids[b_idx]
                self.sync_request_vblks_np(rid, row_np, n_total)

                tail_blk_v = int(row_np[n_total - 1])
                tail_valid = ((s_len - 1) % self.block_size) + 1
                tail_vblks_c.append(tail_blk_v)
                tail_offsets_c.append(tail_valid - 1)
                tail_valids_c.append(tail_valid)
                if tail_valid == self.block_size:
                    newly_sealed_indices_c.append(r_pos)
                    newly_sealed_bpos_c.append(n_total - 1)
                    newly_sealed_rids_c.append(rid)

                n_prev_sealed = (s_len - 1) // self.block_size
                n_prev_sealed_c.append(n_prev_sealed)
                n_sel_c.append(min(n_prev_sealed, self.k_budget) if n_prev_sealed > 0 else 0)

            tail_vblks_dev_c = torch.tensor(tail_vblks_c, dtype=torch.long, device=self.device)
            tail_offsets_dev_c = torch.tensor(tail_offsets_c, dtype=torch.int64, device=self.device)
            n_sel_gpu_c = torch.tensor(n_sel_c, dtype=torch.int64, device=self.device)
            sparse_seq_lens_c = [n_sel_c[r] * self.block_size + tail_valids_c[r] for r in range(bsz)]
            sparse_seq_lens_gpu_c = torch.tensor(sparse_seq_lens_c, dtype=torch.int32, device=self.device)
            max_sparse_s_c = max(sparse_seq_lens_c, default=1)
            step_cache = {
                "key": step_key,
                "tail_vblks": tail_vblks_c,
                "tail_vblks_dev": tail_vblks_dev_c,
                "tail_offsets_dev": tail_offsets_dev_c,
                "tail_valids": tail_valids_c,
                "n_prev_sealed_list": n_prev_sealed_c,
                "n_sel_list": n_sel_c,
                "n_sel_gpu": n_sel_gpu_c,
                "total_n_sel": sum(n_sel_c),
                "all_sel_equal": bool(n_sel_c and all(x == n_sel_c[0] for x in n_sel_c)),
                "sparse_seq_lens_gpu": sparse_seq_lens_gpu_c,
                "max_sparse_s": max_sparse_s_c,
                "max_prev_sealed": max(n_prev_sealed_c, default=0),
                "newly_sealed_indices": newly_sealed_indices_c,
                "newly_sealed_set": set(newly_sealed_indices_c),
                "newly_sealed_bpos": newly_sealed_bpos_c,
                "newly_sealed_rids": newly_sealed_rids_c,
            }
            if attn_metadata is not None:
                attn_metadata._hygon_p4_step_cache = step_cache
        else:
            for b_idx in req_indices:
                rid = req_ids[b_idx]
                if rid not in self._req_registered_vblks:
                    s_len = int(seq_lens_np[b_idx])
                    n_total = (s_len + self.block_size - 1) // self.block_size
                    self.sync_request_vblks_np(rid, block_table_np[b_idx], n_total)

        tail_vblks = step_cache["tail_vblks"]
        tail_vblks_dev = step_cache["tail_vblks_dev"]
        tail_offsets = step_cache["tail_offsets_dev"]
        n_prev_sealed_list = step_cache["n_prev_sealed_list"]
        n_sel_list = step_cache["n_sel_list"]
        n_sel_gpu = step_cache["n_sel_gpu"]
        total_n_sel = step_cache["total_n_sel"]
        all_sel_equal = step_cache["all_sel_equal"]
        sparse_seq_lens_gpu = step_cache["sparse_seq_lens_gpu"]
        max_sparse_s = step_cache["max_sparse_s"]
        max_prev_sealed = step_cache["max_prev_sealed"]
        newly_sealed_indices = step_cache["newly_sealed_indices"]
        newly_sealed_set = step_cache["newly_sealed_set"]
        newly_sealed_bpos = step_cache["newly_sealed_bpos"]
        newly_sealed_rids = step_cache["newly_sealed_rids"]

        is_step1_flags: List[bool] = []
        for r_pos, b_idx in enumerate(req_indices):
            rid = req_ids[b_idx]
            is_s1 = (rid, s_idx) in self._req_is_step1
            is_step1_flags.append(is_s1)
            if is_s1:
                self._req_is_step1.discard((rid, s_idx))
                if rid not in self._req_step1_counted:
                    self._req_step1_counted.add(rid)
                    self.stats["step1_queries"] += 1
            if s_idx == 0:
                if is_s1:
                    self._req_decode_steps[rid] = 0
                else:
                    self._req_decode_steps[rid] = self._req_decode_steps.get(rid, 0) + 1

        phys_tails = self.v2p[s_idx, tail_vblks_dev].long()
        alloc_tails = self._allocated_tail_vblks[s_idx]
        if not all(tb in alloc_tails for tb in tail_vblks):
            missing_tail_mask = phys_tails < 0
            if bool(missing_tail_mask.any().item()):
                miss_tail_v = torch.unique(tail_vblks_dev[missing_tail_mask], sorted=False)
                self.allocate_hot_slots(
                    s_idx,
                    miss_tail_v,
                    is_tail=True,
                    pin_epoch=cur_epoch,
                    min_keep_epoch=min_keep_epoch,
                )
                phys_tails = self.v2p[s_idx, tail_vblks_dev].long()
            alloc_tails.update(tail_vblks)

        self.slot_last_used[phys_tails] = _ACTIVE_TAIL_TS
        self.slot_pin_epoch[phys_tails] = cur_epoch

        slot_map = phys_tails * self.block_size + tail_offsets
        self._dec_slot_map_gpu[:bsz].copy_(slot_map)

        reshape_and_cache_cuda(
            k_dec,
            v_dec,
            hot_k,
            hot_v,
            self._dec_slot_map_gpu[:bsz],
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

        if newly_sealed_indices:
            ns_vblks = torch.tensor(
                [tail_vblks[i] for i in newly_sealed_indices], dtype=torch.long, device=self.device
            )
            ns_keys = [
                self._resolve_block_key(rid, bpos, tail_vblks[i])
                for i, bpos, rid in zip(newly_sealed_indices, newly_sealed_bpos, newly_sealed_rids)
            ]
            ns_phys = phys_tails[newly_sealed_indices]
            self.summary_index.update_from_paged_4d(s_idx, ns_vblks, hot_k[ns_phys])
            self._save_summary_layer_to_hub(s_idx, ns_vblks, ns_keys)
            self.hub.archive_layer_from_gpu(
                self.dense_first_k + s_idx, ns_keys, hot_k[ns_phys], hot_v[ns_phys]
            )
            self.stats["decode_d2h_bytes"] += len(newly_sealed_indices) * self.layer_slice_bytes
            self.slot_last_used[ns_phys] = self._next_tick()
            self.slot_pin_epoch[ns_phys] = cur_epoch
            for i in newly_sealed_indices:
                alloc_tails.discard(tail_vblks[i])

        stride = self.decode_select_stride
        reused_all = False
        if max_prev_sealed > 0 and self.k_budget > 0:
            recompute_rows: List[int] = []
            if stride > 1:
                for r_pos, b_idx in enumerate(req_indices):
                    rid_s = req_ids[b_idx]
                    rcache = self._req_cached_sel.get(rid_s)
                    ct = rcache[s_idx] if rcache is not None else None
                    d_step = self._req_decode_steps.get(rid_s, 0)
                    prev_n = self._req_cached_n_sealed.get(rid_s)
                    cur_n = n_prev_sealed_list[r_pos]
                    nr = n_sel_list[r_pos]
                    off_stride = (
                        (d_step % stride) != 0
                        and not (stride >= 8 and d_step == 2)
                        and (not is_step1_flags[r_pos])
                    )
                    if (
                        off_stride
                        and (prev_n == cur_n)
                        and (ct is not None)
                        and (int(ct.shape[0]) == nr)
                    ):
                        continue
                    if (
                        off_stride
                        and stride >= 64
                        and (prev_n is not None)
                        and (cur_n == prev_n + 1)
                        and (ct is not None)
                        and (rcache is not None)
                    ):
                        new_vblk = int(block_table_np[b_idx, cur_n - 1])
                        rolled: Optional[torch.Tensor] = None
                        if int(ct.shape[0]) == prev_n and cur_n <= self.k_budget and nr == cur_n:
                            rolled = torch.cat([ct, ct.new_tensor([new_vblk])], dim=0)
                        elif (
                            int(ct.shape[0]) == self.k_budget
                            and nr == self.k_budget
                            and self.recent_blocks > 0
                        ):
                            n_sink = min(max(0, int(self.sink_blocks)), cur_n, int(self.k_budget))
                            n_recent = min(
                                int(self.recent_blocks), cur_n - n_sink, int(self.k_budget) - n_sink
                            )
                            if n_recent >= 1 and nr >= n_recent:
                                rolled = torch.cat(
                                    [
                                        ct[: nr - n_recent],
                                        ct[nr - n_recent + 1 :],
                                        ct.new_tensor([new_vblk]),
                                    ],
                                    dim=0,
                                )
                        if rolled is not None:
                            # Off-stride +1 decode seal: shift newly sealed in-HBM block into the
                            # recent tail without invalidating Quest-selected middle prefix blocks.
                            rcache[s_idx] = rolled
                            last_row = self._req_last_sel.get(rid_s)
                            if last_row is not None:
                                last_row[s_idx] = rolled
                            vgen_row = self._req_cached_v2p_gen.get(rid_s)
                            if vgen_row is not None:
                                vgen_row[s_idx] = -1
                            if s_idx == self.num_sparse_layers - 1:
                                self._req_cached_n_sealed[rid_s] = cur_n
                            continue
                    recompute_rows.append(r_pos)
            else:
                recompute_rows = list(range(bsz))

            if not recompute_rows:
                cached_rows = [self._req_cached_sel[req_ids[b_idx]][s_idx] for b_idx in req_indices]
                if all_sel_equal:
                    sel_vblks_2d = torch.stack(cached_rows, dim=0)  # type: ignore[arg-type]
                    sel_valid_2d = torch.ones_like(sel_vblks_2d, dtype=torch.bool)
                else:
                    k_out_c = max(n_sel_list)
                    sel_vblks_2d = torch.zeros((bsz, k_out_c), dtype=torch.long, device=self.device)
                    sel_valid_2d = torch.zeros((bsz, k_out_c), dtype=torch.bool, device=self.device)
                    for r_pos, ct in enumerate(cached_rows):
                        assert ct is not None
                        nr = int(ct.shape[0])
                        if nr > 0:
                            sel_vblks_2d[r_pos, :nr] = ct
                            sel_valid_2d[r_pos, :nr] = True
                reused_all = True
                self.stats["decode_stride_reused_calls"] += 1
            else:
                dec_bt_gpu = (
                    getattr(attn_metadata, "_hygon_p3_cached_dec_bt_gpu", None)
                    if attn_metadata is not None
                    else None
                )
                if dec_bt_gpu is None:
                    bt_all_gpu = (
                        getattr(attn_metadata, "hygon_p3_block_table_gpu", None)
                        if attn_metadata is not None
                        else None
                    )
                    if bt_all_gpu is not None:
                        if bsz == int(bt_all_gpu.shape[0]):
                            dec_bt_gpu = bt_all_gpu[:, :max_prev_sealed].to(torch.long)
                        else:
                            req_idx_t = torch.tensor(req_indices, dtype=torch.long, device=self.device)
                            dec_bt_gpu = bt_all_gpu[req_idx_t, :max_prev_sealed].to(torch.long)
                    else:
                        dec_bt_gpu = torch.as_tensor(
                            block_table_np[req_indices, :max_prev_sealed],
                            dtype=torch.long,
                            device=self.device,
                        )
                    if attn_metadata is not None:
                        attn_metadata._hygon_p3_cached_dec_bt_gpu = dec_bt_gpu

                if len(recompute_rows) == bsz:
                    sel_vblks_2d, sel_valid_2d = self.summary_index.select_blocks_for_batch(
                        s_idx,
                        q_dec,
                        dec_bt_gpu,
                        n_prev_sealed_list,
                        k_budget=self.k_budget,
                        sink_blocks=self.sink_blocks,
                        recent_blocks=self.recent_blocks,
                    )
                    if int(sel_vblks_2d.shape[1]) > 0:
                        for r_pos, b_idx in enumerate(req_indices):
                            rid_c = req_ids[b_idx]
                            nr = n_sel_list[r_pos]
                            sel_slice = sel_vblks_2d[r_pos, :nr].detach() if nr > 0 else None
                            last_row = self._req_last_sel.get(rid_c)
                            if last_row is None:
                                last_row = [None] * self.num_sparse_layers
                                self._req_last_sel[rid_c] = last_row
                            last_row[s_idx] = sel_slice
                            if stride > 1:
                                row_cache = self._req_cached_sel.get(rid_c)
                                if row_cache is None:
                                    row_cache = [None] * self.num_sparse_layers
                                    self._req_cached_sel[rid_c] = row_cache
                                row_cache[s_idx] = sel_vblks_2d[r_pos, :nr].clone()
                                if s_idx == self.num_sparse_layers - 1:
                                    self._req_cached_n_sealed[rid_c] = n_prev_sealed_list[r_pos]
                                vgen_row = self._req_cached_v2p_gen.get(rid_c)
                                if vgen_row is not None:
                                    vgen_row[s_idx] = -1
                else:
                    recomp_dev = torch.tensor(recompute_rows, dtype=torch.long, device=self.device)
                    sub_prev = [n_prev_sealed_list[r] for r in recompute_rows]
                    sub_sel, _ = self.summary_index.select_blocks_for_batch(
                        s_idx,
                        q_dec[recomp_dev],
                        dec_bt_gpu[recomp_dev],
                        sub_prev,
                        k_budget=self.k_budget,
                        sink_blocks=self.sink_blocks,
                        recent_blocks=self.recent_blocks,
                    )
                    k_out_c = max(n_sel_list)
                    sel_vblks_2d = torch.zeros((bsz, k_out_c), dtype=torch.long, device=self.device)
                    sel_valid_2d = torch.zeros((bsz, k_out_c), dtype=torch.bool, device=self.device)
                    recomp_map = {r_pos: j for j, r_pos in enumerate(recompute_rows)}
                    for r_pos, b_idx in enumerate(req_indices):
                        rid_c = req_ids[b_idx]
                        nr = n_sel_list[r_pos]
                        if r_pos in recomp_map:
                            j = recomp_map[r_pos]
                            if nr > 0 and j < int(sub_sel.shape[0]) and nr <= int(sub_sel.shape[1]):
                                row_t = sub_sel[j, :nr]
                                sel_vblks_2d[r_pos, :nr] = row_t
                                sel_valid_2d[r_pos, :nr] = True
                                last_row = self._req_last_sel.get(rid_c)
                                if last_row is None:
                                    last_row = [None] * self.num_sparse_layers
                                    self._req_last_sel[rid_c] = last_row
                                last_row[s_idx] = row_t.detach()
                                row_cache = self._req_cached_sel.get(rid_c)
                                if row_cache is None:
                                    row_cache = [None] * self.num_sparse_layers
                                    self._req_cached_sel[rid_c] = row_cache
                                row_cache[s_idx] = row_t.clone()
                            if s_idx == self.num_sparse_layers - 1:
                                self._req_cached_n_sealed[rid_c] = n_prev_sealed_list[r_pos]
                            vgen_row = self._req_cached_v2p_gen.get(rid_c)
                            if vgen_row is not None:
                                vgen_row[s_idx] = -1
                        else:
                            ct = self._req_cached_sel[rid_c][s_idx]
                            assert ct is not None
                            if nr > 0:
                                sel_vblks_2d[r_pos, :nr] = ct
                                sel_valid_2d[r_pos, :nr] = True
                    self.stats["decode_stride_reused_calls"] += 1
        else:
            sel_vblks_2d = torch.empty((bsz, 0), dtype=torch.long, device=self.device)
            sel_valid_2d = torch.empty((bsz, 0), dtype=torch.bool, device=self.device)

        k_out = int(sel_vblks_2d.shape[1])
        n_miss_entries = 0
        pf_hits_this_layer = 0
        phys_2d: Optional[torch.Tensor] = None

        if k_out > 0:
            phys_2d = self.v2p[s_idx, sel_vblks_2d]
            can_zero_sync = (
                reused_all
                and (not newly_sealed_indices)
                and (not any(is_step1_flags))
                and (not self._prefetched_by_layer[s_idx])
                and all(
                    ((vgr := self._req_cached_v2p_gen.get(req_ids[b_idx])) is not None)
                    and (vgr[s_idx] == self._v2p_invalidate_gen)
                    for b_idx in req_indices
                )
            )
            if can_zero_sync:
                self.stats["steady_block_accesses"] += total_n_sel
                self.stats["steady_hbm_hits"] += total_n_sel
                self.stats["decode_zero_sync_calls"] += 1
                if total_n_sel > 0:
                    hit_phys = (
                        phys_2d.reshape(-1).long() if all_sel_equal else phys_2d[sel_valid_2d].long()
                    )
                    self.slot_last_used[hit_phys] = self._next_tick()
                    self.slot_pin_epoch[hit_phys] = cur_epoch
            else:
                hit_2d = (phys_2d >= 0) & sel_valid_2d
                miss_2d = (phys_2d < 0) & sel_valid_2d

                counts_cpu = torch.cat([hit_2d.sum(dim=1), miss_2d.sum().unsqueeze(0)]).cpu().tolist()
                n_miss_entries = int(counts_cpu[bsz])

                total_hits = 0
                for r_pos in range(bsz):
                    n_acc = n_sel_list[r_pos]
                    if n_acc == 0:
                        continue
                    r_hits = int(counts_cpu[r_pos])
                    total_hits += r_hits
                    r_miss = n_acc - r_hits
                    if is_step1_flags[r_pos]:
                        self.stats["step1_block_accesses"] += n_acc
                        self.stats["step1_hbm_hits"] += r_hits
                        self.stats["step1_hbm_misses"] += r_miss
                    else:
                        self.stats["steady_block_accesses"] += n_acc
                        self.stats["steady_hbm_hits"] += r_hits
                        self.stats["steady_hbm_misses"] += r_miss

                pf_set = self._prefetched_by_layer[s_idx]
                if total_hits > 0:
                    hit_phys = phys_2d[hit_2d].long()
                    self.slot_last_used[hit_phys] = self._next_tick()
                    self.slot_pin_epoch[hit_phys] = cur_epoch
                    if pf_set:
                        hit_uniq_cpu = torch.unique(sel_vblks_2d[hit_2d], sorted=False).cpu().tolist()
                        for vb in hit_uniq_cpu:
                            vbi = int(vb)
                            if vbi in pf_set:
                                pf_set.discard(vbi)
                                self.stats["lookahead_hit_blocks"] += 1
                                pf_hits_this_layer += 1
                if pf_set:
                    self._cleanup_unhit_prefetches(s_idx)

                if n_miss_entries > 0:
                    miss_uniq = torch.unique(sel_vblks_2d[miss_2d], sorted=False)
                    miss_cpu = [int(x) for x in miss_uniq.cpu().tolist()]
                    miss_keys: List[str] = []
                    lazy_vb_to_req_pos: Optional[Dict[int, Tuple[str, int]]] = None
                    for vb in miss_cpu:
                        cached_k = self._vblk_hash[vb] if 0 <= vb < self.max_virtual_blocks else None
                        if cached_k is not None:
                            miss_keys.append(cached_k)
                        else:
                            if lazy_vb_to_req_pos is None:
                                lazy_vb_to_req_pos = {}
                                for r_pos_i, b_idx_i in enumerate(req_indices):
                                    row_np_i = block_table_np[b_idx_i]
                                    rid_i = req_ids[b_idx_i]
                                    for pos_i in range(n_prev_sealed_list[r_pos_i]):
                                        vbi = int(row_np_i[pos_i])
                                        if vbi not in lazy_vb_to_req_pos:
                                            lazy_vb_to_req_pos[vbi] = (rid_i, pos_i)
                            rid_fb, pos_fb = lazy_vb_to_req_pos.get(vb, (req_ids[req_indices[0]], None))
                            miss_keys.append(self._resolve_block_key(rid_fb, pos_fb, vb))
                    dst_slots = self.allocate_hot_slots(
                        s_idx,
                        miss_uniq,
                        is_tail=False,
                        pin_epoch=cur_epoch,
                        min_keep_epoch=min_keep_epoch,
                    )
                    gpu_buf = self._ensure_gpu_load_buf(len(miss_cpu))
                    self.hub.fetch_layer_to_gpu_slots(
                        self.dense_first_k + s_idx,
                        miss_keys,
                        dst_slots,
                        hot_k_flat,
                        hot_v_flat,
                        gpu_buf,
                    )
                    self.stats["decode_h2d_bytes"] += len(miss_cpu) * self.layer_slice_bytes
                    phys_2d = None

                if stride > 1:
                    gen_now = self._v2p_invalidate_gen
                    for b_idx in req_indices:
                        rid_g = req_ids[b_idx]
                        vgr = self._req_cached_v2p_gen.get(rid_g)
                        if vgr is None:
                            vgr = [-1] * self.num_sparse_layers
                            self._req_cached_v2p_gen[rid_g] = vgr
                        vgr[s_idx] = gen_now
        elif self._prefetched_by_layer[s_idx]:
            self._cleanup_unhit_prefetches(s_idx)

        if not (
            (reused_all or (self.tail_warmup_tokens > 0 and not any(is_step1_flags)))
            and n_miss_entries == 0
            and pf_hits_this_layer == 0
        ):
            self._schedule_lookahead_prefetch(
                next_s=s_idx + 1,
                next_epoch=cur_epoch + 1,
                min_keep_epoch=min_keep_epoch,
                hot_k_flat=hot_k_flat,
                hot_v_flat=hot_v_flat,
                block_table_np=block_table_np,
                req_indices=req_indices,
                req_ids=req_ids,
                n_prev_sealed_list=n_prev_sealed_list,
            )

        max_cols = k_out + 1
        self._ensure_decode_gpu_tables(bsz, max_cols)
        bt_contig = self._dec_bt_flat[: bsz * max_cols].view(bsz, max_cols)
        bt_contig.zero_()
        if k_out > 0:
            bt_contig[:, :k_out] = phys_2d if phys_2d is not None else self.v2p[s_idx, sel_vblks_2d]
        bt_contig.scatter_(1, n_sel_gpu.unsqueeze(1), phys_tails.to(torch.int32).unsqueeze(1))

        self._dec_seq_gpu[:bsz].copy_(sparse_seq_lens_gpu)
        max_k = 0 if max_sparse_s > self.pa_zero_maxk_threshold else max_sparse_s
        q_in = q_dec if q_dec.stride(-1) == 1 else q_dec.contiguous()
        _fa2_cuda.paged_attention(
            out_dec,
            q_in.unsqueeze(1),
            hot_k,
            hot_v,
            scale,
            bt_contig,
            self._dec_seq_gpu[:bsz],
            alibi_slopes,
            kv_cache_dtype,
            k_scale,
            v_scale,
            max_k,
        )

    def handle_layer_forward(
        self,
        *,
        layer_idx: int,
        query: torch.Tensor,
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        attn_metadata: Any,
        output: torch.Tensor,
        scale: float,
        alibi_slopes: Optional[torch.Tensor],
        kv_cache_dtype: str,
        k_scale: Optional[torch.Tensor],
        v_scale: Optional[torch.Tensor],
    ) -> torch.Tensor:
        s_idx = int(layer_idx) - self.dense_first_k
        if s_idx < 0 or s_idx >= self.num_sparse_layers:
            raise IndexError(f"Invalid sparse layer_idx={layer_idx} (s_idx={s_idx})")

        hot_k, hot_v = kv_cache
        if self._hot_kv_ref is None:
            self._hot_kv_ref = (hot_k, hot_v)

        req_ids: List[str] = attn_metadata.hygon_p3_req_ids
        q_starts_np: np.ndarray = attn_metadata.hygon_p3_q_starts_np
        seq_lens_np: np.ndarray = attn_metadata.hygon_p3_seq_lens_np
        num_computed_np: np.ndarray = attn_metadata.hygon_p3_num_computed_np
        block_table_np: np.ndarray = attn_metadata.hygon_p3_block_table_np
        prompt_lens_np: Optional[np.ndarray] = getattr(attn_metadata, "hygon_p3_prompt_lens_np", None)

        num_reqs = len(req_ids)
        self.update_peak_active_requests(num_reqs)
        ks = k_scale if k_scale is not None else self._dummy_scale
        vs = v_scale if v_scale is not None else self._dummy_scale

        decode_indices: List[int] = []
        decode_tok_pos: List[int] = []

        for b_idx in range(num_reqs):
            q0 = int(q_starts_np[b_idx])
            q1 = int(q_starts_np[b_idx + 1])
            q_len = q1 - q0
            if q_len <= 0:
                continue
            rid = req_ids[b_idx]
            num_prev = int(num_computed_np[b_idx])
            s_len = int(seq_lens_np[b_idx])
            if prompt_lens_np is not None:
                p_len = int(prompt_lens_np[b_idx])
                self._req_prompt_len[rid] = p_len
            else:
                p_len = self._req_prompt_len.get(rid, s_len)

            # Prompt suffix tokens (even q_len == 1 when num_prev < p_len) MUST take prefill path.
            is_decode_tok = q_len == 1 and num_prev >= p_len and num_prev > 0
            if is_decode_tok:
                decode_indices.append(b_idx)
                decode_tok_pos.append(q0)
                continue

            assert key is not None and value is not None
            self._sync_pending_prefetch()
            self._layer_epoch += 1
            n_total = (s_len + self.block_size - 1) // self.block_size
            row_blks = block_table_np[b_idx, :n_total].tolist()
            is_final = s_len >= p_len

            out_req = self._run_prefill_layer_one(
                s_idx=s_idx,
                req_id=rid,
                req_vblks_cpu=row_blks,
                num_prev=num_prev,
                q_req=query[q0:q1],
                k_req=key[q0:q1],
                v_req=value[q0:q1],
                hot_k=hot_k,
                hot_v=hot_v,
                scale=scale,
                kv_cache_dtype=kv_cache_dtype,
                k_scale=ks,
                v_scale=vs,
                is_final_prompt_chunk=is_final,
            )
            output[q0:q1].copy_(out_req)

        if decode_indices:
            assert key is not None and value is not None
            if len(decode_indices) == num_reqs and decode_tok_pos == list(range(num_reqs)):
                q_dec = query[:num_reqs]
                k_dec = key[:num_reqs]
                v_dec = value[:num_reqs]
                out_dec = output[:num_reqs]
                contiguous_dec = True
            else:
                pos_t = torch.tensor(decode_tok_pos, dtype=torch.long, device=self.device)
                q_dec = query[pos_t]
                k_dec = key[pos_t]
                v_dec = value[pos_t]
                out_dec = torch.empty_like(q_dec, memory_format=torch.contiguous_format)
                contiguous_dec = False

            self._run_decode_layer_batch(
                s_idx=s_idx,
                req_indices=decode_indices,
                req_ids=req_ids,
                q_dec=q_dec,
                k_dec=k_dec,
                v_dec=v_dec,
                out_dec=out_dec,
                hot_k=hot_k,
                hot_v=hot_v,
                block_table_np=block_table_np,
                seq_lens_np=seq_lens_np,
                scale=scale,
                alibi_slopes=alibi_slopes,
                kv_cache_dtype=kv_cache_dtype,
                k_scale=ks,
                v_scale=vs,
                attn_metadata=attn_metadata,
            )
            if not contiguous_dec:
                pos_t = torch.tensor(decode_tok_pos, dtype=torch.long, device=self.device)
                output[pos_t] = out_dec

        if s_idx == self.num_sparse_layers - 1:
            now = time.perf_counter()
            if (not decode_indices) or (now - self._last_snap_ts) >= 0.25:
                self._last_snap_ts = now
                self.hub.write_stats_snapshot()

        return output

    def get_stats(self, *, include_hub: bool = True) -> Dict[str, Any]:
        s1_acc = int(self.stats["step1_block_accesses"])
        st_acc = int(self.stats["steady_block_accesses"])
        tail_count = int((self.slot_last_used >= _ACTIVE_TAIL_TS).sum().item())
        hot_used = int((self.slot_last_used > 0).sum().item())
        snap: Dict[str, Any] = {
            **self.stats,
            "num_layers": self.num_layers,
            "dense_first_k": self.dense_first_k,
            "num_sparse_layers": self.num_sparse_layers,
            "max_virtual_blocks": self.max_virtual_blocks,
            "hot_pool_slots": self.hot_pool_slots,
            "hot_pool_used_slots": hot_used,
            "hot_pool_tail_slots": tail_count,
            "hot_pool_gib": round(self.hot_pool_slots * self.layer_slice_bytes / (1024 ** 3), 4),
            "summary_index_mib": round(self.summary_index.allocated_bytes / (1024.0 * 1024.0), 2),
            "k_budget": self.k_budget,
            "sparse_prefix_prefill_k": self.sparse_prefix_prefill_k,
            "tail_warmup_tokens": self.tail_warmup_tokens,
            "decode_select_stride": self.decode_select_stride,
            "enable_lookahead_prefetch": self.enable_lookahead_prefetch,
            "step1_hbm_hit_rate": round(self.stats["step1_hbm_hits"] / s1_acc, 4) if s1_acc else 0.0,
            "steady_hbm_hit_rate": round(self.stats["steady_hbm_hits"] / st_acc, 4) if st_acc else 0.0,
            "decode_h2d_mib": round(self.stats["decode_h2d_bytes"] / (1024.0 * 1024.0), 4),
            "decode_d2h_mib": round(self.stats["decode_d2h_bytes"] / (1024.0 * 1024.0), 4),
            "prefill_archive_d2h_gib": round(
                self.stats["prefill_archive_d2h_bytes"] / (1024 ** 3), 4
            ),
        }
        if include_hub:
            snap["hub"] = self.hub.get_stats()
        return snap

    def close(self) -> None:
        self._sync_pending_prefetch()
        self.hub.close()


class HygonUnifiedSparseKVConnector(KVConnectorBase_V1):
    """Unified Stage P4 `KVConnectorBase_V1`: handles Dense layers 0..1 & coordinates Sparse 2..35."""

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        self.hub = get_or_create_unified_hub(vllm_config)
        self._block_size = int(vllm_config.cache_config.block_size)

        # Scheduler tracking state
        self._local_matched_blocks: Dict[str, int] = {}
        self._req_local_matched: Dict[str, int] = {}
        self._matched_candidates: Dict[str, Tuple[int, int, List[str]]] = {}
        self._pending_loads: Dict[str, Tuple[int, int, List[str]]] = {}
        self._active_requests: Dict[str, "Request"] = {}
        self._req_block_ids: Dict[str, List[int]] = {}
        self._req_hashes: Dict[str, List[str]] = {}
        self._req_known_unmatched: Dict[str, int] = {}

        # Worker runtime state (Dense layers 0 .. dense_first_k - 1)
        self._layer_names: List[str] = []
        self._layer_name_to_idx: Dict[str, int] = {}
        self._dense_kv_flats: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._load_stream: Optional[torch.cuda.Stream] = None
        self._save_stream: Optional[torch.cuda.Stream] = None
        self._load_done_events: List[torch.cuda.Event] = []
        self._compute_ready_events: List[torch.cuda.Event] = []
        self._gpu_load_buf: Optional[torch.Tensor] = None
        self._gpu_save_k: Optional[torch.Tensor] = None
        self._gpu_save_v: Optional[torch.Tensor] = None
        self._gpu_buf_cap: int = 0
        self._active_load: Optional[Tuple[List[str], torch.Tensor]] = None
        self._active_save: Optional[Tuple[List[Tuple[str, int, bool]], torch.Tensor]] = None

    def _ensure_req_hashes(self, req_id: str, token_ids: Sequence[int], upto_blocks: int) -> List[str]:
        hashes = self._req_hashes.setdefault(req_id, [])
        cur = len(hashes)
        if cur >= upto_blocks:
            return hashes
        prev = hashes[-1] if cur > 0 else None
        for b_idx in range(cur, upto_blocks):
            start = b_idx * self._block_size
            chunk = token_ids[start : start + self._block_size]
            h = compute_prefix_hash(prev, chunk)
            hashes.append(h)
            prev = h
        return hashes

    # ------------------------------------------------------------------
    # Scheduler-side methods
    # ------------------------------------------------------------------

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        token_ids = getattr(request, "all_token_ids", None) or request.prompt_token_ids
        total_tokens = len(token_ids)
        max_match_blocks = max(0, (total_tokens - 1) // self._block_size)
        start_blk = int(num_computed_tokens) // self._block_size
        self._local_matched_blocks[request.request_id] = start_blk
        if max_match_blocks <= start_blk:
            self._matched_candidates.pop(request.request_id, None)
            return 0, False

        hashes = self._ensure_req_hashes(request.request_id, token_ids, max_match_blocks)
        matched_hashes: List[str] = []
        with self.hub.lock:
            for b_idx in range(start_blk, max_match_blocks):
                h = hashes[b_idx]
                rec = self.hub.records.get(h)
                if rec is None or not rec.is_ready_for_load():
                    break
                matched_hashes.append(h)

        if not matched_hashes:
            self._matched_candidates.pop(request.request_id, None)
            return 0, False

        end_blk = start_blk + len(matched_hashes)
        self._matched_candidates[request.request_id] = (start_blk, end_blk, matched_hashes)
        return len(matched_hashes) * self._block_size, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        self._active_requests[req_id] = request
        self._req_block_ids[req_id] = list(blocks.get_block_ids()[0])

        local_blks = self._local_matched_blocks.pop(req_id, 0)
        self._req_local_matched[req_id] = local_blks
        token_ids = getattr(request, "all_token_ids", None) or request.prompt_token_ids

        if local_blks > 0:
            local_hashes = self._ensure_req_hashes(req_id, token_ids, local_blks)
            self.hub.pin_blocks_for_request(req_id, local_hashes[:local_blks], increment_reuse=True)

        cand = self._matched_candidates.pop(req_id, None)
        if num_external_tokens > 0 and cand is not None:
            start_blk, end_blk, matched_hashes = cand
            expected = num_external_tokens // self._block_size
            if len(matched_hashes) > expected:
                matched_hashes = matched_hashes[:expected]
                end_blk = start_blk + len(matched_hashes)
            self.hub.pin_blocks_for_request(req_id, matched_hashes, increment_reuse=True)
            self._pending_loads[req_id] = (start_blk, end_blk, matched_hashes)

    def build_connector_meta(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> HygonUnifiedConnectorMetadata:
        meta = HygonUnifiedConnectorMetadata()
        with self.hub.lock:
            self.hub.step += 1

        queued_save_hashes: set[str] = set()

        def _queue_saves(
            req_id: str,
            token_ids: Sequence[int],
            blk_ids: Sequence[int],
            num_comp: int,
            num_sched: int,
            *,
            send_all_hashes: bool = True,
        ) -> None:
            old_full = int(num_comp) // self._block_size
            new_full = min(
                (int(num_comp) + int(num_sched)) // self._block_size,
                len(blk_ids),
                len(token_ids) // self._block_size,
            )
            hashes = self._ensure_req_hashes(req_id, token_ids, new_full)
            if hashes and (send_all_hashes or new_full > old_full):
                meta.req_sealed_hashes[req_id] = list(hashes)
            if new_full <= old_full:
                return
            self.hub.pin_blocks_for_request(req_id, hashes[old_full:new_full], increment_reuse=False)
            with self.hub.lock:
                for b_idx in range(old_full, new_full):
                    h = hashes[b_idx]
                    rec = self.hub.records.get(h)
                    if rec is not None and rec.is_ready_for_load():
                        rec.last_access_step = self.hub.step
                        continue
                    if h in queued_save_hashes:
                        continue
                    queued_save_hashes.add(h)
                    meta.save_blocks.append((h, int(blk_ids[b_idx]), False))

        # 1. Newly scheduled requests
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            blk_ids = list(new_req.block_ids[0])
            self._req_block_ids[req_id] = blk_ids

            req_obj = self._active_requests.get(req_id)
            toks = (
                getattr(req_obj, "all_token_ids", None)
                if req_obj is not None
                else None
            ) or new_req.prompt_token_ids

            local_blks = self._req_local_matched.pop(req_id, 0)
            if local_blks > 0:
                l_hashes = self._ensure_req_hashes(req_id, toks, local_blks)
                for b_idx in range(min(local_blks, len(blk_ids))):
                    meta.bind_blocks.append((int(blk_ids[b_idx]), l_hashes[b_idx]))

            pending = self._pending_loads.pop(req_id, None)
            total_matched = local_blks
            if pending is not None:
                start_blk, end_blk, matched_hashes = pending
                for offset, h in enumerate(matched_hashes):
                    meta.load_blocks.append((h, int(blk_ids[start_blk + offset])))
                total_matched = max(total_matched, end_blk)

            for vb in blk_ids[total_matched:]:
                meta.unbind_blocks.append(int(vb))

            num_sched = int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
            _queue_saves(
                req_id,
                toks,
                blk_ids,
                new_req.num_computed_tokens,
                num_sched,
                send_all_hashes=True,
            )

        # 2. Running / chunked / resumed requests
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            new_blks = [int(b) for b in cached.new_block_ids[i][0]]
            req_obj = self._active_requests.get(req_id)
            toks = (
                getattr(req_obj, "all_token_ids", None)
                if req_obj is not None
                else None
            ) or []

            if cached.resumed_from_preemption[i]:
                blk_ids = list(new_blks)
                self._req_block_ids[req_id] = blk_ids
                local_blks = self._req_local_matched.pop(req_id, 0)
                if local_blks > 0 and toks:
                    l_hashes = self._ensure_req_hashes(req_id, toks, local_blks)
                    for b_idx in range(min(local_blks, len(blk_ids))):
                        meta.bind_blocks.append((int(blk_ids[b_idx]), l_hashes[b_idx]))
                pending = self._pending_loads.pop(req_id, None)
                total_matched = local_blks
                if pending is not None:
                    start_blk, end_blk, matched_hashes = pending
                    for offset, h in enumerate(matched_hashes):
                        meta.load_blocks.append((h, int(blk_ids[start_blk + offset])))
                    total_matched = max(total_matched, end_blk)
                for vb in blk_ids[total_matched:]:
                    meta.unbind_blocks.append(int(vb))
            else:
                blk_ids = self._req_block_ids.setdefault(req_id, [])
                blk_ids.extend(new_blks)
                for vb in new_blks:
                    meta.unbind_blocks.append(int(vb))

            if req_obj is not None:
                toks = getattr(req_obj, "all_token_ids", None) or req_obj.prompt_token_ids
                num_comp = int(cached.num_computed_tokens[i])
                num_sched = int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
                _queue_saves(
                    req_id,
                    toks,
                    blk_ids,
                    num_comp,
                    num_sched,
                    send_all_hashes=bool(cached.resumed_from_preemption[i]),
                )

        # 3. Clean up finished request tracking
        for fin_id in scheduler_output.finished_req_ids:
            self._active_requests.pop(fin_id, None)
            self._req_block_ids.pop(fin_id, None)
            self._req_hashes.pop(fin_id, None)
            self._pending_loads.pop(fin_id, None)
            self._matched_candidates.pop(fin_id, None)
            self._local_matched_blocks.pop(fin_id, None)
            self._req_local_matched.pop(fin_id, None)
            self.hub.unpin_request(fin_id)

        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        req_id = request.request_id
        self._active_requests.pop(req_id, None)
        self._req_block_ids.pop(req_id, None)
        self._req_hashes.pop(req_id, None)
        self._pending_loads.pop(req_id, None)
        self._matched_candidates.pop(req_id, None)
        self._local_matched_blocks.pop(req_id, None)
        self._req_local_matched.pop(req_id, None)
        self.hub.unpin_request(req_id)
        return False, None

    # ------------------------------------------------------------------
    # Worker-side methods (Dense layers 0..dense_first_k-1 + planner sync)
    # ------------------------------------------------------------------

    def _ensure_gpu_buffers(self, needed_blocks: int, device: torch.device) -> None:
        if needed_blocks <= self._gpu_buf_cap:
            return
        cap = max(int(needed_blocks), self.hub.max_batch_blocks)
        self._gpu_load_buf = torch.empty(
            (self.hub.dense_first_k, cap, 2, self.hub.half_elems),
            dtype=self.hub.dtype,
            device=device,
        )
        self._gpu_save_k = torch.empty(
            (self.hub.dense_first_k, cap, self.hub.half_elems),
            dtype=self.hub.dtype,
            device=device,
        )
        self._gpu_save_v = torch.empty(
            (self.hub.dense_first_k, cap, self.hub.half_elems),
            dtype=self.hub.dtype,
            device=device,
        )
        self._gpu_buf_cap = cap

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._layer_names = list(kv_caches.keys())
        self._layer_name_to_idx = {name: i for i, name in enumerate(self._layer_names)}
        self._dense_kv_flats = []

        device: Optional[torch.device] = None
        for l_idx, name in enumerate(self._layer_names):
            kv = kv_caches[name]
            k_cache, v_cache = kv[0], kv[1]
            if device is None:
                device = k_cache.device
            if l_idx < self.hub.dense_first_k:
                num_blocks = int(k_cache.shape[0])
                k_flat = k_cache.reshape(num_blocks, self.hub.half_elems)
                v_flat = v_cache.reshape(num_blocks, self.hub.half_elems)
                self._dense_kv_flats.append((k_flat, v_flat))

        if device is not None and device.type == "cuda":
            self._load_stream = torch.cuda.Stream(device=device)
            self._save_stream = torch.cuda.Stream(device=device)
            self._load_done_events = [torch.cuda.Event() for _ in range(self.hub.dense_first_k)]
            self._compute_ready_events = [torch.cuda.Event() for _ in range(self.hub.dense_first_k)]
            self._ensure_gpu_buffers(self.hub.max_batch_blocks, device)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, HygonUnifiedConnectorMetadata):
            self._active_load = None
            return

        if self.hub._planner is not None:
            self.hub._planner.apply_step_connector_meta(meta)

        if not meta.load_blocks:
            self._active_load = None
            return

        if not self._dense_kv_flats:
            raise RuntimeError("register_kv_caches must be called before start_load_kv")

        m = len(meta.load_blocks)
        device = self._dense_kv_flats[0][0].device
        self._ensure_gpu_buffers(m, device)

        load_keys: List[str] = []
        dst_ids: List[int] = []
        with self.hub.lock:
            for b_hash, dst_blk in meta.load_blocks:
                rec = self.hub.records.get(b_hash)
                if rec is None or not rec.is_ready_for_load():
                    raise RuntimeError(f"Matched external block {b_hash[:12]} missing from UnifiedHub")
                rec.in_flight_refs += 1
                rec.last_access_step = self.hub.step
                load_keys.append(b_hash)
                dst_ids.append(int(dst_blk))

        dst_ids_gpu = torch.tensor(dst_ids, dtype=torch.long, device=device)
        self._active_load = (load_keys, dst_ids_gpu)

    def wait_for_layer_load(self, layer_name: str) -> None:
        plan = self._active_load
        if plan is None:
            return
        layer_idx = self._layer_name_to_idx[layer_name]
        if layer_idx >= self.hub.dense_first_k:
            return

        load_keys, dst_ids_gpu = plan
        m = len(load_keys)
        k_flat, v_flat = self._dense_kv_flats[layer_idx]
        assert self._gpu_load_buf is not None
        gpu_slice = self._gpu_load_buf[layer_idx, :m]

        if self._load_stream is not None and gpu_slice.device.type == "cuda":
            self._load_stream.wait_stream(torch.cuda.current_stream())
        self.hub.fetch_layer_to_contiguous_gpu(
            layer_idx, load_keys, gpu_slice, stream=self._load_stream
        )
        k_flat.index_copy_(0, dst_ids_gpu, gpu_slice[:, 0, :].contiguous())
        v_flat.index_copy_(0, dst_ids_gpu, gpu_slice[:, 1, :].contiguous())

        if layer_idx == self.hub.dense_first_k - 1:
            with self.hub.lock:
                for b_hash in load_keys:
                    rec = self.hub.records.get(b_hash)
                    if rec is not None:
                        rec.in_flight_refs = max(0, rec.in_flight_refs - 1)
                self.hub.stats["dense_load_calls"] += 1
            self._active_load = None

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, HygonUnifiedConnectorMetadata) or not meta.save_blocks:
            return
        layer_idx = self._layer_name_to_idx[layer_name]
        if layer_idx >= self.hub.dense_first_k:
            return

        if layer_idx == 0:
            s = len(meta.save_blocks)
            device = self._dense_kv_flats[0][0].device
            self._ensure_gpu_buffers(s, device)
            src_ids = [int(src_blk) for _, src_blk, _ in meta.save_blocks]
            with self.hub.lock:
                for b_hash, _, is_shared in meta.save_blocks:
                    rec = self.hub.get_or_create_record_locked(
                        b_hash, is_persistent=True, is_shared_prefix=bool(is_shared)
                    )
                    rec.in_flight_refs += 1
            src_ids_gpu = torch.tensor(src_ids, dtype=torch.long, device=device)
            self._active_save = (list(meta.save_blocks), src_ids_gpu)

        plan = self._active_save
        if plan is None:
            return
        save_blocks, src_ids_gpu = plan
        s = len(save_blocks)
        k_flat, v_flat = self._dense_kv_flats[layer_idx]
        assert self._gpu_save_k is not None and self._gpu_save_v is not None
        k_buf = self._gpu_save_k[layer_idx, :s]
        v_buf = self._gpu_save_v[layer_idx, :s]

        torch.index_select(k_flat, 0, src_ids_gpu, out=k_buf)
        torch.index_select(v_flat, 0, src_ids_gpu, out=v_buf)
        if self._save_stream is not None and self._compute_ready_events:
            self._compute_ready_events[layer_idx].record(torch.cuda.current_stream())
            self._save_stream.wait_event(self._compute_ready_events[layer_idx])
        keys = [b_hash for b_hash, _, _ in save_blocks]
        self.hub.archive_layer_from_gpu(
            layer_idx,
            keys,
            k_buf,
            v_buf,
            is_persistent_flags=[True] * s,
            stream=self._save_stream,
        )

    def wait_for_save(self) -> None:
        plan = self._active_save
        if plan is None:
            return
        save_blocks, _ = plan
        if self._save_stream is not None:
            self._save_stream.synchronize()
        with self.hub.lock:
            for b_hash, _, _ in save_blocks:
                rec = self.hub.records.get(b_hash)
                if rec is not None:
                    rec.in_flight_refs = max(0, rec.in_flight_refs - 1)
            self.hub.stats["dense_save_calls"] += 1
            self.hub.stats["blocks_saved"] += len(save_blocks)
        self._active_save = None
        self.hub.write_stats_snapshot()


__all__ = [
    "HygonUnifiedConnectorMetadata",
    "HygonUnifiedSparseKVConnector",
    "UnifiedBlockRecord",
    "UnifiedPrefixSparsePlanner",
    "UnifiedTieredSparseHub",
    "clear_unified_hubs",
    "get_or_create_unified_hub",
    "parse_p4_env_config",
]
