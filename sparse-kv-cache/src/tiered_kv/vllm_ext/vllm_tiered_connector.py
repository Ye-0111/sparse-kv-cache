"""MFlashKV-style 3-Tier KVConnectorBase_V1 (HBM <-> Pinned DDR <-> Flat NVMe O_DIRECT SSD)."""

from __future__ import annotations

import atexit
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import torch

from tiered_kv.block_meta import compute_prefix_hash
from tiered_kv.vllm_ext.flat_ssd_io import (
    AsyncIOHandle,
    FlatSSDBlockStore,
    allocate_aligned_pinned_bytes,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

_HUB_LOCK = threading.Lock()
_HUB_REGISTRY: Dict[str, "TieredCacheHub"] = {}


def _contiguous_slot_runs(slots: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Group `(slot_list)` into `(start_slot, count, src_offset)` contiguous runs."""
    if not slots:
        return []
    runs: List[Tuple[int, int, int]] = []
    r_start = int(slots[0])
    r_cnt = 1
    src_off = 0
    for idx in range(1, len(slots)):
        s = int(slots[idx])
        if s == r_start + r_cnt:
            r_cnt += 1
        else:
            runs.append((r_start, r_cnt, src_off))
            r_start = s
            r_cnt = 1
            src_off = idx
    runs.append((r_start, r_cnt, src_off))
    return runs


@dataclass
class HygonTieredConnectorMetadata(KVConnectorMetadata):
    """Per-step scheduler plan passed to Worker `HygonTieredKVConnector`."""

    load_blocks: List[Tuple[str, int]] = field(default_factory=list)
    save_blocks: List[Tuple[str, int, bool]] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.load_blocks and not self.save_blocks


@dataclass
class TieredBlockRecord:
    """Global control-plane residency record for one SEALED prefix-hashed KV block."""

    block_hash: str
    ddr_slot: int = -1
    ssd_slots: Optional[List[int]] = None  # length == num_layers
    ref_count: int = 1
    is_shared_prefix: bool = False
    last_access_step: int = 0
    in_flight_refs: int = 0
    ssd_write_handle: Optional[AsyncIOHandle] = None

    @property
    def in_ddr(self) -> bool:
        return self.ddr_slot >= 0

    @property
    def in_ssd(self) -> bool:
        return self.ssd_slots is not None and (
            self.ssd_write_handle is None or self.ssd_write_handle.is_done()
        )

    @property
    def is_resident(self) -> bool:
        return self.ddr_slot >= 0 or self.ssd_slots is not None


class TieredCacheHub:
    """Shared in-process Tier-1 (4K-aligned Pinned DDR) + Tier-2 (Flat O_DIRECT SSD) hub."""

    def __init__(
        self,
        *,
        hub_key: str,
        num_layers: int,
        layer_slice_bytes: int,
        dtype: torch.dtype,
        ddr_max_blocks: int = 256,
        ssd_max_blocks: int = 4096,
        ssd_cache_dir: str | Path = "/workspace/logs/p2_ssd_cache",
        ssd_queue_depth: int = 8,
        ssd_max_coalesce_bytes: int = 4 * 1024 * 1024,
        ssd_io_mode: str = "o_direct",
        eviction_policy: str = "ref_lru",
        async_clean_ssd: bool = True,
        staging_ring_layers: int = 8,
        max_batch_blocks: int = 576,
        stats_out_path: Optional[str | Path] = None,
        cleanup_ssd_on_close: bool = True,
    ) -> None:
        if num_layers <= 0 or layer_slice_bytes <= 0:
            raise ValueError("num_layers and layer_slice_bytes must be positive")
        if eviction_policy not in ("lru", "ref_lru"):
            raise ValueError(f"Unsupported eviction_policy={eviction_policy!r}")
        if ddr_max_blocks < 0:
            raise ValueError(f"ddr_max_blocks must be >= 0, got {ddr_max_blocks}")

        self.hub_key = hub_key
        self.num_layers = int(num_layers)
        self.layer_slice_bytes = int(layer_slice_bytes)
        self.dtype = dtype
        self.elem_bytes = int(torch.tensor([], dtype=dtype).element_size())
        self.half_elems = self.layer_slice_bytes // (2 * self.elem_bytes)
        if self.half_elems * 2 * self.elem_bytes != self.layer_slice_bytes:
            raise ValueError(
                f"layer_slice_bytes={layer_slice_bytes} must be divisible by 2 * {self.elem_bytes}"
            )

        self.ddr_max_blocks = int(ddr_max_blocks)
        self.ssd_max_blocks = int(ssd_max_blocks)
        self.eviction_policy = eviction_policy
        self.async_clean_ssd = bool(async_clean_ssd)
        self.staging_ring_layers = max(1, min(int(staging_ring_layers), self.num_layers))
        self.max_batch_blocks = max(1, int(max_batch_blocks))
        self.stats_out_path = Path(stats_out_path) if stats_out_path else None

        self.lock = threading.RLock()
        self.step: int = 0
        self.records: Dict[str, TieredBlockRecord] = {}
        self._closed: bool = False

        # Layer-major 4 KiB-aligned Pinned DDR Pool:
        # [num_layers, ddr_max_blocks, 2, half_elems]
        self._ddr_backing: Optional[torch.Tensor] = None
        self.ddr_pool: Optional[torch.Tensor] = None
        self._ddr_base_ptr: int = 0
        self._free_ddr_slots: List[int] = list(range(self.ddr_max_blocks))
        if self.ddr_max_blocks > 0:
            total_ddr_bytes = self.num_layers * self.ddr_max_blocks * self.layer_slice_bytes
            self._ddr_backing, aligned_ddr, self._ddr_base_ptr = allocate_aligned_pinned_bytes(
                total_ddr_bytes, pin_memory=True
            )
            self.ddr_pool = aligned_ddr.view(self.dtype).view(
                self.num_layers, self.ddr_max_blocks, 2, self.half_elems
            )

        # 4 KiB-aligned Pinned Staging Rings for O_DIRECT SSD <-> GPU streaming
        self._load_ring_backing: Optional[torch.Tensor] = None
        self.load_ring: Optional[torch.Tensor] = None
        self._load_ring_ptr: int = 0
        self._save_ring_backing: Optional[torch.Tensor] = None
        self.save_ring: Optional[torch.Tensor] = None
        self._save_ring_ptr: int = 0
        self._ring_capacity_blocks: int = 0
        self.ensure_ring_capacity(self.max_batch_blocks)

        # Single flat O_DIRECT NVMe SSD pool: slot unit = single-layer block (e.g. 256 KiB)
        max_ssd_layer_slots = (
            self.ssd_max_blocks * self.num_layers if self.ssd_max_blocks > 0 else None
        )
        safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in hub_key)[:48]
        self.ssd_store: Optional[FlatSSDBlockStore] = None
        if self.ssd_max_blocks > 0:
            self.ssd_store = FlatSSDBlockStore(
                cache_dir=ssd_cache_dir,
                slot_bytes=self.layer_slice_bytes,
                max_slots=max_ssd_layer_slots,
                queue_depth=ssd_queue_depth,
                max_coalesce_bytes=ssd_max_coalesce_bytes,
                io_mode=ssd_io_mode,
                filename=f"flat_kv_{safe_tag}_{os.getpid()}.bin",
                cleanup_on_close=cleanup_ssd_on_close,
            )

        # Telemetry counters
        self.stats: Dict[str, Any] = {
            "blocks_saved": 0,
            "blocks_loaded_ddr": 0,
            "blocks_loaded_ssd": 0,
            "ddr_evictions": 0,
            "clean_evict_drops": 0,
            "dirty_evict_spills": 0,
            "ssd_evictions": 0,
            "d2h_bytes": 0,
            "h2d_bytes": 0,
            "load_calls": 0,
            "save_calls": 0,
            "total_load_wall_ms": 0.0,
            "total_save_wall_ms": 0.0,
            "total_ssd_read_wait_ms": 0.0,
        }

        atexit.register(self.close)

    def ensure_ring_capacity(self, needed_blocks: int) -> None:
        """Ensure 4K-aligned Pinned load/save staging rings fit `needed_blocks` per layer."""
        if needed_blocks <= self._ring_capacity_blocks:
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
        self._ring_capacity_blocks = cap

    def ddr_ptr(self, layer_idx: int, ddr_slot: int) -> int:
        return (
            self._ddr_base_ptr
            + (layer_idx * self.ddr_max_blocks + ddr_slot) * self.layer_slice_bytes
        )

    def load_ring_ptr(self, ring_idx: int, batch_pos: int) -> int:
        return (
            self._load_ring_ptr
            + (ring_idx * self._ring_capacity_blocks + batch_pos) * self.layer_slice_bytes
        )

    def save_ring_ptr(self, buf_idx: int, batch_pos: int) -> int:
        return (
            self._save_ring_ptr
            + (buf_idx * self._ring_capacity_blocks + batch_pos) * self.layer_slice_bytes
        )

    def _eviction_key(self, rec: TieredBlockRecord) -> Tuple[int, ...]:
        if self.eviction_policy == "ref_lru":
            shared_prio = 1 if (rec.is_shared_prefix or rec.ref_count > 1) else 0
            return (shared_prio, int(rec.ref_count), int(rec.last_access_step))
        return (int(rec.last_access_step),)

    def _allocate_ssd_block_slots(self) -> List[int]:
        """Allocate `num_layers` single-layer SSD slots (evicting cold SSD blocks if full)."""
        assert self.ssd_store is not None
        try:
            return self.ssd_store.allocate_extent(self.num_layers)
        except RuntimeError:
            # Evict lowest-priority SSD-resident block and retry
            with self.lock:
                cands = [
                    r
                    for r in self.records.values()
                    if r.ssd_slots is not None and r.in_flight_refs == 0 and r.ddr_slot < 0
                ]
                if not cands:
                    cands = [
                        r
                        for r in self.records.values()
                        if r.ssd_slots is not None and r.in_flight_refs == 0
                    ]
                if not cands:
                    raise
                victim = min(cands, key=self._eviction_key)
                if victim.ssd_write_handle is not None:
                    victim.ssd_write_handle.wait()
                    victim.ssd_write_handle = None
                assert victim.ssd_slots is not None
                self.ssd_store.free_slots(victim.ssd_slots)
                victim.ssd_slots = None
                self.stats["ssd_evictions"] += 1
                if not victim.is_resident:
                    self.records.pop(victim.block_hash, None)
            return self.ssd_store.allocate_extent(self.num_layers)

    def _evict_one_ddr_locked(self) -> int:
        """Evict one DDR slot (clean-drop in 0 ms if SSD copy exists, else spill to SSD)."""
        cands = [
            r
            for r in self.records.values()
            if r.ddr_slot >= 0 and r.in_flight_refs == 0
        ]
        if not cands:
            raise RuntimeError(
                "Pinned DDR pool exhausted and all DDR blocks are currently pinned in-flight"
            )
        victim = min(cands, key=self._eviction_key)
        freed_slot = victim.ddr_slot

        if victim.ssd_write_handle is not None:
            victim.ssd_write_handle.wait()
            victim.ssd_write_handle = None

        if victim.ssd_slots is not None:
            # Clean-Evict: already durable on SSD -> drop DDR slot in 0.00 ms!
            self.stats["clean_evict_drops"] += 1
        elif self.ssd_store is not None:
            # Dirty-Evict fallback (only if async_clean_ssd was False): write all layers to SSD
            ssd_slots = self._allocate_ssd_block_slots()
            items = [(ssd_slots[l_idx], self.ddr_ptr(l_idx, freed_slot)) for l_idx in range(self.num_layers)]
            self.ssd_store.write_batch(items, coalesce=False)
            victim.ssd_slots = ssd_slots
            self.stats["dirty_evict_spills"] += 1
        else:
            # No SSD configured: drop cold DDR block cleanly
            self.stats["clean_evict_drops"] += 1

        victim.ddr_slot = -1
        self.stats["ddr_evictions"] += 1
        if not victim.is_resident:
            self.records.pop(victim.block_hash, None)
        return freed_slot

    def reserve_ddr_slots(self, count: int) -> List[int]:
        """Allocate `count` DDR slots, evicting cold blocks as needed (cannot exceed ddr_max_blocks)."""
        if count <= 0:
            return []
        if count > self.ddr_max_blocks:
            raise RuntimeError(
                f"Requested {count} DDR slots in one step > ddr_max_blocks={self.ddr_max_blocks}"
            )
        with self.lock:
            slots: List[int] = []
            while len(slots) < count:
                if self._free_ddr_slots:
                    slots.append(self._free_ddr_slots.pop(0))
                else:
                    slots.append(self._evict_one_ddr_locked())
            return slots

    def schedule_async_clean_ssd(self, records: Sequence[TieredBlockRecord]) -> Optional[AsyncIOHandle]:
        """Issue non-blocking background O_DIRECT writes for newly sealed DDR blocks (Clean-Evict)."""
        if not self.async_clean_ssd or self.ssd_store is None or not records:
            return None
        items: List[Tuple[int, int]] = []
        target_recs: List[TieredBlockRecord] = []
        with self.lock:
            for rec in records:
                if rec.ddr_slot < 0 or rec.ssd_slots is not None:
                    continue
                rec.ssd_slots = [0] * self.num_layers
                target_recs.append(rec)

        if not target_recs:
            return None

        # Allocate per-layer contiguous SSD extents so all S blocks at layer l sit adjacent on LBA!
        n_recs = len(target_recs)
        for l_idx in range(self.num_layers):
            ext_slots = self.ssd_store.allocate_extent(n_recs)
            for j, rec in enumerate(target_recs):
                assert rec.ssd_slots is not None
                rec.ssd_slots[l_idx] = ext_slots[j]
                items.append((ext_slots[j], self.ddr_ptr(l_idx, rec.ddr_slot)))

        handle = self.ssd_store.issue_write_batch(items, coalesce=True)
        with self.lock:
            for rec in target_recs:
                rec.ssd_write_handle = handle
        return handle

    def evict_all_ddr_to_ssd(self) -> int:
        """Flush any pending SSD writes and evict all DDR slots (test helper for pure-SSD verify)."""
        with self.lock:
            count = 0
            for rec in list(self.records.values()):
                if rec.ssd_write_handle is not None:
                    rec.ssd_write_handle.wait()
                    rec.ssd_write_handle = None
                if rec.ddr_slot >= 0:
                    slot = rec.ddr_slot
                    if rec.ssd_slots is None and self.ssd_store is not None:
                        ssd_slots = self._allocate_ssd_block_slots()
                        items = [
                            (ssd_slots[l_idx], self.ddr_ptr(l_idx, slot))
                            for l_idx in range(self.num_layers)
                        ]
                        self.ssd_store.write_batch(items, coalesce=False)
                        rec.ssd_slots = ssd_slots
                    rec.ddr_slot = -1
                    self._free_ddr_slots.append(slot)
                    self.stats["ddr_evictions"] += 1
                    count += 1
                    if not rec.is_resident:
                        self.records.pop(rec.block_hash, None)
            self.write_stats_snapshot()
            return count

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            ddr_used = sum(1 for r in self.records.values() if r.ddr_slot >= 0)
            ssd_used = sum(1 for r in self.records.values() if r.ssd_slots is not None)
            shared_in_ddr = sum(
                1 for r in self.records.values() if r.ddr_slot >= 0 and r.is_shared_prefix
            )
            snap: Dict[str, Any] = {
                **self.stats,
                "num_tracked_blocks": len(self.records),
                "ddr_used_blocks": ddr_used,
                "ddr_max_blocks": self.ddr_max_blocks,
                "ssd_used_blocks": ssd_used,
                "ssd_max_blocks": self.ssd_max_blocks,
                "shared_prefix_blocks_in_ddr": shared_in_ddr,
                "d2h_gib": round(self.stats["d2h_bytes"] / (1024 ** 3), 4),
                "h2d_gib": round(self.stats["h2d_bytes"] / (1024 ** 3), 4),
                "eviction_policy": self.eviction_policy,
            }
        if self.ssd_store is not None:
            snap["ssd_store"] = self.ssd_store.get_stats()
        return snap

    def write_stats_snapshot(self) -> None:
        if self.stats_out_path is None:
            return
        try:
            self.stats_out_path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(self.get_stats(), indent=2) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=".p2_stats_", suffix=".json", dir=str(self.stats_out_path.parent)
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
                if rec.ssd_write_handle is not None:
                    try:
                        rec.ssd_write_handle.wait()
                    except Exception:
                        pass
                    rec.ssd_write_handle = None
            if self.ssd_store is not None:
                self.ssd_store.close()
            self.write_stats_snapshot()


def get_or_create_tiered_hub(vllm_config: "VllmConfig") -> TieredCacheHub:
    """Resolve singleton `TieredCacheHub` shared by Scheduler & Worker in EngineCoreProc."""
    ktc = vllm_config.kv_transfer_config
    mc = vllm_config.model_config
    cc = vllm_config.cache_config
    pc = vllm_config.parallel_config

    num_layers = int(mc.get_num_layers(pc))
    num_kv_heads = int(mc.get_num_kv_heads(pc))
    head_size = int(mc.get_head_size())
    block_size = int(cc.block_size)
    dtype = mc.dtype
    elem_bytes = int(torch.tensor([], dtype=dtype).element_size())
    layer_slice_bytes = 2 * num_kv_heads * block_size * head_size * elem_bytes

    extra = dict(getattr(ktc, "kv_connector_extra_config", {}) or {})
    hub_key = str(extra.get("hub_id") or getattr(ktc, "engine_id", None) or "default")

    with _HUB_LOCK:
        hub = _HUB_REGISTRY.get(hub_key)
        if hub is None or hub._closed:
            hub = TieredCacheHub(
                hub_key=hub_key,
                num_layers=num_layers,
                layer_slice_bytes=layer_slice_bytes,
                dtype=dtype,
                ddr_max_blocks=int(extra.get("ddr_max_blocks", 256)),
                ssd_max_blocks=int(extra.get("ssd_max_blocks", 4096)),
                ssd_cache_dir=str(extra.get("ssd_cache_dir", "/workspace/logs/p2_ssd_cache")),
                ssd_queue_depth=int(extra.get("ssd_queue_depth", 8)),
                ssd_max_coalesce_bytes=int(extra.get("ssd_max_coalesce_bytes", 4 * 1024 * 1024)),
                ssd_io_mode=str(extra.get("ssd_io_mode", "o_direct")),
                eviction_policy=str(extra.get("eviction_policy", "ref_lru")),
                async_clean_ssd=bool(extra.get("async_clean_ssd", True)),
                staging_ring_layers=int(extra.get("staging_ring_layers", 8)),
                max_batch_blocks=int(extra.get("max_batch_blocks", 576)),
                stats_out_path=extra.get("stats_out_path"),
                cleanup_ssd_on_close=bool(extra.get("cleanup_ssd_on_close", True)),
            )
            _HUB_REGISTRY[hub_key] = hub
        return hub


def clear_tiered_hubs() -> None:
    """Close and clear all registered hubs (used between isolated tests)."""
    with _HUB_LOCK:
        for hub in _HUB_REGISTRY.values():
            hub.close()
        _HUB_REGISTRY.clear()


@dataclass
class _PendingLoadPlan:
    items: List[Tuple[int, int, TieredBlockRecord]]  # (batch_pos, ring_pos_or_-1, rec)
    ddr_items: List[Tuple[int, int]]  # (batch_pos, ddr_slot)
    ssd_items: List[Tuple[int, int]]  # (batch_pos, ssd_rec_idx)
    ssd_recs: List[TieredBlockRecord]
    dst_ids_gpu: torch.Tensor
    ssd_handles: Dict[int, AsyncIOHandle]
    t_start: float
    total_blocks: int


@dataclass
class _PendingSavePlan:
    mode: str  # "ddr_direct" or "ring_to_ssd"
    records: List[TieredBlockRecord]
    ddr_slots: List[int]
    ddr_runs: List[Tuple[int, int, int]]
    src_ids_gpu: torch.Tensor
    ssd_slots_per_layer: Optional[List[List[int]]]
    t_start: float
    ssd_handles: Dict[int, AsyncIOHandle] = field(default_factory=dict)
    saved_layers: int = 0


class HygonTieredKVConnector(KVConnectorBase_V1):
    """MFlashKV-style 3-tier KVConnectorBase_V1 for Hygon DCU ROCm 4D Paged KV caches."""

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        self.hub = get_or_create_tiered_hub(vllm_config)
        self._block_size = int(vllm_config.cache_config.block_size)

        # Scheduler-side tracking state
        self._matched_candidates: Dict[str, Tuple[int, int, List[str]]] = {}
        self._pending_loads: Dict[str, Tuple[int, int, List[str]]] = {}
        self._active_requests: Dict[str, "Request"] = {}
        self._req_block_ids: Dict[str, List[int]] = {}
        self._req_hashes: Dict[str, List[str]] = {}

        # Worker-side CUDA/HIP runtime state (main thread only)
        self._layer_names: List[str] = []
        self._layer_name_to_idx: Dict[str, int] = {}
        self._kv_flats: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._load_stream: Optional[torch.cuda.Stream] = None
        self._save_stream: Optional[torch.cuda.Stream] = None
        self._load_done_events: List[torch.cuda.Event] = []
        self._compute_ready_events: List[torch.cuda.Event] = []
        self._save_buf_done_events: List[torch.cuda.Event] = []
        self._gpu_load_buf: Optional[torch.Tensor] = None
        self._gpu_save_buf: Optional[torch.Tensor] = None
        self._gpu_buf_cap: int = 0

        self._active_load: Optional[_PendingLoadPlan] = None
        self._active_save: Optional[_PendingSavePlan] = None

    # ------------------------------------------------------------------
    # Hash helpers
    # ------------------------------------------------------------------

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
        if max_match_blocks <= start_blk:
            return 0, False

        hashes = self._ensure_req_hashes(request.request_id, token_ids, max_match_blocks)
        matched_hashes: List[str] = []
        with self.hub.lock:
            for b_idx in range(start_blk, max_match_blocks):
                h = hashes[b_idx]
                rec = self.hub.records.get(h)
                if rec is None or not rec.is_resident:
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

        cand = self._matched_candidates.pop(req_id, None)
        if num_external_tokens > 0 and cand is not None:
            start_blk, end_blk, matched_hashes = cand
            expected_blks = num_external_tokens // self._block_size
            if len(matched_hashes) > expected_blks:
                matched_hashes = matched_hashes[:expected_blks]
                end_blk = start_blk + len(matched_hashes)
            with self.hub.lock:
                for h in matched_hashes:
                    rec = self.hub.records.get(h)
                    if rec is not None:
                        rec.ref_count += 1
                        rec.is_shared_prefix = rec.ref_count >= 2
                        rec.last_access_step = self.hub.step
            self._pending_loads[req_id] = (start_blk, end_blk, matched_hashes)

    def build_connector_meta(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> HygonTieredConnectorMetadata:
        meta = HygonTieredConnectorMetadata()
        with self.hub.lock:
            self.hub.step += 1
            cur_step = self.hub.step

        queued_save_hashes: set[str] = set()

        def _queue_saves(req_id: str, token_ids: Sequence[int], blk_ids: Sequence[int], num_comp: int, num_sched: int) -> None:
            old_full = int(num_comp) // self._block_size
            new_full = min((int(num_comp) + int(num_sched)) // self._block_size, len(blk_ids), len(token_ids) // self._block_size)
            if new_full <= old_full:
                return
            hashes = self._ensure_req_hashes(req_id, token_ids, new_full)
            with self.hub.lock:
                for b_idx in range(old_full, new_full):
                    h = hashes[b_idx]
                    rec = self.hub.records.get(h)
                    if rec is not None and rec.is_resident:
                        rec.last_access_step = cur_step
                        continue
                    if h in queued_save_hashes:
                        continue
                    queued_save_hashes.add(h)
                    meta.save_blocks.append((h, int(blk_ids[b_idx]), False))

        # 1. Newly scheduled waiting requests
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            blk_ids = list(new_req.block_ids[0])
            self._req_block_ids[req_id] = blk_ids

            pending = self._pending_loads.pop(req_id, None)
            if pending is not None:
                start_blk, end_blk, matched_hashes = pending
                for offset, h in enumerate(matched_hashes):
                    meta.load_blocks.append((h, int(blk_ids[start_blk + offset])))

            req_obj = self._active_requests.get(req_id)
            toks = (
                getattr(req_obj, "all_token_ids", None)
                if req_obj is not None
                else None
            ) or new_req.prompt_token_ids
            num_sched = int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
            _queue_saves(req_id, toks, blk_ids, new_req.num_computed_tokens, num_sched)

        # 2. Running / chunked-prefill / preempted-resumed requests
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            new_blks = cached.new_block_ids[i][0]
            if cached.resumed_from_preemption[i]:
                blk_ids = list(new_blks)
                self._req_block_ids[req_id] = blk_ids
            else:
                blk_ids = self._req_block_ids.setdefault(req_id, [])
                blk_ids.extend(int(b) for b in new_blks)

            pending = self._pending_loads.pop(req_id, None)
            if pending is not None:
                start_blk, end_blk, matched_hashes = pending
                for offset, h in enumerate(matched_hashes):
                    meta.load_blocks.append((h, int(blk_ids[start_blk + offset])))

            req_obj = self._active_requests.get(req_id)
            if req_obj is not None:
                toks = getattr(req_obj, "all_token_ids", None) or req_obj.prompt_token_ids
                num_comp = int(cached.num_computed_tokens[i])
                num_sched = int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
                _queue_saves(req_id, toks, blk_ids, num_comp, num_sched)

        # 3. Clean up finished request tracking
        for fin_id in scheduler_output.finished_req_ids:
            self._active_requests.pop(fin_id, None)
            self._req_block_ids.pop(fin_id, None)
            self._req_hashes.pop(fin_id, None)
            self._pending_loads.pop(fin_id, None)
            self._matched_candidates.pop(fin_id, None)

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
        return False, None

    # ------------------------------------------------------------------
    # Worker-side methods (main thread CUDA/HIP stream ops)
    # ------------------------------------------------------------------

    def _ensure_gpu_buffers(self, needed_blocks: int, device: torch.device) -> None:
        if needed_blocks <= self._gpu_buf_cap:
            return
        cap = max(int(needed_blocks), self.hub.max_batch_blocks)
        self._gpu_load_buf = torch.empty(
            (cap, 2, self.hub.half_elems), dtype=self.hub.dtype, device=device
        )
        self._gpu_save_buf = torch.empty(
            (2, cap, 2, self.hub.half_elems), dtype=self.hub.dtype, device=device
        )
        self._gpu_buf_cap = cap

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._layer_names = list(kv_caches.keys())
        self._layer_name_to_idx = {name: i for i, name in enumerate(self._layer_names)}
        self._kv_flats = []

        device: Optional[torch.device] = None
        for name in self._layer_names:
            kv = kv_caches[name]
            k_cache, v_cache = kv[0], kv[1]
            if device is None:
                device = k_cache.device
            num_blocks = int(k_cache.shape[0])
            k_flat = k_cache.reshape(num_blocks, self.hub.half_elems)
            v_flat = v_cache.reshape(num_blocks, self.hub.half_elems)
            if k_flat.stride(0) != self.hub.half_elems or k_flat.stride(1) != 1:
                raise RuntimeError(f"Layer {name} key_cache block layout is not contiguous: {k_flat.stride()}")
            if v_flat.stride(0) != self.hub.half_elems or v_flat.stride(1) != 1:
                raise RuntimeError(f"Layer {name} value_cache block layout is not contiguous: {v_flat.stride()}")
            self._kv_flats.append((k_flat, v_flat))

        if device is not None and device.type == "cuda":
            self._load_stream = torch.cuda.Stream(device=device)
            self._save_stream = torch.cuda.Stream(device=device)
            self._load_done_events = [torch.cuda.Event() for _ in self._layer_names]
            self._compute_ready_events = [torch.cuda.Event() for _ in self._layer_names]
            self._save_buf_done_events = [torch.cuda.Event(), torch.cuda.Event()]
            self._ensure_gpu_buffers(self.hub.max_batch_blocks, device)

    def _issue_ssd_read_for_layer(self, plan: _PendingLoadPlan, layer_idx: int) -> None:
        assert self.hub.ssd_store is not None
        ring_idx = layer_idx % self.hub.staging_ring_layers
        items = []
        for batch_pos, ssd_idx in plan.ssd_items:
            ssd_slots = plan.ssd_recs[ssd_idx].ssd_slots
            assert ssd_slots is not None
            items.append((ssd_slots[layer_idx], self.hub.load_ring_ptr(ring_idx, batch_pos)))
        plan.ssd_handles[layer_idx] = self.hub.ssd_store.issue_read_batch(items, coalesce=True)

    def _enqueue_layer_h2d_and_scatter(self, plan: _PendingLoadPlan, layer_idx: int) -> None:
        assert self._gpu_load_buf is not None
        k_flat, v_flat = self._kv_flats[layer_idx]
        m = plan.total_blocks
        gpu_slice = self._gpu_load_buf[:m]

        def _do_copy() -> None:
            # 1. Copy DDR-hit slices directly (coalesced contiguous runs)
            if plan.ddr_items:
                assert self.hub.ddr_pool is not None
                # Build runs where both batch_pos and ddr_slot advance by +1
                ddr_runs: List[Tuple[int, int, int]] = []
                b0, d0 = plan.ddr_items[0]
                cnt = 1
                for b_cur, d_cur in plan.ddr_items[1:]:
                    if b_cur == b0 + cnt and d_cur == d0 + cnt:
                        cnt += 1
                    else:
                        ddr_runs.append((b0, d0, cnt))
                        b0, d0, cnt = b_cur, d_cur, 1
                ddr_runs.append((b0, d0, cnt))
                for b_start, d_start, r_cnt in ddr_runs:
                    gpu_slice[b_start : b_start + r_cnt].copy_(
                        self.hub.ddr_pool[layer_idx, d_start : d_start + r_cnt],
                        non_blocking=True,
                    )

            # 2. Copy SSD-restored slices from 4K-aligned Pinned load_ring
            if plan.ssd_items:
                assert self.hub.load_ring is not None
                ring_idx = layer_idx % self.hub.staging_ring_layers
                ssd_runs: List[Tuple[int, int]] = []
                b0 = plan.ssd_items[0][0]
                cnt = 1
                for b_cur, _ in plan.ssd_items[1:]:
                    if b_cur == b0 + cnt:
                        cnt += 1
                    else:
                        ssd_runs.append((b0, cnt))
                        b0, cnt = b_cur, 1
                ssd_runs.append((b0, cnt))
                for b_start, r_cnt in ssd_runs:
                    gpu_slice[b_start : b_start + r_cnt].copy_(
                        self.hub.load_ring[ring_idx, b_start : b_start + r_cnt],
                        non_blocking=True,
                    )

            # 3. Scatter from staged GPU buffer into ROCm 4D Paged KV tensors
            k_flat.index_copy_(0, plan.dst_ids_gpu, gpu_slice[:, 0, :])
            v_flat.index_copy_(0, plan.dst_ids_gpu, gpu_slice[:, 1, :])
            if self._load_done_events:
                self._load_done_events[layer_idx].record(torch.cuda.current_stream())

        if self._load_stream is not None:
            with torch.cuda.stream(self._load_stream):
                _do_copy()
        else:
            _do_copy()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, HygonTieredConnectorMetadata) or not meta.load_blocks:
            self._active_load = None
            return

        if not self._kv_flats:
            raise RuntimeError("register_kv_caches must be called before start_load_kv")

        t0 = time.perf_counter()
        m = len(meta.load_blocks)
        device = self._kv_flats[0][0].device
        self._ensure_gpu_buffers(m, device)
        self.hub.ensure_ring_capacity(m)

        ddr_items: List[Tuple[int, int]] = []
        ssd_items: List[Tuple[int, int]] = []
        ssd_recs: List[TieredBlockRecord] = []
        items_all: List[Tuple[int, int, TieredBlockRecord]] = []
        dst_ids: List[int] = []
        pending_writes: List[AsyncIOHandle] = []

        with self.hub.lock:
            for batch_pos, (b_hash, dst_blk) in enumerate(meta.load_blocks):
                rec = self.hub.records.get(b_hash)
                if rec is None or not rec.is_resident:
                    raise RuntimeError(f"Matched external block {b_hash[:12]} missing from TieredCacheHub")
                rec.in_flight_refs += 1
                rec.last_access_step = self.hub.step
                dst_ids.append(int(dst_blk))
                items_all.append((batch_pos, -1, rec))
                if rec.ddr_slot >= 0:
                    ddr_items.append((batch_pos, rec.ddr_slot))
                else:
                    if rec.ssd_write_handle is not None and not rec.ssd_write_handle.is_done():
                        pending_writes.append(rec.ssd_write_handle)
                    ssd_idx = len(ssd_recs)
                    ssd_recs.append(rec)
                    ssd_items.append((batch_pos, ssd_idx))

        for h in pending_writes:
            h.wait()

        if self._load_stream is not None:
            with torch.cuda.stream(self._load_stream):
                dst_ids_gpu = torch.tensor(dst_ids, dtype=torch.long, device=device)
        else:
            dst_ids_gpu = torch.tensor(dst_ids, dtype=torch.long, device=device)

        plan = _PendingLoadPlan(
            items=items_all,
            ddr_items=ddr_items,
            ssd_items=ssd_items,
            ssd_recs=ssd_recs,
            dst_ids_gpu=dst_ids_gpu,
            ssd_handles={},
            t_start=t0,
            total_blocks=m,
        )
        self._active_load = plan

        if ssd_items:
            # Two-phase MFlashKV pipeline: issue initial R layers of O_DIRECT SSD reads now
            prefetch_layers = min(self.hub.staging_ring_layers, len(self._kv_flats))
            for l_idx in range(prefetch_layers):
                self._issue_ssd_read_for_layer(plan, l_idx)
        else:
            # 100% DDR hit: queue all layers asynchronously on dedicated load stream
            for l_idx in range(len(self._kv_flats)):
                self._enqueue_layer_h2d_and_scatter(plan, l_idx)

    def wait_for_layer_load(self, layer_name: str) -> None:
        plan = self._active_load
        if plan is None:
            return
        layer_idx = self._layer_name_to_idx[layer_name]
        n_layers = len(self._kv_flats)

        if plan.ssd_items:
            # Recycle ring slot freed by (layer_idx - 1) to prefetch layer (layer_idx - 1 + R)
            ahead = layer_idx - 1 + self.hub.staging_ring_layers
            if layer_idx >= 1 and ahead < n_layers and ahead not in plan.ssd_handles:
                if self._load_done_events:
                    # Wait until H2D copy from ring slot `(layer_idx - 1) % R` completes before NVMe overwrites it
                    self._load_done_events[layer_idx - 1].synchronize()
                self._issue_ssd_read_for_layer(plan, ahead)

            handle = plan.ssd_handles.get(layer_idx)
            if handle is not None:
                wait_ms = handle.wait()
                self.hub.stats["total_ssd_read_wait_ms"] += wait_ms
            self._enqueue_layer_h2d_and_scatter(plan, layer_idx)

        if self._load_done_events:
            torch.cuda.current_stream().wait_event(self._load_done_events[layer_idx])

        if layer_idx == n_layers - 1:
            wall_ms = (time.perf_counter() - plan.t_start) * 1000.0
            with self.hub.lock:
                for _, _, rec in plan.items:
                    rec.in_flight_refs = max(0, rec.in_flight_refs - 1)
                self.hub.stats["load_calls"] += 1
                self.hub.stats["blocks_loaded_ddr"] += len(plan.ddr_items)
                self.hub.stats["blocks_loaded_ssd"] += len(plan.ssd_items)
                self.hub.stats["h2d_bytes"] += (
                    plan.total_blocks * n_layers * self.hub.layer_slice_bytes
                )
                self.hub.stats["total_load_wall_ms"] += wall_ms
            self._active_load = None
            self.hub.write_stats_snapshot()

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, HygonTieredConnectorMetadata) or not meta.save_blocks:
            return

        layer_idx = self._layer_name_to_idx[layer_name]
        if layer_idx == 0:
            t0 = time.perf_counter()
            s = len(meta.save_blocks)
            device = self._kv_flats[0][0].device
            self._ensure_gpu_buffers(s, device)
            self.hub.ensure_ring_capacity(s)

            with self.hub.lock:
                if self.hub.ddr_max_blocks >= s:
                    ddr_slots = self.hub.reserve_ddr_slots(s)
                    mode = "ddr_direct"
                    ssd_slots_per_layer = None
                elif self.hub.ssd_store is not None:
                    ddr_slots = []
                    mode = "ring_to_ssd"
                    ssd_slots_per_layer = [
                        self.hub.ssd_store.allocate_extent(s) for _ in range(len(self._kv_flats))
                    ]
                else:
                    raise RuntimeError(
                        f"Cannot save {s} blocks: ddr_max_blocks={self.hub.ddr_max_blocks} and SSD disabled"
                    )

                recs: List[TieredBlockRecord] = []
                src_ids: List[int] = []
                for pos, (b_hash, src_blk, is_shared) in enumerate(meta.save_blocks):
                    rec = TieredBlockRecord(
                        block_hash=b_hash,
                        ddr_slot=ddr_slots[pos] if ddr_slots else -1,
                        ssd_slots=(
                            [ssd_slots_per_layer[l_i][pos] for l_i in range(len(self._kv_flats))]
                            if ssd_slots_per_layer is not None
                            else None
                        ),
                        ref_count=2 if is_shared else 1,
                        is_shared_prefix=bool(is_shared),
                        last_access_step=self.hub.step,
                        in_flight_refs=1,
                    )
                    self.hub.records[b_hash] = rec
                    recs.append(rec)
                    src_ids.append(int(src_blk))

            src_ids_gpu = torch.tensor(src_ids, dtype=torch.long, device=device)
            self._active_save = _PendingSavePlan(
                mode=mode,
                records=recs,
                ddr_slots=ddr_slots,
                ddr_runs=_contiguous_slot_runs(ddr_slots),
                src_ids_gpu=src_ids_gpu,
                ssd_slots_per_layer=ssd_slots_per_layer,
                t_start=t0,
            )

        plan = self._active_save
        if plan is None:
            return

        assert self._gpu_save_buf is not None
        buf_idx = layer_idx % 2
        s = len(plan.records)
        k_flat, v_flat = self._kv_flats[layer_idx]
        gpu_buf = self._gpu_save_buf[buf_idx, :s]

        def _do_save() -> None:
            if self._save_buf_done_events:
                self._save_buf_done_events[buf_idx].synchronize()
            torch.index_select(k_flat, 0, plan.src_ids_gpu, out=gpu_buf[:, 0, :])
            torch.index_select(v_flat, 0, plan.src_ids_gpu, out=gpu_buf[:, 1, :])
            if plan.mode == "ddr_direct":
                assert self.hub.ddr_pool is not None
                for d_start, r_cnt, src_off in plan.ddr_runs:
                    self.hub.ddr_pool[layer_idx, d_start : d_start + r_cnt].copy_(
                        gpu_buf[src_off : src_off + r_cnt],
                        non_blocking=True,
                    )
            else:
                assert self.hub.save_ring is not None
                self.hub.save_ring[buf_idx, :s].copy_(gpu_buf, non_blocking=True)
            if self._save_buf_done_events:
                self._save_buf_done_events[buf_idx].record(torch.cuda.current_stream())

        if plan.mode == "ring_to_ssd" and layer_idx >= 2:
            prev_handle = plan.ssd_handles.pop(layer_idx - 2, None)
            if prev_handle is not None:
                prev_handle.wait()

        if self._save_stream is not None:
            self._compute_ready_events[layer_idx].record(torch.cuda.current_stream())
            with torch.cuda.stream(self._save_stream):
                self._save_stream.wait_event(self._compute_ready_events[layer_idx])
                _do_save()
                if plan.mode == "ring_to_ssd":
                    self._save_buf_done_events[buf_idx].synchronize()
                    assert self.hub.ssd_store is not None and plan.ssd_slots_per_layer is not None
                    items = [
                        (plan.ssd_slots_per_layer[layer_idx][j], self.hub.save_ring_ptr(buf_idx, j))
                        for j in range(s)
                    ]
                    plan.ssd_handles[layer_idx] = self.hub.ssd_store.issue_write_batch(items, coalesce=True)
        else:
            _do_save()
            if plan.mode == "ring_to_ssd":
                assert self.hub.ssd_store is not None and plan.ssd_slots_per_layer is not None
                items = [
                    (plan.ssd_slots_per_layer[layer_idx][j], self.hub.save_ring_ptr(buf_idx, j))
                    for j in range(s)
                ]
                plan.ssd_handles[layer_idx] = self.hub.ssd_store.issue_write_batch(items, coalesce=True)

        plan.saved_layers += 1

    def wait_for_save(self) -> None:
        plan = self._active_save
        if plan is None:
            return
        if self._save_stream is not None:
            self._save_stream.synchronize()
        for h in plan.ssd_handles.values():
            h.wait()
        plan.ssd_handles.clear()

        n_layers = len(self._kv_flats)
        s = len(plan.records)
        with self.hub.lock:
            for rec in plan.records:
                rec.in_flight_refs = max(0, rec.in_flight_refs - 1)
            self.hub.stats["save_calls"] += 1
            self.hub.stats["blocks_saved"] += s
            self.hub.stats["d2h_bytes"] += s * n_layers * self.hub.layer_slice_bytes
            self.hub.stats["total_save_wall_ms"] += (time.perf_counter() - plan.t_start) * 1000.0

        if plan.mode == "ddr_direct":
            self.hub.schedule_async_clean_ssd(plan.records)

        self._active_save = None
        self.hub.write_stats_snapshot()


__all__ = [
    "HygonTieredConnectorMetadata",
    "HygonTieredKVConnector",
    "TieredBlockRecord",
    "TieredCacheHub",
    "clear_tiered_hubs",
    "get_or_create_tiered_hub",
]
