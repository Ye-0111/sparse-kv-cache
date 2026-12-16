"""Global Shared Single-Layer Exact-LRU HBM Planner + Exclusive DDR/O_DIRECT-SSD Backing (Stage P3).

Implements the core MFlashKV + Hybrid-2 asymmetric tiered runtime:
- Layers `0 .. dense_first_k - 1` (default 2) remain dense in standard vLLM HBM blocks (`V` slots).
- Layers `dense_first_k .. num_layers - 1` (default 34) share a single global physical
  single-layer HBM hot pool (`P_hot` slots) managed by vectorized GPU Exact-LRU with
  `O(1)` generation-counter block release and 2-layer hot-end pinning.
- All sealed sparse-layer blocks (256 KiB at `block_size=64`) are Clean-Evict archived to
  lazy 4 KiB-aligned Pinned DDR slabs (`Tier-1`) and exclusively spilled in coalesced
  batches to a single Flat `O_DIRECT` NVMe SSD store (`Tier-2`) when DDR fills.
"""

from __future__ import annotations

import atexit
import json
import os
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tiered_kv.vllm_ext.flat_ssd_io import FlatSSDBlockStore, allocate_aligned_pinned_bytes
from tiered_kv.vllm_ext.hygon_ck_attn_backend import gather_paged_kv_to_hnd, run_ck_hnd_attention
from tiered_kv.vllm_ext.subblock_summary import SubBlockSummaryIndex
from vllm.attention.utils.fa_utils import reshape_and_cache_cuda

try:
    import flash_attn_2_cuda as _fa2_cuda
except ImportError:  # pragma: no cover
    _fa2_cuda = None

_ACTIVE_TAIL_TS = 1 << 58


class SingleLayerBackingStore:
    """Lazy-slab 4 KiB-aligned Pinned DDR (Tier-1) + Exclusive Flat O_DIRECT SSD (Tier-2)."""

    def __init__(
        self,
        *,
        num_sparse_layers: int,
        max_virtual_blocks: int,
        layer_slice_bytes: int,
        dtype: torch.dtype,
        ddr_max_slots: int,
        ssd_max_slots: int,
        ssd_cache_dir: str | Path = "/workspace/logs/p3_ssd_cache",
        ssd_queue_depth: int = 8,
        ssd_max_coalesce_bytes: int = 4 * 1024 * 1024,
        ssd_io_mode: str = "o_direct",
        slab_bytes: int = 2 * 1024 ** 3,
        cleanup_ssd_on_close: bool = True,
        tag: str = "p3_sparse",
    ) -> None:
        if num_sparse_layers <= 0 or max_virtual_blocks <= 0 or layer_slice_bytes <= 0:
            raise ValueError("num_sparse_layers, max_virtual_blocks, and layer_slice_bytes must be positive")
        if ddr_max_slots < 0 or ssd_max_slots < 0:
            raise ValueError("ddr_max_slots and ssd_max_slots must be >= 0")

        self.num_sparse_layers = int(num_sparse_layers)
        self.max_virtual_blocks = int(max_virtual_blocks)
        self.layer_slice_bytes = int(layer_slice_bytes)
        self.dtype = dtype
        self.elem_bytes = int(torch.tensor([], dtype=dtype).element_size())
        self.half_elems = self.layer_slice_bytes // (2 * self.elem_bytes)
        self.ddr_max_slots = int(ddr_max_slots)
        self.ssd_max_slots = int(ssd_max_slots)

        total_keys = self.num_sparse_layers * self.max_virtual_blocks
        self.ddr_slot_of_key = np.full(total_keys, -1, dtype=np.int32)
        self.ssd_slot_of_key = np.full(total_keys, -1, dtype=np.int32)
        self.ddr_owner_key = np.full(max(1, self.ddr_max_slots), -1, dtype=np.int32)
        self.ddr_clock = np.zeros(max(1, self.ddr_max_slots), dtype=np.int64)
        self._free_ddr_slots: Deque[int] = deque(range(self.ddr_max_slots))
        self._clock: int = 0
        self._closed: bool = False
        self.lock = threading.RLock()

        # Lazy 4 KiB-aligned Pinned DDR slabs (avoids pinning 28 GiB for small workloads)
        slots_per_slab = max(1, int(slab_bytes) // self.layer_slice_bytes)
        self._slab_slots = min(max(1, self.ddr_max_slots), slots_per_slab)
        self._num_slabs = (self.ddr_max_slots + self._slab_slots - 1) // self._slab_slots if self.ddr_max_slots > 0 else 0
        self._slabs: List[Optional[Tuple[torch.Tensor, torch.Tensor, int]]] = [None] * self._num_slabs

        # Separate 4K-aligned Pinned staging buffers for save, sync load, and async prefetch
        self._save_stage: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        self._save_stage_cap: int = 0
        self._load_stage: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        self._load_stage_cap: int = 0
        self._pf_stage: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        self._pf_stage_cap: int = 0

        self.ssd_store: Optional[FlatSSDBlockStore] = None
        if self.ssd_max_slots > 0:
            self.ssd_store = FlatSSDBlockStore(
                cache_dir=ssd_cache_dir,
                slot_bytes=self.layer_slice_bytes,
                max_slots=self.ssd_max_slots,
                queue_depth=ssd_queue_depth,
                max_coalesce_bytes=ssd_max_coalesce_bytes,
                io_mode=ssd_io_mode,
                filename=f"flat_p3_{tag}_{os.getpid()}.bin",
                cleanup_on_close=cleanup_ssd_on_close,
            )

        self.stats: Dict[str, Any] = {
            "archived_blocks": 0,
            "ddr_fetches": 0,
            "ssd_fetches": 0,
            "ssd_spills": 0,
            "d2h_bytes": 0,
            "h2d_bytes": 0,
            "ssd_write_bytes": 0,
            "ssd_read_bytes": 0,
        }
        atexit.register(self.close)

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
                b, u8, ptr = allocate_aligned_pinned_bytes(
                    cap_needed * self.layer_slice_bytes, pin_memory=True
                )
                view = u8.view(self.dtype).view(cap_needed, 2, self.half_elems)
                self._load_stage = (b, view, ptr)
                self._load_stage_cap = cap_needed
            return self._load_stage[1], self._load_stage[2]
        if self._pf_stage is None or cap_needed > self._pf_stage_cap:
            b, u8, ptr = allocate_aligned_pinned_bytes(
                cap_needed * self.layer_slice_bytes, pin_memory=True
            )
            view = u8.view(self.dtype).view(cap_needed, 2, self.half_elems)
            self._pf_stage = (b, view, ptr)
            self._pf_stage_cap = cap_needed
        return self._pf_stage[1], self._pf_stage[2]

    def _spill_cold_ddr_locked(self, min_free_needed: int) -> None:
        occupied_idx = np.flatnonzero(self.ddr_owner_key[: self.ddr_max_slots] >= 0)
        if occupied_idx.size < min_free_needed:
            raise RuntimeError(
                f"Cannot free {min_free_needed} DDR slots (occupied={occupied_idx.size})"
            )
        if self.ssd_store is None:
            raise RuntimeError(
                "SingleLayerBackingStore DDR pool is full and FlatSSDBlockStore is disabled"
            )

        batch_n = min(occupied_idx.size, max(min_free_needed, min(256, occupied_idx.size)))
        clocks = self.ddr_clock[occupied_idx]
        part = np.argpartition(clocks, batch_n - 1)[:batch_n]
        victim_d_slots = occupied_idx[part]
        victim_d_slots = victim_d_slots[np.argsort(self.ddr_clock[victim_d_slots])]

        ssd_slots = self.ssd_store.allocate_extent(batch_n)
        items = [(ssd_slots[i], self.ddr_ptr(int(victim_d_slots[i]))) for i in range(batch_n)]
        self.ssd_store.write_batch(items, coalesce=True)

        for i, d_slot_raw in enumerate(victim_d_slots):
            d_slot = int(d_slot_raw)
            key = int(self.ddr_owner_key[d_slot])
            self.ssd_slot_of_key[key] = int(ssd_slots[i])
            self.ddr_slot_of_key[key] = -1
            self.ddr_owner_key[d_slot] = -1
            self.ddr_clock[d_slot] = 0
            self._free_ddr_slots.append(d_slot)

        self.stats["ssd_spills"] += batch_n
        self.stats["ssd_write_bytes"] += batch_n * self.layer_slice_bytes

    def _reserve_ddr_slots_locked(self, count: int) -> List[int]:
        if count <= 0:
            return []
        if count > self.ddr_max_slots:
            raise RuntimeError(f"Requested {count} DDR slots > ddr_max_slots={self.ddr_max_slots}")
        deficit = count - len(self._free_ddr_slots)
        if deficit > 0:
            self._spill_cold_ddr_locked(deficit)
        return [self._free_ddr_slots.popleft() for _ in range(count)]

    def _scatter_staging_to_ddr_locked(
        self, staging: torch.Tensor, d_slots: Sequence[int]
    ) -> None:
        n = len(d_slots)
        if n == 0:
            return
        # Group contiguous runs within the same slab to minimize copy calls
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

    def _gather_ddr_to_staging_locked(
        self, items: Sequence[Tuple[int, int]], staging: torch.Tensor
    ) -> None:
        n = len(items)
        if n == 0:
            return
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

    def has_key(self, s_idx: int, v_blk: int) -> bool:
        key = s_idx * self.max_virtual_blocks + v_blk
        return bool(self.ddr_slot_of_key[key] >= 0 or self.ssd_slot_of_key[key] >= 0)

    def has_ddr_key(self, s_idx: int, v_blk: int) -> bool:
        key = s_idx * self.max_virtual_blocks + v_blk
        return bool(self.ddr_slot_of_key[key] >= 0)

    def archive_from_gpu(
        self,
        s_idx: int,
        v_blks_cpu: Sequence[int],
        src_k_gpu: torch.Tensor,
        src_v_gpu: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Clean-Evict D2H `[m, ...]` K/V blocks at layer `s_idx` into DDR (or O_DIRECT SSD)."""
        m = len(v_blks_cpu)
        if m == 0:
            return

        # Deduplicate while keeping first occurrence order, skipping already archived blocks
        keep_pos: List[int] = []
        keep_keys: List[int] = []
        seen: set[int] = set()
        base = s_idx * self.max_virtual_blocks
        with self.lock:
            for pos, vb in enumerate(v_blks_cpu):
                key = base + int(vb)
                if key in seen:
                    continue
                if self.ddr_slot_of_key[key] >= 0 or self.ssd_slot_of_key[key] >= 0:
                    continue
                seen.add(key)
                keep_pos.append(pos)
                keep_keys.append(key)

            if not keep_keys:
                return

            n = len(keep_keys)
            if n == m:
                k_flat = src_k_gpu[:m].reshape(m, self.half_elems)
                v_flat = src_v_gpu[:m].reshape(m, self.half_elems)
            else:
                sel_t = torch.tensor(keep_pos, dtype=torch.long, device=src_k_gpu.device)
                k_flat = src_k_gpu[:m].reshape(m, self.half_elems)[sel_t]
                v_flat = src_v_gpu[:m].reshape(m, self.half_elems)[sel_t]

            # Fast path when ddr_max_slots >= n (standard 28 GiB DDR): stage contiguous D2H then scatter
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
                for key, d_slot in zip(keep_keys, d_slots):
                    self._clock += 1
                    self.ddr_slot_of_key[key] = d_slot
                    self.ddr_owner_key[d_slot] = key
                    self.ddr_clock[d_slot] = self._clock
            else:
                # Tiny DDR test/fallback direct to FlatSSDBlockStore via stage buffer
                assert self.ssd_store is not None
                stage_view, stage_ptr = self._ensure_stage("save", n)
                stage_view[:n, 0].copy_(k_flat, non_blocking=False)
                stage_view[:n, 1].copy_(v_flat, non_blocking=False)
                ssd_slots = self.ssd_store.allocate_extent(n)
                items = [(ssd_slots[i], stage_ptr + i * self.layer_slice_bytes) for i in range(n)]
                self.ssd_store.write_batch(items, coalesce=True)
                for key, ss in zip(keep_keys, ssd_slots):
                    self.ssd_slot_of_key[key] = ss
                self.stats["ssd_spills"] += n
                self.stats["ssd_write_bytes"] += n * self.layer_slice_bytes

            self.stats["archived_blocks"] += n
            self.stats["d2h_bytes"] += n * self.layer_slice_bytes

    def fetch_to_gpu_slots(
        self,
        s_idx: int,
        v_blks_cpu: Sequence[int],
        dst_slots_gpu: torch.Tensor,
        hot_k_flat: torch.Tensor,
        hot_v_flat: torch.Tensor,
        gpu_stage_buf: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        for_prefetch: bool = False,
        record_event: Optional[torch.cuda.Event] = None,
    ) -> Tuple[int, int]:
        """Fetch `(s_idx, v_blks)` from DDR/O_DIRECT-SSD and scatter into GPU `[P_hot, ...]`."""
        m = len(v_blks_cpu)
        if m == 0:
            return 0, 0

        base = s_idx * self.max_virtual_blocks
        ddr_items: List[Tuple[int, int]] = []
        ssd_items: List[Tuple[int, int]] = []

        stage_kind = "prefetch" if for_prefetch else "load"
        stage_view, stage_ptr = self._ensure_stage(stage_kind, m)

        with self.lock:
            self._clock += 1
            clk = self._clock
            for pos, vb in enumerate(v_blks_cpu):
                key = base + int(vb)
                d_slot = int(self.ddr_slot_of_key[key])
                if d_slot >= 0:
                    self.ddr_clock[d_slot] = clk
                    ddr_items.append((pos, d_slot))
                else:
                    s_slot = int(self.ssd_slot_of_key[key])
                    if s_slot < 0:
                        raise RuntimeError(
                            f"Missing archived block in SingleLayerBackingStore: s_idx={s_idx}, v_blk={vb}"
                        )
                    ssd_items.append((pos, s_slot))

            if ddr_items:
                self._gather_ddr_to_staging_locked(ddr_items, stage_view)

            if ssd_items:
                assert self.ssd_store is not None
                read_req = [
                    (s_slot, stage_ptr + pos * self.layer_slice_bytes) for pos, s_slot in ssd_items
                ]
                self.ssd_store.read_batch(read_req, coalesce=True)

            self.stats["ddr_fetches"] += len(ddr_items)
            self.stats["ssd_fetches"] += len(ssd_items)
            self.stats["ssd_read_bytes"] += len(ssd_items) * self.layer_slice_bytes
            self.stats["h2d_bytes"] += m * self.layer_slice_bytes

        dst_buf = gpu_stage_buf[:m]

        def _h2d_scatter() -> None:
            dst_buf.copy_(stage_view[:m], non_blocking=True)
            hot_k_flat.index_copy_(0, dst_slots_gpu, dst_buf[:, 0, :])
            hot_v_flat.index_copy_(0, dst_slots_gpu, dst_buf[:, 1, :])
            if record_event is not None:
                record_event.record(torch.cuda.current_stream())

        if stream is not None:
            with torch.cuda.stream(stream):
                _h2d_scatter()
        else:
            _h2d_scatter()

        return len(ddr_items), len(ssd_items)

    def fetch_to_contiguous_gpu(
        self,
        s_idx: int,
        v_blks_cpu: Sequence[int],
        dst_kv_gpu: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> Tuple[int, int]:
        """Fetch archived blocks directly into `[m, 2, half_elems]` GPU buffer (Chunked Case B)."""
        m = len(v_blks_cpu)
        if m == 0:
            return 0, 0
        base = s_idx * self.max_virtual_blocks
        ddr_items: List[Tuple[int, int]] = []
        ssd_items: List[Tuple[int, int]] = []
        stage_view, stage_ptr = self._ensure_stage("load", m)

        with self.lock:
            self._clock += 1
            clk = self._clock
            for pos, vb in enumerate(v_blks_cpu):
                key = base + int(vb)
                d_slot = int(self.ddr_slot_of_key[key])
                if d_slot >= 0:
                    self.ddr_clock[d_slot] = clk
                    ddr_items.append((pos, d_slot))
                else:
                    s_slot = int(self.ssd_slot_of_key[key])
                    if s_slot < 0:
                        raise RuntimeError(
                            f"Missing archived block in Case B gather: s_idx={s_idx}, v_blk={vb}"
                        )
                    ssd_items.append((pos, s_slot))
            if ddr_items:
                self._gather_ddr_to_staging_locked(ddr_items, stage_view)
            if ssd_items:
                assert self.ssd_store is not None
                read_req = [
                    (s_slot, stage_ptr + pos * self.layer_slice_bytes) for pos, s_slot in ssd_items
                ]
                self.ssd_store.read_batch(read_req, coalesce=True)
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

    def free_virtual_blocks(self, v_blks_cpu: Sequence[int]) -> int:
        if not v_blks_cpu:
            return 0
        v_arr = np.asarray(v_blks_cpu, dtype=np.int64)
        freed_ssd: List[int] = []
        reclaimed = 0
        with self.lock:
            for s_idx in range(self.num_sparse_layers):
                keys = s_idx * self.max_virtual_blocks + v_arr
                d_slots = self.ddr_slot_of_key[keys]
                d_mask = d_slots >= 0
                if np.any(d_mask):
                    rel_d = d_slots[d_mask]
                    self.ddr_slot_of_key[keys[d_mask]] = -1
                    self.ddr_owner_key[rel_d] = -1
                    self.ddr_clock[rel_d] = 0
                    self._free_ddr_slots.extend(int(x) for x in rel_d.tolist())
                    reclaimed += int(rel_d.size)

                s_slots = self.ssd_slot_of_key[keys]
                s_mask = s_slots >= 0
                if np.any(s_mask):
                    rel_s = s_slots[s_mask]
                    self.ssd_slot_of_key[keys[s_mask]] = -1
                    freed_ssd.extend(int(x) for x in rel_s.tolist())
                    reclaimed += int(rel_s.size)

            if freed_ssd and self.ssd_store is not None:
                self.ssd_store.free_slots(freed_ssd)
        return reclaimed

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            ddr_used = self.ddr_max_slots - len(self._free_ddr_slots)
            ssd_snap = self.ssd_store.get_stats() if self.ssd_store is not None else None
            snap: Dict[str, Any] = {
                **self.stats,
                "ddr_used_slots": ddr_used,
                "ddr_max_slots": self.ddr_max_slots,
                "ddr_used_gib": round(ddr_used * self.layer_slice_bytes / (1024 ** 3), 4),
                "allocated_slabs": sum(1 for s in self._slabs if s is not None),
                "total_slabs": self._num_slabs,
                "ssd_used_slots": int(ssd_snap["used_slots"]) if ssd_snap is not None else 0,
                "ssd_max_slots": self.ssd_max_slots,
                "d2h_gib": round(self.stats["d2h_bytes"] / (1024 ** 3), 4),
                "h2d_gib": round(self.stats["h2d_bytes"] / (1024 ** 3), 4),
            }
            if ssd_snap is not None:
                snap["ssd_store"] = ssd_snap
            return snap

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            if self.ssd_store is not None:
                self.ssd_store.close()
            self._slabs = []


class GlobalSingleLayerLRUPlanner:
    """Global Shared Single-Layer Exact-LRU HBM Planner spanning sparse layers 2..35."""

    def __init__(
        self,
        *,
        num_layers: int = 36,
        dense_first_k: int = 2,
        max_virtual_blocks: int = 10752,
        hot_pool_slots: int = 80000,
        block_size: int = 64,
        sub_block_size: int = 16,
        num_kv_heads: int = 8,
        num_q_heads: int = 32,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device,
        k_budget: int = 80,
        sink_blocks: int = 2,
        recent_blocks: int = 16,
        tail_warmup_tokens: int = 64,
        enable_lookahead_prefetch: bool = True,
        ddr_max_slots: int = 114688,  # 28 GiB
        ssd_max_slots: int = 253952,  # 62 GiB
        ssd_cache_dir: str | Path = "/workspace/logs/p3_ssd_cache",
        ssd_queue_depth: int = 8,
        ssd_io_mode: str = "o_direct",
        slab_bytes: int = 2 * 1024 ** 3,
        max_num_reqs: int = 32,
        max_prefill_blocks: int = 576,
        min_ck_qlen: int = 128,
        pa_zero_maxk_threshold: int = 8192,
        stats_out_path: Optional[str | Path] = None,
        cleanup_ssd_on_close: bool = True,
        tag: str = "p3_sparse",
    ) -> None:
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
        self.sink_blocks = int(sink_blocks)
        self.recent_blocks = int(recent_blocks)
        self.tail_warmup_tokens = int(tail_warmup_tokens)
        self.enable_lookahead_prefetch = bool(enable_lookahead_prefetch)
        self.min_ck_qlen = int(min_ck_qlen)
        self.pa_zero_maxk_threshold = int(pa_zero_maxk_threshold)
        self.stats_out_path = Path(stats_out_path) if stats_out_path else None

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

        self.backing_store = SingleLayerBackingStore(
            num_sparse_layers=self.num_sparse_layers,
            max_virtual_blocks=self.max_virtual_blocks,
            layer_slice_bytes=self.layer_slice_bytes,
            dtype=self.dtype,
            ddr_max_slots=ddr_max_slots,
            ssd_max_slots=ssd_max_slots,
            ssd_cache_dir=ssd_cache_dir,
            ssd_queue_depth=ssd_queue_depth,
            ssd_io_mode=ssd_io_mode,
            slab_bytes=slab_bytes,
            cleanup_ssd_on_close=cleanup_ssd_on_close,
            tag=tag,
        )

        # GPU Exact-LRU metadata across the single shared P_hot pool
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

        # Reference counts for active virtual blocks across concurrent / shared-prefix requests
        self._vblk_refcount = np.zeros((self.max_virtual_blocks,), dtype=np.int32)
        self._req_registered_vblks: Dict[str, List[int]] = {}
        self._req_prompt_len: Dict[str, int] = {}
        self._req_is_step1: set[Tuple[str, int]] = set()
        self._req_step1_counted: set[str] = set()
        self._req_last_sel: Dict[str, List[Optional[torch.Tensor]]] = {}
        self._step1_q_done: bool = False

        # Reusable GPU scratch & transfer buffers (avoids dynamic allocs during inference)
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
        self._dec_bt_gpu = torch.zeros((self._max_reqs_cap, self._bt_cols), dtype=torch.int32, device=self.device)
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
            "tail_warmup_blocks": 0,
            "tail_warmup_reqs": 0,
            "hbm_evictions": 0,
            "gen_releases": 0,
            "peak_active_requests": 0,
            "decode_calls": 0,
            "prefill_calls": 0,
        }

    def bind_hot_kv_cache(self, hot_kv: Tuple[torch.Tensor, torch.Tensor]) -> None:
        self._hot_kv_ref = hot_kv

    def _ensure_scratch(self, needed_blocks: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._scratch_k is None or self._scratch_v is None or needed_blocks > self._scratch_cap:
            cap = max(int(needed_blocks), 64)
            # Keep scratch_k and scratch_v strictly separate contiguous tensors (stride(0) == half_elems)
            # so reshape_and_cache_cuda indexes exact ROCm 4D block offsets.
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
            self._gpu_load_buf = torch.empty(
                (cap, 2, self.half_elems), dtype=self.dtype, device=self.device
            )
            self._gpu_load_cap = cap
        assert self._gpu_load_buf is not None
        return self._gpu_load_buf

    def _ensure_gpu_pf_buf(self, needed: int) -> torch.Tensor:
        if self._gpu_pf_buf is None or needed > self._gpu_pf_cap:
            cap = max(int(needed), 256)
            self._gpu_pf_buf = torch.empty(
                (cap, 2, self.half_elems), dtype=self.dtype, device=self.device
            )
            self._gpu_pf_cap = cap
        assert self._gpu_pf_buf is not None
        return self._gpu_pf_buf

    def _ensure_decode_gpu_tables(self, batch_size: int) -> None:
        if batch_size <= self._max_reqs_cap:
            return
        new_cap = max(batch_size, self._max_reqs_cap * 2)
        self._dec_bt_gpu = torch.zeros((new_cap, self._bt_cols), dtype=torch.int32, device=self.device)
        self._dec_seq_gpu = torch.zeros((new_cap,), dtype=torch.int32, device=self.device)
        self._dec_slot_map_gpu = torch.zeros((new_cap,), dtype=torch.int64, device=self.device)
        self._max_reqs_cap = new_cap

    def _sync_pending_prefetch(self) -> None:
        if self._prefetch_target_layer >= 0:
            if self._prefetch_event is not None and self.device.type == "cuda":
                torch.cuda.current_stream().wait_event(self._prefetch_event)
            self._prefetch_target_layer = -1

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def allocate_hot_slots(
        self,
        s_idx: int,
        target_vblks: torch.Tensor,
        *,
        is_tail: bool = False,
        pin_epoch: int = -1,
        min_keep_epoch: int = 0,
    ) -> torch.Tensor:
        """Allocate `len(target_vblks)` slots in global `[P_hot]` via vectorized Exact-LRU."""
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
            # Graceful pressure relaxation: protect only mutable tail blocks if active working set exceeds 2-layer pin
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
        """Register any newly assigned virtual block IDs for `req_id` under ref-count protection."""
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

        # Preemption / replaced block table path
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
        """O(1) fast path for request virtual block registration during decode steps."""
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
        for pf_set in self._prefetched_by_layer:
            if pf_set:
                pf_set.difference_update(uniq)
        vb_dev = torch.tensor(uniq, dtype=torch.long, device=self.device)
        phys_sub = self.v2p[:, vb_dev]
        freed_phys = phys_sub[phys_sub >= 0].long()
        if freed_phys.numel() > 0:
            self.slot_last_used[freed_phys] = 0
            self.slot_pin_epoch[freed_phys] = -1
            self.slot_owner_layer[freed_phys] = -1
            self.slot_owner_vblk[freed_phys] = -1
        self.v2p[:, vb_dev] = -1
        self.vblk_gen[vb_dev] += 1
        self.summary_index.invalidate_blocks(vb_dev)
        self.backing_store.free_virtual_blocks(uniq)
        self.stats["gen_releases"] += len(uniq)
        return len(uniq)

    def release_request(self, req_id: str, extra_vblks: Optional[Sequence[int]] = None) -> int:
        """O(1) generation-counter reclamation of all physical HBM/DDR/SSD slots for `req_id`."""
        self._req_prompt_len.pop(req_id, None)
        self._req_step1_counted.discard(req_id)
        self._req_last_sel.pop(req_id, None)
        for s_idx in range(self.num_sparse_layers):
            self._req_is_step1.discard((req_id, s_idx))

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
        self.write_stats_snapshot(force=True)
        return reclaimed

    def update_peak_active_requests(self, active_count: int) -> None:
        if active_count > self.stats["peak_active_requests"]:
            self.stats["peak_active_requests"] = int(active_count)

    def _copy_from_hot_or_backing_to_scratch(
        self,
        s_idx: int,
        v_blks_cpu: Sequence[int],
        scratch_k: torch.Tensor,
        scratch_v: torch.Tensor,
    ) -> None:
        """Populate `scratch_kv[:m]` from GPU hot pool where present and DDR/SSD backing otherwise."""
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
            miss_vblks = [int(v_blks_cpu[p]) for p in miss_pos]
            temp_buf = torch.empty(
                (len(miss_pos), 2, self.half_elems), dtype=self.dtype, device=self.device
            )
            self.backing_store.fetch_to_contiguous_gpu(s_idx, miss_vblks, temp_buf)
            self.stats["prefill_gather_h2d_bytes"] += len(miss_pos) * self.layer_slice_bytes
            t_k = temp_buf[:, 0, :].view(
                len(miss_pos), self.num_kv_heads, self.block_size, self.head_dim
            )
            t_v = temp_buf[:, 1, :].view(
                len(miss_pos), self.num_kv_heads, self.head_dim, self.block_size
            )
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
        """Process one prompt / multi-token request on sparse layer `s_idx`."""
        self.stats["prefill_calls"] += 1
        q_len = int(q_req.shape[0])
        s_len = int(num_prev) + q_len
        n_total_blks = (s_len + self.block_size - 1) // self.block_size
        n_prev_blks = (num_prev + self.block_size - 1) // self.block_size if num_prev > 0 else 0
        n_sealed_before = num_prev // self.block_size
        n_sealed_after = s_len // self.block_size
        tail_after = s_len % self.block_size

        used_vblks = req_vblks_cpu[:n_total_blks]
        self.sync_request_vblks(req_id, used_vblks)
        scratch_k, scratch_v = self._ensure_scratch(n_total_blks)

        if n_prev_blks > 0:
            self._copy_from_hot_or_backing_to_scratch(
                s_idx, used_vblks[:n_prev_blks], scratch_k, scratch_v
            )

        # Write newly computed tokens [num_prev .. s_len-1] into ROCm 4D scratch blocks [0..n_total_blks-1]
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

        # Compute exact attention BEFORE or AFTER archiving (scratch holds exact [0..s_len-1])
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

        req_vblks_dev = torch.tensor(used_vblks, dtype=torch.long, device=self.device)

        # Quantize 4x16 INT8 bounds + Clean-Evict D2H archive newly sealed blocks
        if n_sealed_after > n_sealed_before:
            new_sealed_vblks = req_vblks_dev[n_sealed_before:n_sealed_after]
            self.summary_index.update_from_paged_4d(
                s_idx,
                new_sealed_vblks,
                scratch_k[n_sealed_before:n_sealed_after],
            )
            self.backing_store.archive_from_gpu(
                s_idx,
                used_vblks[n_sealed_before:n_sealed_after],
                scratch_k[n_sealed_before:n_sealed_after],
                scratch_v[n_sealed_before:n_sealed_after],
            )
            self.stats["prefill_archive_d2h_bytes"] += (
                (n_sealed_after - n_sealed_before) * self.layer_slice_bytes
            )

            # If an old partial tail block at `n_sealed_before` just sealed, update its hot copy & unpin
            if num_prev % self.block_size != 0:
                old_tail_v = req_vblks_dev[n_sealed_before]
                old_p = int(self.v2p[s_idx, old_tail_v].item())
                if old_p >= 0:
                    hot_k[old_p] = scratch_k[n_sealed_before]
                    hot_v[old_p] = scratch_v[n_sealed_before]
                    self.slot_last_used[old_p] = self._next_tick()
                    self.slot_pin_epoch[old_p] = self._layer_epoch

        # Map / update current partial tail block inside global HBM hot pool (`ACTIVE_TAIL_TS`)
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

        # Prefill Tail Query Warm-Up (MFlashKV §6.3): promote Step-1 likely blocks directly GPU -> GPU
        if is_final_prompt_chunk:
            self._req_is_step1.add((req_id, s_idx))
            self._step1_q_done = False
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
                if warm_vblks.numel() > 0:
                    cur_p = self.v2p[s_idx, warm_vblks]
                    miss_mask = cur_p < 0
                    hit_mask = ~miss_mask
                    if bool(hit_mask.any().item()):
                        hit_p = cur_p[hit_mask].long()
                        self.slot_last_used[hit_p] = self._next_tick()
                        self.slot_pin_epoch[hit_p] = self._layer_epoch
                    if bool(miss_mask.any().item()):
                        miss_vblks = warm_vblks[miss_mask]
                        # Map each warm_vblk back to its logical index in `0..n_sealed_after-1`
                        eq = req_vblks_dev[:n_sealed_after].unsqueeze(0) == miss_vblks.unsqueeze(1)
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
                if s_idx == 0:
                    self.stats["tail_warmup_reqs"] += 1

        return out_req

    def _cleanup_unhit_prefetches(self, s_idx: int) -> None:
        """Unpin and age speculative lookahead prefetches that were not selected on `s_idx`."""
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
        """1-Layer Lookahead: async H2D-prefetch mandatory + prior-step Top-K DDR blocks for `s_idx + 1`."""
        if not self.enable_lookahead_prefetch or next_s >= self.num_sparse_layers:
            return

        n_sk_cfg = min(max(0, self.sink_blocks), self.k_budget)
        n_rc_cfg = (
            min(max(0, self.recent_blocks), max(0, self.k_budget - n_sk_cfg))
            if self.recent_blocks > 0
            else 0
        )
        mand_vblks: List[int] = []
        valid_sealed: set[int] = set()
        prev_tensors: List[torch.Tensor] = []

        for b_idx, ns in zip(req_indices, n_prev_sealed_list):
            if ns <= 0:
                continue
            row_np = block_table_np[b_idx]
            valid_sealed.update(int(x) for x in row_np[:ns].tolist())
            if ns <= self.k_budget:
                for pos in range(ns):
                    mand_vblks.append(int(row_np[pos]))
            else:
                for pos in range(min(n_sk_cfg, ns)):
                    mand_vblks.append(int(row_np[pos]))
                rc_start = max(n_sk_cfg, ns - n_rc_cfg)
                for pos in range(rc_start, ns):
                    mand_vblks.append(int(row_np[pos]))
                row_sel = self._req_last_sel.get(req_ids[b_idx])
                prev_t = row_sel[next_s] if row_sel is not None else None
                if prev_t is not None and int(prev_t.numel()) > 0:
                    prev_tensors.append(prev_t)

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
        has_ddr = self.backing_store.has_ddr_key
        miss_cpu: List[int] = []
        seen: set[int] = set()
        for vb in raw_miss_cpu:
            if vb in seen or vb not in valid_sealed:
                continue
            seen.add(vb)
            if has_ddr(next_s, vb):
                miss_cpu.append(vb)
        if not miss_cpu:
            return

        eligible_cnt = int(
            ((self.slot_last_used < _ACTIVE_TAIL_TS) & (self.slot_pin_epoch < min_keep_epoch))
            .sum()
            .item()
        )
        max_pf = max(0, eligible_cnt - len(req_indices))
        if max_pf <= 0:
            return
        if len(miss_cpu) > max_pf:
            miss_cpu = miss_cpu[:max_pf]
        miss_dev = torch.tensor(miss_cpu, dtype=torch.long, device=self.device)

        dst_slots = self.allocate_hot_slots(
            next_s,
            miss_dev,
            is_tail=False,
            pin_epoch=next_epoch,
            min_keep_epoch=min_keep_epoch,
        )
        pf_buf = self._ensure_gpu_pf_buf(len(miss_cpu))
        if self._prefetch_stream is not None and self.device.type == "cuda":
            self._prefetch_stream.wait_stream(torch.cuda.current_stream())
        self.backing_store.fetch_to_gpu_slots(
            next_s,
            miss_cpu,
            dst_slots,
            hot_k_flat,
            hot_v_flat,
            pf_buf,
            stream=self._prefetch_stream,
            for_prefetch=True,
            record_event=self._prefetch_event,
        )
        self._prefetch_target_layer = next_s
        self.stats["lookahead_prefetched_blocks"] += len(miss_cpu)
        self._prefetched_by_layer[next_s].update(miss_cpu)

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
        """Batched sparse decode on layer `s_idx` using Exact-LRU, delta H2D/SSD fetch, and PagedAttn."""
        assert _fa2_cuda is not None
        self.stats["decode_calls"] += 1
        bsz = len(req_indices)
        self._ensure_decode_gpu_tables(bsz)

        self._layer_epoch += 1
        cur_epoch = self._layer_epoch
        min_keep_epoch = cur_epoch  # protects current epoch & prefetched (cur_epoch + 1) slots

        # Synchronize any lookahead H2D prefetch queued by layer `s_idx - 1`
        if self._prefetch_target_layer == s_idx:
            if self._prefetch_event is not None and self.device.type == "cuda":
                torch.cuda.current_stream().wait_event(self._prefetch_event)
            self._prefetch_target_layer = -1

        hot_k_flat = hot_k.reshape(self.hot_pool_slots, self.half_elems)
        hot_v_flat = hot_v.reshape(self.hot_pool_slots, self.half_elems)

        # 1. Resolve tail blocks, refcounts, Step-1 flags, and sealed block counts on CPU
        tail_vblks: List[int] = []
        tail_offsets_list: List[int] = []
        tail_valids: List[int] = []
        n_prev_sealed_list: List[int] = []
        n_sel_list: List[int] = []
        is_step1_flags: List[bool] = []
        newly_sealed_indices: List[int] = []

        for r_pos, b_idx in enumerate(req_indices):
            s_len = int(seq_lens_np[b_idx])
            n_total = (s_len + self.block_size - 1) // self.block_size
            row_np = block_table_np[b_idx]
            rid = req_ids[b_idx]
            if s_idx == 0 or rid not in self._req_registered_vblks:
                self.sync_request_vblks_np(rid, row_np, n_total)

            tail_blk_v = int(row_np[n_total - 1])
            tail_valid = ((s_len - 1) % self.block_size) + 1
            tail_vblks.append(tail_blk_v)
            tail_offsets_list.append(tail_valid - 1)
            tail_valids.append(tail_valid)
            if tail_valid == self.block_size:
                newly_sealed_indices.append(r_pos)

            is_s1 = (rid, s_idx) in self._req_is_step1
            is_step1_flags.append(is_s1)
            if is_s1:
                self._req_is_step1.discard((rid, s_idx))
                if rid not in self._req_step1_counted:
                    self._req_step1_counted.add(rid)
                    self.stats["step1_queries"] += 1

            n_prev_sealed = (s_len - 1) // self.block_size
            n_prev_sealed_list.append(n_prev_sealed)
            n_sel_list.append(min(n_prev_sealed, self.k_budget) if n_prev_sealed > 0 else 0)

        tail_vblks_dev = torch.tensor(tail_vblks, dtype=torch.long, device=self.device)
        phys_tails = self.v2p[s_idx, tail_vblks_dev].long()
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

        self.slot_last_used[phys_tails] = _ACTIVE_TAIL_TS
        self.slot_pin_epoch[phys_tails] = cur_epoch

        tail_offsets = torch.tensor(tail_offsets_list, dtype=torch.int64, device=self.device)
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

        # 2. Check if any active tail block just hit 64 valid tokens -> Quantize & Clean-Evict D2H
        if newly_sealed_indices:
            ns_vblks = torch.tensor(
                [tail_vblks[i] for i in newly_sealed_indices], dtype=torch.long, device=self.device
            )
            ns_phys = phys_tails[newly_sealed_indices]
            self.summary_index.update_from_paged_4d(s_idx, ns_vblks, hot_k[ns_phys])
            self.backing_store.archive_from_gpu(
                s_idx, [tail_vblks[i] for i in newly_sealed_indices], hot_k[ns_phys], hot_v[ns_phys]
            )
            self.stats["decode_d2h_bytes"] += len(newly_sealed_indices) * self.layer_slice_bytes
            self.slot_last_used[ns_phys] = self._next_tick()
            self.slot_pin_epoch[ns_phys] = cur_epoch

        # 3. Batched 4x16 INT8 Quest selection over sealed prefix blocks `0 .. n_prev_sealed - 1`
        max_prev_sealed = max(n_prev_sealed_list, default=0)
        if max_prev_sealed > 0 and self.k_budget > 0:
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

            sel_vblks_2d, sel_valid_2d = self.summary_index.select_blocks_for_batch(
                s_idx,
                q_dec,
                dec_bt_gpu,
                n_prev_sealed_list,
                k_budget=self.k_budget,
                sink_blocks=self.sink_blocks,
                recent_blocks=self.recent_blocks,
            )
        else:
            sel_vblks_2d = torch.empty((bsz, 0), dtype=torch.long, device=self.device)
            sel_valid_2d = torch.empty((bsz, 0), dtype=torch.bool, device=self.device)

        k_out = int(sel_vblks_2d.shape[1])
        if k_out > 0:
            for r_pos, b_idx in enumerate(req_indices):
                rid_s = req_ids[b_idx]
                row_sel = self._req_last_sel.get(rid_s)
                if row_sel is None:
                    row_sel = [None] * self.num_sparse_layers
                    self._req_last_sel[rid_s] = row_sel
                nr = n_sel_list[r_pos]
                row_sel[s_idx] = sel_vblks_2d[r_pos, :nr].detach() if nr > 0 else None

        # 4. Vectorized HBM hit/miss resolution across selected blocks & exact delta fetch
        if k_out > 0:
            phys_2d = self.v2p[s_idx, sel_vblks_2d]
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
            if pf_set:
                self._cleanup_unhit_prefetches(s_idx)

            if n_miss_entries > 0:
                miss_uniq = torch.unique(sel_vblks_2d[miss_2d], sorted=False)
                miss_cpu = [int(x) for x in miss_uniq.cpu().tolist()]
                dst_slots = self.allocate_hot_slots(
                    s_idx,
                    miss_uniq,
                    is_tail=False,
                    pin_epoch=cur_epoch,
                    min_keep_epoch=min_keep_epoch,
                )
                gpu_buf = self._ensure_gpu_load_buf(len(miss_cpu))
                self.backing_store.fetch_to_gpu_slots(
                    s_idx,
                    miss_cpu,
                    dst_slots,
                    hot_k_flat,
                    hot_v_flat,
                    gpu_buf,
                )
                self.stats["decode_h2d_bytes"] += len(miss_cpu) * self.layer_slice_bytes
        elif self._prefetched_by_layer[s_idx]:
            self._cleanup_unhit_prefetches(s_idx)

        # 5. Schedule 1-Layer Lookahead Prefetch (`s_idx + 1`) before attention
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

        # 6. Build contiguous sparse block table & seq_lens -> Execute direct ROCm PagedAttention
        max_cols = k_out + 1
        bt_contig = torch.zeros((bsz, max_cols), dtype=torch.int32, device=self.device)
        if k_out > 0:
            bt_contig[:, :k_out] = self.v2p[s_idx, sel_vblks_2d]
        n_sel_gpu = torch.tensor(n_sel_list, dtype=torch.int64, device=self.device)
        bt_contig.scatter_(1, n_sel_gpu.unsqueeze(1), phys_tails.to(torch.int32).unsqueeze(1))

        sparse_seq_lens = [n_sel_list[r] * self.block_size + tail_valids[r] for r in range(bsz)]
        max_sparse_s = max(sparse_seq_lens, default=1)
        self._dec_seq_gpu[:bsz].copy_(
            torch.tensor(sparse_seq_lens, dtype=torch.int32, device=self.device)
        )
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
        """Route one forward pass on sparse layer `layer_idx >= dense_first_k`."""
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
            if q_len == 1 and int(num_computed_np[b_idx]) > 0:
                decode_indices.append(b_idx)
                decode_tok_pos.append(q0)
                continue

            # Prefill / Chunked-Prefill / Mixed multi-token request
            assert key is not None and value is not None
            self._sync_pending_prefetch()
            self._layer_epoch += 1
            num_prev = int(num_computed_np[b_idx])
            s_len = int(seq_lens_np[b_idx])
            n_total = (s_len + self.block_size - 1) // self.block_size
            row_blks = block_table_np[b_idx, :n_total].tolist()
            if prompt_lens_np is not None:
                p_len = int(prompt_lens_np[b_idx])
                self._req_prompt_len[req_ids[b_idx]] = p_len
            else:
                p_len = self._req_prompt_len.get(req_ids[b_idx], s_len)
            is_final = s_len >= p_len

            out_req = self._run_prefill_layer_one(
                s_idx=s_idx,
                req_id=req_ids[b_idx],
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
            self.write_stats_snapshot(force=bool(not decode_indices))

        return output

    def get_stats(self) -> Dict[str, Any]:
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
            "tail_warmup_tokens": self.tail_warmup_tokens,
            "enable_lookahead_prefetch": self.enable_lookahead_prefetch,
            "step1_hbm_hit_rate": round(self.stats["step1_hbm_hits"] / s1_acc, 4) if s1_acc else 0.0,
            "steady_hbm_hit_rate": round(self.stats["steady_hbm_hits"] / st_acc, 4) if st_acc else 0.0,
            "decode_h2d_mib": round(self.stats["decode_h2d_bytes"] / (1024.0 * 1024.0), 4),
            "decode_d2h_mib": round(self.stats["decode_d2h_bytes"] / (1024.0 * 1024.0), 4),
            "prefill_archive_d2h_gib": round(
                self.stats["prefill_archive_d2h_bytes"] / (1024 ** 3), 4
            ),
            "backing_store": self.backing_store.get_stats(),
        }
        return snap

    def write_stats_snapshot(self, force: bool = False) -> None:
        if self.stats_out_path is None:
            return
        now = time.perf_counter()
        if not force and (now - self._last_snap_ts) < 0.25:
            return
        self._last_snap_ts = now
        try:
            self.stats_out_path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(self.get_stats(), indent=2) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=".p3_stats_", suffix=".json", dir=str(self.stats_out_path.parent)
            )
            try:
                os.write(fd, data.encode("utf-8"))
            finally:
                os.close(fd)
            os.replace(tmp_name, self.stats_out_path)
        except OSError:
            pass

    def close(self) -> None:
        self._sync_pending_prefetch()
        self.write_stats_snapshot(force=True)
        self.backing_store.close()


def parse_p3_env_config() -> Dict[str, Any]:
    """Read Stage P3 planner hyperparameters from environment variables."""
    slice_bytes = 262144  # 2 * 8 * 64 * 128 * 2B
    ddr_gib = float(os.environ.get("HYGON_P3_DDR_GIB", "28.0"))
    ssd_gib = float(os.environ.get("HYGON_P3_SSD_GIB", "62.0"))
    return {
        "enabled": os.environ.get("HYGON_P3_SPARSE_ENABLE", "0") == "1",
        "dense_first_k": int(os.environ.get("HYGON_P3_DENSE_LAYERS", "2")),
        "max_virtual_blocks": int(os.environ.get("HYGON_P3_VIRTUAL_BLOCKS", "10752")),
        "hot_pool_slots_override": int(os.environ.get("HYGON_P3_HOT_SLOTS", "0")),
        "k_budget": int(os.environ.get("HYGON_P3_K_BUDGET", "80")),
        "sink_blocks": int(os.environ.get("HYGON_P3_SINK_BLOCKS", "2")),
        "recent_blocks": int(os.environ.get("HYGON_P3_RECENT_BLOCKS", "16")),
        "tail_warmup_tokens": int(os.environ.get("HYGON_P3_TAIL_WARMUP", "64")),
        "enable_lookahead_prefetch": os.environ.get("HYGON_P3_LOOKAHEAD", "1") == "1",
        "ddr_max_slots": int((ddr_gib * (1024 ** 3)) // slice_bytes),
        "ssd_max_slots": int((ssd_gib * (1024 ** 3)) // slice_bytes),
        "ssd_cache_dir": os.environ.get("HYGON_P3_SSD_DIR", "/workspace/logs/p3_ssd_cache"),
        "ssd_queue_depth": int(os.environ.get("HYGON_P3_SSD_QD", "8")),
        "ssd_io_mode": os.environ.get("HYGON_P3_SSD_IO_MODE", "o_direct"),
        "stats_out_path": os.environ.get("HYGON_P3_STATS_OUT") or None,
        "headroom_gib": float(os.environ.get("HYGON_P3_HEADROOM_GIB", "2.0")),
    }


__all__ = [
    "GlobalSingleLayerLRUPlanner",
    "SingleLayerBackingStore",
    "parse_p3_env_config",
]
