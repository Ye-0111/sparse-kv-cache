"""Eviction policies (LRU and shared-prefix Ref-LRU) and 3-tier block movement orchestration."""

from __future__ import annotations

import time
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from .block_meta import BlockMeta, BlockState, BlockTable
from .profiler import InferenceProfiler
from .storage_tiers import HBMFixedPool, NVMeSSDStore, PinnedRAMPool


class LRUEvictor:
    """Selects least-recently-used unpinned victim blocks for HBM and RAM eviction."""

    def __init__(self, sink_blocks: int = 4) -> None:
        self.sink_blocks = sink_blocks

    def _hbm_candidates(self, blocks: Sequence[BlockMeta], active_seq_id: int) -> List[BlockMeta]:
        return [
            b
            for b in blocks
            if b.hbm_slot >= 0
            and not b.pinned_in_step
            and b.state != BlockState.WRITING_TAIL
            and not (b.seq_id == active_seq_id and b.logical_block_id < self.sink_blocks)
        ]

    @staticmethod
    def _ram_candidates(blocks: Sequence[BlockMeta]) -> List[BlockMeta]:
        candidates = [
            b for b in blocks if b.ram_slot >= 0 and b.hbm_slot < 0 and not b.pinned_in_step
        ]
        if not candidates:
            candidates = [b for b in blocks if b.ram_slot >= 0 and b.hbm_slot < 0]
        return candidates

    @staticmethod
    def eviction_key(meta: BlockMeta, active_seq_id: int = 0) -> Tuple[int, ...]:
        """Priority tuple where smaller keys are evicted first."""
        return (int(meta.last_access_step), int(meta.logical_block_id))

    def select_hbm_victim(
        self, blocks: Sequence[BlockMeta], active_seq_id: int = 0
    ) -> BlockMeta:
        """Pick LRU HBM-resident victim obeying hard-pinning constraints."""
        candidates = self._hbm_candidates(blocks, active_seq_id)
        if not candidates:
            raise RuntimeError(
                "No evictable HBM block found: all HBM blocks are hard-pinned, sink, or tail"
            )
        return min(candidates, key=lambda b: self.eviction_key(b, active_seq_id))

    def select_ram_victim(
        self, blocks: Sequence[BlockMeta], active_seq_id: int = 0
    ) -> BlockMeta:
        """Pick LRU unpinned RAM-only victim (preferring not pinned_in_step)."""
        candidates = self._ram_candidates(blocks)
        if not candidates:
            raise RuntimeError("No evictable RAM-only block found in PinnedRAMPool")
        return min(candidates, key=lambda b: self.eviction_key(b, active_seq_id))


class RefLRUEvictor(LRUEvictor):
    """Priority-based victim selector protecting shared-prefix (ref_count>=2) blocks over private blocks."""

    @staticmethod
    def _eviction_key(meta: BlockMeta, active_seq_id: int) -> Tuple[int, int, int, int]:
        if meta.is_shared_prefix or meta.ref_count > 1:
            tier_prio = 2
        elif meta.seq_id != active_seq_id:
            tier_prio = 0
        else:
            tier_prio = 1
        return (
            tier_prio,
            int(meta.ref_count),
            int(meta.last_access_step),
            int(meta.logical_block_id),
        )

    @staticmethod
    def eviction_key(meta: BlockMeta, active_seq_id: int = 0) -> Tuple[int, ...]:
        return RefLRUEvictor._eviction_key(meta, active_seq_id)

    def select_hbm_victim(
        self, blocks: Sequence[BlockMeta], active_seq_id: int = 0
    ) -> BlockMeta:
        candidates = self._hbm_candidates(blocks, active_seq_id)
        if not candidates:
            raise RuntimeError(
                "No evictable HBM block found: all HBM blocks are hard-pinned, sink, or tail"
            )
        return min(candidates, key=lambda b: self.eviction_key(b, active_seq_id))

    def select_ram_victim(
        self, blocks: Sequence[BlockMeta], active_seq_id: int = 0
    ) -> BlockMeta:
        candidates = self._ram_candidates(blocks)
        if not candidates:
            raise RuntimeError("No evictable RAM-only block found in PinnedRAMPool")
        return min(candidates, key=lambda b: self.eviction_key(b, active_seq_id))


class TieredBlockManager:
    """Coordinates eviction and promotion across HBMFixedPool, PinnedRAMPool, and NVMeSSDStore."""

    def __init__(
        self,
        block_table: BlockTable,
        hbm_pool: HBMFixedPool,
        ram_pool: PinnedRAMPool,
        ssd_store: Optional[NVMeSSDStore],
        evictor: LRUEvictor,
        profiler: InferenceProfiler,
        sink_blocks: int = 4,
        all_blocks_fn: Optional[Callable[[], Sequence[BlockMeta]]] = None,
    ) -> None:
        self.block_table = block_table
        self.hbm_pool = hbm_pool
        self.ram_pool = ram_pool
        self.ssd_store = ssd_store
        self.evictor = evictor
        self.profiler = profiler
        self.sink_blocks = sink_blocks
        self.block_bytes = hbm_pool.block_bytes
        self.all_blocks_fn = all_blocks_fn
        self._pinned_metas: List[BlockMeta] = []

        # Dedicated 1-block pinned host staging buffer used for SSD <-> HBM I/O without perturbing RAM pool.
        self._ssd_host_stage: Optional[torch.Tensor] = None
        if self.ssd_store is not None:
            self._ssd_host_stage = torch.empty(
                (
                    hbm_pool.num_layers,
                    2,
                    hbm_pool.num_kv_heads,
                    hbm_pool.block_size,
                    hbm_pool.head_dim,
                ),
                dtype=hbm_pool.dtype,
                pin_memory=torch.cuda.is_available(),
            )

    def _get_all_blocks(self) -> Sequence[BlockMeta]:
        if self.all_blocks_fn is not None:
            return self.all_blocks_fn()
        return self.block_table.blocks

    def _evict_ram_slot_to_ssd(self) -> int:
        """Evict one RAM-only block to NVMe SSD and return the freed RAM slot."""
        if self.ssd_store is None:
            raise RuntimeError(
                "PinnedRAMPool exhausted and no Tier 2 NVMeSSDStore is configured"
            )
        victim = self.evictor.select_ram_victim(
            self._get_all_blocks(), active_seq_id=self.block_table.seq_id
        )
        ram_slot = victim.ram_slot
        if victim.ssd_offset is None:
            ssd_slot = self.ssd_store.allocate_slot()
            self.ssd_store.write_block(ssd_slot, self.ram_pool.get_slot_tensor(ram_slot))
            victim.ssd_offset = ssd_slot
            victim.resident_tiers.add("SSD")
            self.profiler.ram_to_ssd_blocks += 1
            self.profiler.ram_to_ssd_bytes += self.block_bytes

        self.ram_pool.free_slot(ram_slot)
        victim.ram_slot = -1
        victim.resident_tiers.discard("RAM")
        return ram_slot

    def _acquire_ram_slot(self) -> int:
        if self.ram_pool.num_free_slots > 0:
            return self.ram_pool.allocate_slot()
        self._evict_ram_slot_to_ssd()
        return self.ram_pool.allocate_slot()

    def _demote_stage_to_lower_tiers(self, meta: BlockMeta, stage_gpu: torch.Tensor) -> None:
        """Offload a SEALED 1-block GPU tensor directly to Tier 1 RAM (or Tier 2 SSD)."""
        if self.ram_pool.max_blocks > 0:
            ram_slot = self._acquire_ram_slot()
            dst_tensor = self.ram_pool.get_slot_tensor(ram_slot)
            use_nb = self.hbm_pool.device.type == "cuda" and dst_tensor.is_pinned()
            dst_tensor.copy_(stage_gpu, non_blocking=use_nb)
            self.hbm_pool._sync_if_cuda()
            meta.ram_slot = ram_slot
            meta.resident_tiers.add("RAM")
            self.profiler.d2h_blocks += 1
            self.profiler.d2h_bytes += self.block_bytes
            return

        if self.ssd_store is None or self._ssd_host_stage is None:
            raise RuntimeError("No Tier 1 RAM or Tier 2 SSD available for offloading")

        use_nb = self.hbm_pool.device.type == "cuda" and self._ssd_host_stage.is_pinned()
        self._ssd_host_stage.copy_(stage_gpu, non_blocking=use_nb)
        self.hbm_pool._sync_if_cuda()
        self.profiler.d2h_blocks += 1
        self.profiler.d2h_bytes += self.block_bytes
        if meta.ssd_offset is None:
            ssd_slot = self.ssd_store.allocate_slot()
            self.ssd_store.write_block(ssd_slot, self._ssd_host_stage)
            meta.ssd_offset = ssd_slot
            meta.resident_tiers.add("SSD")
            self.profiler.ram_to_ssd_blocks += 1
            self.profiler.ram_to_ssd_bytes += self.block_bytes

    def demote_prefill_slice(
        self,
        meta: BlockMeta,
        layer_kv_list: Sequence[tuple[torch.Tensor, torch.Tensor]],
        start_tok: int,
        end_tok: int,
    ) -> None:
        """Offload an excess SEALED prefill block straight to lower storage tiers."""
        stage_gpu = self.hbm_pool.stage_from_layer_kv_slice(layer_kv_list, start_tok, end_tok)
        self._demote_stage_to_lower_tiers(meta, stage_gpu)

    def evict_one_hbm_block(self, step: int, new_reason: str, new_block_id: int) -> int:
        """Evict one unpinned SEALED block from HBM to RAM/SSD and return its HBM slot."""
        t0 = time.perf_counter()
        victim = self.evictor.select_hbm_victim(
            self._get_all_blocks(), active_seq_id=self.block_table.seq_id
        )
        hbm_slot = victim.hbm_slot

        if self.ram_pool.max_blocks > 0:
            ram_slot = self._acquire_ram_slot()
            self.hbm_pool.copy_slot_to_host(hbm_slot, self.ram_pool.get_slot_tensor(ram_slot))
            victim.ram_slot = ram_slot
            victim.resident_tiers.add("RAM")
        elif self.ssd_store is not None and self._ssd_host_stage is not None:
            self.hbm_pool.copy_slot_to_host(hbm_slot, self._ssd_host_stage)
            if victim.ssd_offset is None:
                ssd_slot = self.ssd_store.allocate_slot()
                self.ssd_store.write_block(ssd_slot, self._ssd_host_stage)
                victim.ssd_offset = ssd_slot
                victim.resident_tiers.add("SSD")
                self.profiler.ram_to_ssd_blocks += 1
                self.profiler.ram_to_ssd_bytes += self.block_bytes
        else:
            raise RuntimeError("Cannot evict HBM block: both RAM and SSD tiers are disabled")

        victim.hbm_slot = -1
        victim.resident_tiers.discard("HBM")
        self.profiler.d2h_blocks += 1
        self.profiler.d2h_bytes += self.block_bytes
        self.profiler.record_slot_reuse(
            step=step,
            hbm_slot=hbm_slot,
            evicted_block_id=victim.logical_block_id,
            new_reason=new_reason,
            new_block_id=new_block_id,
        )
        if self.profiler.t_evict_d2h_ms:
            self.profiler.t_evict_d2h_ms[-1] += (time.perf_counter() - t0) * 1000.0
        return hbm_slot

    def acquire_hbm_slot(self, step: int, new_reason: str, new_block_id: int) -> int:
        """Allocate a free HBM slot or evict an unpinned HBM victim if full."""
        if self.hbm_pool.num_free_slots > 0:
            return self.hbm_pool.allocate_slot()
        return self.evict_one_hbm_block(step=step, new_reason=new_reason, new_block_id=new_block_id)

    def set_step_pins(self, selected_ids: Sequence[int]) -> None:
        """Mark hard-pinned blocks for the current decode step in O(|pinned|)."""
        self.clear_step_pins()
        blocks = self.block_table.blocks
        n = len(blocks)
        pin_set = set(int(bid) for bid in selected_ids if 0 <= int(bid) < n)
        for bid in range(min(self.sink_blocks, n)):
            pin_set.add(bid)
        if n > 0 and blocks[-1].state == BlockState.WRITING_TAIL:
            pin_set.add(n - 1)

        for bid in pin_set:
            meta = blocks[bid]
            meta.pinned_in_step = True
            self._pinned_metas.append(meta)

    def pin_block(self, meta: BlockMeta) -> None:
        """Pin an individual BlockMeta (e.g., newly opened tail) for the active step."""
        if not meta.pinned_in_step:
            meta.pinned_in_step = True
            self._pinned_metas.append(meta)

    def clear_step_pins(self) -> None:
        for meta in self._pinned_metas:
            meta.pinned_in_step = False
        self._pinned_metas.clear()

    def ensure_blocks_in_hbm(self, selected_ids: Sequence[int], step: int) -> None:
        """Ensure all selected logical blocks reside in HBM, promoting RAM hits before SSD hits."""
        ram_needed: List[int] = []
        ssd_needed: List[int] = []

        for bid in selected_ids:
            meta = self.block_table.blocks[bid]
            if meta.hbm_slot >= 0:
                self.profiler.hbm_hits += 1
                meta.last_access_step = step
            elif meta.ram_slot >= 0:
                ram_needed.append(bid)
            elif meta.ssd_offset is not None and self.ssd_store is not None:
                ssd_needed.append(bid)
            else:
                raise RuntimeError(
                    f"Logical block {bid} has no resident data in HBM, RAM, or SSD: {meta}"
                )

        # Promote RAM-resident blocks via symmetric dual-stage swap: stage into
        # _promote_stage and free the RAM slot BEFORE evicting an HBM block into RAM.
        for bid in ram_needed:
            meta = self.block_table.blocks[bid]
            self.profiler.ram_hits += 1
            ram_slot = meta.ram_slot
            t0 = time.perf_counter()
            self.hbm_pool.stage_promote_from_host(self.ram_pool.get_slot_tensor(ram_slot))
            stage_ms = (time.perf_counter() - t0) * 1000.0

            self.ram_pool.free_slot(ram_slot)
            meta.ram_slot = -1
            meta.resident_tiers.discard("RAM")

            dst_hbm_slot = self.acquire_hbm_slot(
                step=step, new_reason="promote_ram", new_block_id=bid
            )
            t1 = time.perf_counter()
            self.hbm_pool.commit_promote_stage(dst_hbm_slot)
            commit_ms = (time.perf_counter() - t1) * 1000.0
            if self.profiler.t_fetch_ram_to_hbm_ms:
                self.profiler.t_fetch_ram_to_hbm_ms[-1] += stage_ms + commit_ms

            meta.hbm_slot = dst_hbm_slot
            meta.resident_tiers.add("HBM")
            meta.last_access_step = step
            self.profiler.h2d_blocks += 1
            self.profiler.h2d_bytes += self.block_bytes

        for bid in ssd_needed:
            meta = self.block_table.blocks[bid]
            self.profiler.ssd_hits += 1
            assert self._ssd_host_stage is not None and self.ssd_store is not None
            t_ssd0 = time.perf_counter()
            self.ssd_store.read_block(meta.ssd_offset, self._ssd_host_stage)
            ssd_ms = (time.perf_counter() - t_ssd0) * 1000.0
            self.profiler.ssd_to_ram_blocks += 1
            self.profiler.ssd_to_ram_bytes += self.block_bytes
            if self.profiler.t_fetch_ssd_to_ram_ms:
                self.profiler.t_fetch_ssd_to_ram_ms[-1] += ssd_ms

            dst_hbm_slot = self.acquire_hbm_slot(
                step=step, new_reason="promote_ssd", new_block_id=bid
            )
            t_h2d0 = time.perf_counter()
            self.hbm_pool.copy_slot_from_host(dst_hbm_slot, self._ssd_host_stage)
            h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0
            if self.profiler.t_fetch_ram_to_hbm_ms:
                self.profiler.t_fetch_ram_to_hbm_ms[-1] += h2d_ms

            meta.hbm_slot = dst_hbm_slot
            meta.resident_tiers.add("HBM")
            meta.last_access_step = step
            self.profiler.h2d_blocks += 1
            self.profiler.h2d_bytes += self.block_bytes

    def promote_ssd_prefix_stage_if_beneficial(self, meta: BlockMeta, step: int) -> None:
        """Commit an SSD-loaded prefix block from _promote_stage into HBM if higher priority than LRU victim."""
        if meta.hbm_slot >= 0:
            return
        if self.hbm_pool.num_free_slots > 0:
            dst_slot = self.hbm_pool.allocate_slot()
            self.hbm_pool.commit_promote_stage(dst_slot)
            meta.hbm_slot = dst_slot
            meta.resident_tiers.add("HBM")
            meta.last_access_step = step
            return

        cands = self.evictor._hbm_candidates(self._get_all_blocks(), self.block_table.seq_id)
        if not cands:
            return
        victim = min(cands, key=lambda b: self.evictor.eviction_key(b, self.block_table.seq_id))
        if self.evictor.eviction_key(meta, self.block_table.seq_id) > self.evictor.eviction_key(
            victim, self.block_table.seq_id
        ):
            dst_slot = self.evict_one_hbm_block(
                step=step,
                new_reason="prefix_ssd_promote",
                new_block_id=meta.logical_block_id,
            )
            self.hbm_pool.commit_promote_stage(dst_slot)
            meta.hbm_slot = dst_slot
            meta.resident_tiers.add("HBM")
            meta.last_access_step = step
