"""Main inference engine orchestrating Prefill -> Archive & Switch -> Dynamic/Tiered Decode."""

from __future__ import annotations

import gc
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .block_meta import BlockMeta, BlockState, BlockTable, PrefixBlockCache
from .config import TieredKVConfig
from .eviction import LRUEvictor, RefLRUEvictor, TieredBlockManager
from .profiler import InferenceProfiler
from .qwen3_adapter import Qwen3PagedAdapter
from .selector import BlockSelector
from .storage_tiers import HBMFixedPool, NVMeSSDStore, PinnedRAMPool


class PagedKVEngine:
    """Single-request / sequential-session 3-tier sparse KV cache inference engine."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: TieredKVConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(device)

        spec = config.kv_spec
        self.adapter = Qwen3PagedAdapter(model)
        self.hbm_pool = HBMFixedPool(
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            max_blocks=config.hbm_max_blocks,
            block_size=spec.block_size,
            head_dim=spec.head_dim,
            dtype=spec.torch_dtype,
            device=self.device,
        )
        self.ram_pool = PinnedRAMPool(
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            max_blocks=config.ram_max_blocks,
            block_size=spec.block_size,
            head_dim=spec.head_dim,
            dtype=spec.torch_dtype,
            pin_memory=(self.device.type == "cuda"),
        )
        self.ssd_store: Optional[NVMeSSDStore] = (
            NVMeSSDStore(
                cache_dir=config.ssd_cache_dir,
                block_bytes=spec.bytes_per_block,
                io_mode=config.ssd_io_mode,
            )
            if config.ssd_cache_dir
            else None
        )

        self.needs_summaries: bool = config.selection_policy in (
            "dynamic_layer0",
            "hybrid_dense_first_k",
            "dynamic_per_layer",
        ) or config.enable_prefix_cache
        self.summary_layers: int = (
            spec.num_layers if config.summary_mode == "all_layers" else 1
        )
        self.dense_first_k_layers: int = (
            int(config.dense_first_k_layers)
            if config.selection_policy == "hybrid_dense_first_k"
            else 0
        )
        self.dense_first_k_pool: Optional[HBMFixedPool] = None

        self.profiler = InferenceProfiler(device=self.device)
        self.evictor: LRUEvictor = (
            RefLRUEvictor(sink_blocks=config.sink_blocks)
            if config.eviction_policy == "ref_lru"
            else LRUEvictor(sink_blocks=config.sink_blocks)
        )
        self.selector = BlockSelector()
        self.prefix_cache: Optional[PrefixBlockCache] = (
            PrefixBlockCache() if config.enable_prefix_cache else None
        )
        self.block_table = self._new_block_table(seq_id=0)
        self.tier_manager = self._build_tier_manager()

        self.step_count: int = 0
        self.last_step_info: Dict[str, Any] = {}
        self.profiler.record_init()

    def _new_block_table(self, seq_id: int) -> BlockTable:
        spec = self.config.kv_spec
        return BlockTable(
            block_size=spec.block_size,
            seq_id=seq_id,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            summary_layers=self.summary_layers,
            dtype=spec.torch_dtype,
            device=self.device if self.needs_summaries else "cpu",
        )

    def _build_tier_manager(self) -> TieredBlockManager:
        all_blocks_fn = (
            (lambda: self.prefix_cache.all_blocks)
            if self.prefix_cache is not None
            else None
        )
        return TieredBlockManager(
            block_table=self.block_table,
            hbm_pool=self.hbm_pool,
            ram_pool=self.ram_pool,
            ssd_store=self.ssd_store,
            evictor=self.evictor,
            profiler=self.profiler,
            sink_blocks=self.config.sink_blocks,
            all_blocks_fn=all_blocks_fn,
        )

    def _sync_if_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _current_step_index(self) -> int:
        if self.prefix_cache is not None:
            return self.prefix_cache.global_step
        return self.step_count

    def _ensure_dense_first_k_pool(self, min_blocks: int) -> Optional[HBMFixedPool]:
        """Allocate or grow the auxiliary dense HBM pool for hybrid_dense_first_k layers."""
        k = self.dense_first_k_layers
        if k <= 0:
            return None
        spec = self.config.kv_spec
        if self.dense_first_k_pool is None:
            cap = max(self.config.hbm_max_blocks, min_blocks + 128)
            self.dense_first_k_pool = HBMFixedPool(
                num_layers=k,
                num_kv_heads=spec.num_kv_heads,
                max_blocks=cap,
                block_size=spec.block_size,
                head_dim=spec.head_dim,
                dtype=spec.torch_dtype,
                device=self.device,
            )
        elif min_blocks > self.dense_first_k_pool.max_blocks:
            old_pool = self.dense_first_k_pool
            new_cap = max(old_pool.max_blocks * 2, min_blocks + 128)
            new_pool = HBMFixedPool(
                num_layers=k,
                num_kv_heads=spec.num_kv_heads,
                max_blocks=new_cap,
                block_size=spec.block_size,
                head_dim=spec.head_dim,
                dtype=spec.torch_dtype,
                device=self.device,
            )
            used = old_pool.max_blocks
            new_pool.pool[:, :, :, :used, :, :].copy_(old_pool.pool)
            new_pool.allocate_slots(old_pool.num_used_slots)
            del old_pool
            self.dense_first_k_pool = new_pool
        else:
            self.dense_first_k_pool.reset()
        return self.dense_first_k_pool

    def _release_prior_unsealed_tail(self) -> None:
        """Free any leftover WRITING_TAIL block from a completed request in prefix-cache mode."""
        if not self.block_table.blocks:
            return
        tail = self.block_table.blocks[-1]
        if tail.state == BlockState.WRITING_TAIL and not tail.is_shared_prefix:
            if tail.hbm_slot >= 0:
                self.hbm_pool.free_slot(tail.hbm_slot)
                tail.hbm_slot = -1
            if tail.ram_slot >= 0:
                self.ram_pool.free_slot(tail.ram_slot)
                tail.ram_slot = -1
            if tail.ssd_offset is not None and self.ssd_store is not None:
                self.ssd_store.free_slot(tail.ssd_offset)
                tail.ssd_offset = None
            tail.resident_tiers.clear()
        if self.prefix_cache is not None:
            self.prefix_cache.prune_unresident()

    def reset_session(self, seq_id: int = 0) -> None:
        """Clear all pools, persistent prefix cache, and metadata."""
        if self.prefix_cache is not None:
            self.prefix_cache.clear()
        self._hard_reset(seq_id=seq_id)

    def _hard_reset(self, seq_id: int = 0) -> None:
        self.hbm_pool.reset()
        self.ram_pool.reset()
        if self.ssd_store is not None:
            self.ssd_store.reset()
        if self.dense_first_k_pool is not None:
            self.dense_first_k_pool.reset()
        self.profiler.reset()
        self.block_table = self._new_block_table(seq_id=seq_id)
        self.tier_manager = self._build_tier_manager()
        self.step_count = 0
        self.last_step_info = {}
        self.profiler.record_init()

    def reset(self, seq_id: int = 0) -> None:
        """Reset per-request control state while preserving persistent tiers in prefix-cache mode."""
        if self.prefix_cache is None:
            self._hard_reset(seq_id=seq_id)
            return

        self._release_prior_unsealed_tail()
        if self.dense_first_k_pool is not None:
            self.dense_first_k_pool.reset()
        self.profiler.reset()
        self.block_table = self._new_block_table(seq_id=seq_id)
        self.tier_manager = self._build_tier_manager()
        self.step_count = 0
        self.last_step_info = {}
        self.profiler.record_init()

    def cleanup(self) -> None:
        """Release Tier 2 NVMe SSD temporary files/dir and auxiliary GPU pools cleanly."""
        if self.ssd_store is not None:
            self.ssd_store.cleanup(remove_dir=True)
            self.ssd_store = None
        if self.dense_first_k_pool is not None:
            del self.dense_first_k_pool
            self.dense_first_k_pool = None

    def _select_initial_hbm_blocks(self, num_blocks: int) -> List[int]:
        """Select sink + most-recent blocks (including tail) to keep in HBM after switch."""
        keep: set[int] = set(range(min(self.config.sink_blocks, num_blocks)))
        keep.add(num_blocks - 1)
        bid = num_blocks - 2
        while bid >= 0 and len(keep) < self.config.hbm_max_blocks:
            keep.add(bid)
            bid -= 1
        return sorted(keep)

    def _register_sealed_blocks_in_prefix_cache(self, blocks: Sequence[BlockMeta]) -> None:
        if self.prefix_cache is None:
            return
        for meta in blocks:
            self.prefix_cache.register_block(meta)

    def _archive_and_switch(
        self,
        token_list: List[int],
        seq_len: int,
        layer_kv_list: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Offload excess prefill blocks to RAM/SSD, keep HBM subset, summarize, and free prefill KV."""
        t_sw0 = time.perf_counter()
        bs = self.config.kv_spec.block_size
        num_blocks = math.ceil(seq_len / bs)
        keep_ids = self._select_initial_hbm_blocks(num_blocks)
        keep_set = set(keep_ids)
        offload_ids = [bid for bid in range(num_blocks) if bid not in keep_set]

        init_step = self._current_step_index()
        self.block_table.register_prefill_blocks(token_list, [-1] * num_blocks, initial_step=init_step)
        if self.needs_summaries:
            self.block_table.record_prefill_summaries_from_kv_list(layer_kv_list, start_block_id=0)
        self._register_sealed_blocks_in_prefix_cache(self.block_table.blocks)

        # Populate dense auxiliary pool before clearing layer_kv_list if hybrid mode is active.
        if self.dense_first_k_layers > 0:
            dense_pool = self._ensure_dense_first_k_pool(num_blocks)
            assert dense_pool is not None
            dense_slots = dense_pool.allocate_slots(num_blocks)
            for l_idx in range(self.dense_first_k_layers):
                k_l, v_l = layer_kv_list[l_idx]
                dense_pool.write_prefill_layer(l_idx, k_l, v_l, dense_slots)

        for bid in offload_ids:
            start_tok = bid * bs
            end_tok = min(start_tok + bs, seq_len)
            meta = self.block_table.blocks[bid]
            self.tier_manager.demote_prefill_slice(meta, layer_kv_list, start_tok, end_tok)

        for bid in keep_ids:
            start_tok = bid * bs
            end_tok = min(start_tok + bs, seq_len)
            slot = self.hbm_pool.allocate_slot()
            self.hbm_pool.load_from_layer_kv_slice(slot, layer_kv_list, start_tok, end_tok)
            meta = self.block_table.blocks[bid]
            meta.hbm_slot = slot
            meta.resident_tiers.add("HBM")
            meta.last_access_step = init_step

        layer_kv_list.clear()
        del layer_kv_list
        gc.collect()
        self._sync_if_cuda()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        switch_ms = (time.perf_counter() - t_sw0) * 1000.0
        self.profiler.record_switch_end(switch_ms)

    def _assemble_prefix_kv(
        self, matched_blocks: Sequence[BlockMeta]
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Assemble cached Post-RoPE K/V tensors for matched prefix blocks without mutating tiers."""
        spec = self.config.kv_spec
        bs = spec.block_size
        n_blk = len(matched_blocks)
        l_pre = n_blk * bs
        prefix_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.empty(
                    (1, spec.num_kv_heads, l_pre, spec.head_dim),
                    dtype=spec.torch_dtype,
                    device=self.device,
                ),
                torch.empty(
                    (1, spec.num_kv_heads, l_pre, spec.head_dim),
                    dtype=spec.torch_dtype,
                    device=self.device,
                ),
            )
            for _ in range(spec.num_layers)
        ]

        block_bytes = self.hbm_pool.block_bytes
        pinned_sinks = list(matched_blocks[: self.config.sink_blocks])
        for s_meta in pinned_sinks:
            s_meta.pinned_in_step = True

        try:
            for b_idx, meta in enumerate(matched_blocks):
                t0 = b_idx * bs
                t1 = t0 + bs
                promote_ssd = False
                if meta.hbm_slot >= 0:
                    self.profiler.prefix_hbm_hits += 1
                    self.profiler.hbm_hits += 1
                    src_gpu = self.hbm_pool.pool[:, :, :, meta.hbm_slot, :, :]
                elif meta.ram_slot >= 0:
                    self.profiler.prefix_ram_hits += 1
                    self.profiler.ram_hits += 1
                    host_src = self.ram_pool.get_slot_tensor(meta.ram_slot)
                    use_nb = self.device.type == "cuda" and host_src.is_pinned()
                    self.hbm_pool._promote_stage.copy_(host_src, non_blocking=use_nb)
                    self._sync_if_cuda()
                    src_gpu = self.hbm_pool._promote_stage
                    self.profiler.h2d_blocks += 1
                    self.profiler.h2d_bytes += block_bytes
                elif meta.ssd_offset is not None and self.ssd_store is not None:
                    self.profiler.prefix_ssd_hits += 1
                    self.profiler.ssd_hits += 1
                    assert self.tier_manager._ssd_host_stage is not None
                    self.ssd_store.read_block(meta.ssd_offset, self.tier_manager._ssd_host_stage)
                    self.profiler.ssd_to_ram_blocks += 1
                    self.profiler.ssd_to_ram_bytes += block_bytes
                    use_nb = (
                        self.device.type == "cuda" and self.tier_manager._ssd_host_stage.is_pinned()
                    )
                    self.hbm_pool._promote_stage.copy_(
                        self.tier_manager._ssd_host_stage, non_blocking=use_nb
                    )
                    self._sync_if_cuda()
                    src_gpu = self.hbm_pool._promote_stage
                    self.profiler.h2d_blocks += 1
                    self.profiler.h2d_bytes += block_bytes
                    promote_ssd = True
                else:
                    raise RuntimeError(
                        f"Cached prefix block {b_idx} has no resident tier data: {meta}"
                    )

                for l_idx in range(spec.num_layers):
                    prefix_kv[l_idx][0][0, :, t0:t1, :].copy_(src_gpu[l_idx, 0])
                    prefix_kv[l_idx][1][0, :, t0:t1, :].copy_(src_gpu[l_idx, 1])

                if promote_ssd:
                    self.tier_manager.promote_ssd_prefix_stage_if_beneficial(
                        meta, step=self._current_step_index()
                    )
        finally:
            for s_meta in pinned_sinks:
                s_meta.pinned_in_step = False

        return prefix_kv

    def _archive_suffix_and_switch(
        self,
        prefix_blocks: Sequence[BlockMeta],
        suffix_tokens: Sequence[int],
        suffix_kv_list: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Archive uncached suffix blocks using tier_manager evictor so shared-prefix policy applies."""
        t_sw0 = time.perf_counter()
        bs = self.config.kv_spec.block_size
        suf_len = len(suffix_tokens)
        num_suf_blocks = math.ceil(suf_len / bs)
        prefix_count = len(prefix_blocks)
        init_step = self._current_step_index()

        self.block_table.attach_cached_prefix_blocks(prefix_blocks)
        suffix_metas = self.block_table.register_suffix_blocks(
            suffix_tokens, [-1] * num_suf_blocks, initial_step=init_step
        )
        if self.needs_summaries:
            self.block_table.record_prefill_summaries_from_kv_list(
                suffix_kv_list, start_block_id=prefix_count
            )
        self._register_sealed_blocks_in_prefix_cache(suffix_metas)

        # Pin active request sinks (0..sink_blocks-1) during suffix placement so they survive eviction.
        self.tier_manager.set_step_pins([])
        try:
            keep_recent = min(num_suf_blocks, max(1, min(self.config.recent_window_blocks + 1, self.config.hbm_max_blocks - self.config.sink_blocks)))
            hbm_start = num_suf_blocks - keep_recent

            # Demote older suffix blocks via TieredBlockManager (invoking evictor.select_ram_victim if RAM full).
            for rel_idx in range(hbm_start):
                start_tok = rel_idx * bs
                end_tok = min(start_tok + bs, suf_len)
                meta = suffix_metas[rel_idx]
                self.tier_manager.demote_prefill_slice(meta, suffix_kv_list, start_tok, end_tok)

            # Ensure initial sinks reside in HBM if evicted by an earlier request.
            for sink_bid in range(min(self.config.sink_blocks, len(self.block_table))):
                if self.block_table.blocks[sink_bid].hbm_slot < 0:
                    self.tier_manager.ensure_blocks_in_hbm([sink_bid], step=init_step)

            # Place recent suffix blocks into HBM slots (invoking evictor.select_hbm_victim when HBM full).
            for rel_idx in range(hbm_start, num_suf_blocks):
                meta = suffix_metas[rel_idx]
                self.tier_manager.pin_block(meta)
                start_tok = rel_idx * bs
                end_tok = min(start_tok + bs, suf_len)
                slot = self.tier_manager.acquire_hbm_slot(
                    step=init_step,
                    new_reason="suffix_prefill",
                    new_block_id=meta.logical_block_id,
                )
                self.hbm_pool.load_from_layer_kv_slice(slot, suffix_kv_list, start_tok, end_tok)
                meta.hbm_slot = slot
                meta.resident_tiers.add("HBM")
                meta.last_access_step = init_step
        finally:
            self.tier_manager.clear_step_pins()

        suffix_kv_list.clear()
        del suffix_kv_list
        gc.collect()
        self._sync_if_cuda()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        switch_ms = (time.perf_counter() - t_sw0) * 1000.0
        self.profiler.record_switch_end(switch_ms)

    def prefill(self, input_ids: torch.Tensor, seq_id: int = 0) -> Tuple[torch.Tensor, int]:
        """Run full-context or prefix-reused prefill, followed by Archive & Switch if needed."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Expected input_ids shape [1, seq_len], got {tuple(input_ids.shape)}")
        input_ids = input_ids.to(self.device)
        seq_len = int(input_ids.shape[1])

        self.reset(seq_id=seq_id)
        if self.prefix_cache is not None:
            self.prefix_cache.global_step += 1

        bs = self.config.kv_spec.block_size
        num_blocks = math.ceil(seq_len / bs)
        token_list = [int(t) for t in input_ids[0].tolist()]

        matched_blocks: List[BlockMeta] = []
        if self.prefix_cache is not None:
            matched_blocks = self.prefix_cache.match_prefix(token_list, bs)
            self.profiler.matched_prefix_blocks = len(matched_blocks)
            self.profiler.matched_prefix_tokens = len(matched_blocks) * bs

        if matched_blocks:
            prefix_toks = len(matched_blocks) * bs
            suffix_tokens = token_list[prefix_toks:]
            suffix_ids = input_ids[:, prefix_toks:]
            suffix_pos_ids = torch.arange(
                prefix_toks, seq_len, device=self.device, dtype=torch.long
            ).unsqueeze(0)

            self._sync_if_cuda()
            t0 = time.perf_counter()
            prefix_kv_list = self._assemble_prefix_kv(matched_blocks)
            with torch.inference_mode():
                logits_3d, suffix_kv_list = self.adapter.prefill_suffix_with_prefix_kv(
                    suffix_ids, suffix_pos_ids, prefix_kv_list
                )
                logits_last = logits_3d[:, -1, :]
                next_token_id = int(logits_last.argmax(dim=-1).item())
            prefix_kv_list.clear()
            del prefix_kv_list
            self._sync_if_cuda()
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            self.profiler.record_prefill_end(prefill_ms)
            if self.prefix_cache is not None:
                self.prefix_cache.global_step += 1
            self._archive_suffix_and_switch(matched_blocks, suffix_tokens, suffix_kv_list)
        else:
            position_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
            init_step = self._current_step_index()

            if num_blocks <= self.config.hbm_max_blocks:
                slots = self.hbm_pool.allocate_slots(num_blocks)
                self.block_table.register_prefill_blocks(token_list, slots, initial_step=init_step)

                self._sync_if_cuda()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits_3d = self.adapter.prefill(input_ids, position_ids, self.hbm_pool, slots)
                    logits_last = logits_3d[:, -1, :]
                    next_token_id = int(logits_last.argmax(dim=-1).item())
                self._sync_if_cuda()
                prefill_ms = (time.perf_counter() - t0) * 1000.0

                if self.needs_summaries:
                    self.block_table.record_prefill_summaries_from_pool(self.hbm_pool, slots)
                if self.dense_first_k_layers > 0:
                    dense_pool = self._ensure_dense_first_k_pool(num_blocks)
                    assert dense_pool is not None
                    dense_slots = dense_pool.allocate_slots(num_blocks)
                    slots_t = torch.tensor(slots, device=self.device, dtype=torch.long)
                    d_t = torch.tensor(dense_slots, device=self.device, dtype=torch.long)
                    dense_pool.pool[:, :, :, d_t, :, :].copy_(
                        self.hbm_pool.pool[: self.dense_first_k_layers].index_select(3, slots_t)
                    )
                self._register_sealed_blocks_in_prefix_cache(self.block_table.blocks)
                self.profiler.record_prefill_end(prefill_ms)
                self.profiler.record_switch_end(0.0)
            else:
                if self.ram_pool.max_blocks == 0 and self.ssd_store is None:
                    raise RuntimeError(
                        f"Prefill seq_len={seq_len} needs {num_blocks} blocks > "
                        f"hbm_max_blocks={self.config.hbm_max_blocks}, and no RAM/SSD tier is configured"
                    )
                self._sync_if_cuda()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits_3d, layer_kv_list = self.adapter.prefill_collect_kv(
                        input_ids, position_ids
                    )
                    logits_last = logits_3d[:, -1, :]
                    next_token_id = int(logits_last.argmax(dim=-1).item())
                self._sync_if_cuda()
                prefill_ms = (time.perf_counter() - t0) * 1000.0
                self.profiler.record_prefill_end(prefill_ms)
                self._archive_and_switch(token_list, seq_len, layer_kv_list)

        tail = self.block_table.blocks[-1]
        self.last_step_info = {
            "step": 0,
            "phase": "prefill",
            "seq_len": seq_len,
            "total_blocks": len(self.block_table),
            "tail_valid_tokens": tail.num_valid_tokens,
            "tail_state": tail.state.value,
            "matched_prefix_blocks": len(matched_blocks),
            "hbm_resident_blocks": sum(1 for b in self.block_table.blocks if b.hbm_slot >= 0),
            "ram_resident_blocks": sum(1 for b in self.block_table.blocks if b.ram_slot >= 0),
            "ssd_resident_blocks": sum(1 for b in self.block_table.blocks if b.ssd_offset is not None),
        }
        return logits_last, next_token_id

    def get_prefix_retention_stats(self, num_prefix_blocks: int) -> Dict[str, Any]:
        """Compute current tier residency breakdown for the leading num_prefix_blocks."""
        if num_prefix_blocks <= 0:
            return {
                "num_prefix_blocks": 0,
                "hbm_blocks": 0,
                "ram_only_blocks": 0,
                "hbm_or_ram_blocks": 0,
                "ssd_only_blocks": 0,
                "hbm_or_ram_rate": 0.0,
            }
        prefix_slice = self.block_table.blocks[:num_prefix_blocks]
        hbm = sum(1 for b in prefix_slice if b.hbm_slot >= 0)
        ram_only = sum(1 for b in prefix_slice if b.hbm_slot < 0 and b.ram_slot >= 0)
        ssd_only = sum(1 for b in prefix_slice if b.hbm_slot < 0 and b.ram_slot < 0 and b.ssd_offset is not None)
        fast = hbm + ram_only
        return {
            "num_prefix_blocks": num_prefix_blocks,
            "hbm_blocks": hbm,
            "ram_only_blocks": ram_only,
            "hbm_or_ram_blocks": fast,
            "ssd_only_blocks": ssd_only,
            "hbm_or_ram_rate": round(fast / num_prefix_blocks, 4),
        }

    def _open_new_tail_if_needed(
        self,
        pre_pin_ids: Sequence[int],
        step: int,
        need_new_tail: bool,
        new_tail_id: Optional[int],
    ) -> Tuple[BlockMeta, bool]:
        self.tier_manager.set_step_pins(pre_pin_ids)
        opened = False
        if need_new_tail:
            assert new_tail_id is not None
            new_slot = self.tier_manager.acquire_hbm_slot(
                step=step, new_reason="new_tail", new_block_id=new_tail_id
            )
            tail = self.block_table.open_new_tail_block(new_slot, step=step)
            self.tier_manager.pin_block(tail)
            self._register_sealed_blocks_in_prefix_cache([tail])
            opened = True
        else:
            tail = self.block_table.blocks[-1]
            self.tier_manager.pin_block(tail)
        return tail, opened

    def decode_step(
        self,
        token_id: int,
        extra_anchor_block_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Execute one decode step under full, sliding_window, dynamic_layer0, hybrid, or per-layer policy."""
        self.step_count += 1
        if self.prefix_cache is not None:
            self.prefix_cache.global_step += 1
        active_step = self._current_step_index()

        self.profiler.start_decode_step()
        t_step_0 = time.perf_counter()

        need_new_tail = self.block_table.needs_new_tail_block()
        new_tail_id = len(self.block_table) if need_new_tail else None
        is_fallback = self.selector.should_fallback_to_full(
            self.block_table, self.config, include_new_tail_id=new_tail_id
        )
        policy = "full" if is_fallback else self.config.selection_policy
        if is_fallback:
            self.profiler.fallback_full_steps += 1

        logical_pos = self.block_table.total_tokens
        input_id = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        pos_ids = torch.tensor([[logical_pos]], device=self.device, dtype=torch.long)

        opened_new_block = False
        sealed_now = False
        selected_ids_repr: List[int] = []
        used_dense_pool_write = False

        try:
            if policy in ("full", "sliding_window"):
                t_sel0 = time.perf_counter()
                selected_ids = self.selector.select(
                    block_table=self.block_table,
                    config=self.config,
                    include_new_tail_id=new_tail_id,
                    extra_anchor_block_ids=extra_anchor_block_ids,
                )
                self.profiler.t_select_ms[-1] = (time.perf_counter() - t_sel0) * 1000.0
                selected_ids_repr = list(selected_ids)

                pre_pins = [bid for bid in selected_ids if bid < len(self.block_table)]
                tail, opened_new_block = self._open_new_tail_if_needed(
                    pre_pins, active_step, need_new_tail, new_tail_id
                )
                self.tier_manager.ensure_blocks_in_hbm(selected_ids, step=active_step)

                write_slot = tail.hbm_slot
                write_offset = tail.num_valid_tokens
                slots, _ = self.block_table.get_selected_hbm_slots(selected_ids)
                last_valid = write_offset + 1
                slots_tensor = torch.tensor(slots, device=self.device, dtype=torch.long)

                self.profiler.sync_cuda()
                t_fwd0 = time.perf_counter()
                with torch.inference_mode():
                    logits_3d = self.adapter.decode_step(
                        input_id=input_id,
                        logical_pos=logical_pos,
                        hbm_pool=self.hbm_pool,
                        write_slot=write_slot,
                        write_offset=write_offset,
                        selected_slots_tensor=slots_tensor,
                        last_block_valid_tokens=last_valid,
                    )
                    logits_last = logits_3d[:, -1, :]
                    next_token_id = int(logits_last.argmax(dim=-1).item())
                self.profiler.sync_cuda()
                fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0
                self.profiler.t_attention_and_mlp_ms[-1] = fwd_ms
                self.profiler.t_model_forward_ms[-1] = fwd_ms

                # If fallback ran under hybrid_dense_first_k config, mirror new token into dense_first_k_pool.
                if self.dense_first_k_pool is not None:
                    used_dense_pool_write = True
                    d_slot = (
                        self.dense_first_k_pool.allocate_slot()
                        if opened_new_block
                        else tail.logical_block_id
                    )
                    for l_idx in range(self.dense_first_k_layers):
                        self.dense_first_k_pool.pool[l_idx, :, :, d_slot, write_offset, :].copy_(
                            self.hbm_pool.pool[l_idx, :, :, write_slot, write_offset, :]
                        )

            elif policy == "dynamic_layer0":
                pre_pins = self.selector.select_mandatory_and_recent(
                    self.block_table, self.config, new_tail_id, extra_anchor_block_ids
                )
                pre_pins_existing = [bid for bid in pre_pins if bid < len(self.block_table)]
                tail, opened_new_block = self._open_new_tail_if_needed(
                    pre_pins_existing, active_step, need_new_tail, new_tail_id
                )
                write_slot = tail.hbm_slot
                write_offset = tail.num_valid_tokens
                last_valid = write_offset + 1

                fwd_total_ms = 0.0
                with torch.inference_mode():
                    t_emb0 = time.perf_counter()
                    hidden, cos, sin = self.adapter.embed_and_rotary(input_id, pos_ids)
                    res0, q0, k0, v0 = self.adapter.project_layer_qkv(0, hidden, cos, sin)
                    self.profiler.sync_cuda()
                    fwd_total_ms += (time.perf_counter() - t_emb0) * 1000.0

                    t_sel0 = time.perf_counter()
                    selected_ids = self.selector.select(
                        block_table=self.block_table,
                        config=self.config,
                        include_new_tail_id=None,
                        extra_anchor_block_ids=extra_anchor_block_ids,
                        query_post_rope=q0,
                        summary_layer_idx=0,
                    )
                    self.profiler.sync_cuda()
                    self.profiler.t_select_ms[-1] = (time.perf_counter() - t_sel0) * 1000.0
                    selected_ids_repr = list(selected_ids)

                    self.tier_manager.set_step_pins(selected_ids)
                    self.tier_manager.ensure_blocks_in_hbm(selected_ids, step=active_step)

                    slots, _ = self.block_table.get_selected_hbm_slots(selected_ids)
                    slots_tensor = torch.tensor(slots, device=self.device, dtype=torch.long)

                    t_l0 = time.perf_counter()
                    self.hbm_pool.write_token_layer(0, k0, v0, write_slot, write_offset)
                    k_ctx, v_ctx = self.hbm_pool.gather_layer(0, slots_tensor, last_valid)
                    hidden = self.adapter.attend_and_mlp_layer(0, res0, q0, k_ctx, v_ctx, False)

                    for l_idx in range(1, self.adapter.num_layers):
                        res, q, k, v = self.adapter.project_layer_qkv(l_idx, hidden, cos, sin)
                        self.hbm_pool.write_token_layer(l_idx, k, v, write_slot, write_offset)
                        k_ctx, v_ctx = self.hbm_pool.gather_layer(l_idx, slots_tensor, last_valid)
                        hidden = self.adapter.attend_and_mlp_layer(l_idx, res, q, k_ctx, v_ctx, False)

                    logits_3d = self.adapter.compute_logits(hidden)
                    logits_last = logits_3d[:, -1, :]
                    next_token_id = int(logits_last.argmax(dim=-1).item())
                    self.profiler.sync_cuda()
                    fwd_total_ms += (time.perf_counter() - t_l0) * 1000.0

                self.profiler.t_attention_and_mlp_ms[-1] = fwd_total_ms
                self.profiler.t_model_forward_ms[-1] = fwd_total_ms

            elif policy == "hybrid_dense_first_k":
                k_dense = self.dense_first_k_layers
                pre_pins = self.selector.select_mandatory_and_recent(
                    self.block_table, self.config, new_tail_id, extra_anchor_block_ids
                )
                pre_pins_existing = [bid for bid in pre_pins if bid < len(self.block_table)]
                tail, opened_new_block = self._open_new_tail_if_needed(
                    pre_pins_existing, active_step, need_new_tail, new_tail_id
                )
                write_slot = tail.hbm_slot
                write_offset = tail.num_valid_tokens
                last_valid = write_offset + 1

                if k_dense > 0:
                    if self.dense_first_k_pool is None:
                        self._ensure_dense_first_k_pool(len(self.block_table))
                    assert self.dense_first_k_pool is not None
                    if opened_new_block:
                        if self.dense_first_k_pool.num_free_slots == 0:
                            self._ensure_dense_first_k_pool(len(self.block_table) + 16)
                        dense_write_slot = self.dense_first_k_pool.allocate_slot()
                    else:
                        dense_write_slot = tail.logical_block_id
                    all_dense_slots = torch.arange(
                        len(self.block_table), device=self.device, dtype=torch.long
                    )
                    used_dense_pool_write = True
                else:
                    dense_write_slot = -1
                    all_dense_slots = None

                fwd_total_ms = 0.0
                with torch.inference_mode():
                    t_d0 = time.perf_counter()
                    hidden, cos, sin = self.adapter.embed_and_rotary(input_id, pos_ids)

                    for l_idx in range(min(k_dense, self.adapter.num_layers)):
                        res, q, k, v = self.adapter.project_layer_qkv(l_idx, hidden, cos, sin)
                        self.hbm_pool.write_token_layer(l_idx, k, v, write_slot, write_offset)
                        assert self.dense_first_k_pool is not None and all_dense_slots is not None
                        self.dense_first_k_pool.write_token_layer(
                            l_idx, k, v, dense_write_slot, write_offset
                        )
                        k_ctx, v_ctx = self.dense_first_k_pool.gather_layer(
                            l_idx, all_dense_slots, last_valid
                        )
                        hidden = self.adapter.attend_and_mlp_layer(l_idx, res, q, k_ctx, v_ctx, False)

                    if k_dense < self.adapter.num_layers:
                        res_k, q_k, k_k, v_k = self.adapter.project_layer_qkv(
                            k_dense, hidden, cos, sin
                        )
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_d0) * 1000.0

                        t_sel0 = time.perf_counter()
                        selected_ids = self.selector.select(
                            block_table=self.block_table,
                            config=self.config,
                            include_new_tail_id=None,
                            extra_anchor_block_ids=extra_anchor_block_ids,
                            query_post_rope=q_k,
                            summary_layer_idx=k_dense,
                        )
                        self.profiler.sync_cuda()
                        self.profiler.t_select_ms[-1] = (time.perf_counter() - t_sel0) * 1000.0
                        selected_ids_repr = list(selected_ids)

                        self.tier_manager.set_step_pins(selected_ids)
                        self.tier_manager.ensure_blocks_in_hbm(selected_ids, step=active_step)

                        slots, _ = self.block_table.get_selected_hbm_slots(selected_ids)
                        slots_tensor = torch.tensor(slots, device=self.device, dtype=torch.long)

                        t_rest0 = time.perf_counter()
                        self.hbm_pool.write_token_layer(k_dense, k_k, v_k, write_slot, write_offset)
                        k_ctx, v_ctx = self.hbm_pool.gather_layer(k_dense, slots_tensor, last_valid)
                        hidden = self.adapter.attend_and_mlp_layer(
                            k_dense, res_k, q_k, k_ctx, v_ctx, False
                        )

                        for l_idx in range(k_dense + 1, self.adapter.num_layers):
                            res, q, k, v = self.adapter.project_layer_qkv(l_idx, hidden, cos, sin)
                            self.hbm_pool.write_token_layer(l_idx, k, v, write_slot, write_offset)
                            k_ctx, v_ctx = self.hbm_pool.gather_layer(
                                l_idx, slots_tensor, last_valid
                            )
                            hidden = self.adapter.attend_and_mlp_layer(
                                l_idx, res, q, k_ctx, v_ctx, False
                            )
                        logits_3d = self.adapter.compute_logits(hidden)
                        logits_last = logits_3d[:, -1, :]
                        next_token_id = int(logits_last.argmax(dim=-1).item())
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_rest0) * 1000.0
                    else:
                        selected_ids_repr = list(range(len(self.block_table)))
                        logits_3d = self.adapter.compute_logits(hidden)
                        logits_last = logits_3d[:, -1, :]
                        next_token_id = int(logits_last.argmax(dim=-1).item())
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_d0) * 1000.0

                self.profiler.t_attention_and_mlp_ms[-1] = fwd_total_ms
                self.profiler.t_model_forward_ms[-1] = fwd_total_ms

            elif policy == "dynamic_per_layer":
                pre_pins = self.selector.select_mandatory_and_recent(
                    self.block_table, self.config, new_tail_id, extra_anchor_block_ids
                )
                pre_pins_existing = [bid for bid in pre_pins if bid < len(self.block_table)]
                tail, opened_new_block = self._open_new_tail_if_needed(
                    pre_pins_existing, active_step, need_new_tail, new_tail_id
                )
                write_slot = tail.hbm_slot
                write_offset = tail.num_valid_tokens
                last_valid = write_offset + 1

                fwd_total_ms = 0.0
                sel_total_ms = 0.0
                with torch.inference_mode():
                    t_emb0 = time.perf_counter()
                    hidden, cos, sin = self.adapter.embed_and_rotary(input_id, pos_ids)
                    self.profiler.sync_cuda()
                    fwd_total_ms += (time.perf_counter() - t_emb0) * 1000.0

                    for l_idx in range(self.adapter.num_layers):
                        t_proj0 = time.perf_counter()
                        res, q, k, v = self.adapter.project_layer_qkv(l_idx, hidden, cos, sin)
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_proj0) * 1000.0

                        t_s0 = time.perf_counter()
                        selected_l = self.selector.select(
                            block_table=self.block_table,
                            config=self.config,
                            include_new_tail_id=None,
                            extra_anchor_block_ids=extra_anchor_block_ids,
                            query_post_rope=q,
                            summary_layer_idx=l_idx,
                        )
                        self.profiler.sync_cuda()
                        sel_total_ms += (time.perf_counter() - t_s0) * 1000.0
                        if l_idx == 0:
                            selected_ids_repr = list(selected_l)

                        self.tier_manager.set_step_pins(selected_l)
                        self.tier_manager.ensure_blocks_in_hbm(selected_l, step=active_step)

                        slots_l, _ = self.block_table.get_selected_hbm_slots(selected_l)
                        slots_tensor_l = torch.tensor(
                            slots_l, device=self.device, dtype=torch.long
                        )

                        t_attn0 = time.perf_counter()
                        self.hbm_pool.write_token_layer(l_idx, k, v, write_slot, write_offset)
                        k_ctx, v_ctx = self.hbm_pool.gather_layer(
                            l_idx, slots_tensor_l, last_valid
                        )
                        hidden = self.adapter.attend_and_mlp_layer(
                            l_idx, res, q, k_ctx, v_ctx, False
                        )
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_attn0) * 1000.0

                    t_lg0 = time.perf_counter()
                    logits_3d = self.adapter.compute_logits(hidden)
                    logits_last = logits_3d[:, -1, :]
                    next_token_id = int(logits_last.argmax(dim=-1).item())
                    self.profiler.sync_cuda()
                    fwd_total_ms += (time.perf_counter() - t_lg0) * 1000.0

                self.profiler.t_select_ms[-1] = sel_total_ms
                self.profiler.t_attention_and_mlp_ms[-1] = fwd_total_ms
                self.profiler.t_model_forward_ms[-1] = fwd_total_ms

            elif policy == "full_streaming":
                spec = self.config.kv_spec
                bs = spec.block_size
                h_kv = spec.num_kv_heads
                head_dim = spec.head_dim
                layer_bytes = 2 * h_kv * bs * head_dim * spec.dtype_bytes
                n_existing = len(self.block_table)

                pin_ids: set[int] = set(range(min(self.config.sink_blocks, n_existing)))
                n_recent = max(0, self.config.hbm_max_blocks - len(pin_ids) - 1)
                for bid in range(max(0, n_existing - n_recent), n_existing):
                    pin_ids.add(bid)

                tail, opened_new_block = self._open_new_tail_if_needed(
                    sorted(pin_ids), active_step, need_new_tail, new_tail_id
                )
                write_slot = tail.hbm_slot
                write_offset = tail.num_valid_tokens
                last_valid = write_offset + 1
                total_blocks = len(self.block_table)
                valid_tokens = (total_blocks - 1) * bs + last_valid
                selected_ids_repr = list(range(total_blocks))

                hbm_bids: List[int] = []
                hbm_slots: List[int] = []
                ram_bids: List[int] = []
                ram_slots: List[int] = []
                ssd_bids: List[int] = []
                ssd_offsets: List[int] = []
                for bid, meta in enumerate(self.block_table.blocks):
                    if meta.hbm_slot >= 0:
                        hbm_bids.append(bid)
                        hbm_slots.append(meta.hbm_slot)
                    elif meta.ram_slot >= 0:
                        ram_bids.append(bid)
                        ram_slots.append(meta.ram_slot)
                    elif meta.ssd_offset is not None and self.ssd_store is not None:
                        ssd_bids.append(bid)
                        ssd_offsets.append(meta.ssd_offset)
                    else:
                        raise RuntimeError(
                            f"Logical block {bid} has no resident data for full_streaming: {meta}"
                        )

                self.profiler.hbm_hits += len(hbm_bids)
                self.profiler.ram_hits += len(ram_bids)
                self.profiler.ssd_hits += len(ssd_bids)
                self.profiler.h2d_blocks += len(ram_bids) + len(ssd_bids)
                self.profiler.ssd_to_ram_blocks += len(ssd_bids)

                k_layer_all = torch.empty(
                    (1, h_kv, total_blocks * bs, head_dim),
                    dtype=spec.torch_dtype,
                    device=self.device,
                )
                v_layer_all = torch.empty(
                    (1, h_kv, total_blocks * bs, head_dim),
                    dtype=spec.torch_dtype,
                    device=self.device,
                )
                k_blocks_view = k_layer_all.view(h_kv, total_blocks, bs, head_dim)
                v_blocks_view = v_layer_all.view(h_kv, total_blocks, bs, head_dim)

                hbm_bids_t = torch.tensor(hbm_bids, device=self.device, dtype=torch.long)
                hbm_slots_t = torch.tensor(hbm_slots, device=self.device, dtype=torch.long)

                chunk_cap = min(256, max(len(ram_bids), len(ssd_bids), 1))
                host_chunk = torch.empty(
                    (chunk_cap, 2, h_kv, bs, head_dim),
                    dtype=spec.torch_dtype,
                    pin_memory=(self.device.type == "cuda"),
                )
                gpu_chunk = torch.empty(
                    (chunk_cap, 2, h_kv, bs, head_dim),
                    dtype=spec.torch_dtype,
                    device=self.device,
                )
                ram_chunks = [
                    (
                        torch.tensor(ram_slots[c0 : c0 + chunk_cap], dtype=torch.long),
                        torch.tensor(
                            ram_bids[c0 : c0 + chunk_cap], device=self.device, dtype=torch.long
                        ),
                    )
                    for c0 in range(0, len(ram_bids), chunk_cap)
                ]
                ssd_chunks = [
                    (
                        ssd_offsets[c0 : c0 + chunk_cap],
                        torch.tensor(
                            ssd_bids[c0 : c0 + chunk_cap], device=self.device, dtype=torch.long
                        ),
                    )
                    for c0 in range(0, len(ssd_bids), chunk_cap)
                ]

                fwd_total_ms = 0.0
                try:
                    with torch.inference_mode():
                        self.profiler.sync_cuda()
                        t_emb0 = time.perf_counter()
                        hidden, cos, sin = self.adapter.embed_and_rotary(input_id, pos_ids)
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_emb0) * 1000.0

                        for l_idx in range(self.adapter.num_layers):
                            t_proj0 = time.perf_counter()
                            res, q, k, v = self.adapter.project_layer_qkv(l_idx, hidden, cos, sin)
                            self.hbm_pool.write_token_layer(l_idx, k, v, write_slot, write_offset)

                            if hbm_bids:
                                k_blocks_view[:, hbm_bids_t, :, :] = self.hbm_pool.pool[
                                    l_idx, 0
                                ].index_select(1, hbm_slots_t)
                                v_blocks_view[:, hbm_bids_t, :, :] = self.hbm_pool.pool[
                                    l_idx, 1
                                ].index_select(1, hbm_slots_t)
                            # Always ensure newest decoded token resides cleanly in target slot view.
                            k_blocks_view[:, total_blocks - 1, write_offset, :] = k[0, :, 0, :]
                            v_blocks_view[:, total_blocks - 1, write_offset, :] = v[0, :, 0, :]
                            self.profiler.sync_cuda()
                            fwd_total_ms += (time.perf_counter() - t_proj0) * 1000.0

                            for r_slots_cpu, r_bids_gpu in ram_chunks:
                                k_len = int(r_slots_cpu.numel())
                                assert self.ram_pool.pool is not None
                                torch.index_select(
                                    self.ram_pool.pool[:, l_idx],
                                    0,
                                    r_slots_cpu,
                                    out=host_chunk[:k_len],
                                )
                                t_h2d0 = time.perf_counter()
                                gpu_chunk[:k_len].copy_(
                                    host_chunk[:k_len], non_blocking=(self.device.type == "cuda")
                                )
                                self._sync_if_cuda()
                                self.profiler.t_fetch_ram_to_hbm_ms[-1] += (
                                    time.perf_counter() - t_h2d0
                                ) * 1000.0
                                self.profiler.h2d_bytes += k_len * layer_bytes
                                k_blocks_view[:, r_bids_gpu, :, :] = gpu_chunk[:k_len, 0].permute(
                                    1, 0, 2, 3
                                )
                                v_blocks_view[:, r_bids_gpu, :, :] = gpu_chunk[:k_len, 1].permute(
                                    1, 0, 2, 3
                                )

                            for s_offs, s_bids_gpu in ssd_chunks:
                                k_len = len(s_offs)
                                assert self.ssd_store is not None
                                t_s0 = time.perf_counter()
                                for i_s, off in enumerate(s_offs):
                                    self.ssd_store.read_layer_slice(
                                        off, l_idx, layer_bytes, host_chunk[i_s]
                                    )
                                self.profiler.t_fetch_ssd_to_ram_ms[-1] += (
                                    time.perf_counter() - t_s0
                                ) * 1000.0
                                self.profiler.ssd_to_ram_bytes += k_len * layer_bytes

                                t_h2d0 = time.perf_counter()
                                gpu_chunk[:k_len].copy_(
                                    host_chunk[:k_len], non_blocking=(self.device.type == "cuda")
                                )
                                self._sync_if_cuda()
                                self.profiler.t_fetch_ram_to_hbm_ms[-1] += (
                                    time.perf_counter() - t_h2d0
                                ) * 1000.0
                                self.profiler.h2d_bytes += k_len * layer_bytes
                                k_blocks_view[:, s_bids_gpu, :, :] = gpu_chunk[:k_len, 0].permute(
                                    1, 0, 2, 3
                                )
                                v_blocks_view[:, s_bids_gpu, :, :] = gpu_chunk[:k_len, 1].permute(
                                    1, 0, 2, 3
                                )

                            self.profiler.sync_cuda()
                            t_a0 = time.perf_counter()
                            hidden = self.adapter.attend_and_mlp_layer(
                                l_idx,
                                res,
                                q,
                                k_layer_all[:, :, :valid_tokens, :],
                                v_layer_all[:, :, :valid_tokens, :],
                                False,
                            )
                            self.profiler.sync_cuda()
                            fwd_total_ms += (time.perf_counter() - t_a0) * 1000.0

                        t_lg0 = time.perf_counter()
                        logits_3d = self.adapter.compute_logits(hidden)
                        logits_last = logits_3d[:, -1, :]
                        next_token_id = int(logits_last.argmax(dim=-1).item())
                        self.profiler.sync_cuda()
                        fwd_total_ms += (time.perf_counter() - t_lg0) * 1000.0

                    self.profiler.t_attention_and_mlp_ms[-1] = fwd_total_ms
                    self.profiler.t_model_forward_ms[-1] = fwd_total_ms
                finally:
                    del k_blocks_view, v_blocks_view, k_layer_all, v_layer_all, host_chunk, gpu_chunk
            else:
                raise ValueError(f"Unsupported effective policy '{policy}'")

            sealed_meta, sealed_now = self.block_table.commit_decode_token(
                token_id, step=active_step
            )
            if sealed_now:
                if self.needs_summaries:
                    block_k = self.hbm_pool.pool[
                        : self.summary_layers, 0, :, sealed_meta.hbm_slot, :, :
                    ]
                    self.block_table.record_sealed_block_summary(
                        sealed_meta.logical_block_id, block_k
                    )
                self._register_sealed_blocks_in_prefix_cache([sealed_meta])
        finally:
            self.tier_manager.clear_step_pins()

        self.profiler.t_step_total_ms[-1] = (time.perf_counter() - t_step_0) * 1000.0
        self.profiler.record_decode_end()

        self.last_step_info = {
            "step": self.step_count,
            "phase": "decode",
            "effective_policy": policy,
            "is_full_fallback": is_fallback,
            "logical_pos": logical_pos,
            "write_slot": write_slot,
            "write_offset": write_offset,
            "opened_new_block": opened_new_block,
            "sealed_block": sealed_now,
            "selected_block_ids": selected_ids_repr,
            "total_blocks": len(self.block_table),
            "total_tokens": self.block_table.total_tokens,
            "hbm_resident_blocks": sum(1 for b in self.block_table.blocks if b.hbm_slot >= 0),
            "ram_resident_blocks": sum(1 for b in self.block_table.blocks if b.ram_slot >= 0),
            "ssd_resident_blocks": sum(1 for b in self.block_table.blocks if b.ssd_offset is not None),
            "dense_first_k_used": used_dense_pool_write,
        }
        return logits_last, next_token_id


TieredKVEngine = PagedKVEngine
