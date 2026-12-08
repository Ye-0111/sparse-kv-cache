"""Unified block metadata table, vectorized (k_min, k_max) summaries, and chained prefix caching."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch


class BlockState(str, Enum):
    """Lifecycle state of a logical KV cache block."""

    WRITING_TAIL = "WRITING_TAIL"
    SEALED = "SEALED"


@dataclass
class BlockMeta:
    """Single source-of-truth metadata record for one logical KV block."""

    logical_block_id: int
    seq_id: int
    prefix_hash: Optional[str] = None
    state: BlockState = BlockState.WRITING_TAIL
    num_valid_tokens: int = 0
    token_ids: List[int] = field(default_factory=list)

    hbm_slot: int = -1
    ram_slot: int = -1
    ssd_offset: Optional[int] = None
    resident_tiers: Set[str] = field(default_factory=set)

    k_min: Optional[torch.Tensor] = None
    k_max: Optional[torch.Tensor] = None
    _all_layer_k_min: Optional[torch.Tensor] = field(default=None, repr=False)
    _all_layer_k_max: Optional[torch.Tensor] = field(default=None, repr=False)

    last_access_step: int = 0
    ref_count: int = 1
    is_shared_prefix: bool = False
    pinned_in_step: bool = False


def compute_prefix_hash(prev_hash: Optional[str], token_ids: Sequence[int]) -> str:
    """Compute chained SHA-256 hash linking predecessor block hash and current block tokens."""
    hasher = hashlib.sha256()
    hasher.update((prev_hash or "GENESIS").encode("ascii"))
    hasher.update(struct.pack("<I", len(token_ids)))
    for tid in token_ids:
        hasher.update(struct.pack("<q", int(tid)))
    return hasher.hexdigest()


def compute_block_k_bounds(k_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute token-wise (min, max) summary bounds along sequence dimension -2."""
    return k_tokens.amin(dim=-2), k_tokens.amax(dim=-2)


class PrefixBlockCache:
    """Persistent registry mapping chained prefix hashes to cached SEALED BlockMeta entries."""

    def __init__(self) -> None:
        self.by_hash: Dict[str, BlockMeta] = {}
        self.all_blocks: List[BlockMeta] = []
        self._tracked_ids: Set[int] = set()
        self.global_step: int = 0

    def register_block(self, meta: BlockMeta) -> None:
        """Track a block in global residency list and index SEALED blocks by chained hash."""
        obj_id = id(meta)
        if obj_id not in self._tracked_ids:
            self._tracked_ids.add(obj_id)
            self.all_blocks.append(meta)
        if meta.state == BlockState.SEALED and meta.prefix_hash:
            # Snapshot detached summary tensors so subsequent table resets never alias cached views.
            if meta.k_min is not None:
                meta.k_min = meta.k_min.detach().clone()
            if meta.k_max is not None:
                meta.k_max = meta.k_max.detach().clone()
            if meta._all_layer_k_min is not None:
                meta._all_layer_k_min = meta._all_layer_k_min.detach().clone()
            if meta._all_layer_k_max is not None:
                meta._all_layer_k_max = meta._all_layer_k_max.detach().clone()
            self.by_hash.setdefault(meta.prefix_hash, meta)

    def match_prefix(self, token_ids: Sequence[int], block_size: int) -> List[BlockMeta]:
        """Match longest contiguous resident SEALED prefix while leaving >= 1 suffix token."""
        num_tokens = len(token_ids)
        max_match_blocks = max(0, (num_tokens - 1) // block_size)
        matched: List[BlockMeta] = []
        prev_hash: Optional[str] = None

        for blk_idx in range(max_match_blocks):
            start = blk_idx * block_size
            chunk = [int(t) for t in token_ids[start : start + block_size]]
            h = compute_prefix_hash(prev_hash, chunk)
            meta = self.by_hash.get(h)
            if meta is None or not meta.resident_tiers:
                break
            meta.ref_count += 1
            meta.is_shared_prefix = meta.ref_count >= 2
            meta.last_access_step = self.global_step
            matched.append(meta)
            prev_hash = h

        return matched

    def prune_unresident(self) -> None:
        """Drop stale metadata records that no longer reside on any physical tier."""
        kept: List[BlockMeta] = []
        kept_ids: Set[int] = set()
        for meta in self.all_blocks:
            if meta.resident_tiers:
                kept.append(meta)
                kept_ids.add(id(meta))
            elif meta.prefix_hash and self.by_hash.get(meta.prefix_hash) is meta:
                del self.by_hash[meta.prefix_hash]
        self.all_blocks = kept
        self._tracked_ids = kept_ids

    def clear(self) -> None:
        self.by_hash.clear()
        self.all_blocks.clear()
        self._tracked_ids.clear()
        self.global_step = 0


class BlockTable:
    """Control-plane table tracking logical blocks, HBM/RAM/SSD mappings, sealing, and summaries."""

    def __init__(
        self,
        block_size: int,
        seq_id: int = 0,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        summary_layers: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if summary_layers <= 0:
            raise ValueError(f"summary_layers must be positive, got {summary_layers}")
        self.block_size = block_size
        self.seq_id = seq_id
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.summary_layers = summary_layers
        self.dtype = dtype
        self.summary_device = torch.device(device)

        self.blocks: List[BlockMeta] = []
        self.total_tokens: int = 0
        self.current_step: int = 0

        self._summary_capacity: int = 256
        self._k_min_bank = torch.empty(
            (self._summary_capacity, summary_layers, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.summary_device,
        )
        self._k_max_bank = torch.empty(
            (self._summary_capacity, summary_layers, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.summary_device,
        )

    def __len__(self) -> int:
        return len(self.blocks)

    def _refresh_summary_views(self, meta: BlockMeta, block_id: int) -> None:
        meta.k_min = self._k_min_bank[block_id, 0]
        meta.k_max = self._k_max_bank[block_id, 0]
        if self.summary_layers > 1:
            meta._all_layer_k_min = self._k_min_bank[block_id]
            meta._all_layer_k_max = self._k_max_bank[block_id]

    def _ensure_summary_capacity(self, needed_blocks: int) -> None:
        if needed_blocks <= self._summary_capacity:
            return
        new_cap = max(self._summary_capacity * 2, needed_blocks + 128)
        new_min = torch.empty(
            (new_cap, self.summary_layers, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.summary_device,
        )
        new_max = torch.empty(
            (new_cap, self.summary_layers, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.summary_device,
        )
        new_min[: self._summary_capacity].copy_(self._k_min_bank)
        new_max[: self._summary_capacity].copy_(self._k_max_bank)
        self._k_min_bank = new_min
        self._k_max_bank = new_max
        self._summary_capacity = new_cap

        for meta in self.blocks:
            if meta.state == BlockState.SEALED and meta.k_min is not None:
                self._refresh_summary_views(meta, meta.logical_block_id)

    def _append_blocks_for_tokens(
        self,
        start_blk_idx: int,
        initial_prev_hash: Optional[str],
        token_ids: Sequence[int],
        hbm_slots: Sequence[int],
        initial_step: int = 0,
    ) -> List[BlockMeta]:
        num_tokens = len(token_ids)
        if num_tokens == 0:
            return []
        expected_blocks = math.ceil(num_tokens / self.block_size)
        if len(hbm_slots) != expected_blocks:
            raise ValueError(
                f"Expected {expected_blocks} HBM slots for {num_tokens} tokens, got {len(hbm_slots)}"
            )

        added: List[BlockMeta] = []
        prev_hash = initial_prev_hash
        for rel_idx in range(expected_blocks):
            blk_idx = start_blk_idx + rel_idx
            start = rel_idx * self.block_size
            end = min(start + self.block_size, num_tokens)
            chunk = [int(t) for t in token_ids[start:end]]
            is_full = len(chunk) == self.block_size
            if is_full:
                prefix_hash = compute_prefix_hash(prev_hash, chunk)
                state = BlockState.SEALED
                prev_hash = prefix_hash
            else:
                prefix_hash = None
                state = BlockState.WRITING_TAIL

            slot_val = int(hbm_slots[rel_idx])
            meta = BlockMeta(
                logical_block_id=blk_idx,
                seq_id=self.seq_id,
                prefix_hash=prefix_hash,
                state=state,
                num_valid_tokens=len(chunk),
                token_ids=chunk,
                hbm_slot=slot_val,
                resident_tiers={"HBM"} if slot_val >= 0 else set(),
                last_access_step=initial_step,
            )
            self.blocks.append(meta)
            added.append(meta)

        self.total_tokens += num_tokens
        return added

    def register_prefill_blocks(
        self,
        token_ids: Sequence[int],
        hbm_slots: Sequence[int],
        initial_step: int = 0,
    ) -> List[BlockMeta]:
        """Register prefill blocks in logical order, sealing full blocks and leaving partial tail open."""
        if self.blocks:
            raise RuntimeError("register_prefill_blocks requires an empty BlockTable")
        if len(token_ids) == 0:
            raise ValueError("token_ids cannot be empty")
        self._append_blocks_for_tokens(
            start_blk_idx=0,
            initial_prev_hash=None,
            token_ids=token_ids,
            hbm_slots=hbm_slots,
            initial_step=initial_step,
        )
        return list(self.blocks)

    def attach_cached_prefix_blocks(self, prefix_blocks: Sequence[BlockMeta]) -> None:
        """Attach pre-existing cached SEALED prefix blocks and copy their summaries into banks."""
        if self.blocks:
            raise RuntimeError("attach_cached_prefix_blocks requires an empty BlockTable")
        n = len(prefix_blocks)
        self._ensure_summary_capacity(n)
        for idx, meta in enumerate(prefix_blocks):
            if meta.state != BlockState.SEALED:
                raise RuntimeError(f"Cached prefix block {idx} is not SEALED")
            meta.logical_block_id = idx
            if meta._all_layer_k_min is not None and meta._all_layer_k_min.shape[0] >= self.summary_layers:
                self._k_min_bank[idx].copy_(
                    meta._all_layer_k_min[: self.summary_layers].to(
                        device=self.summary_device, dtype=self.dtype
                    )
                )
                self._k_max_bank[idx].copy_(
                    meta._all_layer_k_max[: self.summary_layers].to(
                        device=self.summary_device, dtype=self.dtype
                    )
                )
                self._refresh_summary_views(meta, idx)
            elif meta.k_min is not None and meta.k_max is not None:
                self._k_min_bank[idx, 0].copy_(
                    meta.k_min.to(device=self.summary_device, dtype=self.dtype)
                )
                self._k_max_bank[idx, 0].copy_(
                    meta.k_max.to(device=self.summary_device, dtype=self.dtype)
                )
                meta.k_min = self._k_min_bank[idx, 0]
                meta.k_max = self._k_max_bank[idx, 0]
            self.blocks.append(meta)
        self.total_tokens = sum(b.num_valid_tokens for b in self.blocks)

    def register_suffix_blocks(
        self,
        suffix_token_ids: Sequence[int],
        hbm_slots: Sequence[int],
        initial_step: int = 0,
    ) -> List[BlockMeta]:
        """Append new suffix prefill blocks after cached SEALED prefix blocks."""
        if len(suffix_token_ids) == 0:
            raise ValueError("suffix_token_ids cannot be empty")
        if not self.blocks:
            return self.register_prefill_blocks(
                suffix_token_ids, hbm_slots, initial_step=initial_step
            )
        prev_tail = self.blocks[-1]
        if prev_tail.state != BlockState.SEALED:
            raise RuntimeError("Cached prefix must end cleanly on a SEALED block boundary")
        return self._append_blocks_for_tokens(
            start_blk_idx=len(self.blocks),
            initial_prev_hash=prev_tail.prefix_hash,
            token_ids=suffix_token_ids,
            hbm_slots=hbm_slots,
            initial_step=initial_step,
        )

    def record_prefill_summaries_from_kv_list(
        self,
        layer_kv_list: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        start_block_id: int = 0,
    ) -> None:
        """Compute vectorized (k_min, k_max) summaries directly from prefill Post-RoPE K tensors."""
        seq_len_kv = int(layer_kv_list[0][0].shape[2])
        count = seq_len_kv // self.block_size
        if count <= 0:
            return
        self._ensure_summary_capacity(start_block_id + count)
        tokens_full = count * self.block_size

        for l_idx in range(self.summary_layers):
            k_l = layer_kv_list[l_idx][0]
            k_blocks = (
                k_l[0, :, :tokens_full, :]
                .view(self.num_kv_heads, count, self.block_size, self.head_dim)
                .permute(1, 0, 2, 3)
            )
            kmin, kmax = compute_block_k_bounds(k_blocks)
            self._k_min_bank[start_block_id : start_block_id + count, l_idx].copy_(
                kmin.to(device=self.summary_device, dtype=self.dtype)
            )
            self._k_max_bank[start_block_id : start_block_id + count, l_idx].copy_(
                kmax.to(device=self.summary_device, dtype=self.dtype)
            )

        for bid in range(start_block_id, start_block_id + count):
            self._refresh_summary_views(self.blocks[bid], bid)

    def record_prefill_summaries_from_pool(
        self, hbm_pool: Any, slot_ids: Sequence[int]
    ) -> None:
        """Compute vectorized (k_min, k_max) summaries from blocks stored directly in HBMFixedPool."""
        full_blocks = self.total_tokens // self.block_size
        if full_blocks <= 0:
            return
        self._ensure_summary_capacity(full_blocks)
        slots_t = torch.tensor(slot_ids[:full_blocks], device=hbm_pool.device, dtype=torch.long)

        for l_idx in range(self.summary_layers):
            k_blocks = (
                hbm_pool.pool[l_idx, 0].index_select(1, slots_t).permute(1, 0, 2, 3)
            )
            kmin, kmax = compute_block_k_bounds(k_blocks)
            self._k_min_bank[:full_blocks, l_idx].copy_(
                kmin.to(device=self.summary_device, dtype=self.dtype)
            )
            self._k_max_bank[:full_blocks, l_idx].copy_(
                kmax.to(device=self.summary_device, dtype=self.dtype)
            )

        for bid in range(full_blocks):
            self._refresh_summary_views(self.blocks[bid], bid)

    def record_sealed_block_summary(self, block_id: int, block_k: torch.Tensor) -> None:
        """Compute and store (k_min, k_max) bounds for one newly SEALED block [L_sum, H_kv, bs, D]."""
        if block_k.shape[0] < self.summary_layers:
            raise ValueError(
                f"Expected at least {self.summary_layers} summary layers, got {block_k.shape[0]}"
            )
        self._ensure_summary_capacity(block_id + 1)
        kmin, kmax = compute_block_k_bounds(block_k[: self.summary_layers])
        self._k_min_bank[block_id].copy_(kmin.to(device=self.summary_device, dtype=self.dtype))
        self._k_max_bank[block_id].copy_(kmax.to(device=self.summary_device, dtype=self.dtype))
        self._refresh_summary_views(self.blocks[block_id], block_id)

    def get_layer_summary_views(
        self, layer_idx: int, num_blocks: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous [num_blocks, H_kv, D] (k_min, k_max) views for scoring."""
        idx = 0 if self.summary_layers == 1 else layer_idx
        return self._k_min_bank[:num_blocks, idx], self._k_max_bank[:num_blocks, idx]

    def needs_new_tail_block(self) -> bool:
        """Return True if appending a new decode token requires allocating a fresh tail block."""
        if not self.blocks:
            return True
        tail = self.blocks[-1]
        return tail.state == BlockState.SEALED or tail.num_valid_tokens >= self.block_size

    def open_new_tail_block(self, hbm_slot: int, step: Optional[int] = None) -> BlockMeta:
        """Append a new WRITING_TAIL block bound to the specified HBM slot."""
        if not self.needs_new_tail_block():
            raise RuntimeError("Current tail block still has free capacity")
        blk_idx = len(self.blocks)
        meta = BlockMeta(
            logical_block_id=blk_idx,
            seq_id=self.seq_id,
            prefix_hash=None,
            state=BlockState.WRITING_TAIL,
            num_valid_tokens=0,
            token_ids=[],
            hbm_slot=int(hbm_slot),
            resident_tiers={"HBM"},
            last_access_step=self.current_step if step is None else int(step),
        )
        self.blocks.append(meta)
        return meta

    def commit_decode_token(self, token_id: int, step: int) -> Tuple[BlockMeta, bool]:
        """Commit one decode token into the current WRITING_TAIL block and seal if full."""
        if not self.blocks:
            raise RuntimeError("No tail block open in BlockTable")
        tail = self.blocks[-1]
        if tail.state != BlockState.WRITING_TAIL or tail.num_valid_tokens >= self.block_size:
            raise RuntimeError(
                f"Tail block {tail.logical_block_id} is not writable "
                f"(state={tail.state}, valid={tail.num_valid_tokens})"
            )

        tail.token_ids.append(int(token_id))
        tail.num_valid_tokens += 1
        tail.last_access_step = int(step)
        self.total_tokens += 1
        self.current_step = int(step)

        sealed_now = False
        if tail.num_valid_tokens == self.block_size:
            prev_hash = self.blocks[-2].prefix_hash if len(self.blocks) >= 2 else None
            tail.prefix_hash = compute_prefix_hash(prev_hash, tail.token_ids)
            tail.state = BlockState.SEALED
            sealed_now = True

        return tail, sealed_now

    def get_selected_hbm_slots(
        self, block_ids: Optional[Sequence[int]] = None
    ) -> Tuple[List[int], int]:
        """Return ordered HBM slots and valid token count of the final selected block."""
        if not self.blocks:
            raise RuntimeError("BlockTable is empty")
        if block_ids is None:
            ordered_ids = list(range(len(self.blocks)))
        else:
            ordered_ids = sorted({int(bid) for bid in block_ids})
        if not ordered_ids:
            raise ValueError("Selected block_ids cannot be empty")

        slots: List[int] = []
        for bid in ordered_ids:
            meta = self.blocks[bid]
            if meta.hbm_slot < 0:
                raise RuntimeError(f"Logical block {bid} is not currently resident in HBM")
            slots.append(meta.hbm_slot)

        last_valid = self.blocks[ordered_ids[-1]].num_valid_tokens
        return slots, last_valid
