"""Storage tier pools: Tier 0 HBMFixedPool, Tier 1 PinnedRAMPool, Tier 2 NVMeSSDStore."""

from __future__ import annotations

import mmap
import os
import shutil
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np
import torch


class _SlotPoolMixin:
    """Shared physical slot allocation and lifecycle tracking for fixed-capacity pools."""

    def _init_slots(self, max_blocks: int) -> None:
        self.max_blocks = max_blocks
        self._free_slots: Deque[int] = deque(range(max_blocks))
        self._used_slots: set[int] = set()

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def num_used_slots(self) -> int:
        return len(self._used_slots)

    def reset(self) -> None:
        """Mark all physical slots as free without reallocating backing memory."""
        self._free_slots = deque(range(self.max_blocks))
        self._used_slots.clear()

    def allocate_slot(self) -> int:
        """Allocate one free physical slot."""
        if not self._free_slots:
            raise RuntimeError(
                f"{type(self).__name__} exhausted: all {self.max_blocks} slots are currently in use"
            )
        slot = self._free_slots.popleft()
        self._used_slots.add(slot)
        return slot

    def allocate_slots(self, count: int) -> List[int]:
        """Allocate count free physical slots."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count > len(self._free_slots):
            raise RuntimeError(
                f"{type(self).__name__} insufficient capacity: requested {count} slots, "
                f"only {len(self._free_slots)} free out of {self.max_blocks}"
            )
        return [self.allocate_slot() for _ in range(count)]

    def free_slot(self, slot: int) -> None:
        """Return an allocated physical slot back to the free queue."""
        if slot not in self._used_slots:
            raise ValueError(f"Slot {slot} is not currently allocated in {type(self).__name__}")
        self._used_slots.remove(slot)
        self._free_slots.append(slot)


class HBMFixedPool(_SlotPoolMixin):
    """Pre-allocated fixed-capacity HBM KV cache pool (Tier 0).

    Tensor layout: [num_layers, 2, num_kv_heads, max_blocks, block_size, head_dim]
    where index 0 stores Post-RoPE Keys and index 1 stores Values.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        max_blocks: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        if max_blocks <= 0:
            raise ValueError(f"max_blocks must be positive, got {max_blocks}")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        self.pool = torch.empty(
            (num_layers, 2, num_kv_heads, max_blocks, block_size, head_dim),
            dtype=dtype,
            device=self.device,
        )
        # Single contiguous 1-block GPU staging buffers so HBM->RAM eviction
        # and RAM->HBM promotion can overlap without corrupting one another.
        self._io_stage = torch.empty(
            (num_layers, 2, num_kv_heads, block_size, head_dim),
            dtype=dtype,
            device=self.device,
        )
        self._promote_stage = torch.empty(
            (num_layers, 2, num_kv_heads, block_size, head_dim),
            dtype=dtype,
            device=self.device,
        )
        self._init_slots(max_blocks)

    @property
    def layout_description(self) -> str:
        return "[num_layers, 2, num_kv_heads, max_blocks, block_size, head_dim]"

    @property
    def pool_bytes(self) -> int:
        return int(self.pool.numel() * self.pool.element_size())

    @property
    def pool_mib(self) -> float:
        return self.pool_bytes / (1024 ** 2)

    @property
    def block_bytes(self) -> int:
        return int(self._io_stage.numel() * self._io_stage.element_size())

    def _sync_if_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def write_prefill_layer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_ids: Sequence[int],
    ) -> None:
        """Write prefill Post-RoPE K/V [1, num_kv_heads, seq_len, head_dim] into HBM slots."""
        seq_len = int(k.shape[2])
        full_blocks = seq_len // self.block_size
        rem = seq_len % self.block_size
        expected_blocks = full_blocks + (1 if rem > 0 else 0)
        if len(slot_ids) != expected_blocks:
            raise ValueError(
                f"Expected {expected_blocks} slots for seq_len={seq_len}, got {len(slot_ids)}"
            )

        if full_blocks > 0:
            full_tokens = full_blocks * self.block_size
            first_full = list(slot_ids[:full_blocks])
            is_contiguous = first_full == list(range(first_full[0], first_full[0] + full_blocks))
            k_full = k[0, :, :full_tokens, :].view(
                self.num_kv_heads, full_blocks, self.block_size, self.head_dim
            )
            v_full = v[0, :, :full_tokens, :].view(
                self.num_kv_heads, full_blocks, self.block_size, self.head_dim
            )
            if is_contiguous:
                start = first_full[0]
                end = start + full_blocks
                self.pool[layer_idx, 0, :, start:end, :, :].copy_(k_full)
                self.pool[layer_idx, 1, :, start:end, :, :].copy_(v_full)
            else:
                for blk_idx, slot in enumerate(first_full):
                    self.pool[layer_idx, 0, :, slot, :, :].copy_(k_full[:, blk_idx, :, :])
                    self.pool[layer_idx, 1, :, slot, :, :].copy_(v_full[:, blk_idx, :, :])

        if rem > 0:
            tail_slot = slot_ids[-1]
            tail_start = full_blocks * self.block_size
            self.pool[layer_idx, 0, :, tail_slot, :rem, :].copy_(k[0, :, tail_start:, :])
            self.pool[layer_idx, 1, :, tail_slot, :rem, :].copy_(v[0, :, tail_start:, :])

    def write_token_layer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot: int,
        token_offset: int,
    ) -> None:
        """Write single-token Post-RoPE K/V [1, num_kv_heads, 1, head_dim] into (slot, offset)."""
        self.pool[layer_idx, 0, :, slot, token_offset, :].copy_(k[0, :, 0, :])
        self.pool[layer_idx, 1, :, slot, token_offset, :].copy_(v[0, :, 0, :])

    def gather_layer(
        self,
        layer_idx: int,
        slots_tensor: torch.Tensor,
        last_block_valid_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather ordered K/V tensors [1, num_kv_heads, total_valid_tokens, head_dim] for one layer."""
        m = int(slots_tensor.numel())
        if m <= 0:
            raise ValueError("slots_tensor must be non-empty")
        if not (1 <= last_block_valid_tokens <= self.block_size):
            raise ValueError(
                f"last_block_valid_tokens must be in [1, {self.block_size}], got {last_block_valid_tokens}"
            )

        k_ctx = self.pool[layer_idx, 0].index_select(1, slots_tensor).view(
            1, self.num_kv_heads, m * self.block_size, self.head_dim
        )
        v_ctx = self.pool[layer_idx, 1].index_select(1, slots_tensor).view(
            1, self.num_kv_heads, m * self.block_size, self.head_dim
        )
        if last_block_valid_tokens < self.block_size:
            valid_len = (m - 1) * self.block_size + last_block_valid_tokens
            k_ctx = k_ctx[:, :, :valid_len, :]
            v_ctx = v_ctx[:, :, :valid_len, :]
        return k_ctx, v_ctx

    def extract_block(self, slot: int) -> torch.Tensor:
        """Return a contiguous [num_layers, 2, num_kv_heads, block_size, head_dim] block tensor."""
        return self.pool[:, :, :, slot, :, :].contiguous()

    def load_block(self, slot: int, block_tensor: torch.Tensor) -> None:
        """Load a [num_layers, 2, num_kv_heads, block_size, head_dim] block into an HBM slot."""
        self.pool[:, :, :, slot, :, :].copy_(block_tensor)

    def copy_slot_to_host(self, slot: int, host_dst: torch.Tensor) -> None:
        """Coalesced D2H copy of one HBM slot into a contiguous host tensor."""
        self._io_stage.copy_(self.pool[:, :, :, slot, :, :])
        use_nb = self.device.type == "cuda" and host_dst.is_pinned()
        host_dst.copy_(self._io_stage, non_blocking=use_nb)
        self._sync_if_cuda()

    def copy_slot_from_host(self, slot: int, host_src: torch.Tensor) -> None:
        """Coalesced H2D copy of one contiguous host tensor into an HBM slot."""
        use_nb = self.device.type == "cuda" and host_src.is_pinned()
        self._io_stage.copy_(host_src, non_blocking=use_nb)
        self._sync_if_cuda()
        self.pool[:, :, :, slot, :, :].copy_(self._io_stage)

    def stage_promote_from_host(self, host_src: torch.Tensor) -> None:
        """H2D copy of one contiguous host tensor into the dedicated promote buffer."""
        use_nb = self.device.type == "cuda" and host_src.is_pinned()
        self._promote_stage.copy_(host_src, non_blocking=use_nb)
        self._sync_if_cuda()

    def commit_promote_stage(self, slot: int) -> None:
        """Copy the staged promotion block into the target HBM slot on device."""
        self.pool[:, :, :, slot, :, :].copy_(self._promote_stage)
        self._sync_if_cuda()

    def stage_from_layer_kv_slice(
        self,
        layer_kv_list: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        start_tok: int,
        end_tok: int,
    ) -> torch.Tensor:
        """Assemble one block from prefill layer_kv_list into self._io_stage."""
        n_tok = end_tok - start_tok
        for layer_idx, (k_l, v_l) in enumerate(layer_kv_list):
            self._io_stage[layer_idx, 0, :, :n_tok, :].copy_(k_l[0, :, start_tok:end_tok, :])
            self._io_stage[layer_idx, 1, :, :n_tok, :].copy_(v_l[0, :, start_tok:end_tok, :])
        return self._io_stage

    def load_from_layer_kv_slice(
        self,
        slot: int,
        layer_kv_list: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        start_tok: int,
        end_tok: int,
    ) -> None:
        """Load one block directly from prefill layer_kv_list into HBM slot."""
        n_tok = end_tok - start_tok
        for layer_idx, (k_l, v_l) in enumerate(layer_kv_list):
            self.pool[layer_idx, 0, :, slot, :n_tok, :].copy_(k_l[0, :, start_tok:end_tok, :])
            self.pool[layer_idx, 1, :, slot, :n_tok, :].copy_(v_l[0, :, start_tok:end_tok, :])


class PinnedRAMPool(_SlotPoolMixin):
    """Pre-allocated host pinned RAM pool (Tier 1).

    Block-major layout: [max_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]
    so every physical RAM slot is a contiguous, 4 KiB-aligned buffer for both PCIe DMA
    and zero-copy O_DIRECT NVMe transfers.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        max_blocks: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        pin_memory: bool = True,
    ) -> None:
        if max_blocks < 0:
            raise ValueError(f"max_blocks must be >= 0, got {max_blocks}")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.dtype = dtype
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._init_slots(max_blocks)

        if max_blocks > 0:
            self.pool: Optional[torch.Tensor] = torch.empty(
                (max_blocks, num_layers, 2, num_kv_heads, block_size, head_dim),
                dtype=dtype,
                pin_memory=self.pin_memory,
            )
        else:
            self.pool = None

    @property
    def pool_bytes(self) -> int:
        if self.pool is None:
            return 0
        return int(self.pool.numel() * self.pool.element_size())

    @property
    def pool_mib(self) -> float:
        return self.pool_bytes / (1024 ** 2)

    def get_slot_tensor(self, slot: int) -> torch.Tensor:
        """Return contiguous [num_layers, 2, num_kv_heads, block_size, head_dim] view."""
        if self.pool is None:
            raise RuntimeError("PinnedRAMPool has capacity 0")
        return self.pool[slot]


def _pwritev_all(fd: int, mv: memoryview, offset: int, total_bytes: int) -> None:
    done = 0
    while done < total_bytes:
        written = os.pwritev(fd, [mv[done:]], offset + done)
        if written <= 0:
            raise OSError(f"Short pwritev at offset {offset + done}/{total_bytes}")
        done += written


def _preadv_all(fd: int, mv: memoryview, offset: int, total_bytes: int) -> None:
    done = 0
    while done < total_bytes:
        nread = os.preadv(fd, [mv[done:]], offset + done)
        if nread <= 0:
            raise OSError(f"Short preadv at offset {offset + done}/{total_bytes}")
        done += nread


class NVMeSSDStore:
    """Local NVMe SSD block store (Tier 2) with explicit OS Page Cache control."""

    def __init__(
        self,
        cache_dir: str | Path,
        block_bytes: int,
        io_mode: str = "o_direct_cold",
        filename: str = "kv_tier2_store.bin",
    ) -> None:
        if io_mode not in ("buffered_os_cache", "posix_fadvise_cold", "o_direct_cold"):
            raise ValueError(f"Unsupported ssd_io_mode '{io_mode}'")
        if io_mode == "o_direct_cold" and (block_bytes % 4096) != 0:
            raise ValueError(f"o_direct_cold requires 4096-byte aligned block_bytes, got {block_bytes}")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.cache_dir / filename
        self.block_bytes = int(block_bytes)
        self.io_mode = io_mode

        self._next_slot: int = 0
        self._free_slots: Deque[int] = deque()
        self._used_slots: set[int] = set()
        self._bounce_mm: Optional[mmap.mmap] = None

        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        if self.io_mode == "o_direct_cold":
            flags |= os.O_DIRECT
        self._fd: Optional[int] = os.open(self.file_path, flags, 0o664)

    @property
    def num_used_slots(self) -> int:
        return len(self._used_slots)

    def _ensure_open(self) -> int:
        if self._fd is None:
            flags = os.O_RDWR | os.O_CREAT
            if self.io_mode == "o_direct_cold":
                flags |= os.O_DIRECT
            self._fd = os.open(self.file_path, flags, 0o664)
        return self._fd

    def _get_bounce_mmap(self) -> mmap.mmap:
        if self._bounce_mm is None:
            self._bounce_mm = mmap.mmap(-1, self.block_bytes)
        return self._bounce_mm

    def allocate_slot(self) -> int:
        """Allocate a reusable SSD slot index (byte offset = slot * block_bytes)."""
        if self._free_slots:
            slot = self._free_slots.popleft()
        else:
            slot = self._next_slot
            self._next_slot += 1
        self._used_slots.add(slot)
        return slot

    def free_slot(self, slot: int) -> None:
        if slot not in self._used_slots:
            raise ValueError(f"SSD slot {slot} is not allocated")
        self._used_slots.remove(slot)
        self._free_slots.append(slot)

    def reset(self) -> None:
        """Reset SSD slot allocator and truncate backing store file."""
        self._free_slots.clear()
        self._used_slots.clear()
        self._next_slot = 0
        if self._fd is not None:
            os.ftruncate(self._fd, 0)

    def write_block(self, slot: int, host_tensor: torch.Tensor) -> None:
        """Write one contiguous block tensor from Host RAM into SSD slot."""
        if not host_tensor.is_contiguous():
            host_tensor = host_tensor.contiguous()
        byte_view = host_tensor.view(torch.uint8).reshape(-1)
        if byte_view.numel() != self.block_bytes:
            raise ValueError(
                f"Expected {self.block_bytes} bytes, got {byte_view.numel()}"
            )

        fd = self._ensure_open()
        offset = slot * self.block_bytes
        is_aligned = (host_tensor.data_ptr() % 4096) == 0

        if self.io_mode == "o_direct_cold" and not is_aligned:
            mm = self._get_bounce_mmap()
            mv = memoryview(mm)
            try:
                dst_np = np.frombuffer(mv, dtype=np.uint8)
                dst_np[:] = byte_view.numpy()
                del dst_np
                _pwritev_all(fd, mv, offset, self.block_bytes)
            finally:
                mv.release()
            return

        src_np = byte_view.numpy()
        mv = memoryview(src_np)
        try:
            _pwritev_all(fd, mv, offset, self.block_bytes)
            if self.io_mode == "posix_fadvise_cold":
                os.fdatasync(fd)
                os.posix_fadvise(fd, offset, self.block_bytes, os.POSIX_FADV_DONTNEED)
        finally:
            mv.release()

    def _read_bytes_at(self, offset: int, num_bytes: int, host_dst: torch.Tensor) -> None:
        """Read exact byte span starting at file offset into contiguous host_dst."""
        if not host_dst.is_contiguous():
            raise ValueError("host_dst must be contiguous")
        byte_view = host_dst.view(torch.uint8).reshape(-1)
        if byte_view.numel() != num_bytes:
            raise ValueError(f"Expected {num_bytes} bytes, got {byte_view.numel()}")

        fd = self._ensure_open()
        is_aligned = (
            (host_dst.data_ptr() % 4096) == 0
            and (offset % 4096) == 0
            and (num_bytes % 4096) == 0
        )

        if self.io_mode == "o_direct_cold" and not is_aligned:
            mm = self._get_bounce_mmap()
            mv = memoryview(mm)[:num_bytes]
            try:
                _preadv_all(fd, mv, offset, num_bytes)
                src_np = np.frombuffer(mv, dtype=np.uint8)
                byte_view.numpy()[:] = src_np
                del src_np
            finally:
                mv.release()
            return

        dst_np = byte_view.numpy()
        mv = memoryview(dst_np)
        try:
            if self.io_mode == "posix_fadvise_cold":
                os.posix_fadvise(fd, offset, num_bytes, os.POSIX_FADV_DONTNEED)
            _preadv_all(fd, mv, offset, num_bytes)
            if self.io_mode == "posix_fadvise_cold":
                os.posix_fadvise(fd, offset, num_bytes, os.POSIX_FADV_DONTNEED)
        finally:
            mv.release()

    def read_block(self, slot: int, host_dst: torch.Tensor) -> None:
        """Read one block from SSD slot into pre-allocated contiguous Host RAM tensor."""
        self._read_bytes_at(slot * self.block_bytes, self.block_bytes, host_dst)

    def read_layer_slice(
        self, slot: int, layer_idx: int, layer_bytes: int, host_dst: torch.Tensor
    ) -> None:
        """Read a single layer's K/V slice [2, num_kv_heads, block_size, head_dim] from an SSD block."""
        offset = slot * self.block_bytes + layer_idx * layer_bytes
        self._read_bytes_at(offset, layer_bytes, host_dst)

    def close(self) -> None:
        """Close open file descriptors and bounce buffer."""
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._bounce_mm is not None:
            self._bounce_mm.close()
            self._bounce_mm = None

    def cleanup(self, remove_dir: bool = True) -> None:
        """Close descriptors and remove backing store file (and directory if requested)."""
        self.close()
        self.file_path.unlink(missing_ok=True)
        if remove_dir and self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)
