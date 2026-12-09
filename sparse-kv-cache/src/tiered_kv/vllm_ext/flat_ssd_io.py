"""4 KiB-aligned single-file Flat NVMe SSD engine with extent coalescing and High-QD O_DIRECT."""

from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import mmap
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_ALIGNMENT = 4096


class _IOVec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.preadv64.argtypes = [ctypes.c_int, ctypes.POINTER(_IOVec), ctypes.c_int, ctypes.c_int64]
_LIBC.preadv64.restype = ctypes.c_ssize_t
_LIBC.pwritev64.argtypes = [ctypes.c_int, ctypes.POINTER(_IOVec), ctypes.c_int, ctypes.c_int64]
_LIBC.pwritev64.restype = ctypes.c_ssize_t


def allocate_aligned_pinned_bytes(
    num_bytes: int,
    alignment: int = _ALIGNMENT,
    pin_memory: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate a 4 KiB-aligned (and optionally pinned) uint8 buffer on host RAM.

    Returns:
        `(backing_tensor, aligned_view, aligned_data_ptr)` where the caller must keep
        `backing_tensor` alive for the lifetime of `aligned_view`.
    """
    if num_bytes <= 0:
        raise ValueError(f"num_bytes must be positive, got {num_bytes}")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of 2, got {alignment}")

    use_pin = bool(pin_memory and torch.cuda.is_available())
    # Try exact size first: OS/ROCm page-locked allocations >= 4 KiB are already 4 KiB page-aligned,
    # and avoiding `+ alignment` prevents PyTorch's CachingHostAllocator from rounding exact power-of-2
    # slabs (e.g. 2 GiB = 2^31) up to the next power-of-2 bucket (4 GiB = 2^32, 2x host RAM blowup).
    exact = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=use_pin)
    exact_ptr = int(exact.data_ptr())
    if (exact_ptr % alignment) == 0:
        return exact, exact, exact_ptr
    del exact

    backing = torch.empty(num_bytes + alignment, dtype=torch.uint8, pin_memory=use_pin)
    raw_ptr = int(backing.data_ptr())
    offset = (alignment - (raw_ptr % alignment)) % alignment
    aligned = backing[offset : offset + num_bytes]
    aligned_ptr = int(aligned.data_ptr())
    if (aligned_ptr % alignment) != 0:
        raise RuntimeError(f"Failed to align host buffer to {alignment} bytes (ptr={aligned_ptr:#x})")
    return backing, aligned, aligned_ptr


@dataclass(frozen=True)
class CoalescedExtent:
    """Contiguous on-disk LBA extent mapped to potentially scattered host pointers."""

    start_slot: int
    num_slots: int
    byte_offset: int
    total_bytes: int
    host_ptrs: Tuple[int, ...]


def coalesce_slot_transfers(
    items: Sequence[Tuple[int, int]],
    slot_bytes: int,
    max_coalesce_bytes: int = 4 * 1024 * 1024,
    max_iov: int = 256,
) -> List[CoalescedExtent]:
    """Sort `(ssd_slot, host_ptr)` pairs and merge adjacent LBA slots into scatter-gather extents."""
    if not items:
        return []
    if slot_bytes <= 0:
        raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")

    max_slots_per_ext = max(1, min(int(max_iov), int(max_coalesce_bytes) // slot_bytes))
    ordered = sorted(items, key=lambda pair: int(pair[0]))

    extents: List[CoalescedExtent] = []
    cur_start = int(ordered[0][0])
    cur_prev = cur_start
    cur_ptrs: List[int] = [int(ordered[0][1])]

    for slot_raw, ptr_raw in ordered[1:]:
        slot = int(slot_raw)
        ptr = int(ptr_raw)
        if slot == cur_prev + 1 and len(cur_ptrs) < max_slots_per_ext:
            cur_ptrs.append(ptr)
            cur_prev = slot
        else:
            extents.append(
                CoalescedExtent(
                    start_slot=cur_start,
                    num_slots=len(cur_ptrs),
                    byte_offset=cur_start * slot_bytes,
                    total_bytes=len(cur_ptrs) * slot_bytes,
                    host_ptrs=tuple(cur_ptrs),
                )
            )
            cur_start = slot
            cur_prev = slot
            cur_ptrs = [ptr]

    extents.append(
        CoalescedExtent(
            start_slot=cur_start,
            num_slots=len(cur_ptrs),
            byte_offset=cur_start * slot_bytes,
            total_bytes=len(cur_ptrs) * slot_bytes,
            host_ptrs=tuple(cur_ptrs),
        )
    )
    return extents


def _iov_rw_all(
    *,
    is_write: bool,
    fd: int,
    host_ptrs: Sequence[int],
    slot_bytes: int,
    byte_offset: int,
) -> int:
    """Execute scatter-gather `pwritev64` or `preadv64` handling partial I/O and EINTR."""
    n_slots = len(host_ptrs)
    total_bytes = n_slots * slot_bytes
    fn = _LIBC.pwritev64 if is_write else _LIBC.preadv64

    arr = (_IOVec * n_slots)(*[_IOVec(p, slot_bytes) for p in host_ptrs])
    done = 0
    syscalls = 0

    while done < total_bytes:
        if done == 0:
            iov_ptr = arr
            iov_cnt = n_slots
        else:
            skip_slots = done // slot_bytes
            rem_in_slot = done % slot_bytes
            rem_cnt = n_slots - skip_slots
            sub_arr = (_IOVec * rem_cnt)()
            sub_arr[0].iov_base = int(host_ptrs[skip_slots]) + rem_in_slot
            sub_arr[0].iov_len = slot_bytes - rem_in_slot
            for idx in range(1, rem_cnt):
                sub_arr[idx].iov_base = int(host_ptrs[skip_slots + idx])
                sub_arr[idx].iov_len = slot_bytes
            iov_ptr = sub_arr
            iov_cnt = rem_cnt

        ret = int(fn(fd, iov_ptr, iov_cnt, byte_offset + done))
        syscalls += 1
        if ret < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            op = "pwritev64" if is_write else "preadv64"
            raise OSError(
                err,
                f"{op} failed (fd={fd}, offset={byte_offset + done}, len={total_bytes - done}): "
                f"{os.strerror(err)}",
            )
        if ret == 0:
            op = "pwritev64" if is_write else "preadv64"
            raise EOFError(
                f"Unexpected 0-byte {op} at offset {byte_offset + done} (remaining={total_bytes - done})"
            )
        done += ret

    return syscalls


class AsyncIOHandle:
    """Two-phase (`issue` / `wait`) handle for concurrent NVMe batch transfers."""

    def __init__(
        self,
        futures: Sequence[concurrent.futures.Future],
        total_bytes: int,
        num_slots: int,
        t_submit: float,
        on_complete: Optional[Callable[[float, int], None]] = None,
    ) -> None:
        self._futures = list(futures)
        self.total_bytes = int(total_bytes)
        self.num_slots = int(num_slots)
        self._t_submit = float(t_submit)
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._done = len(self._futures) == 0
        self._elapsed_ms: float = 0.0

    def is_done(self) -> bool:
        if self._done:
            return True
        return all(f.done() for f in self._futures)

    def wait(self) -> float:
        """Wait for all submitted I/O tasks to complete and return elapsed milliseconds."""
        with self._lock:
            if not self._done:
                syscalls = 0
                for fut in self._futures:
                    syscalls += int(fut.result())
                self._elapsed_ms = (time.perf_counter() - self._t_submit) * 1000.0
                self._done = True
                if self._on_complete is not None:
                    self._on_complete(self._elapsed_ms, syscalls)
                    self._on_complete = None
            return self._elapsed_ms


class FlatSSDBlockStore:
    """Single-file 4 KiB-aligned NVMe SSD pool with extent coalescing and High-QD O_DIRECT."""

    _VALID_MODES = ("o_direct", "o_direct_cold", "posix_fadvise_cold", "buffered_os_cache")

    def __init__(
        self,
        cache_dir: str | Path,
        slot_bytes: int = 256 * 1024,
        *,
        max_slots: Optional[int] = None,
        queue_depth: int = 8,
        max_coalesce_bytes: int = 4 * 1024 * 1024,
        max_iov: int = 256,
        io_mode: str = "o_direct",
        filename: str = "hygon_flat_kv_pool.bin",
        cleanup_on_close: bool = False,
    ) -> None:
        if io_mode not in self._VALID_MODES:
            raise ValueError(f"Unsupported io_mode={io_mode!r}; expected one of {self._VALID_MODES}")
        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")
        if queue_depth <= 0:
            raise ValueError(f"queue_depth must be positive, got {queue_depth}")

        self.io_mode = "o_direct" if io_mode == "o_direct_cold" else io_mode
        if self.io_mode == "o_direct" and (slot_bytes % _ALIGNMENT) != 0:
            raise ValueError(f"O_DIRECT requires 4096-byte aligned slot_bytes, got {slot_bytes}")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.cache_dir / filename
        self.slot_bytes = int(slot_bytes)
        self.max_slots = int(max_slots) if max_slots is not None else None
        self.queue_depth = int(queue_depth)
        self.max_coalesce_bytes = int(max_coalesce_bytes)
        self.max_iov = int(max_iov)
        self.cleanup_on_close = bool(cleanup_on_close)

        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        if self.io_mode == "o_direct":
            flags |= os.O_DIRECT
        self._fd: Optional[int] = os.open(self.file_path, flags, 0o664)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.queue_depth,
            thread_name_prefix="hygon-flat-ssd",
        )
        self._bounce_mm: Optional[mmap.mmap] = None

        self._alloc_lock = threading.Lock()
        self._free_extents: List[Tuple[int, int]] = []
        self._next_slot: int = 0
        self._used_slots: set[int] = set()
        self._peak_used_slots: int = 0

        self._stats_lock = threading.Lock()
        self._read_bytes: int = 0
        self._write_bytes: int = 0
        self._read_slots: int = 0
        self._write_slots: int = 0
        self._read_syscalls: int = 0
        self._write_syscalls: int = 0
        self._read_seconds: float = 0.0
        self._write_seconds: float = 0.0
        self._last_read_bw_mib_s: float = 0.0
        self._last_write_bw_mib_s: float = 0.0
        self._closed: bool = False

    def _ensure_open(self) -> int:
        if self._closed:
            raise RuntimeError("FlatSSDBlockStore is already closed")
        if self._fd is None:
            flags = os.O_RDWR | os.O_CREAT
            if self.io_mode == "o_direct":
                flags |= os.O_DIRECT
            self._fd = os.open(self.file_path, flags, 0o664)
        return self._fd

    def allocate_extent(self, count: int) -> List[int]:
        """Allocate `count` slots, preferring one contiguous LBA extent."""
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        if count == 0:
            return []

        with self._alloc_lock:
            if self.max_slots is not None and (len(self._used_slots) + count) > self.max_slots:
                raise RuntimeError(
                    f"FlatSSDBlockStore exhausted: need {count} slots, "
                    f"used={len(self._used_slots)}/{self.max_slots}"
                )

            # 1. First-fit inside coalesced free intervals for contiguous placement
            for idx, (start, length) in enumerate(self._free_extents):
                if length >= count:
                    slots = list(range(start, start + count))
                    if length == count:
                        del self._free_extents[idx]
                    else:
                        self._free_extents[idx] = (start + count, length - count)
                    self._used_slots.update(slots)
                    self._peak_used_slots = max(self._peak_used_slots, len(self._used_slots))
                    return slots

            # 2. Bump high-water mark if within max_slots
            if self.max_slots is None or (self._next_slot + count) <= self.max_slots:
                start = self._next_slot
                self._next_slot += count
                slots = list(range(start, start + count))
                self._used_slots.update(slots)
                self._peak_used_slots = max(self._peak_used_slots, len(self._used_slots))
                return slots

            # 3. Fragmented fallback: stitch remaining free intervals + tail
            slots = []
            while len(slots) < count and self._free_extents:
                start, length = self._free_extents[0]
                take = min(length, count - len(slots))
                slots.extend(range(start, start + take))
                if take == length:
                    self._free_extents.pop(0)
                else:
                    self._free_extents[0] = (start + take, length - take)
            if len(slots) < count:
                need_tail = count - len(slots)
                slots.extend(range(self._next_slot, self._next_slot + need_tail))
                self._next_slot += need_tail

            self._used_slots.update(slots)
            self._peak_used_slots = max(self._peak_used_slots, len(self._used_slots))
            return slots

    def free_slots(self, slots: Sequence[int]) -> None:
        """Free slots and coalesce adjacent free intervals."""
        if not slots:
            return
        with self._alloc_lock:
            to_free = sorted({int(s) for s in slots})
            for s in to_free:
                if s not in self._used_slots:
                    raise ValueError(f"SSD slot {s} is not currently allocated")
                self._used_slots.remove(s)

            # Build run-length intervals from freed slots and merge with _free_extents
            new_intervals: List[Tuple[int, int]] = []
            r_start = to_free[0]
            r_len = 1
            for s in to_free[1:]:
                if s == r_start + r_len:
                    r_len += 1
                else:
                    new_intervals.append((r_start, r_len))
                    r_start = s
                    r_len = 1
            new_intervals.append((r_start, r_len))

            merged_input = sorted(self._free_extents + new_intervals, key=lambda iv: iv[0])
            coalesced: List[Tuple[int, int]] = []
            for start, length in merged_input:
                if coalesced and coalesced[-1][0] + coalesced[-1][1] == start:
                    p_start, p_len = coalesced[-1]
                    coalesced[-1] = (p_start, p_len + length)
                else:
                    coalesced.append((start, length))
            self._free_extents = coalesced

    def _validate_items(self, items: Sequence[Tuple[int, int]]) -> None:
        if self.io_mode != "o_direct":
            return
        for slot, ptr in items:
            if (int(ptr) % _ALIGNMENT) != 0:
                raise ValueError(
                    f"O_DIRECT requires 4096-byte aligned host pointer for slot {slot}, "
                    f"got ptr={int(ptr):#x}"
                )

    def _run_extent(self, fd: int, ext: CoalescedExtent, *, is_write: bool) -> int:
        syscalls = _iov_rw_all(
            is_write=is_write,
            fd=fd,
            host_ptrs=ext.host_ptrs,
            slot_bytes=self.slot_bytes,
            byte_offset=ext.byte_offset,
        )
        if self.io_mode == "posix_fadvise_cold":
            if is_write:
                os.fdatasync(fd)
            os.posix_fadvise(fd, ext.byte_offset, ext.total_bytes, os.POSIX_FADV_DONTNEED)
        return syscalls

    def issue_write_batch(
        self,
        items: Sequence[Tuple[int, int]],
        *,
        coalesce: bool = True,
        sync_on_finish: bool = False,
    ) -> AsyncIOHandle:
        """Asynchronously submit batched `(ssd_slot, host_ptr)` writes via scatter-gather I/O."""
        if not items:
            return AsyncIOHandle([], 0, 0, time.perf_counter())
        self._validate_items(items)
        fd = self._ensure_open()

        if coalesce:
            extents = coalesce_slot_transfers(
                items,
                self.slot_bytes,
                max_coalesce_bytes=self.max_coalesce_bytes,
                max_iov=self.max_iov,
            )
        else:
            extents = [
                CoalescedExtent(int(s), 1, int(s) * self.slot_bytes, self.slot_bytes, (int(p),))
                for s, p in items
            ]

        total_bytes = len(items) * self.slot_bytes
        t_sub = time.perf_counter()
        futs = [self._executor.submit(self._run_extent, fd, ext, is_write=True) for ext in extents]

        def _on_done(elapsed_ms: float, syscalls: int) -> None:
            if sync_on_finish:
                os.fdatasync(fd)
            sec = max(elapsed_ms / 1000.0, 1e-9)
            bw = (total_bytes / (1024 ** 2)) / sec
            with self._stats_lock:
                self._write_bytes += total_bytes
                self._write_slots += len(items)
                self._write_syscalls += syscalls
                self._write_seconds += sec
                self._last_write_bw_mib_s = bw

        return AsyncIOHandle(futs, total_bytes, len(items), t_sub, on_complete=_on_done)

    def write_batch(
        self,
        items: Sequence[Tuple[int, int]],
        *,
        coalesce: bool = True,
        sync_on_finish: bool = False,
    ) -> float:
        """Synchronously write `(ssd_slot, host_ptr)` batch and return elapsed ms."""
        handle = self.issue_write_batch(items, coalesce=coalesce, sync_on_finish=sync_on_finish)
        return handle.wait()

    def issue_read_batch(
        self,
        items: Sequence[Tuple[int, int]],
        *,
        coalesce: bool = True,
    ) -> AsyncIOHandle:
        """Asynchronously submit batched `(ssd_slot, host_ptr)` reads via scatter-gather I/O."""
        if not items:
            return AsyncIOHandle([], 0, 0, time.perf_counter())
        self._validate_items(items)
        fd = self._ensure_open()

        if coalesce:
            extents = coalesce_slot_transfers(
                items,
                self.slot_bytes,
                max_coalesce_bytes=self.max_coalesce_bytes,
                max_iov=self.max_iov,
            )
        else:
            extents = [
                CoalescedExtent(int(s), 1, int(s) * self.slot_bytes, self.slot_bytes, (int(p),))
                for s, p in items
            ]

        total_bytes = len(items) * self.slot_bytes
        t_sub = time.perf_counter()
        futs = [self._executor.submit(self._run_extent, fd, ext, is_write=False) for ext in extents]

        def _on_done(elapsed_ms: float, syscalls: int) -> None:
            sec = max(elapsed_ms / 1000.0, 1e-9)
            bw = (total_bytes / (1024 ** 2)) / sec
            with self._stats_lock:
                self._read_bytes += total_bytes
                self._read_slots += len(items)
                self._read_syscalls += syscalls
                self._read_seconds += sec
                self._last_read_bw_mib_s = bw

        return AsyncIOHandle(futs, total_bytes, len(items), t_sub, on_complete=_on_done)

    def read_batch(
        self,
        items: Sequence[Tuple[int, int]],
        *,
        coalesce: bool = True,
    ) -> float:
        """Synchronously read `(ssd_slot, host_ptr)` batch and return elapsed ms."""
        handle = self.issue_read_batch(items, coalesce=coalesce)
        return handle.wait()

    def _get_bounce_ptr(self) -> Tuple[mmap.mmap, int]:
        if self._bounce_mm is None:
            self._bounce_mm = mmap.mmap(-1, self.slot_bytes)
        buf = (ctypes.c_char * self.slot_bytes).from_buffer(self._bounce_mm)
        ptr = ctypes.addressof(buf)
        del buf
        return self._bounce_mm, ptr

    def write_slot_tensor(self, slot: int, host_tensor: torch.Tensor) -> float:
        """Write one contiguous CPU tensor of `slot_bytes` into `slot`."""
        if not host_tensor.is_contiguous():
            host_tensor = host_tensor.contiguous()
        byte_view = host_tensor.view(torch.uint8).reshape(-1)
        if byte_view.numel() != self.slot_bytes:
            raise ValueError(f"Expected {self.slot_bytes} bytes, got {byte_view.numel()}")
        ptr = int(byte_view.data_ptr())
        if self.io_mode != "o_direct" or (ptr % _ALIGNMENT) == 0:
            return self.write_batch([(slot, ptr)], coalesce=False)

        mm, b_ptr = self._get_bounce_ptr()
        mv = memoryview(mm)
        try:
            np.frombuffer(mv, dtype=np.uint8)[:] = byte_view.numpy()
            return self.write_batch([(slot, b_ptr)], coalesce=False)
        finally:
            mv.release()

    def read_slot_tensor(self, slot: int, host_tensor: torch.Tensor) -> float:
        """Read one slot into a contiguous CPU tensor of `slot_bytes`."""
        if not host_tensor.is_contiguous():
            raise ValueError("Destination tensor must be contiguous")
        byte_view = host_tensor.view(torch.uint8).reshape(-1)
        if byte_view.numel() != self.slot_bytes:
            raise ValueError(f"Expected {self.slot_bytes} bytes, got {byte_view.numel()}")
        ptr = int(byte_view.data_ptr())
        if self.io_mode != "o_direct" or (ptr % _ALIGNMENT) == 0:
            return self.read_batch([(slot, ptr)], coalesce=False)

        mm, b_ptr = self._get_bounce_ptr()
        mv = memoryview(mm)
        try:
            dt = self.read_batch([(slot, b_ptr)], coalesce=False)
            byte_view.numpy()[:] = np.frombuffer(mv, dtype=np.uint8)
            return dt
        finally:
            mv.release()

    def get_stats(self) -> Dict[str, Any]:
        """Return I/O throughput, syscall coalescing, and capacity statistics."""
        with self._alloc_lock:
            used_slots = len(self._used_slots)
            peak_slots = self._peak_used_slots
            next_slot = self._next_slot
            free_extents = len(self._free_extents)
        with self._stats_lock:
            r_bytes = self._read_bytes
            w_bytes = self._write_bytes
            r_sec = self._read_seconds
            w_sec = self._write_seconds
            return {
                "io_mode": self.io_mode,
                "file_path": str(self.file_path),
                "slot_bytes": self.slot_bytes,
                "queue_depth": self.queue_depth,
                "max_coalesce_bytes": self.max_coalesce_bytes,
                "used_slots": used_slots,
                "peak_used_slots": peak_slots,
                "high_water_slots": next_slot,
                "free_extents_count": free_extents,
                "read_bytes": r_bytes,
                "write_bytes": w_bytes,
                "read_gib": round(r_bytes / (1024 ** 3), 4),
                "write_gib": round(w_bytes / (1024 ** 3), 4),
                "read_slots": self._read_slots,
                "write_slots": self._write_slots,
                "read_syscalls": self._read_syscalls,
                "write_syscalls": self._write_syscalls,
                "last_read_bw_mib_s": round(self._last_read_bw_mib_s, 2),
                "last_write_bw_mib_s": round(self._last_write_bw_mib_s, 2),
                "cumulative_read_bw_mib_s": round((r_bytes / (1024 ** 2)) / r_sec, 2) if r_sec > 0 else 0.0,
                "cumulative_write_bw_mib_s": round((w_bytes / (1024 ** 2)) / w_sec, 2) if w_sec > 0 else 0.0,
            }

    def close(self, cleanup: Optional[bool] = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        if self._bounce_mm is not None:
            self._bounce_mm.close()
            self._bounce_mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        do_cleanup = self.cleanup_on_close if cleanup is None else bool(cleanup)
        if do_cleanup and self.file_path.exists():
            try:
                self.file_path.unlink()
            except OSError:
                pass


__all__ = [
    "AsyncIOHandle",
    "CoalescedExtent",
    "FlatSSDBlockStore",
    "allocate_aligned_pinned_bytes",
    "coalesce_slot_transfers",
]
