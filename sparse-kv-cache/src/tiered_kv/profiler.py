"""Four-phase HBM memory, tier traffic, slot-reuse, and latency profiler."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
import torch

MIB = 1024 ** 2


@dataclass
class FourPhaseMemoryStats:
    """Tracks allocated and reserved HBM peaks across all four lifecycle phases."""

    init_allocated_mib: float = 0.0
    init_reserved_mib: float = 0.0
    prefill_peak_allocated_mib: float = 0.0
    prefill_peak_reserved_mib: float = 0.0
    post_prefill_allocated_mib: float = 0.0
    post_prefill_reserved_mib: float = 0.0
    switch_peak_allocated_mib: float = 0.0
    switch_peak_reserved_mib: float = 0.0
    post_switch_allocated_mib: float = 0.0
    post_switch_reserved_mib: float = 0.0
    decode_peak_allocated_mib: float = 0.0
    decode_peak_reserved_mib: float = 0.0
    e2e_peak_allocated_mib: float = 0.0
    e2e_peak_reserved_mib: float = 0.0


class InferenceProfiler:
    """Collects per-request memory peaks, tier hit/traffic counters, and latency breakdown."""

    def __init__(self, device: torch.device | str = "cuda", max_reuse_events: int = 256) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.max_reuse_events = max_reuse_events
        self.reset()

    def reset(self) -> None:
        self.memory = FourPhaseMemoryStats()
        self.hbm_hits: int = 0
        self.ram_hits: int = 0
        self.ssd_hits: int = 0

        self.d2h_blocks: int = 0
        self.d2h_bytes: int = 0
        self.h2d_blocks: int = 0
        self.h2d_bytes: int = 0
        self.ram_to_ssd_blocks: int = 0
        self.ram_to_ssd_bytes: int = 0
        self.ssd_to_ram_blocks: int = 0
        self.ssd_to_ram_bytes: int = 0

        self.hbm_slot_reuse_count: int = 0
        self.hbm_slot_reuse_events: List[Dict[str, Any]] = []
        self.fallback_full_steps: int = 0

        self.matched_prefix_blocks: int = 0
        self.matched_prefix_tokens: int = 0
        self.prefix_hbm_hits: int = 0
        self.prefix_ram_hits: int = 0
        self.prefix_ssd_hits: int = 0

        self.t_prefill_ms: float = 0.0
        self.t_archive_switch_ms: float = 0.0
        self.t_select_ms: List[float] = []
        self.t_evict_d2h_ms: List[float] = []
        self.t_fetch_ssd_to_ram_ms: List[float] = []
        self.t_fetch_ram_to_hbm_ms: List[float] = []
        self.t_attention_and_mlp_ms: List[float] = []
        self.t_model_forward_ms: List[float] = []
        self.t_sync_wait_ms: List[float] = []
        self.t_step_total_ms: List[float] = []

    def _cur_alloc_mib(self) -> float:
        return round(torch.cuda.memory_allocated(self.device) / MIB, 2) if self.is_cuda else 0.0

    def _cur_res_mib(self) -> float:
        return round(torch.cuda.memory_reserved(self.device) / MIB, 2) if self.is_cuda else 0.0

    def _peak_alloc_mib(self) -> float:
        return round(torch.cuda.max_memory_allocated(self.device) / MIB, 2) if self.is_cuda else 0.0

    def _peak_res_mib(self) -> float:
        return round(torch.cuda.max_memory_reserved(self.device) / MIB, 2) if self.is_cuda else 0.0

    def reset_cuda_peak(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def sync_cuda(self) -> float:
        """Synchronize device stream and accumulate time into current decode step t_sync_wait."""
        if not self.is_cuda:
            return 0.0
        t0 = time.perf_counter()
        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.t_sync_wait_ms:
            self.t_sync_wait_ms[-1] += elapsed_ms
        return elapsed_ms

    def record_init(self) -> None:
        self.memory.init_allocated_mib = self._cur_alloc_mib()
        self.memory.init_reserved_mib = self._cur_res_mib()
        self.reset_cuda_peak()

    def record_prefill_end(self, elapsed_ms: float) -> None:
        self.t_prefill_ms = round(elapsed_ms, 3)
        self.memory.prefill_peak_allocated_mib = self._peak_alloc_mib()
        self.memory.prefill_peak_reserved_mib = self._peak_res_mib()
        self.memory.post_prefill_allocated_mib = self._cur_alloc_mib()
        self.memory.post_prefill_reserved_mib = self._cur_res_mib()
        self.reset_cuda_peak()

    def record_switch_end(self, elapsed_ms: float) -> None:
        self.t_archive_switch_ms = round(elapsed_ms, 3)
        self.memory.switch_peak_allocated_mib = max(
            self._peak_alloc_mib(), self.memory.post_prefill_allocated_mib
        )
        self.memory.switch_peak_reserved_mib = max(
            self._peak_res_mib(), self.memory.post_prefill_reserved_mib
        )
        self.memory.post_switch_allocated_mib = self._cur_alloc_mib()
        self.memory.post_switch_reserved_mib = self._cur_res_mib()
        self.reset_cuda_peak()

    def record_decode_end(self) -> None:
        self.memory.decode_peak_allocated_mib = self._peak_alloc_mib()
        self.memory.decode_peak_reserved_mib = self._peak_res_mib()
        self.memory.e2e_peak_allocated_mib = max(
            self.memory.prefill_peak_allocated_mib,
            self.memory.switch_peak_allocated_mib,
            self.memory.decode_peak_allocated_mib,
        )
        self.memory.e2e_peak_reserved_mib = max(
            self.memory.prefill_peak_reserved_mib,
            self.memory.switch_peak_reserved_mib,
            self.memory.decode_peak_reserved_mib,
        )

    def record_slot_reuse(
        self, step: int, hbm_slot: int, evicted_block_id: int, new_reason: str, new_block_id: int
    ) -> None:
        self.hbm_slot_reuse_count += 1
        if len(self.hbm_slot_reuse_events) < self.max_reuse_events:
            self.hbm_slot_reuse_events.append(
                {
                    "step": int(step),
                    "hbm_slot": int(hbm_slot),
                    "evicted_block_id": int(evicted_block_id),
                    "new_reason": str(new_reason),
                    "new_block_id": int(new_block_id),
                }
            )

    def start_decode_step(self) -> None:
        """Append zeroed per-step latency slots for the current decode step."""
        self.t_select_ms.append(0.0)
        self.t_evict_d2h_ms.append(0.0)
        self.t_fetch_ssd_to_ram_ms.append(0.0)
        self.t_fetch_ram_to_hbm_ms.append(0.0)
        self.t_attention_and_mlp_ms.append(0.0)
        self.t_model_forward_ms.append(0.0)
        self.t_sync_wait_ms.append(0.0)
        self.t_step_total_ms.append(0.0)

    @staticmethod
    def _summarize_series(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"steps": 0, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "total_ms": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "steps": len(vals),
            "median_ms": round(float(np.median(arr)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "total_ms": round(float(np.sum(arr)), 2),
        }

    def summary(self) -> Dict[str, Any]:
        total_lookups = self.hbm_hits + self.ram_hits + self.ssd_hits
        return {
            "memory_mib": asdict(self.memory),
            "tier_hits": {
                "hbm_hits": self.hbm_hits,
                "ram_hits": self.ram_hits,
                "ssd_hits": self.ssd_hits,
                "total_lookups": total_lookups,
                "hbm_hit_rate": round(self.hbm_hits / total_lookups, 4) if total_lookups else 0.0,
                "ram_hit_rate": round(self.ram_hits / total_lookups, 4) if total_lookups else 0.0,
                "ssd_hit_rate": round(self.ssd_hits / total_lookups, 4) if total_lookups else 0.0,
            },
            "traffic": {
                "d2h_blocks": self.d2h_blocks,
                "d2h_bytes": self.d2h_bytes,
                "d2h_mib": round(self.d2h_bytes / MIB, 2),
                "h2d_blocks": self.h2d_blocks,
                "h2d_bytes": self.h2d_bytes,
                "h2d_mib": round(self.h2d_bytes / MIB, 2),
                "ram_to_ssd_blocks": self.ram_to_ssd_blocks,
                "ram_to_ssd_bytes": self.ram_to_ssd_bytes,
                "ram_to_ssd_mib": round(self.ram_to_ssd_bytes / MIB, 2),
                "ssd_to_ram_blocks": self.ssd_to_ram_blocks,
                "ssd_to_ram_bytes": self.ssd_to_ram_bytes,
                "ssd_to_ram_mib": round(self.ssd_to_ram_bytes / MIB, 2),
            },
            "hbm_slot_reuse_count": self.hbm_slot_reuse_count,
            "hbm_slot_reuse_events_sample": self.hbm_slot_reuse_events[:32],
            "fallback_full_steps": self.fallback_full_steps,
            "prefix_reuse": {
                "matched_prefix_blocks": self.matched_prefix_blocks,
                "matched_prefix_tokens": self.matched_prefix_tokens,
                "prefix_hbm_hits": self.prefix_hbm_hits,
                "prefix_ram_hits": self.prefix_ram_hits,
                "prefix_ssd_hits": self.prefix_ssd_hits,
            },
            "latency_ms": {
                "t_prefill_ms": self.t_prefill_ms,
                "t_archive_switch_ms": self.t_archive_switch_ms,
                "t_select": self._summarize_series(self.t_select_ms),
                "t_evict_d2h": self._summarize_series(self.t_evict_d2h_ms),
                "t_fetch_ssd_to_ram": self._summarize_series(self.t_fetch_ssd_to_ram_ms),
                "t_fetch_ram_to_hbm": self._summarize_series(self.t_fetch_ram_to_hbm_ms),
                "t_attention_and_mlp": self._summarize_series(self.t_attention_and_mlp_ms),
                "t_model_forward": self._summarize_series(self.t_model_forward_ms),
                "t_sync_wait": self._summarize_series(self.t_sync_wait_ms),
                "t_step_total": self._summarize_series(self.t_step_total_ms),
            },
        }
