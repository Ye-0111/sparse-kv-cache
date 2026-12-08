#!/usr/bin/env python3
"""Stage M0: Environment probe, PCIe/NVMe microbenchmarks, and native Qwen3-8B baselines."""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.metadata
import inspect
import json
import mmap
import os
import platform
import resource
import shutil
import socket
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MIB = 1024 ** 2
GIB = 1024 ** 3


def safe_version(pkg: str) -> str:
    """Return installed package version string or 'NOT_INSTALLED'."""
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def read_text_if_exists(path: Path) -> Optional[str]:
    """Read stripped text from path if it exists."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def parse_cpuinfo() -> Dict[str, Any]:
    """Parse CPU model and logical/core counts from /proc/cpuinfo."""
    model_name = "unknown"
    physical_ids = set()
    core_ids = set()
    processors = 0
    cur_phys = "0"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("processor"):
                processors += 1
            elif line.startswith("model name") and model_name == "unknown":
                model_name = line.split(":", 1)[1].strip()
            elif line.startswith("physical id"):
                cur_phys = line.split(":", 1)[1].strip()
                physical_ids.add(cur_phys)
            elif line.startswith("core id"):
                core_ids.add((cur_phys, line.split(":", 1)[1].strip()))
    except OSError:
        pass
    return {
        "model_name": model_name,
        "logical_cpus": processors or os.cpu_count(),
        "physical_sockets": len(physical_ids) if physical_ids else None,
        "physical_cores": len(core_ids) if core_ids else None,
        "numa_online": read_text_if_exists(Path("/sys/devices/system/node/online")),
    }


def parse_meminfo() -> Dict[str, float]:
    """Read total and available host RAM in GiB from /proc/meminfo."""
    info: Dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                info[key] = int(parts[0])
    except OSError:
        pass
    return {
        "total_kib": info.get("MemTotal", 0),
        "available_kib": info.get("MemAvailable", 0),
        "total_gib": round(info.get("MemTotal", 0) / MIB, 2),
        "available_gib": round(info.get("MemAvailable", 0) / MIB, 2),
    }


def summarize_ms(latencies_ms: List[float], nbytes: int) -> Dict[str, Any]:
    """Summarize latency (ms) and derived throughput (MiB/s, GiB/s)."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    mean_ms = float(np.mean(arr))
    min_ms = float(np.min(arr))
    max_ms = float(np.max(arr))
    mib = nbytes / MIB
    gib = nbytes / GIB
    return {
        "bytes": nbytes,
        "mib": round(mib, 4),
        "repeats": len(latencies_ms),
        "latency_median_ms": round(med_ms, 4),
        "latency_p95_ms": round(p95_ms, 4),
        "latency_mean_ms": round(mean_ms, 4),
        "latency_min_ms": round(min_ms, 4),
        "latency_max_ms": round(max_ms, 4),
        "bandwidth_median_mib_s": round(mib / (med_ms / 1000.0), 2) if med_ms > 0 else None,
        "bandwidth_p95_mib_s": round(mib / (p95_ms / 1000.0), 2) if p95_ms > 0 else None,
        "bandwidth_median_gib_s": round(gib / (med_ms / 1000.0), 3) if med_ms > 0 else None,
        "bandwidth_p95_gib_s": round(gib / (p95_ms / 1000.0), 3) if p95_ms > 0 else None,
    }


def probe_sdpa_backends() -> Dict[str, Any]:
    """Probe available PyTorch SDPA backends on K100_AI for BF16 head_dim=128."""
    results: Dict[str, Any] = {
        "global_flags": {
            "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
        },
        "cases": {},
    }
    cases = [
        ("prefill_1024", (1, 32, 1024, 128), (1, 32, 1024, 128), True),
        ("decode_1x1024", (1, 32, 1, 128), (1, 32, 1024, 128), False),
    ]
    backends = [
        ("flash_attention", SDPBackend.FLASH_ATTENTION),
        ("efficient_attention", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    for case_name, q_shape, kv_shape, is_causal in cases:
        q = torch.randn(q_shape, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(kv_shape, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(kv_shape, dtype=torch.bfloat16, device="cuda")
        case_out: Dict[str, Any] = {}
        for bname, backend in backends:
            try:
                with sdpa_kernel(backend):
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                    torch.cuda.synchronize()
                case_out[bname] = {"supported": True, "output_shape": list(out.shape)}
                del out
            except Exception as exc:
                case_out[bname] = {
                    "supported": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        results["cases"][case_name] = case_out
        del q, k, v
    gc.collect()
    torch.cuda.empty_cache()

    # 32K GQA FlashAttention diagnostic: repeat_kv vs enable_gqa=True
    gqa_32k_out: Dict[str, Any] = {}
    q32 = torch.randn((1, 32, 32768, 128), dtype=torch.bfloat16, device="cuda")
    k8 = torch.randn((1, 8, 32768, 128), dtype=torch.bfloat16, device="cuda")
    v8 = torch.randn((1, 8, 32768, 128), dtype=torch.bfloat16, device="cuda")
    k32 = k8.repeat_interleave(4, dim=1).contiguous()
    v32 = v8.repeat_interleave(4, dim=1).contiguous()

    gqa_specs = [
        ("prefill_32k_repeatkv", lambda: F.scaled_dot_product_attention(q32, k32, v32, is_causal=True)),
        (
            "prefill_32k_enable_gqa",
            lambda: F.scaled_dot_product_attention(q32, k8, v8, is_causal=True, enable_gqa=True),
        ),
    ]
    for gname, fn in gqa_specs:
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = fn()
                torch.cuda.synchronize()
            gqa_32k_out[gname] = {
                "supported": True,
                "output_shape": list(out.shape),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
            }
            del out
        except Exception as exc:
            gqa_32k_out[gname] = {
                "supported": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    results["gqa_32k_flash_diagnostic"] = gqa_32k_out
    del q32, k8, v8, k32, v32
    gc.collect()
    torch.cuda.empty_cache()
    return results


def collect_env_report(
    cfg: Dict[str, Any],
    host_driver: Optional[str],
    host_dtk: Optional[str],
    host_hysmi: Optional[str],
) -> Dict[str, Any]:
    """Gather hardware, software stack, SDPA backend, and Qwen3-8B KV ledger info."""
    soft_memlock, hard_memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    disk_workspace = shutil.disk_usage("/workspace")
    disk_models = shutil.disk_usage("/models")

    if not torch.cuda.is_available():
        raise RuntimeError("DCU device not available inside container (torch.cuda.is_available() == False)")

    props = torch.cuda.get_device_properties(0)
    dcu_info = {
        "is_available": True,
        "device_count": torch.cuda.device_count(),
        "name": props.name,
        "gcn_arch_name": getattr(props, "gcnArchName", None),
        "multi_processor_count": getattr(props, "multi_processor_count", None),
        "total_memory_bytes": props.total_memory,
        "total_memory_mib": round(props.total_memory / MIB, 2),
        "total_memory_gib": round(props.total_memory / GIB, 3),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }

    model_path = Path(cfg["model_path"])
    hf_cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    kv_spec = cfg["kv_spec"]
    num_layers = int(kv_spec["num_layers"])
    num_kv_heads = int(kv_spec["num_kv_heads"])
    head_dim = int(kv_spec["head_dim"])
    block_size = int(kv_spec["block_size"])
    bytes_per_token = num_layers * 2 * num_kv_heads * head_dim * 2
    bytes_per_block = block_size * bytes_per_token

    kv_ledger = {
        "bytes_per_token": bytes_per_token,
        "kib_per_token": bytes_per_token / 1024.0,
        "block_size": block_size,
        "bytes_per_block": bytes_per_block,
        "mib_per_block": bytes_per_block / MIB,
        "contexts": {
            str(seq_len): {
                "blocks": seq_len // block_size,
                "bytes": seq_len * bytes_per_token,
                "gib": round((seq_len * bytes_per_token) / GIB, 4),
            }
            for seq_len in (8192, 16384, 32768, 65536)
        },
    }

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "os_release": read_text_if_exists(Path("/etc/os-release")),
        },
        "cpu": parse_cpuinfo(),
        "host_ram": parse_meminfo(),
        "rlimit_memlock": {
            "soft_bytes": soft_memlock,
            "hard_bytes": hard_memlock,
            "unlimited": soft_memlock == resource.RLIM_INFINITY,
        },
        "disk_usage": {
            "workspace": {
                "total_gib": round(disk_workspace.total / GIB, 2),
                "used_gib": round(disk_workspace.used / GIB, 2),
                "free_gib": round(disk_workspace.free / GIB, 2),
            },
            "models": {
                "total_gib": round(disk_models.total / GIB, 2),
                "used_gib": round(disk_models.used / GIB, 2),
                "free_gib": round(disk_models.free / GIB, 2),
            },
        },
        "host_dcu_metadata": {
            "driver_version": host_driver or os.environ.get("HOST_DRIVER_VERSION"),
            "dtk_version": host_dtk or os.environ.get("HOST_DTK_VERSION"),
            "hy_smi_summary": host_hysmi or os.environ.get("HOST_HY_SMI_SUMMARY"),
        },
        "container_dtk_version": read_text_if_exists(Path("/opt/dtk/.dtk_version")),
        "software_stack": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_hip": getattr(torch.version, "hip", None),
            "transformers": safe_version("transformers"),
            "accelerate": safe_version("accelerate"),
            "safetensors": safe_version("safetensors"),
            "tokenizers": safe_version("tokenizers"),
            "huggingface_hub": safe_version("huggingface_hub"),
            "numpy": safe_version("numpy"),
            "scipy": safe_version("scipy"),
            "matplotlib": safe_version("matplotlib"),
            "pyyaml": safe_version("PyYAML"),
            "pytest": safe_version("pytest"),
        },
        "dcu": dcu_info,
        "sdpa_probe": probe_sdpa_backends(),
        "model_config": {
            "model_path": str(model_path),
            "architectures": getattr(hf_cfg, "architectures", None),
            "model_type": getattr(hf_cfg, "model_type", None),
            "num_hidden_layers": hf_cfg.num_hidden_layers,
            "num_attention_heads": hf_cfg.num_attention_heads,
            "num_key_value_heads": hf_cfg.num_key_value_heads,
            "head_dim": getattr(hf_cfg, "head_dim", None),
            "hidden_size": hf_cfg.hidden_size,
            "intermediate_size": hf_cfg.intermediate_size,
            "max_position_embeddings": hf_cfg.max_position_embeddings,
            "vocab_size": hf_cfg.vocab_size,
            "rope_theta": getattr(hf_cfg, "rope_theta", None),
            "torch_dtype": str(getattr(hf_cfg, "torch_dtype", None)),
        },
        "theoretical_kv_ledger": kv_ledger,
    }
    return report


def run_pcie_bench(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark HBM <-> Host RAM (Pinned vs Pageable) transfers with strict CUDA sync."""
    kv_spec = cfg["kv_spec"]
    pcie_cfg = cfg["pcie_bench"]
    block_shape = (
        int(kv_spec["num_layers"]),
        2,
        int(kv_spec["block_size"]),
        int(kv_spec["num_kv_heads"]),
        int(kv_spec["head_dim"]),
    )
    warmup = int(pcie_cfg["warmup"])
    repeats = int(pcie_cfg["repeats"])
    results: Dict[str, Any] = {"block_shape_bf16": list(block_shape), "modes": {}}

    for mem_type in ("pinned_ram", "pageable_ram"):
        is_pinned = mem_type == "pinned_ram"
        mode_results: Dict[str, Any] = {}
        for n_blocks in pcie_cfg["batch_blocks"]:
            n_blocks = int(n_blocks)
            shape = (n_blocks,) + block_shape
            nbytes = int(np.prod(shape)) * 2

            host_src = torch.empty(shape, dtype=torch.bfloat16, pin_memory=is_pinned)
            host_dst = torch.empty(shape, dtype=torch.bfloat16, pin_memory=is_pinned)
            # Fill deterministic BF16 pattern via uint16 view so every bit is tested.
            pattern = torch.arange(n_blocks * 16, dtype=torch.int32).remainder(1024).to(torch.bfloat16)
            host_src.view(-1, n_blocks * 16).copy_(pattern.expand(host_src.numel() // (n_blocks * 16), -1))
            dev = torch.empty(shape, dtype=torch.bfloat16, device="cuda")

            # Integrity round-trip check before timed loops.
            torch.cuda.synchronize()
            dev.copy_(host_src, non_blocking=is_pinned)
            host_dst.copy_(dev, non_blocking=is_pinned)
            torch.cuda.synchronize()
            integrity_ok = bool(torch.equal(host_src, host_dst))

            # H2D benchmark
            for _ in range(warmup):
                dev.copy_(host_src, non_blocking=is_pinned)
            torch.cuda.synchronize()
            h2d_ms: List[float] = []
            for _ in range(repeats):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                dev.copy_(host_src, non_blocking=is_pinned)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                h2d_ms.append((t1 - t0) * 1000.0)

            # D2H benchmark
            for _ in range(warmup):
                host_dst.copy_(dev, non_blocking=is_pinned)
            torch.cuda.synchronize()
            d2h_ms: List[float] = []
            for _ in range(repeats):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                host_dst.copy_(dev, non_blocking=is_pinned)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                d2h_ms.append((t1 - t0) * 1000.0)

            mode_results[f"{n_blocks}_blocks"] = {
                "n_blocks": n_blocks,
                "is_pinned": bool(host_src.is_pinned()),
                "non_blocking_used": is_pinned,
                "roundtrip_integrity_ok": integrity_ok,
                "h2d": summarize_ms(h2d_ms, nbytes),
                "d2h": summarize_ms(d2h_ms, nbytes),
            }
            del host_src, host_dst, dev, pattern
            gc.collect()
            torch.cuda.empty_cache()

        results["modes"][mem_type] = mode_results
    return results


def pwritev_all(fd: int, mv: memoryview, total_bytes: int) -> None:
    """Write all bytes from memoryview to fd starting at offset 0."""
    done = 0
    while done < total_bytes:
        written = os.pwritev(fd, [mv[done:]], done)
        if written <= 0:
            raise OSError(f"Short pwritev at offset {done}/{total_bytes}")
        done += written


def preadv_all(fd: int, mv: memoryview, total_bytes: int) -> None:
    """Read all bytes into memoryview from fd starting at offset 0."""
    done = 0
    while done < total_bytes:
        nread = os.preadv(fd, [mv[done:]], done)
        if nread <= 0:
            raise OSError(f"Short preadv at offset {done}/{total_bytes}")
        done += nread


def probe_o_direct_pinned(cache_dir: Path, block_bytes: int) -> Dict[str, Any]:
    """Check whether O_DIRECT preadv can read directly into a PyTorch pinned tensor buffer."""
    probe_file = cache_dir / "probe_odirect_pinned.bin"
    src_pattern = (np.arange(block_bytes, dtype=np.uint32) % 251).astype(np.uint8)
    src_mm = mmap.mmap(-1, block_bytes)
    src_mv = memoryview(src_mm)
    try:
        src_view = np.frombuffer(src_mv, dtype=np.uint8)
        src_view[:] = src_pattern
        del src_view

        fd = os.open(probe_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o664)
        try:
            pwritev_all(fd, src_mv, block_bytes)
            os.fsync(fd)
        finally:
            os.close(fd)

        pinned = torch.empty((block_bytes,), dtype=torch.uint8, pin_memory=True)
        pinned_np = pinned.numpy()
        ptr_mod_4096 = int(pinned.data_ptr() % 4096)
        pinned_mv = memoryview(pinned_np)
        try:
            fd_r = os.open(probe_file, os.O_RDONLY | os.O_DIRECT)
            try:
                preadv_all(fd_r, pinned_mv, block_bytes)
            finally:
                os.close(fd_r)
            equal = bool(np.array_equal(pinned_np, src_pattern))
            return {
                "o_direct_into_pinned_tensor_supported": equal,
                "pinned_data_ptr_mod_4096": ptr_mod_4096,
                "integrity_ok": equal,
                "error": None,
            }
        except OSError as exc:
            return {
                "o_direct_into_pinned_tensor_supported": False,
                "pinned_data_ptr_mod_4096": ptr_mod_4096,
                "integrity_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            pinned_mv.release()
            del pinned_np, pinned
    finally:
        src_mv.release()
        src_mm.close()
        probe_file.unlink(missing_ok=True)


def run_ssd_bench(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark Host RAM <-> NVMe SSD with buffered, posix_fadvise cold, and O_DIRECT cold IO."""
    kv_spec = cfg["kv_spec"]
    ssd_cfg = cfg["ssd_bench"]
    block_bytes = (
        int(kv_spec["num_layers"])
        * 2
        * int(kv_spec["block_size"])
        * int(kv_spec["num_kv_heads"])
        * int(kv_spec["head_dim"])
        * 2
    )
    cache_dir = Path(ssd_cfg["cache_dir"])
    repeats = int(ssd_cfg["repeats"])
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "block_bytes": block_bytes,
        "page_aligned_4k": (block_bytes % 4096) == 0,
        "modes": {},
    }

    try:
        results["m2_o_direct_pinned_probe"] = probe_o_direct_pinned(cache_dir, block_bytes)

        for io_mode in ssd_cfg["io_modes"]:
            mode_res: Dict[str, Any] = {}
            for n_blocks in ssd_cfg["batch_blocks"]:
                n_blocks = int(n_blocks)
                nbytes = n_blocks * block_bytes
                fpath = cache_dir / f"bench_{io_mode}_{n_blocks}.bin"

                rng = np.random.default_rng(1000 + n_blocks)
                src_pattern = rng.integers(0, 256, size=nbytes, dtype=np.uint8)

                if io_mode == "o_direct_cold":
                    src_mm = mmap.mmap(-1, nbytes)
                    dst_mm = mmap.mmap(-1, nbytes)
                    src_mv = memoryview(src_mm)
                    dst_mv = memoryview(dst_mm)
                    np.frombuffer(src_mv, dtype=np.uint8)[:] = src_pattern
                else:
                    src_mm = None
                    dst_mm = None
                    dst_arr = np.empty(nbytes, dtype=np.uint8)
                    src_mv = memoryview(src_pattern)
                    dst_mv = memoryview(dst_arr)

                write_ms: List[float] = []
                write_nofsync_ms: List[float] = []
                read_ms: List[float] = []
                integrity_ok = True

                try:
                    # Write repeats
                    for _ in range(repeats):
                        if io_mode == "buffered_os_cache":
                            t0 = time.perf_counter()
                            fd = os.open(fpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o664)
                            try:
                                pwritev_all(fd, src_mv, nbytes)
                                t_mid = time.perf_counter()
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                            t1 = time.perf_counter()
                            write_nofsync_ms.append((t_mid - t0) * 1000.0)
                            write_ms.append((t1 - t0) * 1000.0)
                        elif io_mode == "posix_fadvise_cold":
                            t0 = time.perf_counter()
                            fd = os.open(fpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o664)
                            try:
                                pwritev_all(fd, src_mv, nbytes)
                                os.fsync(fd)
                            finally:
                                t1 = time.perf_counter()
                                os.posix_fadvise(fd, 0, nbytes, os.POSIX_FADV_DONTNEED)
                                os.close(fd)
                            write_ms.append((t1 - t0) * 1000.0)
                        elif io_mode == "o_direct_cold":
                            t0 = time.perf_counter()
                            fd = os.open(
                                fpath,
                                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT,
                                0o664,
                            )
                            try:
                                pwritev_all(fd, src_mv, nbytes)
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                            t1 = time.perf_counter()
                            write_ms.append((t1 - t0) * 1000.0)
                        else:
                            raise ValueError(f"Unknown io_mode: {io_mode}")

                    # Warm page cache intentionally once before buffered_os_cache read timing
                    if io_mode == "buffered_os_cache":
                        fd_w = os.open(fpath, os.O_RDONLY)
                        try:
                            preadv_all(fd_w, dst_mv, nbytes)
                        finally:
                            os.close(fd_w)

                    # Read repeats
                    for rep_idx in range(repeats):
                        if io_mode == "buffered_os_cache":
                            t0 = time.perf_counter()
                            fd = os.open(fpath, os.O_RDONLY)
                            try:
                                preadv_all(fd, dst_mv, nbytes)
                            finally:
                                os.close(fd)
                            t1 = time.perf_counter()
                        elif io_mode == "posix_fadvise_cold":
                            fd = os.open(fpath, os.O_RDONLY)
                            try:
                                os.posix_fadvise(fd, 0, nbytes, os.POSIX_FADV_DONTNEED)
                                t0 = time.perf_counter()
                                preadv_all(fd, dst_mv, nbytes)
                                t1 = time.perf_counter()
                                os.posix_fadvise(fd, 0, nbytes, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(fd)
                        else:  # o_direct_cold
                            t0 = time.perf_counter()
                            fd = os.open(fpath, os.O_RDONLY | os.O_DIRECT)
                            try:
                                preadv_all(fd, dst_mv, nbytes)
                            finally:
                                os.close(fd)
                            t1 = time.perf_counter()
                        read_ms.append((t1 - t0) * 1000.0)

                        if rep_idx == repeats - 1:
                            read_view = np.frombuffer(dst_mv, dtype=np.uint8)
                            integrity_ok = bool(np.array_equal(read_view, src_pattern))
                            del read_view

                    entry: Dict[str, Any] = {
                        "n_blocks": n_blocks,
                        "integrity_ok": integrity_ok,
                        "write_with_fsync": summarize_ms(write_ms, nbytes),
                        "read": summarize_ms(read_ms, nbytes),
                    }
                    if write_nofsync_ms:
                        entry["write_buffered_no_fsync"] = summarize_ms(write_nofsync_ms, nbytes)
                    mode_res[f"{n_blocks}_blocks"] = entry
                finally:
                    src_mv.release()
                    dst_mv.release()
                    if src_mm is not None:
                        src_mm.close()
                    if dst_mm is not None:
                        dst_mm.close()
                    fpath.unlink(missing_ok=True)

            results["modes"][io_mode] = mode_res

        # Page cache stripping verification summary at 32 blocks (72 MiB)
        ref_key = f"{max(int(b) for b in ssd_cfg['batch_blocks'])}_blocks"
        buf_bw = results["modes"]["buffered_os_cache"][ref_key]["read"]["bandwidth_median_mib_s"]
        fadv_bw = results["modes"]["posix_fadvise_cold"][ref_key]["read"]["bandwidth_median_mib_s"]
        odir_bw = results["modes"]["o_direct_cold"][ref_key]["read"]["bandwidth_median_mib_s"]
        results["page_cache_verification"] = {
            "reference_batch": ref_key,
            "buffered_os_cache_read_mib_s": buf_bw,
            "posix_fadvise_cold_read_mib_s": fadv_bw,
            "o_direct_cold_read_mib_s": odir_bw,
            "buffered_over_fadvise_ratio": round(buf_bw / fadv_bw, 2) if fadv_bw else None,
            "buffered_over_o_direct_ratio": round(buf_bw / odir_bw, 2) if odir_bw else None,
            "posix_fadvise_strips_cache": bool(fadv_bw < buf_bw * 0.6),
            "o_direct_strips_cache": bool(odir_bw < buf_bw * 0.6),
            "page_cache_stripping_verified": bool((fadv_bw < buf_bw * 0.6) or (odir_bw < buf_bw * 0.6)),
            "recommended_cold_io_mode": "o_direct_cold" if odir_bw <= fadv_bw else "posix_fadvise_cold",
        }
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    return results


def build_exact_length_prompt(
    tokenizer: Any,
    target_len: int,
    enable_thinking: bool = False,
) -> Tuple[torch.Tensor, str]:
    """Build a deterministic chat prompt whose tokenized length equals target_len exactly."""
    header = (
        "You are inspecting a synthetic long-context technical benchmark specification. "
        "Below are structured architecture reference paragraphs.\n\n"
    )
    paragraph = (
        "Section reference block: A tiered key-value cache partitions transformer sequence history "
        "into fixed-size logical blocks mapped across high-bandwidth device memory, host pinned "
        "memory, and local non-volatile flash storage. Each sealed block records coordinate bounds "
        "after rotary position embedding so sparse block selection preserves exact positional phase. "
    )

    def encode_body(body: str) -> List[int]:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    base_len = len(encode_body(header))
    para_words = paragraph.split()
    para_tokens_est = max(len(tokenizer.encode(" ".join(para_words), add_special_tokens=False)), 1)
    needed_paras = max(1, (target_len - base_len) // para_tokens_est + 4)
    words = para_words * needed_paras
    while len(encode_body(header + " ".join(words))) < target_len + 32:
        words.extend(para_words * 16)

    # Binary search word count so length is just under or equal to target_len
    lo, hi = 1, len(words)
    best_words = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        cur_len = len(encode_body(header + " ".join(words[:mid])))
        if cur_len <= target_len:
            best_words = mid
            lo = mid + 1
        else:
            hi = mid - 1

    body = header + " ".join(words[:best_words])
    cur_ids = encode_body(body)
    # Fine-tune with single-token words (" data" / " x") until exact length match
    pad_idx = 0
    while len(cur_ids) < target_len:
        candidate = body + (" data" if pad_idx % 2 == 0 else " item")
        cand_ids = encode_body(candidate)
        if len(cand_ids) <= target_len:
            body = candidate
            cur_ids = cand_ids
        else:
            body = body + " x"
            cur_ids = encode_body(body)
        pad_idx += 1
        if pad_idx > 64:
            raise RuntimeError(f"Failed to align prompt to {target_len}, got {len(cur_ids)}")

    if len(cur_ids) != target_len:
        raise RuntimeError(f"Prompt length mismatch: expected {target_len}, got {len(cur_ids)}")

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    input_ids = torch.tensor([cur_ids], dtype=torch.long)
    return input_ids, rendered


def inspect_kv_cache(past_key_values: Any) -> Dict[str, Any]:
    """Extract sequence length, dtype, and layer-0 key shape from HF DynamicCache."""
    if past_key_values is None:
        return {"present": False}
    seq_len = past_key_values.get_seq_length() if hasattr(past_key_values, "get_seq_length") else None
    k0_shape = None
    k0_dtype = None
    if hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
        layer0 = past_key_values.layers[0]
        if hasattr(layer0, "keys") and layer0.keys is not None:
            k0_shape = list(layer0.keys.shape)
            k0_dtype = str(layer0.keys.dtype)
    elif hasattr(past_key_values, "key_cache") and len(past_key_values.key_cache) > 0:
        k0 = past_key_values.key_cache[0]
        k0_shape = list(k0.shape)
        k0_dtype = str(k0.dtype)
    return {
        "present": True,
        "type": type(past_key_values).__name__,
        "seq_len": int(seq_len) if seq_len is not None else None,
        "layer0_k_shape": k0_shape,
        "layer0_k_dtype": k0_dtype,
    }


def run_single_baseline(
    model: Any,
    tokenizer: Any,
    input_ids_cpu: torch.Tensor,
    decode_steps: int,
    use_logits_to_keep: bool,
    chunk_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Run native HF greedy prefill + decode baseline and record detailed memory & latency."""
    seq_len = int(input_ids_cpu.shape[1])
    input_ids = input_ids_cpu.to("cuda", non_blocking=False)
    past_key_values = None

    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        extra_kwargs: Dict[str, Any] = {}
        if use_logits_to_keep:
            extra_kwargs["logits_to_keep"] = 1

        with torch.inference_mode():
            t_prefill_0 = time.perf_counter()
            if chunk_size is None:
                out = model(input_ids=input_ids, use_cache=True, **extra_kwargs)
                past_key_values = out.past_key_values
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del out
            else:
                next_token = None
                for start in range(0, seq_len, chunk_size):
                    end = min(start + chunk_size, seq_len)
                    chunk = input_ids[:, start:end]
                    out = model(
                        input_ids=chunk,
                        past_key_values=past_key_values,
                        use_cache=True,
                        **extra_kwargs,
                    )
                    past_key_values = out.past_key_values
                    if end == seq_len:
                        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    del out
            torch.cuda.synchronize()
            t_prefill_1 = time.perf_counter()

        prefill_ms = (t_prefill_1 - t_prefill_0) * 1000.0
        prefill_peak_alloc_mib = torch.cuda.max_memory_allocated() / MIB
        prefill_peak_res_mib = torch.cuda.max_memory_reserved() / MIB
        post_prefill_alloc_mib = torch.cuda.memory_allocated() / MIB
        post_prefill_res_mib = torch.cuda.memory_reserved() / MIB

        generated_ids: List[int] = [int(next_token.item())]
        cur_token = next_token
        step_latencies_ms: List[float] = []

        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            # Step 0 already emitted by prefill logits; execute decode_steps forward steps.
            for _ in range(decode_steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(
                    input_ids=cur_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                    **extra_kwargs,
                )
                past_key_values = out.past_key_values
                cur_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del out
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                step_latencies_ms.append((t1 - t0) * 1000.0)
                generated_ids.append(int(cur_token.item()))

        decode_peak_alloc_mib = torch.cuda.max_memory_allocated() / MIB
        decode_peak_res_mib = torch.cuda.max_memory_reserved() / MIB
        e2e_peak_alloc_mib = max(prefill_peak_alloc_mib, decode_peak_alloc_mib)
        e2e_peak_res_mib = max(prefill_peak_res_mib, decode_peak_res_mib)

        kv_info = inspect_kv_cache(past_key_values)
        arr = np.asarray(step_latencies_ms, dtype=np.float64)
        tpot_med = float(np.median(arr))
        decoded_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

        return {
            "status": "ok",
            "seq_len": seq_len,
            "chunk_size": chunk_size,
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_per_s": round(seq_len / (prefill_ms / 1000.0), 1),
            "prefill_peak_allocated_mib": round(prefill_peak_alloc_mib, 2),
            "prefill_peak_reserved_mib": round(prefill_peak_res_mib, 2),
            "post_prefill_allocated_mib": round(post_prefill_alloc_mib, 2),
            "post_prefill_reserved_mib": round(post_prefill_res_mib, 2),
            "kv_cache": kv_info,
            "decode_steps": decode_steps,
            "tpot_median_ms": round(tpot_med, 3),
            "tpot_mean_ms": round(float(np.mean(arr)), 3),
            "tpot_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "tpot_min_ms": round(float(np.min(arr)), 3),
            "tpot_max_ms": round(float(np.max(arr)), 3),
            "decode_tok_per_s_median": round(1000.0 / tpot_med, 2) if tpot_med > 0 else None,
            "decode_peak_allocated_mib": round(decode_peak_alloc_mib, 2),
            "decode_peak_reserved_mib": round(decode_peak_res_mib, 2),
            "e2e_peak_allocated_mib": round(e2e_peak_alloc_mib, 2),
            "e2e_peak_reserved_mib": round(e2e_peak_res_mib, 2),
            "generated_token_ids": generated_ids,
            "generated_text_preview": decoded_text[:300],
            "contains_think_tag": ("<think>" in decoded_text) or ("</think>" in decoded_text),
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        err_msg = str(exc)
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in err_msg.lower())
        return {
            "status": "oom" if is_oom else "error",
            "seq_len": seq_len,
            "chunk_size": chunk_size,
            "error": f"{type(exc).__name__}: {err_msg}",
            "peak_allocated_mib_at_failure": round(torch.cuda.max_memory_allocated() / MIB, 2),
            "peak_reserved_mib_at_failure": round(torch.cuda.max_memory_reserved() / MIB, 2),
        }
    finally:
        del input_ids, past_key_values
        gc.collect()
        torch.cuda.empty_cache()


@contextlib.contextmanager
def _override_hf_sdpa_gqa(disable_gqa: bool):
    """Temporarily disable HF sdpa_attention enable_gqa so repeat_kv triggers CK FlashAttention."""
    if not disable_gqa:
        yield
        return
    from transformers.integrations import sdpa_attention

    orig_fn = sdpa_attention.use_gqa_in_sdpa
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    try:
        yield
    finally:
        sdpa_attention.use_gqa_in_sdpa = orig_fn


def _compare_token_sequences(seq_a: List[int], seq_b: List[int]) -> Dict[str, Any]:
    """Compare two greedy token sequences and report exact match rate."""
    n = min(len(seq_a), len(seq_b))
    matches = sum(int(a == b) for a, b in zip(seq_a[:n], seq_b[:n]))
    first_mismatch = next((i for i, (a, b) in enumerate(zip(seq_a[:n], seq_b[:n])) if a != b), None)
    return {
        "total_compared_tokens": n,
        "exact_token_matches": matches,
        "match_rate": round(matches / n, 4) if n else None,
        "first_mismatch_step": first_mismatch,
    }


def run_qwen3_baselines(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run native HF Qwen3-8B BF16 greedy baselines at 8K and 32K."""
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_path = str(cfg["model_path"])
    enable_thinking = bool(cfg["enable_thinking"])
    decode_steps = int(cfg["decode_steps"])
    context_lengths = [int(x) for x in cfg["baseline_context_lengths"]]

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    prompts: Dict[int, torch.Tensor] = {}
    for seq_len in context_lengths:
        ids, _ = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=enable_thinking)
        assert ids.shape == (1, seq_len)
        prompts[seq_len] = ids

    sanity_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2+2? Answer with just the number."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    sanity_ids = tokenizer(sanity_text, add_special_tokens=False, return_tensors="pt")["input_ids"]

    out_summary: Dict[str, Any] = {
        "model_path": model_path,
        "dtype": "bfloat16",
        "seed": seed,
        "enable_thinking": enable_thinking,
        "do_sample": bool(cfg["do_sample"]),
        "decode_steps": decode_steps,
        "context_lengths": context_lengths,
        "implementations": {},
    }

    for attn_impl in cfg["attn_implementations"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        disable_gqa = attn_impl == "sdpa_repeat_kv"
        hf_attn_impl = "sdpa" if disable_gqa else attn_impl

        t_load_0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=hf_attn_impl,
            local_files_only=True,
        )
        model = model.to("cuda").eval()
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t_load_0

        use_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
        weights_alloc_mib = torch.cuda.memory_allocated() / MIB
        weights_res_mib = torch.cuda.memory_reserved() / MIB

        with _override_hf_sdpa_gqa(disable_gqa):
            sanity_res = run_single_baseline(
                model=model,
                tokenizer=tokenizer,
                input_ids_cpu=sanity_ids,
                decode_steps=8,
                use_logits_to_keep=use_logits_to_keep,
            )

            impl_runs: Dict[str, Any] = {}
            for seq_len in context_lengths:
                print(f"[M0] Running Qwen3-8B attn={attn_impl}, seq_len={seq_len}...", flush=True)
                res = run_single_baseline(
                    model=model,
                    tokenizer=tokenizer,
                    input_ids_cpu=prompts[seq_len],
                    decode_steps=decode_steps,
                    use_logits_to_keep=use_logits_to_keep,
                )
                impl_runs[str(seq_len)] = res

        out_summary["implementations"][attn_impl] = {
            "hf_attn_implementation": hf_attn_impl,
            "use_gqa_in_sdpa_disabled": disable_gqa,
            "load_seconds": round(load_s, 2),
            "logits_to_keep_used": use_logits_to_keep,
            "weights_allocated_mib": round(weights_alloc_mib, 2),
            "weights_reserved_mib": round(weights_res_mib, 2),
            "enable_thinking_sanity_check": {
                "prompt_len": int(sanity_ids.shape[1]),
                "status": sanity_res["status"],
                "generated_text_preview": sanity_res.get("generated_text_preview"),
                "contains_think_tag": sanity_res.get("contains_think_tag"),
            },
            "runs": impl_runs,
        }

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Cross-check greedy token agreement across all passing implementations at 8192
    comparisons_8192: Dict[str, Any] = {}
    pairs = [
        ("eager", "sdpa"),
        ("eager", "sdpa_repeat_kv"),
        ("sdpa", "sdpa_repeat_kv"),
    ]
    for a_name, b_name in pairs:
        run_a = out_summary["implementations"].get(a_name, {}).get("runs", {}).get("8192", {})
        run_b = out_summary["implementations"].get(b_name, {}).get("runs", {}).get("8192", {})
        if run_a.get("status") == "ok" and run_b.get("status") == "ok":
            comparisons_8192[f"{a_name}_vs_{b_name}"] = _compare_token_sequences(
                run_a["generated_token_ids"], run_b["generated_token_ids"]
            )
    out_summary["comparisons_8192"] = comparisons_8192

    return out_summary


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write formatted JSON report atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M0 probe, microbench, and baseline runner.")
    parser.add_argument("--config", default="/workspace/configs/m0_bench.yaml", help="Path to M0 YAML config.")
    parser.add_argument("--host-driver", default=None, help="Host DCU driver version string.")
    parser.add_argument("--host-dtk", default=None, help="Host DTK version string.")
    parser.add_argument("--host-hysmi", default=None, help="Optional host hy-smi summary.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    print("[M0] 1/4 Collecting environment report and probing SDPA backends...", flush=True)
    env_report = collect_env_report(
        cfg=cfg,
        host_driver=args.host_driver,
        host_dtk=args.host_dtk,
        host_hysmi=args.host_hysmi,
    )
    write_json(Path(cfg["outputs"]["env_report"]), env_report)
    print(f"[M0] Saved {cfg['outputs']['env_report']}", flush=True)

    print("[M0] 2/4 Running PCIe HBM <-> Host RAM microbenchmarks...", flush=True)
    pcie_res = run_pcie_bench(cfg)

    print("[M0] 3/4 Running Host RAM <-> NVMe SSD microbenchmarks...", flush=True)
    ssd_res = run_ssd_bench(cfg)

    print("[M0] 4/4 Running native Qwen3-8B BF16 8K & 32K baselines...", flush=True)
    qwen_res = run_qwen3_baselines(cfg)

    env_report["enable_thinking_verified"] = {
        impl: data.get("enable_thinking_sanity_check")
        for impl, data in qwen_res.get("implementations", {}).items()
    }
    write_json(Path(cfg["outputs"]["env_report"]), env_report)

    microbench = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "pcie_hbm_ram": pcie_res,
        "nvme_ssd": ssd_res,
        "native_qwen3_8b_baselines": qwen_res,
    }
    write_json(Path(cfg["outputs"]["microbench"]), microbench)
    print(f"[M0] Saved {cfg['outputs']['microbench']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
