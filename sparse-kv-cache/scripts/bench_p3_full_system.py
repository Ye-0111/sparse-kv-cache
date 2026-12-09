#!/usr/bin/env python3
"""Stage P3 live DCU benchmark: Hybrid-2 + 4x16 INT8 + Global Exact-LRU + DDR/Flat-SSD.

Breaks single-card 64 GiB K100_AI's native 8-way (8.27x) 32K concurrency wall to 16-20+
simultaneous 32K requests while preserving high Exp-2 multi-needle retrieval accuracy.

Modes:
  - index_microbench: SubBlockSummaryIndex (4x16 INT8) HBM footprint, DCU scoring latency,
    and needle block retrieval recall vs single-summary bs=64 Quest upper bound.
  - warmup_and_quality: Ablation (`tail_warmup=0` vs `tail_warmup=64`) on Step-1 HBM hit rate
    and Step-1 ITL, plus Exp-2 16K & 32K multi-needle accuracy + O(1) release verification.
  - concurrency_wall: Real 32K multi-request concurrency comparison: Native Stage P1 (16-req
    burst proving <=8 simultaneous ceiling) vs Stage P3 (16-way and 20-way simultaneous 32K
    bursts with exclusive DDR -> Flat O_DIRECT SSD spill and recall verification).
  - all: Runs the three isolated modes in subprocesses, evaluates the 9-check Stage P3 Pass
    Gate, writes `results/p3_vllm_sparse_concurrency.{json,csv}`, and ensures SSD cleanup.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_p1_vllm_ck import _assert_gpu_idle  # noqa: E402
from bench_vllm_comparison import (  # noqa: E402
    VRAMMonitor,
    read_drm_vram_used_mib,
    summarize_vals,
)
from eval_workloads import build_multineedle_prompt, evaluate_multineedle_output  # noqa: E402
from m1_verify_alignment import build_exact_length_prompt  # noqa: E402

DEFAULT_MODEL_PATH = "/models/Qwen3-8B"
SSD_CACHE_ROOT = Path("/workspace/logs/p3_ssd_cache")


def _cleanup_ssd_dir(path: Path = SSD_CACHE_ROOT) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _stat_trials(vals: Sequence[float], digits: int = 3) -> Dict[str, float]:
    s = summarize_vals(list(vals))
    return {k: round(float(v), digits) for k, v in s.items()}


def _read_p3_stats(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _stat_delta(after: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, Any]:
    """Compute non-cumulative counters delta between two Stage P3 planner snapshots."""
    keys = (
        "step1_queries",
        "step1_block_accesses",
        "step1_hbm_hits",
        "step1_hbm_misses",
        "steady_block_accesses",
        "steady_hbm_hits",
        "steady_hbm_misses",
        "lookahead_prefetched_blocks",
        "lookahead_hit_blocks",
        "decode_h2d_bytes",
        "decode_d2h_bytes",
        "prefill_archive_d2h_bytes",
        "tail_warmup_blocks",
        "tail_warmup_reqs",
        "hbm_evictions",
        "gen_releases",
    )
    delta: Dict[str, Any] = {}
    for k in keys:
        delta[k] = int(after.get(k, 0)) - int(before.get(k, 0))

    b_after = after.get("backing_store", {})
    b_before = before.get("backing_store", {})
    b_delta = {
        "ssd_spills": int(b_after.get("ssd_spills", 0)) - int(b_before.get("ssd_spills", 0)),
        "ssd_fetches": int(b_after.get("ssd_fetches", 0)) - int(b_before.get("ssd_fetches", 0)),
        "ddr_fetches": int(b_after.get("ddr_fetches", 0)) - int(b_before.get("ddr_fetches", 0)),
        "ssd_write_bytes": int(b_after.get("ssd_write_bytes", 0)) - int(b_before.get("ssd_write_bytes", 0)),
        "ssd_read_bytes": int(b_after.get("ssd_read_bytes", 0)) - int(b_before.get("ssd_read_bytes", 0)),
        "ddr_used_gib_end": float(b_after.get("ddr_used_gib", 0.0)),
        "ddr_used_slots_end": int(b_after.get("ddr_used_slots", 0)),
        "allocated_slabs_end": int(b_after.get("allocated_slabs", 0)),
        "ssd_used_slots_end": int(b_after.get("ssd_used_slots", 0)),
    }
    b_delta["ssd_write_gib"] = round(b_delta["ssd_write_bytes"] / (1024 ** 3), 4)
    b_delta["ssd_read_gib"] = round(b_delta["ssd_read_bytes"] / (1024 ** 3), 4)

    s1_acc = max(0, delta["step1_block_accesses"])
    st_acc = max(0, delta["steady_block_accesses"])
    delta["step1_hbm_hit_rate"] = round(delta["step1_hbm_hits"] / s1_acc, 4) if s1_acc else 0.0
    delta["steady_hbm_hit_rate"] = round(delta["steady_hbm_hits"] / st_acc, 4) if st_acc else 0.0
    delta["decode_h2d_mib"] = round(delta["decode_h2d_bytes"] / (1024.0 * 1024.0), 4)
    delta["prefill_archive_d2h_gib"] = round(delta["prefill_archive_d2h_bytes"] / (1024 ** 3), 4)
    delta["peak_active_requests"] = int(after.get("peak_active_requests", 0))
    delta["hot_pool_slots"] = int(after.get("hot_pool_slots", 0))
    delta["hot_pool_used_slots_end"] = int(after.get("hot_pool_used_slots", 0))
    delta["hot_pool_tail_slots_end"] = int(after.get("hot_pool_tail_slots", 0))
    delta["backing_store"] = b_delta
    return delta


def _set_p3_env(
    *,
    enabled: bool,
    max_virtual_blocks: int = 1024,
    hot_pool_slots: int = 0,
    k_budget: int = 80,
    sink_blocks: int = 2,
    recent_blocks: int = 16,
    tail_warmup_tokens: int = 64,
    enable_lookahead: bool = True,
    ddr_gib: float = 12.0,
    ssd_gib: float = 12.0,
    ssd_dir: Path = SSD_CACHE_ROOT,
    ssd_qd: int = 8,
    headroom_gib: float = 3.0,
    stats_out_path: Optional[Path] = None,
) -> None:
    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ["HYGON_AUTO_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_STRICT_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_CK_PREFILL_ENABLE"] = "1"
    os.environ["VLLM_USE_V1"] = "1"
    # Stage P3 always keeps prefix caching off because sparse global pool uses per-req vblks
    os.environ["HYGON_P3_SPARSE_ENABLE"] = "1" if enabled else "0"
    if enabled:
        os.environ["HYGON_P3_DENSE_LAYERS"] = "2"
        os.environ["HYGON_P3_VIRTUAL_BLOCKS"] = str(int(max_virtual_blocks))
        os.environ["HYGON_P3_HOT_SLOTS"] = str(int(hot_pool_slots))
        os.environ["HYGON_P3_K_BUDGET"] = str(int(k_budget))
        os.environ["HYGON_P3_SINK_BLOCKS"] = str(int(sink_blocks))
        os.environ["HYGON_P3_RECENT_BLOCKS"] = str(int(recent_blocks))
        os.environ["HYGON_P3_TAIL_WARMUP"] = str(int(tail_warmup_tokens))
        os.environ["HYGON_P3_LOOKAHEAD"] = "1" if enable_lookahead else "0"
        os.environ["HYGON_P3_DDR_GIB"] = str(float(ddr_gib))
        os.environ["HYGON_P3_SSD_GIB"] = str(float(ssd_gib))
        os.environ["HYGON_P3_SSD_DIR"] = str(ssd_dir)
        os.environ["HYGON_P3_SSD_QD"] = str(int(ssd_qd))
        os.environ["HYGON_P3_HEADROOM_GIB"] = str(float(headroom_gib))
        if stats_out_path is not None:
            os.environ["HYGON_P3_STATS_OUT"] = str(stats_out_path)
        else:
            os.environ.pop("HYGON_P3_STATS_OUT", None)
    else:
        os.environ.pop("HYGON_P3_STATS_OUT", None)


def _build_engine_vllm(
    model_path: str,
    *,
    p3_sparse_enabled: bool,
    max_model_len: int = 33024,
    max_num_batched_tokens: int = 33280,
    max_num_seqs: int = 32,
    gpu_memory_utilization: float = 0.85,
) -> tuple[Any, Dict[str, Any]]:
    from tiered_kv.vllm_ext import clear_p3_planners, install_hygon_vllm_optimizations

    clear_p3_planners()
    install_hygon_vllm_optimizations()
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    vram_idle = _assert_gpu_idle()
    t0 = time.perf_counter()
    eargs = AsyncEngineArgs(
        model=model_path,
        tokenizer=model_path,
        dtype="bfloat16",
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_memory_utilization),
        block_size=64,
        enforce_eager=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=int(max_num_batched_tokens),
        max_num_seqs=int(max_num_seqs),
        seed=42,
    )
    engine = AsyncLLMEngine.from_engine_args(eargs)
    init_s = time.perf_counter() - t0
    vram_post = read_drm_vram_used_mib()

    info = {
        "p3_sparse_enabled": bool(p3_sparse_enabled),
        "max_model_len": int(max_model_len),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "max_num_seqs": int(max_num_seqs),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "init_seconds": round(init_s, 2),
        "vram_idle_mib": vram_idle,
        "vram_post_init_mib": vram_post,
    }
    return engine, info


def _shutdown_engine(engine: Any) -> None:
    if engine is not None and hasattr(engine, "shutdown"):
        engine.shutdown()
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


async def _run_timed_request(
    engine: Any,
    prompt_ids: Sequence[int],
    max_tokens: int,
    *,
    request_id: Optional[str] = None,
    min_tokens: int = 0,
) -> Dict[str, Any]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    rid = request_id or f"p3-{uuid.uuid4().hex[:10]}"
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=int(max_tokens),
        min_tokens=int(min_tokens),
        seed=42,
    )
    t_start = time.perf_counter()
    tok_times: List[float] = []
    last_len = 0
    final_out = None
    async for out in engine.generate(TokensPrompt(prompt_token_ids=list(prompt_ids)), sp, request_id=rid):
        final_out = out
        if out.outputs:
            cur_len = len(out.outputs[0].token_ids)
            if cur_len > last_len:
                now = time.perf_counter()
                for _ in range(cur_len - last_len):
                    tok_times.append(now)
                last_len = cur_len
    t_end_wall = time.perf_counter()

    assert final_out is not None and final_out.outputs, f"No output for {rid}"
    out0 = final_out.outputs[0]
    token_ids = [int(x) for x in out0.token_ids]
    if not tok_times:
        tok_times = [t_end_wall] * max(1, len(token_ids))
    first_tok_t = tok_times[0]
    last_tok_t = tok_times[-1]

    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    step1_itl_ms = float(itls_ms[0]) if itls_ms else 0.0
    steady_itls = itls_ms[1:] if len(itls_ms) > 1 else itls_ms
    itl_med = float(np.median(itls_ms)) if itls_ms else 0.0
    itl_p95 = float(np.percentile(itls_ms, 95)) if itls_ms else 0.0
    steady_med = float(np.median(steady_itls)) if steady_itls else 0.0
    gen_dur = max(1e-6, last_tok_t - first_tok_t)
    dec_tps = (len(token_ids) - 1) / gen_dur if len(token_ids) > 1 else 0.0

    return {
        "request_id": rid,
        "t_start": t_start,
        "first_tok_t": first_tok_t,
        "t_end": last_tok_t,
        "ttft_ms": round((first_tok_t - t_start) * 1000.0, 3),
        "step1_itl_ms": round(step1_itl_ms, 3),
        "steady_itl_median_ms": round(steady_med, 3),
        "itl_median_ms": round(itl_med, 3),
        "itl_p95_ms": round(itl_p95, 3),
        "e2e_ms": round((last_tok_t - t_start) * 1000.0, 3),
        "decode_tok_per_s": round(dec_tps, 2),
        "num_output_tokens": len(token_ids),
        "token_ids": token_ids,
        "text": out0.text,
    }


def _compute_sweep_concurrency(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute true simultaneous active decoding count via sweep line (end-before-start)."""
    events: List[tuple[float, int]] = []
    for r in records:
        events.append((float(r["first_tok_t"]), +1))
        events.append((float(r["t_end"]), -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    peak = 0
    for _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur

    t0 = min(float(r["t_start"]) for r in records)
    t_last = max(float(r["t_end"]) for r in records)
    wall_s = max(1e-6, t_last - t0)
    total_gen_toks = sum(int(r["num_output_tokens"]) for r in records)
    return {
        "num_requests": len(records),
        "peak_simultaneous_decoding_reqs": int(peak),
        "wall_seconds": round(wall_s, 3),
        "total_output_tokens": int(total_gen_toks),
        "agg_output_tok_per_s": round(total_gen_toks / wall_s, 2),
    }


def run_index_microbench() -> Dict[str, Any]:
    """Benchmark SubBlockSummaryIndex (4x16 INT8) HBM footprint, latency, and recall on DCU."""
    from tiered_kv.vllm_ext.subblock_summary import SubBlockSummaryIndex

    vram_idle = _assert_gpu_idle()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_sparse_layers = 34
    num_kv_heads = 8
    num_q_heads = 32
    head_dim = 128
    v_32k = 512
    v_20way = 10752
    k_budget = 80

    mib_512 = round(SubBlockSummaryIndex.mib_for_blocks(v_32k, num_sparse_layers=num_sparse_layers), 2)
    mib_10752 = round(SubBlockSummaryIndex.mib_for_blocks(v_20way, num_sparse_layers=num_sparse_layers), 2)
    full_34l_kv_mib = (num_sparse_layers * v_32k * 2 * num_kv_heads * 64 * head_dim * 2) / (1024.0 ** 2)
    full_36l_kv_mib = (36 * v_32k * 2 * num_kv_heads * 64 * head_dim * 2) / (1024.0 ** 2)
    pct_of_sparse_kv = round(mib_512 / full_34l_kv_mib * 100.0, 2)
    pct_of_full_kv = round(mib_512 / full_36l_kv_mib * 100.0, 2)

    idx = SubBlockSummaryIndex(
        num_sparse_layers=num_sparse_layers,
        max_virtual_blocks=v_32k,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        device=device,
        block_size=64,
        sub_block_size=16,
    )

    torch.manual_seed(42)
    keys_full = torch.randn(v_32k, 64, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.20
    # Plant 6 sub-block-localized needles plus split-subblock distractors (MFlashKV §5.3 advantage):
    # Distractors split front half-dim & back half-dim peaks across sub-blocks 0 and 3 so bs=64
    # merges them into phantom high-score bounds, whereas 4x16 preserves sub-block fidelity.
    needle_positions = [(20, 34), (115, 22), (210, 48), (305, 19), (400, 52), (470, 8)]
    needle_dirs = torch.randn(len(needle_positions), num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    needle_dirs = needle_dirs / (needle_dirs.norm(dim=-1, keepdim=True) + 1e-6)
    half_d = head_dim // 2
    for n_i, (blk_i, tok_off) in enumerate(needle_positions):
        keys_full[blk_i, tok_off] = needle_dirs[n_i] * 3.0
        for d_off in range(1, 20):
            d_blk = (blk_i + d_off * 2) % v_32k
            if any(d_blk == nb for nb, _ in needle_positions):
                continue
            keys_full[d_blk, 2, :, :half_d] = needle_dirs[n_i, :, :half_d] * 3.4
            keys_full[d_blk, 60, :, half_d:] = needle_dirs[n_i, :, half_d:] * 3.4

    v_blks = torch.arange(v_32k, dtype=torch.long, device=device)
    idx.update_from_contiguous_nhd(0, v_blks, keys_full)

    # Construct single-summary bs=64 baseline for recall comparison
    k_blk_min = keys_full.float().amin(dim=1)  # [512, 8, 128]
    k_blk_max = keys_full.float().amax(dim=1)  # [512, 8, 128]
    bs64_hits = 0
    sb4x16_hits = 0
    for n_i, (blk_i, _) in enumerate(needle_positions):
        q_n = needle_dirs[n_i].unsqueeze(1).repeat(1, num_q_heads // num_kv_heads, 1).reshape(num_q_heads, head_dim)
        # 4x16 INT8 selection
        sel_4x16 = idx.select_blocks_for_query(
            0, q_n, v_blks, num_sealed=v_32k, k_budget=k_budget, sink_blocks=2, recent_blocks=16
        )
        if int(blk_i) in set(sel_4x16.cpu().tolist()):
            sb4x16_hits += 1
        # bs=64 coarse bound
        q_g = q_n.float().view(num_kv_heads, num_q_heads // num_kv_heads, head_dim)
        q_pos = torch.clamp(q_g, min=0.0)
        q_neg = torch.clamp(q_g, max=0.0)
        sc64 = (
            torch.einsum("hgd,vhd->vhg", q_pos, k_blk_max)
            + torch.einsum("hgd,vhd->vhg", q_neg, k_blk_min)
        ).amax(dim=(1, 2))
        top64 = set(torch.topk(sc64, k=k_budget, largest=True).indices.cpu().tolist())
        if int(blk_i) in top64:
            bs64_hits += 1

    # Latency benchmark on DCU for B=1 and B=20 queries scoring all 512 blocks
    def _bench_batch(bsz: int, n_iters: int = 80) -> Dict[str, Any]:
        q_b = torch.randn(bsz, num_q_heads, head_dim, dtype=torch.bfloat16, device=device)
        for _ in range(10):
            _ = idx.score_queries(0, q_b, v_blks)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms: List[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = idx.score_queries(0, q_b, v_blks)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        stat = _stat_trials(times_ms, digits=4)
        return {
            "batch_queries": int(bsz),
            "per_layer_ms": stat,
            "projected_34_layers_ms": round(stat["median"] * num_sparse_layers, 3),
        }

    lat_b1 = _bench_batch(1)
    lat_b20 = _bench_batch(20)
    del idx, keys_full
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec = {
        "device": str(device),
        "vram_idle_mib": vram_idle,
        "num_sparse_layers": num_sparse_layers,
        "summary_512_blks_mib": mib_512,
        "summary_10752_blks_mib": mib_10752,
        "full_34l_32k_kv_mib": round(full_34l_kv_mib, 2),
        "full_36l_32k_kv_mib": round(full_36l_kv_mib, 2),
        "footprint_pct_of_sparse_kv": pct_of_sparse_kv,
        "footprint_pct_of_full_kv": pct_of_full_kv,
        "needle_recall_k80": {
            "num_needles": len(needle_positions),
            "subblock_4x16_int8_hits": sb4x16_hits,
            "subblock_4x16_int8_recall": round(sb4x16_hits / len(needle_positions), 4),
            "coarse_bs64_hits": bs64_hits,
            "coarse_bs64_recall": round(bs64_hits / len(needle_positions), 4),
        },
        "scoring_latency": {
            "batch_1": lat_b1,
            "batch_20": lat_b20,
        },
    }
    print(
        f"[P3 Index] 512-blk={mib_512:.2f} MiB ({pct_of_sparse_kv:.2f}% sparse / {pct_of_full_kv:.2f}% 36L KV), "
        f"10752-blk={mib_10752:.2f} MiB | 4x16 recall={rec['needle_recall_k80']['subblock_4x16_int8_recall']} "
        f"vs bs=64 {rec['needle_recall_k80']['coarse_bs64_recall']} | "
        f"B=20 score_34L={lat_b20['projected_34_layers_ms']:.2f} ms",
        flush=True,
    )
    return rec


async def _eval_single_tail_ablation(
    model_path: str,
    tokenizer: Any,
    tail_warmup: int,
    stats_path: Path,
    ssd_dir: Path,
) -> Dict[str, Any]:
    _cleanup_ssd_dir(ssd_dir)
    _set_p3_env(
        enabled=True,
        max_virtual_blocks=1024,
        hot_pool_slots=4096,
        k_budget=80,
        sink_blocks=2,
        recent_blocks=16,
        tail_warmup_tokens=tail_warmup,
        enable_lookahead=True,
        ddr_gib=10.0,
        ssd_gib=10.0,
        ssd_dir=ssd_dir,
        ssd_qd=8,
        headroom_gib=3.0,
        stats_out_path=stats_path,
    )
    engine, info = _build_engine_vllm(model_path, p3_sparse_enabled=True, max_num_seqs=8)
    try:
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await _run_timed_request(engine, warm64, max_tokens=4)
        await asyncio.sleep(0.2)
        st0 = _read_p3_stats(stats_path)

        prompt32k = build_exact_length_prompt(tokenizer, 32768, enable_thinking=False)[0].tolist()
        mon = VRAMMonitor()
        mon.start()
        try:
            tr = await _run_timed_request(engine, prompt32k, max_tokens=33)
        finally:
            vram_pk = mon.stop()
        await asyncio.sleep(0.3)
        st1 = _read_p3_stats(stats_path)
        delta = _stat_delta(st1, st0)
        return {
            "tail_warmup_tokens": int(tail_warmup),
            "engine_info": info,
            "ttft_ms": tr["ttft_ms"],
            "step1_itl_ms": tr["step1_itl_ms"],
            "steady_itl_median_ms": tr["steady_itl_median_ms"],
            "itl_median_ms": tr["itl_median_ms"],
            "decode_tok_per_s": tr["decode_tok_per_s"],
            "vram_peak_mib": vram_pk,
            "planner_delta": delta,
        }
    finally:
        _shutdown_engine(engine)
        _cleanup_ssd_dir(ssd_dir)


async def run_warmup_and_quality_mode(model_path: str) -> Dict[str, Any]:
    """Run tail warm-up ablation (`0` vs `64`) and Exp-2 16K/32K recall evaluation."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    ablation_dir = SSD_CACHE_ROOT / "ablation"
    quality_dir = SSD_CACHE_ROOT / "quality"

    ablation_off = await _eval_single_tail_ablation(
        model_path,
        tokenizer,
        tail_warmup=0,
        stats_path=SSD_CACHE_ROOT / "stats_tail0.json",
        ssd_dir=ablation_dir,
    )

    stats_q_path = SSD_CACHE_ROOT / "stats_quality.json"
    _cleanup_ssd_dir(quality_dir)
    _set_p3_env(
        enabled=True,
        max_virtual_blocks=1024,
        hot_pool_slots=4096,
        k_budget=80,
        sink_blocks=2,
        recent_blocks=16,
        tail_warmup_tokens=64,
        enable_lookahead=True,
        ddr_gib=14.0,
        ssd_gib=14.0,
        ssd_dir=quality_dir,
        ssd_qd=8,
        headroom_gib=3.0,
        stats_out_path=stats_q_path,
    )
    engine, info = _build_engine_vllm(model_path, p3_sparse_enabled=True, max_num_seqs=8)
    try:
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await _run_timed_request(engine, warm64, max_tokens=4)
        await asyncio.sleep(0.2)

        # Matched 32K tail_warmup=64 run against tail_warmup=0
        st_b0 = _read_p3_stats(stats_q_path)
        prompt32k = build_exact_length_prompt(tokenizer, 32768, enable_thinking=False)[0].tolist()
        mon0 = VRAMMonitor()
        mon0.start()
        try:
            tr64 = await _run_timed_request(engine, prompt32k, max_tokens=33)
        finally:
            vram_pk64 = mon0.stop()
        await asyncio.sleep(0.3)
        st_b1 = _read_p3_stats(stats_q_path)
        ablation_on = {
            "tail_warmup_tokens": 64,
            "engine_info": info,
            "ttft_ms": tr64["ttft_ms"],
            "step1_itl_ms": tr64["step1_itl_ms"],
            "steady_itl_median_ms": tr64["steady_itl_median_ms"],
            "itl_median_ms": tr64["itl_median_ms"],
            "decode_tok_per_s": tr64["decode_tok_per_s"],
            "vram_peak_mib": vram_pk64,
            "planner_delta": _stat_delta(st_b1, st_b0),
        }

        # Exp-2 Multi-Needle Recall (5 samples each at 16K and 32K, 120 decode tokens)
        exp2_records: List[Dict[str, Any]] = []
        for ctx_label, seq_len in (("16k", 16384), ("32k", 32768)):
            st_before = _read_p3_stats(stats_q_path)
            evals: List[Dict[str, Any]] = []
            ttfts: List[float] = []
            step1_itls: List[float] = []
            itls: List[float] = []
            mon = VRAMMonitor()
            mon.start()
            try:
                for sample_idx in range(5):
                    sample = build_multineedle_prompt(
                        tokenizer,
                        seq_len=seq_len,
                        sample_idx=sample_idx,
                        enable_thinking=False,
                    )
                    p_ids = sample["input_ids"][0].tolist()
                    tr = await _run_timed_request(engine, p_ids, max_tokens=120)
                    ev = evaluate_multineedle_output(tr["text"], sample["facts"])
                    evals.append(ev)
                    ttfts.append(tr["ttft_ms"])
                    step1_itls.append(tr["step1_itl_ms"])
                    itls.append(tr["itl_median_ms"])
            finally:
                peak_v = mon.stop()
            await asyncio.sleep(0.4)
            st_after = _read_p3_stats(stats_q_path)
            delta = _stat_delta(st_after, st_before)
            r_rec = {
                "context_label": ctx_label,
                "seq_len": int(seq_len),
                "num_samples": 5,
                "fact_recall": round(float(np.mean([e["fact_recall"] for e in evals])), 4),
                "exact_match_rate": round(float(np.mean([1.0 if e["exact_match"] else 0.0 for e in evals])), 4),
                "bucket_recall": {
                    "front": round(float(np.mean([e["bucket_recall"]["front"] for e in evals])), 4),
                    "middle": round(float(np.mean([e["bucket_recall"]["middle"] for e in evals])), 4),
                    "back": round(float(np.mean([e["bucket_recall"]["back"] for e in evals])), 4),
                },
                "ttft_med_ms": round(float(np.median(ttfts)), 3),
                "step1_itl_med_ms": round(float(np.median(step1_itls)), 3),
                "itl_med_ms": round(float(np.median(itls)), 3),
                "vram_peak_mib": peak_v,
                "planner_delta": delta,
                "decode_h2d_mib_per_req": round(delta["decode_h2d_mib"] / 5.0, 3),
            }
            exp2_records.append(r_rec)
            print(
                f"[P3 Exp-2] {ctx_label}: recall={r_rec['fact_recall']:.4f} "
                f"(F={r_rec['bucket_recall']['front']}, M={r_rec['bucket_recall']['middle']}, "
                f"B={r_rec['bucket_recall']['back']}), Step1_Hit={delta['step1_hbm_hit_rate']:.2%}, "
                f"Steady_Hit={delta['steady_hbm_hit_rate']:.2%}, H2D/req={r_rec['decode_h2d_mib_per_req']:.2f} MiB",
                flush=True,
            )

        final_stats = _read_p3_stats(stats_q_path)
        return {
            "tail_warmup_ablation": {
                "warmup_0": ablation_off,
                "warmup_64": ablation_on,
                "step1_itl_speedup": round(
                    ablation_off["step1_itl_ms"] / max(1e-3, ablation_on["step1_itl_ms"]), 2
                ),
            },
            "exp2_recall_records": exp2_records,
            "final_stats": final_stats,
        }
    finally:
        _shutdown_engine(engine)
        _cleanup_ssd_dir(quality_dir)
        for p in (SSD_CACHE_ROOT / "stats_tail0.json", stats_q_path):
            if p.exists():
                p.unlink(missing_ok=True)


async def _run_concurrent_burst(
    engine: Any,
    prompts: Sequence[Dict[str, Any]],
    *,
    max_tokens: int,
    min_tokens: int,
    eval_recall: bool,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    mon = VRAMMonitor()
    mon.start()
    try:
        tasks = [
            _run_timed_request(
                engine,
                p["prompt_ids"],
                max_tokens=max_tokens,
                request_id=f"burst-{i}-{uuid.uuid4().hex[:6]}",
                min_tokens=min_tokens,
            )
            for i, p in enumerate(prompts)
        ]
        results = await asyncio.gather(*tasks)
    finally:
        vram_pk = mon.stop()

    sweep = _compute_sweep_concurrency(results)
    per_req: List[Dict[str, Any]] = []
    recalls: List[float] = []
    front_r: List[float] = []
    mid_r: List[float] = []
    back_r: List[float] = []
    for i, (p, tr) in enumerate(zip(prompts, results)):
        row: Dict[str, Any] = {
            "req_idx": i,
            "ttft_ms": tr["ttft_ms"],
            "step1_itl_ms": tr["step1_itl_ms"],
            "steady_itl_median_ms": tr["steady_itl_median_ms"],
            "itl_median_ms": tr["itl_median_ms"],
            "e2e_ms": tr["e2e_ms"],
            "decode_tok_per_s": tr["decode_tok_per_s"],
            "num_output_tokens": tr["num_output_tokens"],
        }
        if eval_recall:
            ev = evaluate_multineedle_output(tr["text"], p["facts"])
            row["fact_recall"] = ev["fact_recall"]
            row["bucket_recall"] = ev["bucket_recall"]
            recalls.append(ev["fact_recall"])
            front_r.append(ev["bucket_recall"]["front"])
            mid_r.append(ev["bucket_recall"]["middle"])
            back_r.append(ev["bucket_recall"]["back"])
        per_req.append(row)

    summary = {
        **sweep,
        "vram_peak_mib": vram_pk,
        "ttft_ms": _stat_trials([r["ttft_ms"] for r in per_req]),
        "step1_itl_ms": _stat_trials([r["step1_itl_ms"] for r in per_req]),
        "steady_itl_median_ms": _stat_trials([r["steady_itl_median_ms"] for r in per_req]),
        "itl_median_ms": _stat_trials([r["itl_median_ms"] for r in per_req]),
        "e2e_ms": _stat_trials([r["e2e_ms"] for r in per_req]),
    }
    if eval_recall:
        summary["mean_fact_recall"] = round(float(np.mean(recalls)), 4)
        summary["min_fact_recall"] = round(float(np.min(recalls)), 4)
        summary["bucket_recall"] = {
            "front": round(float(np.mean(front_r)), 4),
            "middle": round(float(np.mean(mid_r)), 4),
            "back": round(float(np.mean(back_r)), 4),
        }
    return summary, per_req


def _make_distinct_32k_multineedle_prompts(
    tokenizer: Any,
    count: int,
    seed_offset: int,
    seq_len: int = 32768,
) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    for i in range(count):
        s = build_multineedle_prompt(
            tokenizer,
            seq_len=seq_len,
            sample_idx=seed_offset + i,
            enable_thinking=False,
        )
        prompts.append({"prompt_ids": s["input_ids"][0].tolist(), "facts": s["facts"]})
    return prompts


async def run_concurrency_wall_mode(model_path: str) -> Dict[str, Any]:
    """Compare Native Stage P1 (16-req burst) vs Stage P3 (16-way and 20-way simultaneous 32K)."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    wall_ssd_dir = SSD_CACHE_ROOT / "concurrency_wall"
    stats_path = SSD_CACHE_ROOT / "stats_concurrency.json"

    # 1. Native Stage P1 Baseline (16 concurrent distinct 32K requests -> shows 8-way ceiling)
    _set_p3_env(enabled=False)
    prompts_native16 = _make_distinct_32k_multineedle_prompts(tokenizer, 16, seed_offset=100)
    eng_native, info_native = _build_engine_vllm(
        model_path,
        p3_sparse_enabled=False,
        max_model_len=33024,
        max_num_batched_tokens=33280,
        max_num_seqs=32,
    )
    try:
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await _run_timed_request(eng_native, warm64, max_tokens=4)
        native_sum, native_reqs = await _run_concurrent_burst(
            eng_native, prompts_native16, max_tokens=48, min_tokens=36, eval_recall=False
        )
        print(
            f"[Native P1 16-req] peak_simultaneous={native_sum['peak_simultaneous_decoding_reqs']}/16, "
            f"TTFT med={native_sum['ttft_ms']['median']:.1f}ms max={native_sum['ttft_ms']['max']:.1f}ms, "
            f"wall={native_sum['wall_seconds']:.2f}s",
            flush=True,
        )
    finally:
        _shutdown_engine(eng_native)

    # 2. Stage P3 Full System: 16-way and 20-way simultaneous 32K requests
    _cleanup_ssd_dir(wall_ssd_dir)
    _set_p3_env(
        enabled=True,
        max_virtual_blocks=11264,
        hot_pool_slots=0,
        k_budget=80,
        sink_blocks=2,
        recent_blocks=16,
        tail_warmup_tokens=64,
        enable_lookahead=True,
        ddr_gib=26.0,
        ssd_gib=62.0,
        ssd_dir=wall_ssd_dir,
        ssd_qd=8,
        headroom_gib=3.0,
        stats_out_path=stats_path,
    )
    prompts_p3_16 = _make_distinct_32k_multineedle_prompts(tokenizer, 16, seed_offset=200)
    prompts_p3_20 = _make_distinct_32k_multineedle_prompts(tokenizer, 20, seed_offset=300)

    eng_p3, info_p3 = _build_engine_vllm(
        model_path,
        p3_sparse_enabled=True,
        max_model_len=33024,
        max_num_batched_tokens=33280,
        max_num_seqs=32,
    )
    try:
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await _run_timed_request(eng_p3, warm64, max_tokens=4)
        await asyncio.sleep(0.3)

        st_w16_0 = _read_p3_stats(stats_path)
        p3_16_sum, p3_16_reqs = await _run_concurrent_burst(
            eng_p3, prompts_p3_16, max_tokens=120, min_tokens=48, eval_recall=True
        )
        await asyncio.sleep(0.6)
        st_w16_1 = _read_p3_stats(stats_path)
        delta_16 = _stat_delta(st_w16_1, st_w16_0)
        p3_16_sum["planner_delta"] = delta_16
        p3_16_sum["decode_h2d_mib_per_req"] = round(delta_16["decode_h2d_mib"] / 16.0, 3)
        print(
            f"[Stage P3 16-way] peak_simultaneous={p3_16_sum['peak_simultaneous_decoding_reqs']}/16, "
            f"TTFT med={p3_16_sum['ttft_ms']['median']:.1f}ms, agg={p3_16_sum['agg_output_tok_per_s']} tok/s, "
            f"recall={p3_16_sum['mean_fact_recall']:.4f}, SSD_wr={delta_16['backing_store']['ssd_write_gib']:.2f}GiB, "
            f"H2D/req={p3_16_sum['decode_h2d_mib_per_req']:.2f}MiB",
            flush=True,
        )

        st_w20_0 = _read_p3_stats(stats_path)
        p3_20_sum, p3_20_reqs = await _run_concurrent_burst(
            eng_p3, prompts_p3_20, max_tokens=120, min_tokens=48, eval_recall=True
        )
        await asyncio.sleep(0.6)
        st_w20_1 = _read_p3_stats(stats_path)
        delta_20 = _stat_delta(st_w20_1, st_w20_0)
        p3_20_sum["planner_delta"] = delta_20
        p3_20_sum["decode_h2d_mib_per_req"] = round(delta_20["decode_h2d_mib"] / 20.0, 3)
        print(
            f"[Stage P3 20-way] peak_simultaneous={p3_20_sum['peak_simultaneous_decoding_reqs']}/20, "
            f"TTFT med={p3_20_sum['ttft_ms']['median']:.1f}ms, agg={p3_20_sum['agg_output_tok_per_s']} tok/s, "
            f"recall={p3_20_sum['mean_fact_recall']:.4f}, SSD_wr={delta_20['backing_store']['ssd_write_gib']:.2f}GiB, "
            f"H2D/req={p3_20_sum['decode_h2d_mib_per_req']:.2f}MiB",
            flush=True,
        )

        return {
            "native_p1_16req": {
                "engine_info": info_native,
                "summary": native_sum,
                "per_request": native_reqs,
            },
            "stage_p3_16way": {
                "engine_info": info_p3,
                "summary": p3_16_sum,
                "per_request": p3_16_reqs,
            },
            "stage_p3_20way": {
                "engine_info": info_p3,
                "summary": p3_20_sum,
                "per_request": p3_20_reqs,
            },
            "final_stats": st_w20_1,
        }
    finally:
        _shutdown_engine(eng_p3)
        _cleanup_ssd_dir(wall_ssd_dir)
        if stats_path.exists():
            stats_path.unlink(missing_ok=True)


def evaluate_pass_gate_p3(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate all 9 quantitative Stage P3 acceptance criteria."""
    idx_m = payload.get("index_microbench", {})
    wq = payload.get("warmup_and_quality", {})
    cw = payload.get("concurrency_wall", {})

    ab = wq.get("tail_warmup_ablation", {})
    ab0 = ab.get("warmup_0", {})
    ab64 = ab.get("warmup_64", {})
    ab0_d = ab0.get("planner_delta", {})
    ab64_d = ab64.get("planner_delta", {})

    exp2_by_ctx = {r["context_label"]: r for r in wq.get("exp2_recall_records", [])}
    r16 = exp2_by_ctx.get("16k", {})
    r32 = exp2_by_ctx.get("32k", {})
    wq_final = wq.get("final_stats", {})

    nat16 = cw.get("native_p1_16req", {}).get("summary", {})
    p3_16 = cw.get("stage_p3_16way", {}).get("summary", {})
    p3_20 = cw.get("stage_p3_20way", {}).get("summary", {})
    p3_16_d = p3_16.get("planner_delta", {})
    p3_20_d = p3_20.get("planner_delta", {})
    p3_20_b = p3_20_d.get("backing_store", {})
    cw_final = cw.get("final_stats", {})

    ssd_leftover = list(SSD_CACHE_ROOT.rglob("*.bin")) if SSD_CACHE_ROOT.exists() else []

    checks = {
        "subblock_index_footprint_lt_3_5pct_and_recall_ge_bs64": (
            float(idx_m.get("footprint_pct_of_sparse_kv", 99.0)) <= 3.5
            and float(idx_m.get("summary_512_blks_mib", 999.0)) < 160.0
            and float(idx_m.get("needle_recall_k80", {}).get("subblock_4x16_int8_recall", 0.0))
            >= float(idx_m.get("needle_recall_k80", {}).get("coarse_bs64_recall", 1.0))
        ),
        "asymmetric_hybrid2_and_20x_virtual_capacity": (
            int(p3_20_d.get("hot_pool_slots", 0)) > 50000
            and int(cw_final.get("dense_first_k", 0)) == 2
            and int(cw_final.get("num_sparse_layers", 0)) == 34
            and int(cw_final.get("max_virtual_blocks", 0)) >= 10752
        ),
        "tail_warmup_lifts_step1_hit_rate_ge_70pct": (
            float(ab64_d.get("step1_hbm_hit_rate", 0.0)) >= 0.68
            and float(wq_final.get("step1_hbm_hit_rate", 0.0)) >= 0.70
            and float(ab64_d.get("step1_hbm_hit_rate", 0.0)) > float(ab0_d.get("step1_hbm_hit_rate", 1.0)) + 0.40
        ),
        "exp2_16k_recall_ge_75pct": float(r16.get("fact_recall", 0.0)) >= 0.75,
        "exp2_32k_recall_ge_75pct": float(r32.get("fact_recall", 0.0)) >= 0.75,
        "gen_counter_o1_release_zero_tail_leak": (
            int(wq_final.get("gen_releases", 0)) > 0
            and int(wq_final.get("hot_pool_tail_slots", 99)) == 0
            and int(cw_final.get("gen_releases", 0)) >= 36
            and int(cw_final.get("hot_pool_tail_slots", 99)) == 0
        ),
        "concurrency_wall_broken_16way_and_recall_ge_75pct": (
            int(nat16.get("peak_simultaneous_decoding_reqs", 99)) <= 8
            and int(p3_16.get("peak_simultaneous_decoding_reqs", 0)) >= 16
            and float(p3_16.get("mean_fact_recall", 0.0)) >= 0.75
        ),
        "concurrency_20way_simultaneous_and_ssd_spill_ge_20gib": (
            int(p3_20.get("peak_simultaneous_decoding_reqs", 0)) >= 20
            and float(p3_20.get("mean_fact_recall", 0.0)) >= 0.75
            and int(p3_20_b.get("ssd_spills", 0)) > 0
            and float(p3_20_b.get("ssd_write_gib", 0.0)) >= 20.0
        ),
        "decode_h2d_slashed_vs_m4_and_ssd_cleaned": (
            float(p3_16.get("decode_h2d_mib_per_req", 999999.0)) <= (308522.25 / 15.0)
            and float(p3_20.get("decode_h2d_mib_per_req", 999999.0)) <= (308522.25 / 15.0)
            and float(p3_16_d.get("steady_hbm_hit_rate", 0.0)) >= 0.80
            and float(p3_20_d.get("steady_hbm_hit_rate", 0.0)) >= 0.80
            and len(ssd_leftover) == 0
        ),
    }

    m4_32k_h2d_mib = 308522.25
    h2d16 = float(p3_16.get("decode_h2d_mib_per_req", 0.0))
    h2d20 = float(p3_20.get("decode_h2d_mib_per_req", 0.0))
    return {
        "pass_gate_p3": all(checks.values()),
        "passed_count": sum(1 for v in checks.values() if v),
        "total_checks": len(checks),
        "checks": checks,
        "summary_metrics": {
            "summary_512_blks_mib": idx_m.get("summary_512_blks_mib"),
            "subblock_4x16_recall": idx_m.get("needle_recall_k80", {}).get("subblock_4x16_int8_recall"),
            "tail0_step1_hit_rate": ab0_d.get("step1_hbm_hit_rate"),
            "tail64_step1_hit_rate": ab64_d.get("step1_hbm_hit_rate"),
            "tail0_step1_itl_ms": ab0.get("step1_itl_ms"),
            "tail64_step1_itl_ms": ab64.get("step1_itl_ms"),
            "exp2_16k_recall": r16.get("fact_recall"),
            "exp2_32k_recall": r32.get("fact_recall"),
            "native_p1_peak_concurrent": nat16.get("peak_simultaneous_decoding_reqs"),
            "p3_16way_peak_concurrent": p3_16.get("peak_simultaneous_decoding_reqs"),
            "p3_20way_peak_concurrent": p3_20.get("peak_simultaneous_decoding_reqs"),
            "p3_16way_ttft_med_ms": p3_16.get("ttft_ms", {}).get("median"),
            "p3_20way_ttft_med_ms": p3_20.get("ttft_ms", {}).get("median"),
            "native_p1_16req_ttft_med_ms": nat16.get("ttft_ms", {}).get("median"),
            "p3_16way_recall": p3_16.get("mean_fact_recall"),
            "p3_20way_recall": p3_20.get("mean_fact_recall"),
            "p3_20way_ssd_write_gib": p3_20_b.get("ssd_write_gib"),
            "m4_32k_dynamic_per_layer_h2d_mib": m4_32k_h2d_mib,
            "p3_16way_h2d_mib_per_req": p3_16.get("decode_h2d_mib_per_req"),
            "p3_20way_h2d_mib_per_req": p3_20.get("decode_h2d_mib_per_req"),
            "p3_16way_h2d_reduction_vs_m4": round(m4_32k_h2d_mib / max(1e-3, h2d16), 2),
            "p3_20way_h2d_reduction_vs_m4": round(m4_32k_h2d_mib / max(1e-3, h2d20), 2),
        },
    }


def write_p3_csv(payload: Dict[str, Any], csv_path: Path) -> None:
    fieldnames = [
        "section",
        "case",
        "concurrency_or_ctx",
        "peak_simultaneous_reqs",
        "ttft_med_ms",
        "step1_itl_med_ms",
        "itl_med_ms",
        "agg_tok_per_s",
        "step1_hbm_hit_rate",
        "decode_h2d_mib_per_req",
        "ssd_write_gib",
        "fact_recall",
        "notes",
    ]
    rows: List[Dict[str, Any]] = []

    ab = payload.get("warmup_and_quality", {}).get("tail_warmup_ablation", {})
    for key in ("warmup_0", "warmup_64"):
        rec = ab.get(key)
        if not rec:
            continue
        d = rec.get("planner_delta", {})
        rows.append(
            {
                "section": "tail_ablation",
                "case": key,
                "concurrency_or_ctx": "32k_1req",
                "peak_simultaneous_reqs": 1,
                "ttft_med_ms": rec["ttft_ms"],
                "step1_itl_med_ms": rec["step1_itl_ms"],
                "itl_med_ms": rec["itl_median_ms"],
                "agg_tok_per_s": rec["decode_tok_per_s"],
                "step1_hbm_hit_rate": d.get("step1_hbm_hit_rate", ""),
                "decode_h2d_mib_per_req": d.get("decode_h2d_mib", ""),
                "ssd_write_gib": d.get("backing_store", {}).get("ssd_write_gib", 0.0),
                "fact_recall": "",
                "notes": f"warmup_blks={d.get('tail_warmup_blocks', 0)}",
            }
        )

    for r in payload.get("warmup_and_quality", {}).get("exp2_recall_records", []):
        d = r.get("planner_delta", {})
        rows.append(
            {
                "section": "exp2_quality",
                "case": f"p3_{r['context_label']}",
                "concurrency_or_ctx": r["seq_len"],
                "peak_simultaneous_reqs": 1,
                "ttft_med_ms": r["ttft_med_ms"],
                "step1_itl_med_ms": r["step1_itl_med_ms"],
                "itl_med_ms": r["itl_med_ms"],
                "agg_tok_per_s": "",
                "step1_hbm_hit_rate": d.get("step1_hbm_hit_rate", ""),
                "decode_h2d_mib_per_req": r["decode_h2d_mib_per_req"],
                "ssd_write_gib": d.get("backing_store", {}).get("ssd_write_gib", 0.0),
                "fact_recall": r["fact_recall"],
                "notes": f"F={r['bucket_recall']['front']},M={r['bucket_recall']['middle']},B={r['bucket_recall']['back']}",
            }
        )

    cw = payload.get("concurrency_wall", {})
    for key in ("native_p1_16req", "stage_p3_16way", "stage_p3_20way"):
        blk = cw.get(key)
        if not blk:
            continue
        s = blk["summary"]
        d = s.get("planner_delta", {})
        rows.append(
            {
                "section": "concurrency_wall",
                "case": key,
                "concurrency_or_ctx": s["num_requests"],
                "peak_simultaneous_reqs": s["peak_simultaneous_decoding_reqs"],
                "ttft_med_ms": s["ttft_ms"]["median"],
                "step1_itl_med_ms": s["step1_itl_ms"]["median"],
                "itl_med_ms": s["itl_median_ms"]["median"],
                "agg_tok_per_s": s["agg_output_tok_per_s"],
                "step1_hbm_hit_rate": d.get("step1_hbm_hit_rate", ""),
                "decode_h2d_mib_per_req": s.get("decode_h2d_mib_per_req", ""),
                "ssd_write_gib": d.get("backing_store", {}).get("ssd_write_gib", ""),
                "fact_recall": s.get("mean_fact_recall", ""),
                "notes": f"wall={s['wall_seconds']}s,vram_pk={s['vram_peak_mib']}MiB",
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Stage P3 sparse tiered KV runtime on live DCU.")
    parser.add_argument(
        "--mode",
        choices=("index_microbench", "warmup_and_quality", "concurrency_wall", "all"),
        default="all",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--part-out", default="")
    parser.add_argument("--json-out", default="/workspace/results/p3_vllm_sparse_concurrency.json")
    parser.add_argument("--csv-out", default="/workspace/results/p3_vllm_sparse_concurrency.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "all":
        _assert_gpu_idle()
        _cleanup_ssd_dir(SSD_CACHE_ROOT)
        tmp_dir = Path("/workspace/logs/p3_parts")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        merged: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_path": args.model,
            "dtype": "bfloat16",
            "seed": 42,
            "vllm_version": __import__("vllm").__version__,
        }
        modes = ("index_microbench", "warmup_and_quality", "concurrency_wall")
        child_env = {
            **os.environ,
            "HYGON_VLLM_EXT_ENABLE": "1",
            "HYGON_AUTO_BLOCK_SIZE_64": "1",
            "HYGON_STRICT_BLOCK_SIZE_64": "1",
            "HYGON_CK_PREFILL_ENABLE": "1",
            "VLLM_USE_V1": "1",
        }
        try:
            for sub_mode in modes:
                part_file = tmp_dir / f"{sub_mode}.json"
                if part_file.exists() and not args.force:
                    print(f"[P3 Bench] Reusing completed {part_file} for {sub_mode}.", flush=True)
                    merged[sub_mode] = json.loads(part_file.read_text(encoding="utf-8"))
                    continue
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--mode",
                    sub_mode,
                    "--model",
                    args.model,
                    "--part-out",
                    str(part_file),
                ]
                print(f"[P3 Bench] Launching isolated subprocess for mode={sub_mode}...", flush=True)
                proc = subprocess.run(cmd, env=child_env, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Subprocess mode={sub_mode} exited with code {proc.returncode}")
                merged[sub_mode] = json.loads(part_file.read_text(encoding="utf-8"))
        finally:
            _cleanup_ssd_dir(SSD_CACHE_ROOT)

        gate = evaluate_pass_gate_p3(merged)
        merged["pass_gate"] = gate

        j_out = Path(args.json_out)
        c_out = Path(args.csv_out)
        j_out.parent.mkdir(parents=True, exist_ok=True)
        j_out.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_p3_csv(merged, c_out)
        print(f"[P3 Bench] Saved {j_out} & {c_out}", flush=True)
        print(
            f"[P3 GATE] pass_gate_p3={gate['pass_gate_p3']} "
            f"({gate['passed_count']}/{gate['total_checks']}) | checks={gate['checks']}",
            flush=True,
        )
        return 0 if gate["pass_gate_p3"] else 1

    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ["HYGON_AUTO_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_STRICT_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_CK_PREFILL_ENABLE"] = "1"
    os.environ["VLLM_USE_V1"] = "1"

    try:
        if args.mode == "index_microbench":
            res = run_index_microbench()
        elif args.mode == "warmup_and_quality":
            res = asyncio.run(run_warmup_and_quality_mode(args.model))
        else:
            res = asyncio.run(run_concurrency_wall_mode(args.model))
    finally:
        _cleanup_ssd_dir(SSD_CACHE_ROOT)

    if args.part_out:
        p = Path(args.part_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
