#!/usr/bin/env python3
"""Stage P1 live DCU benchmark: Hygon CK-Prefill + FlashAttn-Decode on vLLM V1 vs V0/Triton/Native HF."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_vllm_comparison import (  # noqa: E402
    VRAMMonitor,
    _load_m1_reference_tokens,
    _reset_prefix_cache_if_supported,
    _stat_trials,
    read_drm_vram_used_mib,
    run_one_vllm_request,
)
from eval_workloads import (  # noqa: E402
    build_multineedle_prompt,
    build_shared_prefix_recall_session,
    evaluate_multineedle_output,
)
from m1_verify_alignment import build_exact_length_prompt  # noqa: E402


def _assert_gpu_idle(
    max_busy_mib: float = 512.0,
    wait_timeout_s: float = 300.0,
    poll_interval_s: float = 3.0,
) -> Optional[float]:
    deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
    logged_wait = False
    while True:
        vram = read_drm_vram_used_mib()
        if vram is None or vram <= max_busy_mib:
            if logged_wait and vram is not None:
                print(
                    f"[P1 Bench] GPU K100_AI is now idle ({vram:.2f} MiB <= {max_busy_mib:.1f} MiB). Proceeding.",
                    flush=True,
                )
            return vram
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Shared GPU K100_AI remained busy ({vram:.2f} MiB > {max_busy_mib:.1f} MiB) "
                f"after waiting {wait_timeout_s:.0f}s. Aborting benchmark to avoid interfering with concurrent users."
            )
        if not logged_wait:
            print(
                f"[P1 Bench] Shared GPU K100_AI currently uses {vram:.2f} MiB (> {max_busy_mib:.1f} MiB); "
                f"waiting up to {wait_timeout_s:.0f}s for idle window...",
                flush=True,
            )
            logged_wait = True
        time.sleep(min(float(poll_interval_s), remaining))


def _build_engine_p1(
    model_path: str,
    *,
    enforce_eager: bool,
    enable_prefix_caching: bool,
    max_model_len: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float = 0.85,
    block_size: Optional[int] = None,
) -> tuple[Any, Dict[str, Any]]:
    from tiered_kv.vllm_ext import install_hygon_vllm_optimizations

    install_hygon_vllm_optimizations()
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from vllm.platforms import current_platform

    vram_idle = _assert_gpu_idle()
    t0 = time.perf_counter()
    eargs = AsyncEngineArgs(
        model=model_path,
        tokenizer=model_path,
        dtype="bfloat16",
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_memory_utilization),
        block_size=block_size,
        enforce_eager=bool(enforce_eager),
        enable_prefix_caching=bool(enable_prefix_caching),
        enable_chunked_prefill=True,
        max_num_batched_tokens=int(max_num_batched_tokens),
        seed=42,
    )
    engine = AsyncLLMEngine.from_engine_args(eargs)
    init_s = time.perf_counter() - t0
    vram_post = read_drm_vram_used_mib()

    vllm_cfg = getattr(engine, "vllm_config", None)
    eff_bs = (
        int(vllm_cfg.cache_config.block_size)
        if vllm_cfg is not None and getattr(vllm_cfg, "cache_config", None) is not None
        else (int(block_size) if block_size is not None else 64)
    )
    resolved_backend = current_platform.get_attn_backend_cls(
        None, 128, __import__("torch").bfloat16, "auto", eff_bs, True, False
    )
    assert eff_bs == 64, f"Expected block_size=64, got {eff_bs}"
    assert "HygonCKFlashAttentionBackend" in resolved_backend, resolved_backend

    info = {
        "engine_gen": "v1",
        "hygon_ck_ext": True,
        "resolved_attn_backend": resolved_backend,
        "block_size": eff_bs,
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "init_seconds": round(init_s, 2),
        "vram_idle_mib": vram_idle,
        "vram_post_init_mib": vram_post,
        "enforce_eager": enforce_eager,
        "enable_prefix_caching": enable_prefix_caching,
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
    }
    return engine, info


async def run_p1_latency_mode(
    mode_name: str,
    model_path: str,
    *,
    max_num_batched_tokens: int,
    include_recall: bool,
    seq_lengths: Sequence[int] = (512, 8192, 16384, 32768),
    num_repeats: int = 3,
    decode_steps: int = 32,
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    m1_refs = _load_m1_reference_tokens()

    engine, init_info = _build_engine_p1(
        model_path=model_path,
        enforce_eager=False,
        enable_prefix_caching=False,
        max_model_len=33024,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=0.85,
        block_size=None,
    )

    print(f"[P1 {mode_name}] Running untimed warmup (64 + 32768)...", flush=True)
    warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
    await run_one_vllm_request(engine, warm64, max_tokens=4)
    warm32k = build_exact_length_prompt(tokenizer, 32768, enable_thinking=False)[0].tolist()
    await run_one_vllm_request(engine, warm32k, max_tokens=4)

    latency_records: List[Dict[str, Any]] = []
    for seq_len in seq_lengths:
        prompt_ids = build_exact_length_prompt(tokenizer, int(seq_len), enable_thinking=False)[0].tolist()
        mon = VRAMMonitor()
        mon.start()
        trials: List[Dict[str, Any]] = []
        try:
            for _ in range(num_repeats):
                tr = await run_one_vllm_request(engine, prompt_ids, max_tokens=decode_steps + 1)
                trials.append(tr)
        finally:
            peak_vram = mon.stop()

        ttft_stat = _stat_trials([t["ttft_ms"] for t in trials])
        itl_med_stat = _stat_trials([t["itl_median_ms"] for t in trials])
        itl_p95_stat = _stat_trials([t["itl_p95_ms"] for t in trials])
        itl_p99_stat = _stat_trials([t["itl_p99_ms"] for t in trials])
        mean_tpot_stat = _stat_trials([t["mean_tpot_ms"] for t in trials])
        e2e_stat = _stat_trials([t["e2e_ms"] for t in trials])
        tok_s_stat = _stat_trials([t["decode_tok_per_s"] for t in trials], digits=2)

        match_info: Optional[Dict[str, Any]] = None
        if seq_len in m1_refs:
            ref_33 = m1_refs[seq_len][: decode_steps + 1]
            got_33 = trials[0]["token_ids"][: decode_steps + 1]
            first_div = next((i for i, (a, b) in enumerate(zip(ref_33, got_33)) if a != b), len(ref_33))
            exact_total = sum(1 for a, b in zip(ref_33, got_33) if a == b)
            match_info = {
                "compared_tokens": len(ref_33),
                "exact_matches": exact_total,
                "first_divergence_step": first_div,
            }

        rec = {
            "mode": mode_name,
            "seq_len": int(seq_len),
            "decode_steps": int(decode_steps),
            "num_repeats": int(num_repeats),
            "vram_peak_mib": peak_vram,
            "ttft_ms": ttft_stat,
            "tpot_itl_median_ms": itl_med_stat,
            "tpot_itl_p95_ms": itl_p95_stat,
            "tpot_itl_p99_ms": itl_p99_stat,
            "mean_tpot_ms": mean_tpot_stat,
            "decode_tok_per_s": tok_s_stat,
            "e2e_ms": e2e_stat,
            "multi_token_yields_max": max(t["multi_token_yields"] for t in trials),
            "token_match_vs_m1_native": match_info,
            "sample_text_preview": trials[0]["text"][:180],
        }
        latency_records.append(rec)
        print(
            f"[P1 {mode_name}] seq={seq_len}: TTFT={ttft_stat['median']}ms, "
            f"ITL_med={itl_med_stat['median']}ms (p95={itl_p95_stat['median']}ms), "
            f"{tok_s_stat['median']} tok/s, vram_pk={peak_vram}MiB, match={match_info}",
            flush=True,
        )

    recall_records: List[Dict[str, Any]] = []
    if include_recall:
        for seq_len in (16384, 32768):
            ctx_label = f"{seq_len // 1024}k"
            mon = VRAMMonitor()
            mon.start()
            evals: List[Dict[str, Any]] = []
            ttfts: List[float] = []
            tpots: List[float] = []
            mean_tpots: List[float] = []
            try:
                for s_idx in range(5):
                    sample = build_multineedle_prompt(
                        tokenizer, seq_len=seq_len, sample_idx=s_idx, block_size=16, enable_thinking=False
                    )
                    tr = await run_one_vllm_request(
                        engine, sample["input_ids"][0].tolist(), max_tokens=121
                    )
                    ev = evaluate_multineedle_output(tr["text"], sample["facts"])
                    evals.append(ev)
                    ttfts.append(tr["ttft_ms"])
                    tpots.append(tr["itl_median_ms"])
                    mean_tpots.append(tr["mean_tpot_ms"])
            finally:
                peak_vram = mon.stop()

            tot_rec = sum(e["num_recalled"] for e in evals)
            tot_all = sum(e["num_total"] for e in evals)
            recall_val = round(tot_rec / tot_all, 4) if tot_all else 0.0
            em_rate = round(sum(1 for e in evals if e["exact_match"]) / len(evals), 4)
            r_rec = {
                "mode": mode_name,
                "context_label": ctx_label,
                "seq_len": int(seq_len),
                "num_samples": 5,
                "decode_steps": 120,
                "fact_recall": recall_val,
                "exact_match_rate": em_rate,
                "bucket_recall": {
                    "front": round(float(np.mean([e["bucket_recall"]["front"] for e in evals])), 4),
                    "middle": round(float(np.mean([e["bucket_recall"]["middle"] for e in evals])), 4),
                    "back": round(float(np.mean([e["bucket_recall"]["back"] for e in evals])), 4),
                },
                "ttft_med_ms": round(float(np.median(ttfts)), 3),
                "tpot_itl_med_ms": round(float(np.median(tpots)), 3),
                "mean_tpot_med_ms": round(float(np.median(mean_tpots)), 3),
                "vram_peak_mib": peak_vram,
            }
            recall_records.append(r_rec)
            print(
                f"[P1 {mode_name}] Exp-2 Recall {ctx_label}: recall={recall_val:.4f} "
                f"(F={r_rec['bucket_recall']['front']}, M={r_rec['bucket_recall']['middle']}, "
                f"B={r_rec['bucket_recall']['back']}), TTFT={r_rec['ttft_med_ms']}ms, "
                f"ITL_med={r_rec['tpot_itl_med_ms']}ms",
                flush=True,
            )

    if hasattr(engine, "shutdown"):
        engine.shutdown()
    torch = __import__("torch")
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()

    return {
        "engine_info": init_info,
        "latency_records": latency_records,
        "recall_records": recall_records,
    }


async def run_p1_prefix_cache_mode(model_path: str, num_repeats: int = 3) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    engine, init_info = _build_engine_p1(
        model_path=model_path,
        enforce_eager=False,
        enable_prefix_caching=True,
        max_model_len=33024,
        max_num_batched_tokens=33024,
        gpu_memory_utilization=0.85,
        block_size=None,
    )

    warm = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
    await run_one_vllm_request(engine, warm, max_tokens=4)
    reset_ok = await _reset_prefix_cache_if_supported(engine)

    session = build_shared_prefix_recall_session(
        tokenizer=tokenizer,
        prefix_tokens=16384,
        suffix_tokens=2048,
        num_queries=6,
        block_size=16,
        enable_thinking=False,
    )

    repeat_runs: List[Dict[str, Any]] = []
    mon = VRAMMonitor()
    mon.start()
    try:
        for rep in range(num_repeats):
            did_reset = await _reset_prefix_cache_if_supported(engine)
            salt_offset = 0 if did_reset else rep
            req_rows: List[Dict[str, Any]] = []
            t_sess0 = time.perf_counter()
            for req in session["requests"]:
                prompt_list = req["input_ids"][0].tolist()
                if salt_offset > 0:
                    prompt_list = [int(prompt_list[0]) + salt_offset] + prompt_list[1:]
                tr = await run_one_vllm_request(engine, prompt_list, max_tokens=65)
                ev = evaluate_multineedle_output(tr["text"], [req["target_fact"]])
                req_rows.append(
                    {
                        "req_idx": int(req["req_idx"]),
                        "target_subsystem": req["target_fact"]["name"],
                        "fact_recall": ev["fact_recall"],
                        "ttft_ms": tr["ttft_ms"],
                        "itl_median_ms": tr["itl_median_ms"],
                        "mean_tpot_ms": tr["mean_tpot_ms"],
                        "e2e_ms": tr["e2e_ms"],
                    }
                )
            sess_total_ms = round((time.perf_counter() - t_sess0) * 1000.0, 2)
            repeat_runs.append(
                {
                    "repeat": rep,
                    "reset_used": did_reset,
                    "session_total_ms": sess_total_ms,
                    "req0_cold_ttft_ms": req_rows[0]["ttft_ms"],
                    "req1_5_cached_ttft_med_ms": round(
                        float(np.median([r["ttft_ms"] for r in req_rows[1:]])), 3
                    ),
                    "mean_fact_recall": round(float(np.mean([r["fact_recall"] for r in req_rows])), 4),
                    "requests": req_rows,
                }
            )
    finally:
        peak_vram = mon.stop()

    per_req_agg: List[Dict[str, Any]] = []
    for q_idx in range(len(session["requests"])):
        qs = [r["requests"][q_idx] for r in repeat_runs]
        per_req_agg.append(
            {
                "req_idx": q_idx,
                "target_subsystem": qs[0]["target_subsystem"],
                "fact_recall": qs[0]["fact_recall"],
                "ttft_ms": _stat_trials([x["ttft_ms"] for x in qs]),
                "itl_median_ms": _stat_trials([x["itl_median_ms"] for x in qs]),
                "mean_tpot_ms": _stat_trials([x["mean_tpot_ms"] for x in qs]),
                "e2e_ms": _stat_trials([x["e2e_ms"] for x in qs]),
            }
        )

    summary = {
        "engine_info": {**init_info, "reset_prefix_cache_supported": reset_ok},
        "vram_peak_mib": peak_vram,
        "session_total_ms": _stat_trials([r["session_total_ms"] for r in repeat_runs], digits=2),
        "req0_cold_ttft_ms": _stat_trials([r["req0_cold_ttft_ms"] for r in repeat_runs]),
        "req1_5_cached_ttft_ms": _stat_trials([r["req1_5_cached_ttft_med_ms"] for r in repeat_runs]),
        "mean_fact_recall": round(float(np.median([r["mean_fact_recall"] for r in repeat_runs])), 4),
        "per_request": per_req_agg,
    }
    print(
        f"[P1 prefix_cache] session={summary['session_total_ms']['median']}ms, "
        f"req0_ttft={summary['req0_cold_ttft_ms']['median']}ms -> "
        f"req1_5_ttft={summary['req1_5_cached_ttft_ms']['median']}ms, "
        f"recall={summary['mean_fact_recall']}",
        flush=True,
    )
    if hasattr(engine, "shutdown"):
        engine.shutdown()
    torch = __import__("torch")
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    return summary


def evaluate_pass_gate_p1(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Verify all Stage P1 Pass Gate criteria programmatically."""
    chk = payload.get("vllm_v1_hygon_ck_chunked", {})
    full = payload.get("vllm_v1_hygon_ck_fullprefill", {})
    pc = payload.get("vllm_v1_hygon_ck_prefix_cache", {})

    def _by_len(blk: Dict[str, Any], s: int) -> Dict[str, Any]:
        return next(r for r in blk.get("latency_records", []) if int(r["seq_len"]) == s)

    chk_512 = _by_len(chk, 512)
    chk_8k = _by_len(chk, 8192)
    chk_32k = _by_len(chk, 32768)
    full_512 = _by_len(full, 512)
    full_8k = _by_len(full, 8192)
    full_32k = _by_len(full, 32768)

    rec_16k = next(r for r in full.get("recall_records", []) if r["context_label"] == "16k")
    rec_32k = next(r for r in full.get("recall_records", []) if r["context_label"] == "32k")

    checks = {
        "chunked_512_match_33_33": chk_512["token_match_vs_m1_native"]["exact_matches"] == 33,
        "chunked_8k_match_33_33": chk_8k["token_match_vs_m1_native"]["exact_matches"] == 33,
        "full_512_match_33_33": full_512["token_match_vs_m1_native"]["exact_matches"] == 33,
        "full_8k_match_33_33": full_8k["token_match_vs_m1_native"]["exact_matches"] == 33,
        "chunked_32k_ttft_under_18s": float(chk_32k["ttft_ms"]["median"]) < 18000.0,
        "full_32k_ttft_under_14s": float(full_32k["ttft_ms"]["median"]) < 14000.0,
        "chunked_32k_decode_le_53ms": float(chk_32k["tpot_itl_median_ms"]["median"]) <= 53.0,
        "full_32k_decode_le_53ms": float(full_32k["tpot_itl_median_ms"]["median"]) <= 53.0,
        "exp2_16k_recall_ge_08333": float(rec_16k["fact_recall"]) >= 0.8333,
        "exp2_32k_recall_ge_08333": float(rec_32k["fact_recall"]) >= 0.8333,
        "exp3_prefix_recall_100": float(pc["mean_fact_recall"]) == 1.0,
    }
    return {
        "pass_gate_p1": all(checks.values()),
        "checks": checks,
        "summary_metrics": {
            "chunked_32k_ttft_ms": chk_32k["ttft_ms"]["median"],
            "full_32k_ttft_ms": full_32k["ttft_ms"]["median"],
            "chunked_32k_itl_ms": chk_32k["tpot_itl_median_ms"]["median"],
            "full_32k_itl_ms": full_32k["tpot_itl_median_ms"]["median"],
            "exp2_16k_recall": rec_16k["fact_recall"],
            "exp2_32k_recall": rec_32k["fact_recall"],
            "exp3_req0_cold_ttft_ms": pc["req0_cold_ttft_ms"]["median"],
            "exp3_req1_5_cached_ttft_ms": pc["req1_5_cached_ttft_ms"]["median"],
            "exp3_recall": pc["mean_fact_recall"],
        },
    }


def write_p1_csv(payload: Dict[str, Any], csv_path: Path) -> None:
    fieldnames = [
        "mode",
        "bench_type",
        "context",
        "seq_len",
        "ttft_med_ms",
        "tpot_itl_med_ms",
        "tpot_itl_p95_ms",
        "mean_tpot_med_ms",
        "decode_tok_per_s",
        "e2e_med_ms",
        "vram_peak_mib",
        "fact_recall",
        "notes",
    ]
    rows: List[Dict[str, Any]] = []
    for mode_key in ("vllm_v1_hygon_ck_chunked", "vllm_v1_hygon_ck_fullprefill"):
        blk = payload.get(mode_key, {})
        for r in blk.get("latency_records", []):
            match = r.get("token_match_vs_m1_native")
            note = f"match={match['exact_matches']}/{match['compared_tokens']}" if match else ""
            rows.append(
                {
                    "mode": r["mode"],
                    "bench_type": "latency_32steps",
                    "context": f"{r['seq_len'] // 1024}k" if r["seq_len"] >= 1024 else str(r["seq_len"]),
                    "seq_len": r["seq_len"],
                    "ttft_med_ms": r["ttft_ms"]["median"],
                    "tpot_itl_med_ms": r["tpot_itl_median_ms"]["median"],
                    "tpot_itl_p95_ms": r["tpot_itl_p95_ms"]["median"],
                    "mean_tpot_med_ms": r["mean_tpot_ms"]["median"],
                    "decode_tok_per_s": r["decode_tok_per_s"]["median"],
                    "e2e_med_ms": r["e2e_ms"]["median"],
                    "vram_peak_mib": r["vram_peak_mib"],
                    "fact_recall": "",
                    "notes": note,
                }
            )
        for r in blk.get("recall_records", []):
            rows.append(
                {
                    "mode": r["mode"],
                    "bench_type": "exp2_recall_120steps",
                    "context": r["context_label"],
                    "seq_len": r["seq_len"],
                    "ttft_med_ms": r["ttft_med_ms"],
                    "tpot_itl_med_ms": r["tpot_itl_med_ms"],
                    "tpot_itl_p95_ms": "",
                    "mean_tpot_med_ms": r["mean_tpot_med_ms"],
                    "decode_tok_per_s": "",
                    "e2e_med_ms": "",
                    "vram_peak_mib": r["vram_peak_mib"],
                    "fact_recall": r["fact_recall"],
                    "notes": f"F={r['bucket_recall']['front']},M={r['bucket_recall']['middle']},B={r['bucket_recall']['back']}",
                }
            )
    pc = payload.get("vllm_v1_hygon_ck_prefix_cache")
    if isinstance(pc, dict) and "per_request" in pc:
        rows.append(
            {
                "mode": "vllm_v1_hygon_ck_prefix_cache",
                "bench_type": "exp3_prefix_16k_6req",
                "context": "16k+2k",
                "seq_len": 18432,
                "ttft_med_ms": pc["req1_5_cached_ttft_ms"]["median"],
                "tpot_itl_med_ms": pc["per_request"][1]["itl_median_ms"]["median"],
                "tpot_itl_p95_ms": "",
                "mean_tpot_med_ms": pc["per_request"][1]["mean_tpot_ms"]["median"],
                "decode_tok_per_s": "",
                "e2e_med_ms": pc["session_total_ms"]["median"],
                "vram_peak_mib": pc["vram_peak_mib"],
                "fact_recall": pc["mean_fact_recall"],
                "notes": f"req0_cold_ttft={pc['req0_cold_ttft_ms']['median']}ms",
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Stage P1 Hygon CK-Prefill vLLM V1 optimizations.")
    parser.add_argument(
        "--mode",
        choices=("chunked", "fullprefill", "prefix_cache", "all"),
        default="all",
    )
    parser.add_argument("--model", default="/models/Qwen3-8B")
    parser.add_argument("--part-out", default="")
    parser.add_argument("--json-out", default="/workspace/results/p1_vllm_ck_optimization.json")
    parser.add_argument("--csv-out", default="/workspace/results/p1_vllm_ck_optimization.csv")
    parser.add_argument("--force", action="store_true", help="Re-run even if logs/p1_parts/<mode>.json exists.")
    args = parser.parse_args()

    if args.mode == "all":
        _assert_gpu_idle()
        tmp_dir = Path("/workspace/logs/p1_parts")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        merged: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_path": args.model,
            "dtype": "bfloat16",
            "seed": 42,
            "vllm_version": __import__("vllm").__version__,
        }
        modes = [
            ("chunked", "vllm_v1_hygon_ck_chunked"),
            ("fullprefill", "vllm_v1_hygon_ck_fullprefill"),
            ("prefix_cache", "vllm_v1_hygon_ck_prefix_cache"),
        ]
        child_env = {
            **os.environ,
            "HYGON_VLLM_EXT_ENABLE": "1",
            "HYGON_AUTO_BLOCK_SIZE_64": "1",
            "HYGON_STRICT_BLOCK_SIZE_64": "1",
            "HYGON_CK_PREFILL_ENABLE": "1",
            "VLLM_USE_V1": "1",
        }
        for sub_mode, key in modes:
            part_file = tmp_dir / f"{sub_mode}.json"
            if part_file.exists() and not args.force:
                print(f"[P1 Bench] Reusing completed {part_file} for {key}.", flush=True)
                merged[key] = json.loads(part_file.read_text(encoding="utf-8"))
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
            print(f"[P1 Bench] Launching isolated subprocess for mode={sub_mode}...", flush=True)
            proc = subprocess.run(cmd, env=child_env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Subprocess mode={sub_mode} exited with code {proc.returncode}")
            merged[key] = json.loads(part_file.read_text(encoding="utf-8"))

        # Load baseline comparison anchors from results/vllm_comparison.json if present
        base_path = Path("/workspace/results/vllm_comparison.json")
        if base_path.exists():
            db = json.loads(base_path.read_text(encoding="utf-8"))
            v1_base = {int(r["seq_len"]): r for r in db.get("vllm_v1_triton_graph", {}).get("latency_records", [])}
            v0_base = {int(r["seq_len"]): r for r in db.get("vllm_v0_flash_graph", {}).get("latency_records", [])}
            chk_32k_ttft = merged["vllm_v1_hygon_ck_chunked"]["latency_records"][-1]["ttft_ms"]["median"]
            full_32k_ttft = merged["vllm_v1_hygon_ck_fullprefill"]["latency_records"][-1]["ttft_ms"]["median"]
            if 32768 in v1_base and 32768 in v0_base:
                v1_ttft = v1_base[32768]["ttft_ms"]["median"]
                v0_ttft = v0_base[32768]["ttft_ms"]["median"]
                merged["baseline_speedups_32k"] = {
                    "vllm_v1_triton_32k_ttft_ms": v1_ttft,
                    "vllm_v0_flash_32k_ttft_ms": v0_ttft,
                    "chunked_speedup_vs_v1_triton": round(v1_ttft / chk_32k_ttft, 2),
                    "chunked_speedup_vs_v0_flash": round(v0_ttft / chk_32k_ttft, 2),
                    "full_speedup_vs_v1_triton": round(v1_ttft / full_32k_ttft, 2),
                    "full_speedup_vs_v0_flash": round(v0_ttft / full_32k_ttft, 2),
                }

        gate = evaluate_pass_gate_p1(merged)
        merged["pass_gate"] = gate

        j_out = Path(args.json_out)
        c_out = Path(args.csv_out)
        j_out.parent.mkdir(parents=True, exist_ok=True)
        j_out.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_p1_csv(merged, c_out)
        print(f"[P1 Bench] Saved {j_out} & {c_out}", flush=True)
        print(f"[P1 GATE] pass_gate_p1={gate['pass_gate_p1']} | checks={gate['checks']}", flush=True)
        return 0 if gate["pass_gate_p1"] else 1

    import asyncio

    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ.setdefault("HYGON_AUTO_BLOCK_SIZE_64", "1")
    os.environ.setdefault("HYGON_STRICT_BLOCK_SIZE_64", "1")
    os.environ.setdefault("HYGON_CK_PREFILL_ENABLE", "1")
    os.environ["VLLM_USE_V1"] = "1"

    if args.mode == "chunked":
        res = asyncio.run(
            run_p1_latency_mode(
                "vllm_v1_hygon_ck_chunked",
                args.model,
                max_num_batched_tokens=2048,
                include_recall=False,
            )
        )
    elif args.mode == "fullprefill":
        res = asyncio.run(
            run_p1_latency_mode(
                "vllm_v1_hygon_ck_fullprefill",
                args.model,
                max_num_batched_tokens=33024,
                include_recall=True,
            )
        )
    else:
        res = asyncio.run(run_p1_prefix_cache_mode(args.model, num_repeats=3))

    if args.part_out:
        p = Path(args.part_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
