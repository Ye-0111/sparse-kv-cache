#!/usr/bin/env python3
"""Benchmark Hygon-DTK vLLM 0.9.2 vs Native HF and Tiered Sparse KV on Qwen3-8B (K100_AI)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import glob
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_workloads import (  # noqa: E402
    build_multineedle_prompt,
    build_shared_prefix_recall_session,
    evaluate_multineedle_output,
)
from m1_verify_alignment import build_exact_length_prompt  # noqa: E402

MIB = 1024 ** 2
GIB = 1024 ** 3


def read_drm_vram_used_mib() -> Optional[float]:
    """Read actual GPU HBM allocation from Linux sysfs DRM counter without touching CUDA context."""
    vals: List[int] = []
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        try:
            raw = Path(p).read_text(encoding="utf-8").strip()
            if raw:
                vals.append(int(raw))
        except OSError:
            continue
    if not vals:
        return None
    return round(max(vals) / MIB, 2)


class VRAMMonitor:
    """Background sampler tracking peak hardware VRAM usage via sysfs."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.peak_mib: Optional[float] = read_drm_vram_used_mib()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.peak_mib = read_drm_vram_used_mib()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = read_drm_vram_used_mib()
            if v is not None and (self.peak_mib is None or v > self.peak_mib):
                self.peak_mib = v
            time.sleep(self.interval_s)

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        v = read_drm_vram_used_mib()
        if v is not None and (self.peak_mib is None or v > self.peak_mib):
            self.peak_mib = v
        return self.peak_mib


def summarize_vals(vals: Sequence[float], digits: int = 3) -> Dict[str, float]:
    arr = np.asarray(list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"median": 0.0, "mean": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": round(float(np.median(arr)), digits),
        "mean": round(float(np.mean(arr)), digits),
        "p95": round(float(np.percentile(arr, 95)), digits),
        "p99": round(float(np.percentile(arr, 99)), digits),
        "min": round(float(np.min(arr)), digits),
        "max": round(float(np.max(arr)), digits),
    }


def _stat_trials(vals: Sequence[float], digits: int = 3) -> Dict[str, float]:
    arr = np.asarray(list(vals), dtype=np.float64)
    return {
        "median": round(float(np.median(arr)), digits),
        "min": round(float(np.min(arr)), digits),
        "max": round(float(np.max(arr)), digits),
    }


async def run_one_vllm_request(
    engine: Any,
    prompt_token_ids: Sequence[int],
    max_tokens: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream one deterministic greedy request through AsyncLLMEngine and record exact TTFT & ITLs."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=int(max_tokens),
        ignore_eos=True,
        seed=int(seed),
    )
    req_id = f"bench-{uuid.uuid4().hex}"
    prompt = TokensPrompt(prompt_token_ids=[int(t) for t in prompt_token_ids])

    t_start = time.perf_counter()
    first_tok_t: Optional[float] = None
    last_tok_t: Optional[float] = None
    prev_n = 0
    itls_ms: List[float] = []
    yield_events = 0
    multi_token_yields = 0
    final_output: Any = None

    async for out in engine.generate(prompt, sp, req_id):
        now = time.perf_counter()
        final_output = out
        cur_ids = out.outputs[0].token_ids if out.outputs else ()
        n_cur = len(cur_ids)
        if n_cur > prev_n:
            yield_events += 1
            delta_n = n_cur - prev_n
            if first_tok_t is None:
                first_tok_t = now
                last_tok_t = now
                if delta_n > 1:
                    multi_token_yields += 1
                    # Keep ITLs accurate if first yield delivered >1 tokens
                    for _ in range(delta_n - 1):
                        itls_ms.append(0.0)
            else:
                assert last_tok_t is not None
                dt_ms = (now - last_tok_t) * 1000.0
                if delta_n > 1:
                    multi_token_yields += 1
                per_tok_ms = dt_ms / delta_n
                for _ in range(delta_n):
                    itls_ms.append(per_tok_ms)
                last_tok_t = now
            prev_n = n_cur

    t_end = time.perf_counter()
    assert final_output is not None and first_tok_t is not None and last_tok_t is not None
    tok_ids = [int(t) for t in final_output.outputs[0].token_ids]
    text = str(final_output.outputs[0].text)
    ttft_ms = (first_tok_t - t_start) * 1000.0
    decode_wall_ms = (t_end - first_tok_t) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    n_decode = max(len(tok_ids) - 1, 0)
    mean_tpot_ms = decode_wall_ms / max(n_decode, 1)
    decode_tok_s = (n_decode / (decode_wall_ms / 1000.0)) if decode_wall_ms > 0 else 0.0

    itl_summary = summarize_vals(itls_ms)
    return {
        "prompt_tokens": len(prompt_token_ids),
        "output_tokens": len(tok_ids),
        "decode_steps": n_decode,
        "ttft_ms": round(ttft_ms, 3),
        "prefill_tok_per_s": round(len(prompt_token_ids) / (ttft_ms / 1000.0), 2) if ttft_ms > 0 else 0.0,
        "decode_wall_ms": round(decode_wall_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "mean_tpot_ms": round(mean_tpot_ms, 3),
        "decode_tok_per_s": round(decode_tok_s, 2),
        "itl_median_ms": itl_summary["median"],
        "itl_p95_ms": itl_summary["p95"],
        "itl_p99_ms": itl_summary["p99"],
        "yield_events": yield_events,
        "multi_token_yields": multi_token_yields,
        "token_ids": tok_ids,
        "text": text,
    }


async def _reset_prefix_cache_if_supported(engine: Any) -> bool:
    if hasattr(engine, "reset_prefix_cache"):
        try:
            res = engine.reset_prefix_cache()
            if inspect.isawaitable(res):
                await res
            return True
        except Exception as exc:
            print(f"[vLLM] reset_prefix_cache unavailable/failed ({exc}); falling back to token salt.", flush=True)
            return False
    return False


def _load_m1_reference_tokens() -> Dict[int, List[int]]:
    m1_path = Path("/workspace/results/m1_alignment.json")
    if not m1_path.exists():
        return {}
    d1 = json.loads(m1_path.read_text(encoding="utf-8"))
    out: Dict[int, List[int]] = {}
    for key, expected_len in [("short_512", 512), ("long_8k", 8192)]:
        case = d1.get("cases", {}).get(key)
        if case and "per_step" in case:
            out[expected_len] = [int(s["native_token_id"]) for s in case["per_step"]]
    return out


def _build_engine(
    model_path: str,
    enforce_eager: bool,
    enable_prefix_caching: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    engine_gen: str = "v1",
    block_size: Optional[int] = None,
) -> tuple[Any, Dict[str, Any]]:
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    is_v0 = engine_gen == "v0"
    eff_block_size = int(block_size) if block_size is not None else (64 if is_v0 else 16)
    vram_idle = read_drm_vram_used_mib()
    t_init0 = time.perf_counter()
    eargs_kwargs: Dict[str, Any] = {
        "model": model_path,
        "tokenizer": model_path,
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "block_size": eff_block_size,
        "enforce_eager": bool(enforce_eager),
        "enable_prefix_caching": bool(enable_prefix_caching),
        "seed": 42,
    }
    if is_v0:
        eargs_kwargs["enable_chunked_prefill"] = False
        eargs_kwargs["max_num_batched_tokens"] = int(max_model_len)
    else:
        eargs_kwargs["enable_chunked_prefill"] = True

    eargs = AsyncEngineArgs(**eargs_kwargs)
    engine = AsyncLLMEngine.from_engine_args(eargs)
    init_s = time.perf_counter() - t_init0
    vram_post_init = read_drm_vram_used_mib()
    info = {
        "engine_gen": engine_gen,
        "block_size": eff_block_size,
        "init_seconds": round(init_s, 2),
        "vram_idle_mib": vram_idle,
        "vram_post_init_mib": vram_post_init,
        "enforce_eager": enforce_eager,
        "enable_prefix_caching": enable_prefix_caching,
        "enable_chunked_prefill": eargs_kwargs["enable_chunked_prefill"],
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
    }
    return engine, info


async def run_mode_latency_and_recall(
    mode_name: str,
    model_path: str,
    enforce_eager: bool,
    include_recall: bool,
    engine_gen: str = "v1",
    seq_lengths: Sequence[int] = (512, 8192, 16384, 32768),
    num_repeats: int = 3,
    decode_steps: int = 32,
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    m1_refs = _load_m1_reference_tokens()

    engine, init_info = _build_engine(
        model_path=model_path,
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        max_model_len=33024,
        gpu_memory_utilization=0.80 if engine_gen == "v0" else 0.85,
        engine_gen=engine_gen,
    )

    # Untimed warmup across short and 32K prompt lengths to trigger Triton JIT / kernel selection
    print(f"[vLLM {mode_name}] Running untimed warmup (64 + 32768)...", flush=True)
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
            for rep in range(num_repeats):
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
            f"[vLLM {mode_name}] seq={seq_len}: TTFT={ttft_stat['median']}ms, "
            f"ITL_med={itl_med_stat['median']}ms (mean_tpot={mean_tpot_stat['median']}ms, "
            f"p95={itl_p95_stat['median']}ms), {tok_s_stat['median']} tok/s, vram_pk={peak_vram}MiB, "
            f"match={match_info}",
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
                f"[vLLM {mode_name}] Exp-2 Recall {ctx_label}: recall={recall_val:.4f} "
                f"(F={r_rec['bucket_recall']['front']}, M={r_rec['bucket_recall']['middle']}, "
                f"B={r_rec['bucket_recall']['back']}), TTFT={r_rec['ttft_med_ms']}ms, "
                f"ITL_med={r_rec['tpot_itl_med_ms']}ms",
                flush=True,
            )

    if hasattr(engine, "shutdown"):
        engine.shutdown()

    return {
        "engine_info": init_info,
        "latency_records": latency_records,
        "recall_records": recall_records,
    }


async def run_mode_prefix_cache(
    model_path: str,
    num_repeats: int = 3,
    engine_gen: str = "v1",
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    engine, init_info = _build_engine(
        model_path=model_path,
        enforce_eager=False,
        enable_prefix_caching=True,
        max_model_len=24576,
        gpu_memory_utilization=0.80 if engine_gen == "v0" else 0.85,
        engine_gen=engine_gen,
    )

    # Warmup short request then reset prefix cache cleanly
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
            # If reset wasn't supported on a future build, salt token 0 slightly per repeat;
            # here vLLM 0.9.2 exposes reset_prefix_cache(), so keep exact identical tokens when reset succeeds.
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
        f"[vLLM prefix_cache] session={summary['session_total_ms']['median']}ms, "
        f"req0_ttft={summary['req0_cold_ttft_ms']['median']}ms -> "
        f"req1_5_ttft={summary['req1_5_cached_ttft_ms']['median']}ms, "
        f"recall={summary['mean_fact_recall']}",
        flush=True,
    )
    if hasattr(engine, "shutdown"):
        engine.shutdown()

    return summary


def write_csv(payload: Dict[str, Any], csv_path: Path) -> None:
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
    for mode_key in (
        "vllm_v1_triton_graph",
        "vllm_v0_flash_graph",
        "vllm_v0_flash_eager",
        "vllm_graph",
        "vllm_eager",
    ):
        block = payload.get(mode_key, {})
        if not isinstance(block, dict) or block.get("status") == "error":
            continue
        for r in block.get("latency_records", []):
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
        for r in block.get("recall_records", []):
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
    for pc_key in ("vllm_v0_prefix_cache", "vllm_prefix_cache"):
        pc = payload.get(pc_key)
        if isinstance(pc, dict) and pc.get("status") != "error" and "per_request" in pc:
            rows.append(
                {
                    "mode": pc_key,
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
    parser = argparse.ArgumentParser(description="Benchmark vLLM 0.9.2 on Hygon K100_AI vs baselines.")
    parser.add_argument(
        "--mode",
        choices=(
            "graph",
            "eager",
            "prefix_cache",
            "all",
            "v0_graph",
            "v0_eager",
            "v0_prefix_cache",
            "resume_from_v1_graph",
        ),
        default="all",
    )
    parser.add_argument("--model", default="/models/Qwen3-8B")
    parser.add_argument("--part-out", default="")
    parser.add_argument("--json-out", default="/workspace/results/vllm_comparison.json")
    parser.add_argument("--csv-out", default="/workspace/results/vllm_comparison.csv")
    args = parser.parse_args()

    if args.mode in ("all", "resume_from_v1_graph"):
        tmp_dir = Path("/workspace/logs/vllm_parts")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        merged: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_path": args.model,
            "dtype": "bfloat16",
            "seed": 42,
            "vllm_version": __import__("vllm").__version__,
        }

        if args.mode == "resume_from_v1_graph":
            v1_graph_file = tmp_dir / "graph.json"
            if v1_graph_file.exists():
                merged["vllm_v1_triton_graph"] = json.loads(v1_graph_file.read_text(encoding="utf-8"))
                print(f"[vLLM Bench] Reusing existing {v1_graph_file} as vllm_v1_triton_graph.", flush=True)
            bs16_bug_file = tmp_dir / "v0_bs16_bug_graph.json"
            if bs16_bug_file.exists():
                merged["vllm_v0_bs16_bug_note"] = json.loads(bs16_bug_file.read_text(encoding="utf-8"))
            schedule_modes = [
                ("v0_graph", "vllm_v0_flash_graph", {"VLLM_USE_V1": "0"}),
                ("v0_eager", "vllm_v0_flash_eager", {"VLLM_USE_V1": "0"}),
                ("v0_prefix_cache", "vllm_v0_prefix_cache", {"VLLM_USE_V1": "0"}),
            ]
        else:
            schedule_modes = [
                ("graph", "vllm_graph", {}),
                ("eager", "vllm_eager", {}),
                ("prefix_cache", "vllm_prefix_cache", {}),
            ]

        for sub_mode, key, extra_env in schedule_modes:
            part_file = tmp_dir / f"{sub_mode}.json"
            if args.mode == "resume_from_v1_graph" and part_file.exists():
                print(f"[vLLM Bench] Reusing completed {part_file} for {key}.", flush=True)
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
            env = {**os.environ, **extra_env}
            print(f"[vLLM Bench] Launching isolated subprocess for mode={sub_mode} (env={extra_env})...", flush=True)
            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode != 0:
                merged[key] = {"status": "error", "returncode": int(proc.returncode)}
                raise RuntimeError(f"Subprocess mode={sub_mode} exited with code {proc.returncode}")
            merged[key] = json.loads(part_file.read_text(encoding="utf-8"))

        j_out = Path(args.json_out)
        c_out = Path(args.csv_out)
        j_out.parent.mkdir(parents=True, exist_ok=True)
        j_out.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_csv(merged, c_out)
        print(f"[vLLM Bench] Saved {j_out} & {c_out}", flush=True)
        return 0

    if args.mode == "graph":
        res = asyncio.run(
            run_mode_latency_and_recall("vllm_graph", args.model, enforce_eager=False, include_recall=True, engine_gen="v1")
        )
    elif args.mode == "eager":
        res = asyncio.run(
            run_mode_latency_and_recall("vllm_eager", args.model, enforce_eager=True, include_recall=False, engine_gen="v1")
        )
    elif args.mode == "prefix_cache":
        res = asyncio.run(run_mode_prefix_cache(args.model, num_repeats=3, engine_gen="v1"))
    elif args.mode == "v0_graph":
        res = asyncio.run(
            run_mode_latency_and_recall("vllm_v0_flash_graph", args.model, enforce_eager=False, include_recall=True, engine_gen="v0")
        )
    elif args.mode == "v0_eager":
        res = asyncio.run(
            run_mode_latency_and_recall("vllm_v0_flash_eager", args.model, enforce_eager=True, include_recall=False, engine_gen="v0")
        )
    else:
        res = asyncio.run(run_mode_prefix_cache(args.model, num_repeats=3, engine_gen="v0"))

    if args.part_out:
        p = Path(args.part_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
