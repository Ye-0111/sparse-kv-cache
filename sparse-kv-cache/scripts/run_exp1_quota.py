#!/usr/bin/env python3
"""Exp-1: 32K steady-state HBM quota sweep (100/50/25/12.5%) + 8K/16K fallback inflection points."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from m1_verify_alignment import (  # noqa: E402
    build_exact_length_prompt,
    run_native_hf,
    summarize_tpot,
)
from m2_verify_tiers_sw import _to_vocab_1d  # noqa: E402
from tiered_kv import TieredKVConfig, TieredKVEngine  # noqa: E402

MIB = 1024 ** 2


def _stat_3(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(vals), dtype=np.float64)
    return {
        "median": round(float(np.median(arr)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def run_single_engine_trial(
    model: Any,
    kv_cfg: TieredKVConfig,
    prompt_ids: torch.Tensor,
    decode_steps: int,
    tokenizer: Any,
) -> Dict[str, Any]:
    """Run one timed TieredKVEngine trial (Prefill -> Archive & Switch -> Decode) with cleanup."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    engine = TieredKVEngine(model=model, config=kv_cfg, device="cuda")
    tokens: List[int] = []
    tpot_ms: List[float] = []

    try:
        torch.cuda.synchronize()
        e2e_t0 = time.perf_counter()
        _, next_tok = engine.prefill(prompt_ids, seq_id=0)
        tokens.append(next_tok)

        cur_tok = next_tok
        for _ in range(decode_steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, next_tok = engine.decode_step(cur_tok)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            tpot_ms.append((t1 - t0) * 1000.0)
            tokens.append(next_tok)
            cur_tok = next_tok

        torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - e2e_t0) * 1000.0
        prof = engine.profiler.summary()
        preview = tokenizer.decode(tokens, skip_special_tokens=False)
        tpot_arr = np.asarray(tpot_ms, dtype=np.float64)
        return {
            "status": "ok",
            "valid_steps": decode_steps,
            "tokens": tokens,
            "contains_think_tag": ("<think>" in preview or "</think>" in preview),
            "e2e_total_ms": round(e2e_ms, 2),
            "tpot_summary": {
                **summarize_tpot(tpot_ms),
                "p99_ms": round(float(np.percentile(tpot_arr, 99)), 3),
            },
            "profiler": prof,
        }
    finally:
        engine.cleanup()
        if kv_cfg.ssd_cache_dir:
            shutil.rmtree(kv_cfg.ssd_cache_dir, ignore_errors=True)
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def run_single_native_trial(
    model: Any,
    prompt_ids: torch.Tensor,
    decode_steps: int,
    tokenizer: Any,
) -> Dict[str, Any]:
    """Run one timed Native HF baseline trial matching Exp-1 metric structure."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = run_native_hf(model, prompt_ids, decode_steps=decode_steps)
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    p = res["perf"]
    preview = tokenizer.decode(res["tokens"], skip_special_tokens=False)
    return {
        "status": "ok",
        "valid_steps": decode_steps,
        "tokens": res["tokens"],
        "contains_think_tag": ("<think>" in preview or "</think>" in preview),
        "e2e_total_ms": round(e2e_ms, 2),
        "tpot_summary": {
            **p["tpot"],
            "p99_ms": None,
        },
        "profiler": {
            "memory_mib": {
                "init_allocated_mib": 15624.61,
                "init_reserved_mib": 15770.0,
                "prefill_peak_allocated_mib": p["prefill_peak_allocated_mib"],
                "prefill_peak_reserved_mib": p["prefill_peak_reserved_mib"],
                "post_prefill_allocated_mib": p["post_prefill_allocated_mib"],
                "post_prefill_reserved_mib": p["prefill_peak_reserved_mib"],
                "switch_peak_allocated_mib": p["post_prefill_allocated_mib"],
                "switch_peak_reserved_mib": p["prefill_peak_reserved_mib"],
                "post_switch_allocated_mib": p["post_prefill_allocated_mib"],
                "post_switch_reserved_mib": p["prefill_peak_reserved_mib"],
                "decode_peak_allocated_mib": p["decode_peak_allocated_mib"],
                "decode_peak_reserved_mib": p["decode_peak_reserved_mib"],
                "e2e_peak_allocated_mib": p["e2e_peak_allocated_mib"],
                "e2e_peak_reserved_mib": p["e2e_peak_reserved_mib"],
            },
            "tier_hits": {
                "hbm_hits": decode_steps,
                "ram_hits": 0,
                "ssd_hits": 0,
                "total_lookups": decode_steps,
                "hbm_hit_rate": 1.0,
                "ram_hit_rate": 0.0,
                "ssd_hit_rate": 0.0,
            },
            "traffic": {
                "d2h_mib": 0.0,
                "h2d_mib": 0.0,
                "ram_to_ssd_mib": 0.0,
                "ssd_to_ram_mib": 0.0,
            },
            "hbm_slot_reuse_count": 0,
            "fallback_full_steps": 0,
            "latency_ms": {
                "t_prefill_ms": p["prefill_ms"],
                "t_archive_switch_ms": 0.0,
                "t_select": {"median_ms": 0.0},
                "t_evict_d2h": {"median_ms": 0.0},
                "t_fetch_ssd_to_ram": {"median_ms": 0.0},
                "t_fetch_ram_to_hbm": {"median_ms": 0.0},
                "t_attention_and_mlp": {"median_ms": p["tpot"]["median_ms"]},
                "t_sync_wait": {"median_ms": 0.0},
                "t_step_total": {"median_ms": p["tpot"]["median_ms"]},
            },
        },
    }


def aggregate_trials(
    context_label: str,
    seq_len: int,
    quota_label: str,
    quota_ratio: float,
    hbm_max_blocks: int,
    ram_max_blocks: int,
    method: str,
    trials: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate 3 timed repeats cleanly into median + min/max summary."""
    first = trials[0]
    mems = [t["profiler"]["memory_mib"] for t in trials]
    lats = [t["profiler"]["latency_ms"] for t in trials]
    hits = [t["profiler"]["tier_hits"] for t in trials]
    traf = [t["profiler"]["traffic"] for t in trials]
    tpots = [t["tpot_summary"] for t in trials]

    summary = {
        "context_label": context_label,
        "seq_len": seq_len,
        "quota_label": quota_label,
        "quota_ratio": quota_ratio,
        "hbm_max_blocks": hbm_max_blocks,
        "ram_max_blocks": ram_max_blocks,
        "method": method,
        "status": "ok",
        "num_repeats": len(trials),
        "valid_steps": first["valid_steps"],
        "contains_think_tag": any(t["contains_think_tag"] for t in trials),
        "tokens_first_trial": first["tokens"],
        "memory_mib": {
            "prefill_peak_allocated": _stat_3([m["prefill_peak_allocated_mib"] for m in mems]),
            "prefill_peak_reserved": _stat_3([m["prefill_peak_reserved_mib"] for m in mems]),
            "switch_peak_allocated": _stat_3([m["switch_peak_allocated_mib"] for m in mems]),
            "switch_peak_reserved": _stat_3([m["switch_peak_reserved_mib"] for m in mems]),
            "post_switch_allocated": _stat_3([m["post_switch_allocated_mib"] for m in mems]),
            "decode_peak_allocated": _stat_3([m["decode_peak_allocated_mib"] for m in mems]),
            "decode_peak_reserved": _stat_3([m["decode_peak_reserved_mib"] for m in mems]),
            "e2e_peak_allocated": _stat_3([m["e2e_peak_allocated_mib"] for m in mems]),
            "e2e_peak_reserved": _stat_3([m["e2e_peak_reserved_mib"] for m in mems]),
        },
        "tpot_ms": {
            "median": _stat_3([tp["median_ms"] for tp in tpots]),
            "p95": _stat_3([tp["p95_ms"] for tp in tpots]),
            "p99": _stat_3([tp["p99_ms"] for tp in tpots])
            if all(tp.get("p99_ms") is not None for tp in tpots)
            else None,
        },
        "latency_ms": {
            "prefill_ms": _stat_3([l["t_prefill_ms"] for l in lats]),
            "archive_switch_ms": _stat_3([l["t_archive_switch_ms"] for l in lats]),
            "e2e_total_ms": _stat_3([t["e2e_total_ms"] for t in trials]),
            "t_select_med": _stat_3([l["t_select"]["median_ms"] for l in lats]),
            "t_evict_d2h_med": _stat_3([l["t_evict_d2h"]["median_ms"] for l in lats]),
            "t_fetch_ssd_to_ram_med": _stat_3([l["t_fetch_ssd_to_ram"]["median_ms"] for l in lats]),
            "t_fetch_ram_to_hbm_med": _stat_3([l["t_fetch_ram_to_hbm"]["median_ms"] for l in lats]),
            "t_attention_and_mlp_med": _stat_3([l["t_attention_and_mlp"]["median_ms"] for l in lats]),
            "t_sync_wait_med": _stat_3([l["t_sync_wait"]["median_ms"] for l in lats]),
        },
        "tier_rates": {
            "hbm_hit_rate": _stat_3([h["hbm_hit_rate"] for h in hits]),
            "ram_hit_rate": _stat_3([h["ram_hit_rate"] for h in hits]),
            "ssd_hit_rate": _stat_3([h["ssd_hit_rate"] for h in hits]),
        },
        "traffic_mib": {
            "d2h_mib": _stat_3([tr["d2h_mib"] for tr in traf]),
            "h2d_mib": _stat_3([tr["h2d_mib"] for tr in traf]),
            "ram_to_ssd_mib": _stat_3([tr["ram_to_ssd_mib"] for tr in traf]),
            "ssd_to_ram_mib": _stat_3([tr["ssd_to_ram_mib"] for tr in traf]),
        },
        "hbm_slot_reuse_count": int(np.median([t["profiler"]["hbm_slot_reuse_count"] for t in trials])),
        "fallback_full_steps": int(np.median([t["profiler"]["fallback_full_steps"] for t in trials])),
    }
    return summary


def run_benchmark_entry(
    model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    cfg: Dict[str, Any],
    context_label: str,
    seq_len: int,
    quota_label: str,
    quota_ratio: float,
    hbm_max_blocks: int,
    ram_max_blocks: int,
    ssd_dir: Optional[str],
    method: str,
    policy_opts: Dict[str, Any],
    decode_steps: int,
    num_repeats: int,
) -> Dict[str, Any]:
    """Run either native_hf or TieredKVEngine for num_repeats trials (catching capacity_exceeded cleanly)."""
    if method == "proto_full":
        probe_cfg = TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": cfg["kv_spec"],
                "hbm_max_blocks": hbm_max_blocks,
                "ram_max_blocks": 0,
                "selection_policy": "full",
                "adaptive_full_fallback": False,
                "seed": cfg["seed"],
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
            }
        )
        num_blocks = (seq_len + int(cfg["kv_spec"]["block_size"]) - 1) // int(cfg["kv_spec"]["block_size"])
        if num_blocks > hbm_max_blocks:
            return {
                "context_label": context_label,
                "seq_len": seq_len,
                "quota_label": quota_label,
                "quota_ratio": quota_ratio,
                "hbm_max_blocks": hbm_max_blocks,
                "ram_max_blocks": ram_max_blocks,
                "method": method,
                "status": "capacity_exceeded",
                "num_repeats": 0,
                "valid_steps": 0,
                "error": f"seq_len={seq_len} needs {num_blocks} blocks > hbm_max_blocks={hbm_max_blocks}",
            }

    trials: List[Dict[str, Any]] = []
    for rep_idx in range(num_repeats):
        if method == "native_hf":
            res = run_single_native_trial(model, prompt_ids, decode_steps, tokenizer)
        else:
            kv_cfg = TieredKVConfig.from_dict(
                {
                    "model_path": cfg["model_path"],
                    "kv_spec": cfg["kv_spec"],
                    "hbm_max_blocks": hbm_max_blocks,
                    "ram_max_blocks": ram_max_blocks,
                    "ssd_cache_dir": ssd_dir,
                    "ssd_io_mode": cfg["ssd_io_mode"],
                    "seed": cfg["seed"],
                    "enable_thinking": cfg["enable_thinking"],
                    "do_sample": cfg["do_sample"],
                    **policy_opts,
                }
            )
            try:
                res = run_single_engine_trial(model, kv_cfg, prompt_ids, decode_steps, tokenizer)
            except RuntimeError as exc:
                if ssd_dir:
                    shutil.rmtree(ssd_dir, ignore_errors=True)
                return {
                    "context_label": context_label,
                    "seq_len": seq_len,
                    "quota_label": quota_label,
                    "quota_ratio": quota_ratio,
                    "hbm_max_blocks": hbm_max_blocks,
                    "ram_max_blocks": ram_max_blocks,
                    "method": method,
                    "status": "capacity_exceeded",
                    "num_repeats": rep_idx,
                    "valid_steps": 0,
                    "error": str(exc),
                }
        trials.append(res)

    return aggregate_trials(
        context_label=context_label,
        seq_len=seq_len,
        quota_label=quota_label,
        quota_ratio=quota_ratio,
        hbm_max_blocks=hbm_max_blocks,
        ram_max_blocks=ram_max_blocks,
        method=method,
        trials=trials,
    )


def write_csv(rows: Sequence[Dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "context_label",
        "seq_len",
        "quota_label",
        "quota_ratio",
        "hbm_max_blocks",
        "ram_max_blocks",
        "method",
        "status",
        "num_repeats",
        "valid_steps",
        "prefill_peak_alloc_mib",
        "switch_peak_alloc_mib",
        "post_switch_alloc_mib",
        "decode_peak_alloc_mib",
        "decode_peak_res_mib",
        "e2e_peak_alloc_mib",
        "e2e_peak_res_mib",
        "tpot_med_ms",
        "tpot_p95_ms",
        "prefill_ms",
        "archive_switch_ms",
        "e2e_total_ms",
        "t_attn_mlp_med_ms",
        "t_select_med_ms",
        "t_evict_d2h_med_ms",
        "t_fetch_ssd_med_ms",
        "t_fetch_ram_med_ms",
        "hbm_hit_rate",
        "ram_hit_rate",
        "ssd_hit_rate",
        "d2h_mib",
        "h2d_mib",
        "ram_to_ssd_mib",
        "ssd_to_ram_mib",
        "hbm_slot_reuse",
        "fallback_full_steps",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            if r["status"] != "ok":
                writer.writerow(
                    {
                        "context_label": r["context_label"],
                        "seq_len": r["seq_len"],
                        "quota_label": r["quota_label"],
                        "quota_ratio": r["quota_ratio"],
                        "hbm_max_blocks": r["hbm_max_blocks"],
                        "ram_max_blocks": r["ram_max_blocks"],
                        "method": r["method"],
                        "status": r["status"],
                        "num_repeats": r["num_repeats"],
                        "valid_steps": r["valid_steps"],
                    }
                )
                continue
            mem = r["memory_mib"]
            tp = r["tpot_ms"]
            lat = r["latency_ms"]
            tr = r["tier_rates"]
            tf = r["traffic_mib"]
            writer.writerow(
                {
                    "context_label": r["context_label"],
                    "seq_len": r["seq_len"],
                    "quota_label": r["quota_label"],
                    "quota_ratio": r["quota_ratio"],
                    "hbm_max_blocks": r["hbm_max_blocks"],
                    "ram_max_blocks": r["ram_max_blocks"],
                    "method": r["method"],
                    "status": r["status"],
                    "num_repeats": r["num_repeats"],
                    "valid_steps": r["valid_steps"],
                    "prefill_peak_alloc_mib": mem["prefill_peak_allocated"]["median"],
                    "switch_peak_alloc_mib": mem["switch_peak_allocated"]["median"],
                    "post_switch_alloc_mib": mem["post_switch_allocated"]["median"],
                    "decode_peak_alloc_mib": mem["decode_peak_allocated"]["median"],
                    "decode_peak_res_mib": mem["decode_peak_reserved"]["median"],
                    "e2e_peak_alloc_mib": mem["e2e_peak_allocated"]["median"],
                    "e2e_peak_res_mib": mem["e2e_peak_reserved"]["median"],
                    "tpot_med_ms": tp["median"]["median"],
                    "tpot_p95_ms": tp["p95"]["median"],
                    "prefill_ms": lat["prefill_ms"]["median"],
                    "archive_switch_ms": lat["archive_switch_ms"]["median"],
                    "e2e_total_ms": lat["e2e_total_ms"]["median"],
                    "t_attn_mlp_med_ms": lat["t_attention_and_mlp_med"]["median"],
                    "t_select_med_ms": lat["t_select_med"]["median"],
                    "t_evict_d2h_med_ms": lat["t_evict_d2h_med"]["median"],
                    "t_fetch_ssd_med_ms": lat["t_fetch_ssd_to_ram_med"]["median"],
                    "t_fetch_ram_med_ms": lat["t_fetch_ram_to_hbm_med"]["median"],
                    "hbm_hit_rate": tr["hbm_hit_rate"]["median"],
                    "ram_hit_rate": tr["ram_hit_rate"]["median"],
                    "ssd_hit_rate": tr["ssd_hit_rate"]["median"],
                    "d2h_mib": tf["d2h_mib"]["median"],
                    "h2d_mib": tf["h2d_mib"]["median"],
                    "ram_to_ssd_mib": tf["ram_to_ssd_mib"]["median"],
                    "ssd_to_ram_mib": tf["ssd_to_ram_mib"]["median"],
                    "hbm_slot_reuse": r["hbm_slot_reuse_count"],
                    "fallback_full_steps": r["fallback_full_steps"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M4 Exp-1: 32K Quota Sweep + 8K/16K Inflection.")
    parser.add_argument("--config", default="/workspace/configs/exp1_quota_sweep.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    num_repeats = int(cfg["num_repeats"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    print("[Exp-1] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # Untimed GPU warmup (rocBLAS & CK FlashAttention compilation)
    warm_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=bool(cfg["enable_thinking"]))
    _ = run_single_native_trial(model, warm_ids, 2, tokenizer)
    _ = run_single_engine_trial(
        model,
        TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": cfg["kv_spec"],
                "hbm_max_blocks": 8,
                "ram_max_blocks": 8,
                "selection_policy": "dynamic_layer0",
                "k_budget": 4,
                "sink_blocks": 1,
                "recent_window_blocks": 1,
                "seed": seed,
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
            }
        ),
        warm_ids,
        2,
        tokenizer,
    )

    records: List[Dict[str, Any]] = []
    full_32k_tokens: Optional[List[int]] = None
    streaming_alignment_checks: Dict[str, Any] = {}

    try:
        # 1. Main 32K Sweep
        s32 = cfg["sweep_32k"]
        seq32 = int(s32["seq_len"])
        dec32 = int(s32["decode_steps"])
        dec_stream = int(s32["streaming_decode_steps"])
        prompt32 = build_exact_length_prompt(tokenizer, seq32, enable_thinking=bool(cfg["enable_thinking"]))

        print("[Exp-1] Running 32k native_hf baseline (3 repeats)...", flush=True)
        nat32 = run_benchmark_entry(
            model, tokenizer, prompt32, cfg, "32k", seq32, "native", 1.0, 2080, 0, None,
            "native_hf", {}, dec32, num_repeats
        )
        records.append(nat32)
        print(
            f"[Exp-1] 32k native_hf: decode_pk={nat32['memory_mib']['decode_peak_allocated']['median']} MiB, "
            f"tpot_med={nat32['tpot_ms']['median']['median']} ms",
            flush=True,
        )

        for q in s32["quotas"]:
            q_lbl = str(q["label"])
            q_ratio = float(q["ratio"])
            hbm_b = int(q["hbm_max_blocks"])
            ram_b = int(q["ram_max_blocks"])
            ssd_base = f"/workspace/ssd_cache_exp1_32k_{q_lbl}" if q["use_ssd"] else None

            method_specs = [
                ("proto_full", {"selection_policy": "full", "adaptive_full_fallback": False}, dec32, None),
            ]
            if q_ratio < 1.0:
                method_specs.append(
                    (
                        "proto_full_streaming",
                        {"selection_policy": "full_streaming", "adaptive_full_fallback": True, "sink_blocks": 4},
                        dec_stream,
                        f"{ssd_base}_stream" if ssd_base else None,
                    )
                )
            method_specs.extend(
                [
                    (
                        "sliding_window",
                        {
                            "selection_policy": "sliding_window",
                            "adaptive_full_fallback": True,
                            "sink_blocks": 4,
                            "recent_window_blocks": min(256, hbm_b - 5),
                            "k_budget": min(261, hbm_b),
                        },
                        dec32,
                        f"{ssd_base}_sw" if ssd_base else None,
                    ),
                    (
                        "dynamic_layer0_k100",
                        {
                            "selection_policy": "dynamic_layer0",
                            "adaptive_full_fallback": True,
                            "sink_blocks": 4,
                            "recent_window_blocks": 28,
                            "k_budget": hbm_b,
                        },
                        dec32,
                        f"{ssd_base}_dyn100" if ssd_base else None,
                    ),
                    (
                        "dynamic_layer0_k50",
                        {
                            "selection_policy": "dynamic_layer0",
                            "adaptive_full_fallback": True,
                            "sink_blocks": 4,
                            "recent_window_blocks": 28,
                            "k_budget": max(64, hbm_b // 2),
                        },
                        dec32,
                        f"{ssd_base}_dyn50" if ssd_base else None,
                    ),
                ]
            )

            for m_name, p_opts, d_steps, m_ssd in method_specs:
                print(
                    f"[Exp-1] Running 32k quota={q_lbl} ({hbm_b} HBM / {ram_b} RAM) method={m_name}...",
                    flush=True,
                )
                rec = run_benchmark_entry(
                    model, tokenizer, prompt32, cfg, "32k", seq32, q_lbl, q_ratio,
                    hbm_b, ram_b, m_ssd, m_name, p_opts, d_steps, num_repeats
                )
                records.append(rec)
                if m_name == "proto_full" and q_lbl == "100pct" and rec["status"] == "ok":
                    full_32k_tokens = rec["tokens_first_trial"]
                if m_name == "proto_full_streaming" and rec["status"] == "ok" and full_32k_tokens is not None:
                    s_toks = rec["tokens_first_trial"]
                    matches = sum(1 for a, b in zip(full_32k_tokens[: len(s_toks)], s_toks) if a == b)
                    streaming_alignment_checks[q_lbl] = {
                        "matches": matches,
                        "total": len(s_toks),
                        "exact_match": matches == len(s_toks),
                    }
                    print(f"[Exp-1]   proto_full_streaming vs proto_full align ({q_lbl}): {matches}/{len(s_toks)}", flush=True)
                if rec["status"] == "ok":
                    print(
                        f"[Exp-1]   decode_pk={rec['memory_mib']['decode_peak_allocated']['median']} MiB, "
                        f"tpot_med={rec['tpot_ms']['median']['median']} ms, "
                        f"fb={rec['fallback_full_steps']}, ssd_read={rec['traffic_mib']['ssd_to_ram_mib']['median']} MiB",
                        flush=True,
                    )
                else:
                    print(f"[Exp-1]   status={rec['status']}", flush=True)

        # 2. Auxiliary 8K & 16K Inflection Checks
        for aux in cfg["inflection_aux"]:
            c_lbl = str(aux["label"])
            seq_a = int(aux["seq_len"])
            dec_a = int(aux["decode_steps"])
            prompt_a = build_exact_length_prompt(tokenizer, seq_a, enable_thinking=bool(cfg["enable_thinking"]))
            aux_cases = [
                ("native", 1.0, int(aux["full_hbm"]), 0, None, "native_hf", {}),
                (
                    "100pct",
                    1.0,
                    int(aux["full_hbm"]),
                    0,
                    None,
                    "sliding_window",
                    {"selection_policy": "sliding_window", "adaptive_full_fallback": True, "sink_blocks": 4, "recent_window_blocks": 28, "k_budget": 128},
                ),
                (
                    "100pct",
                    1.0,
                    int(aux["full_hbm"]),
                    0,
                    None,
                    "dynamic_layer0_k50",
                    {"selection_policy": "dynamic_layer0", "adaptive_full_fallback": True, "sink_blocks": 4, "recent_window_blocks": 28, "k_budget": int(aux["k_budget_50"])},
                ),
                (
                    "25pct",
                    0.25,
                    int(aux["sparse_hbm"]),
                    int(aux["sparse_ram"]),
                    f"/workspace/ssd_cache_exp1_{c_lbl}_25_sw",
                    "sliding_window",
                    {"selection_policy": "sliding_window", "adaptive_full_fallback": True, "sink_blocks": 4, "recent_window_blocks": min(256, int(aux["sparse_hbm"]) - 5), "k_budget": min(261, int(aux["sparse_hbm"]))},
                ),
                (
                    "25pct",
                    0.25,
                    int(aux["sparse_hbm"]),
                    int(aux["sparse_ram"]),
                    f"/workspace/ssd_cache_exp1_{c_lbl}_25_dyn50",
                    "dynamic_layer0_k50",
                    {"selection_policy": "dynamic_layer0", "adaptive_full_fallback": True, "sink_blocks": 4, "recent_window_blocks": 28, "k_budget": int(aux["k_budget_50"])},
                ),
            ]
            for q_lbl, q_rat, hb, rb, sd, mn, opts in aux_cases:
                print(f"[Exp-1] Running {c_lbl} quota={q_lbl} method={mn}...", flush=True)
                rec = run_benchmark_entry(
                    model, tokenizer, prompt_a, cfg, c_lbl, seq_a, q_lbl, q_rat, hb, rb, sd, mn, opts, dec_a, num_repeats
                )
                records.append(rec)
                print(
                    f"[Exp-1]   decode_pk={rec['memory_mib']['decode_peak_allocated']['median']} MiB, "
                    f"tpot_med={rec['tpot_ms']['median']['median']} ms, fb={rec['fallback_full_steps']}",
                    flush=True,
                )
    finally:
        for leftover in Path("/workspace").glob("ssd_cache_exp1_*"):
            shutil.rmtree(leftover, ignore_errors=True)

    clean_records = []
    for r in records:
        rc = dict(r)
        rc.pop("tokens_first_trial", None)
        clean_records.append(rc)

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": cfg["model_path"],
        "dtype": cfg["dtype"],
        "seed": seed,
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
        "num_repeats": num_repeats,
        "ssd_io_mode": cfg["ssd_io_mode"],
        "streaming_alignment_vs_full_32k": streaming_alignment_checks,
        "records": clean_records,
    }
    json_path = Path(cfg["outputs"]["json_path"])
    csv_path = Path(cfg["outputs"]["csv_path"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(clean_records, csv_path)
    print(f"[Exp-1] Saved {json_path} & {csv_path} (entries={len(clean_records)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
