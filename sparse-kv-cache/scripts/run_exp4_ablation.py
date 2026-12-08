#!/usr/bin/env python3
"""Exp-4: Ablations A (block_size 16/32/64), B (selection variants), and C (cold NVMe vs Page Cache)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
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

from eval_workloads import build_multineedle_prompt  # noqa: E402
from m1_verify_alignment import build_exact_length_prompt  # noqa: E402
from run_exp1_quota import aggregate_trials, run_single_engine_trial  # noqa: E402
from run_exp2_recall import run_recall_sample  # noqa: E402
from tiered_kv import TieredKVConfig  # noqa: E402


def _make_kv_spec(base_spec: Dict[str, Any], block_size: int) -> Dict[str, Any]:
    return {**base_spec, "block_size": int(block_size)}


def _run_timed_trials(
    model: Any,
    tokenizer: Any,
    kv_cfg: TieredKVConfig,
    prompt_ids: torch.Tensor,
    decode_steps: int,
    num_repeats: int,
    ctx_label: str,
    seq_len: int,
    method: str,
) -> Dict[str, Any]:
    trials = [
        run_single_engine_trial(model, kv_cfg, prompt_ids, decode_steps, tokenizer)
        for _ in range(num_repeats)
    ]
    agg = aggregate_trials(
        context_label=ctx_label,
        seq_len=seq_len,
        quota_label=method,
        quota_ratio=0.25,
        hbm_max_blocks=kv_cfg.hbm_max_blocks,
        ram_max_blocks=kv_cfg.ram_max_blocks,
        method=method,
        trials=trials,
    )
    agg.pop("tokens_first_trial", None)
    # Also retain p95/p99 of per-step I/O components for Ablation C tail diagnostics
    lats = [t["profiler"]["latency_ms"] for t in trials]
    agg["latency_tails_ms"] = {
        "t_fetch_ssd_to_ram_p95": round(float(np.median([l["t_fetch_ssd_to_ram"]["p95_ms"] for l in lats])), 3),
        "t_fetch_ssd_to_ram_p99": round(float(np.median([l["t_fetch_ssd_to_ram"]["p99_ms"] for l in lats])), 3),
        "t_fetch_ram_to_hbm_p95": round(float(np.median([l["t_fetch_ram_to_hbm"]["p95_ms"] for l in lats])), 3),
        "t_evict_d2h_p95": round(float(np.median([l["t_evict_d2h"]["p95_ms"] for l in lats])), 3),
        "tpot_max_ms": round(float(np.median([t["tpot_summary"]["max_ms"] for t in trials])), 3),
    }
    return agg


def _run_recall_eval_set(
    model: Any,
    tokenizer: Any,
    kv_cfg: TieredKVConfig,
    samples: Sequence[Dict[str, Any]],
    decode_steps: int,
) -> Dict[str, Any]:
    evals = [
        run_recall_sample(model, tokenizer, kv_cfg, s, decode_steps)["eval"]
        for s in samples
    ]
    tot_ok = sum(e["num_recalled"] for e in evals)
    tot_all = sum(e["num_total"] for e in evals)
    b_front = [e["bucket_recall"]["front"] for e in evals]
    b_mid = [e["bucket_recall"]["middle"] for e in evals]
    b_back = [e["bucket_recall"]["back"] for e in evals]
    return {
        "num_samples": len(samples),
        "fact_recall": round(tot_ok / tot_all, 4),
        "exact_match_rate": round(sum(1 for e in evals if e["exact_match"]) / len(evals), 4),
        "bucket_recall": {
            "front": round(float(np.mean(b_front)), 4),
            "middle": round(float(np.mean(b_mid)), 4),
            "back": round(float(np.mean(b_back)), 4),
        },
    }


def run_ablation_a(
    model: Any, tokenizer: Any, cfg: Dict[str, Any]
) -> List[Dict[str, Any]]:
    ab = cfg["ablation_a_block_size"]
    seq_len = int(ab["seq_len"])
    t_steps = int(ab["timing_decode_steps"])
    r_steps = int(cfg["recall_decode_steps"])
    n_samples = int(cfg["recall_num_samples"])
    n_reps = int(cfg["num_repeats"])

    prompt_t = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=bool(cfg["enable_thinking"]))
    results: List[Dict[str, Any]] = []

    for c in ab["cases"]:
        bs = int(c["block_size"])
        cname = str(c["name"])
        ssd_dir = f"/workspace/ssd_cache_exp4_a_{cname}"
        kv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": _make_kv_spec(cfg["base_kv_spec"], bs),
                "hbm_max_blocks": int(c["hbm_max_blocks"]),
                "ram_max_blocks": int(c["ram_max_blocks"]),
                "ssd_cache_dir": ssd_dir,
                "ssd_io_mode": ab["ssd_io_mode"],
                "selection_policy": "dynamic_layer0",
                "k_budget": int(c["k_budget"]),
                "sink_blocks": int(c["sink_blocks"]),
                "recent_window_blocks": int(c["recent_window_blocks"]),
                "seed": cfg["seed"],
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
            }
        )
        print(f"[Exp-4 Abl-A] Running 32K {cname} (block_size={bs}, k={c['k_budget']})...", flush=True)
        perf = _run_timed_trials(model, tokenizer, kv_cfg, prompt_t, t_steps, n_reps, "32k", seq_len, cname)
        samples = [
            build_multineedle_prompt(tokenizer, seq_len, i, block_size=bs, enable_thinking=bool(cfg["enable_thinking"]))
            for i in range(n_samples)
        ]
        recall = _run_recall_eval_set(model, tokenizer, kv_cfg, samples, r_steps)
        row = {"ablation": "A_block_size", "name": cname, "block_size": bs, "perf": perf, "recall": recall}
        results.append(row)
        print(
            f"[Exp-4 Abl-A]   {cname}: tpot_med={perf['tpot_ms']['median']['median']}ms, "
            f"t_sel={perf['latency_ms']['t_select_med']['median']}ms, "
            f"h2d={perf['traffic_mib']['h2d_mib']['median']}MiB, recall={recall['fact_recall']}",
            flush=True,
        )
    return results


def run_ablation_b(
    model: Any, tokenizer: Any, cfg: Dict[str, Any]
) -> Dict[str, List[Dict[str, Any]]]:
    ab = cfg["ablation_b_selection_variants"]
    n_reps = int(cfg["num_repeats"])
    n_samples = int(cfg["recall_num_samples"])
    r_steps = int(cfg["recall_decode_steps"])
    out: Dict[str, List[Dict[str, Any]]] = {}

    # 16K: Timing (3 repeats) + 5-sample Recall
    c16 = ab["ctx_16k"]
    seq16 = int(c16["seq_len"])
    prompt16 = build_exact_length_prompt(tokenizer, seq16, enable_thinking=bool(cfg["enable_thinking"]))
    samples16 = [
        build_multineedle_prompt(tokenizer, seq16, i, block_size=16, enable_thinking=bool(cfg["enable_thinking"]))
        for i in range(n_samples)
    ]
    rows_16: List[Dict[str, Any]] = []
    l0_h2d_16 = None
    for v in ab["variants"]:
        vname = str(v["name"])
        kv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": _make_kv_spec(cfg["base_kv_spec"], 16),
                "hbm_max_blocks": int(c16["hbm_max_blocks"]),
                "ram_max_blocks": int(c16["ram_max_blocks"]),
                "ssd_cache_dir": None,
                "k_budget": int(c16["k_budget"]),
                "sink_blocks": int(c16["sink_blocks"]),
                "recent_window_blocks": int(c16["recent_window_blocks"]),
                "seed": cfg["seed"],
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
                **v["policy_opts"],
            }
        )
        print(f"[Exp-4 Abl-B] Running 16K variant={vname}...", flush=True)
        perf = _run_timed_trials(
            model, tokenizer, kv_cfg, prompt16, int(c16["timing_decode_steps"]), n_reps, "16k", seq16, vname
        )
        h2d_val = perf["traffic_mib"]["h2d_mib"]["median"]
        if vname == "dynamic_layer0":
            l0_h2d_16 = h2d_val
        mult = round(h2d_val / max(l0_h2d_16 or h2d_val, 0.01), 2)
        recall = _run_recall_eval_set(model, tokenizer, kv_cfg, samples16, r_steps)
        rows_16.append(
            {
                "ablation": "B_variants_16k",
                "name": vname,
                "h2d_multiplier_vs_layer0": mult,
                "perf": perf,
                "recall": recall,
            }
        )
        print(
            f"[Exp-4 Abl-B]   16k/{vname}: tpot={perf['tpot_ms']['median']['median']}ms, "
            f"h2d={h2d_val}MiB ({mult}x), dec_pk={perf['memory_mib']['decode_peak_allocated']['median']}MiB, "
            f"recall={recall['fact_recall']}",
            flush=True,
        )
    out["ctx_16k"] = rows_16

    # 32K: System timing comparison (3 repeats)
    c32 = ab["ctx_32k"]
    seq32 = int(c32["seq_len"])
    prompt32 = build_exact_length_prompt(tokenizer, seq32, enable_thinking=bool(cfg["enable_thinking"]))
    rows_32: List[Dict[str, Any]] = []
    l0_h2d_32 = None
    for v in ab["variants"]:
        vname = str(v["name"])
        kv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": _make_kv_spec(cfg["base_kv_spec"], 16),
                "hbm_max_blocks": int(c32["hbm_max_blocks"]),
                "ram_max_blocks": int(c32["ram_max_blocks"]),
                "ssd_cache_dir": None,
                "k_budget": int(c32["k_budget"]),
                "sink_blocks": int(c32["sink_blocks"]),
                "recent_window_blocks": int(c32["recent_window_blocks"]),
                "seed": cfg["seed"],
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
                **v["policy_opts"],
            }
        )
        print(f"[Exp-4 Abl-B] Running 32K variant={vname}...", flush=True)
        perf = _run_timed_trials(
            model, tokenizer, kv_cfg, prompt32, int(c32["timing_decode_steps"]), n_reps, "32k", seq32, vname
        )
        h2d_val = perf["traffic_mib"]["h2d_mib"]["median"]
        if vname == "dynamic_layer0":
            l0_h2d_32 = h2d_val
        mult = round(h2d_val / max(l0_h2d_32 or h2d_val, 0.01), 2)
        rows_32.append(
            {
                "ablation": "B_variants_32k",
                "name": vname,
                "h2d_multiplier_vs_layer0": mult,
                "perf": perf,
            }
        )
        print(
            f"[Exp-4 Abl-B]   32k/{vname}: tpot={perf['tpot_ms']['median']['median']}ms, "
            f"h2d={h2d_val}MiB ({mult}x), dec_pk={perf['memory_mib']['decode_peak_allocated']['median']}MiB",
            flush=True,
        )
    out["ctx_32k"] = rows_32
    return out


def run_ablation_c(
    model: Any, tokenizer: Any, cfg: Dict[str, Any]
) -> List[Dict[str, Any]]:
    ac = cfg["ablation_c_cold_media"]
    seq_len = int(ac["seq_len"])
    n_reps = int(cfg["num_repeats"])
    prompt_c = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=bool(cfg["enable_thinking"]))
    results: List[Dict[str, Any]] = []

    for c in ac["cases"]:
        cname = str(c["name"])
        ssd_dir = f"/workspace/ssd_cache_exp4_c_{cname}" if c["use_ssd"] else None
        kv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": _make_kv_spec(cfg["base_kv_spec"], 16),
                "hbm_max_blocks": int(ac["hbm_max_blocks"]),
                "ram_max_blocks": int(c["ram_max_blocks"]),
                "ssd_cache_dir": ssd_dir,
                "ssd_io_mode": str(c["ssd_io_mode"]),
                "selection_policy": str(ac["selection_policy"]),
                "k_budget": int(ac["k_budget"]),
                "sink_blocks": int(ac["sink_blocks"]),
                "recent_window_blocks": int(ac["recent_window_blocks"]),
                "seed": cfg["seed"],
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
            }
        )
        print(f"[Exp-4 Abl-C] Running {cname} (ram={c['ram_max_blocks']}, io={c['ssd_io_mode']})...", flush=True)
        perf = _run_timed_trials(
            model, tokenizer, kv_cfg, prompt_c, int(ac["decode_steps"]), n_reps, "16k", seq_len, cname
        )
        results.append(
            {
                "ablation": "C_cold_media",
                "name": cname,
                "ssd_target_ratio": float(c["ssd_target_ratio"]),
                "ssd_io_mode": str(c["ssd_io_mode"]) if c["use_ssd"] else "none",
                "perf": perf,
            }
        )
        print(
            f"[Exp-4 Abl-C]   {cname}: tpot P50={perf['tpot_ms']['median']['median']} / "
            f"P95={perf['tpot_ms']['p95']['median']} / P99={perf['tpot_ms']['p99']['median']} ms, "
            f"ssd_rate={perf['tier_rates']['ssd_hit_rate']['median']}, ssd_mib={perf['traffic_mib']['ssd_to_ram_mib']['median']}",
            flush=True,
        )
    return results


def write_exp4_csv(
    abl_a: Sequence[Dict[str, Any]],
    abl_b: Dict[str, List[Dict[str, Any]]],
    abl_c: Sequence[Dict[str, Any]],
    csv_path: Path,
) -> None:
    fieldnames = [
        "ablation",
        "name",
        "context",
        "block_size",
        "ssd_io_mode",
        "decode_peak_alloc_mib",
        "tpot_p50_ms",
        "tpot_p95_ms",
        "tpot_p99_ms",
        "t_select_med_ms",
        "t_fetch_ssd_p50_ms",
        "t_fetch_ssd_p95_ms",
        "h2d_mib",
        "ssd_to_ram_mib",
        "ssd_hit_rate",
        "h2d_multiplier_vs_l0",
        "fact_recall",
    ]
    rows_out: List[Dict[str, Any]] = []
    for r in abl_a:
        p = r["perf"]
        rows_out.append(
            {
                "ablation": r["ablation"],
                "name": r["name"],
                "context": "32k",
                "block_size": r["block_size"],
                "ssd_io_mode": "o_direct_cold",
                "decode_peak_alloc_mib": p["memory_mib"]["decode_peak_allocated"]["median"],
                "tpot_p50_ms": p["tpot_ms"]["median"]["median"],
                "tpot_p95_ms": p["tpot_ms"]["p95"]["median"],
                "tpot_p99_ms": p["tpot_ms"]["p99"]["median"],
                "t_select_med_ms": p["latency_ms"]["t_select_med"]["median"],
                "t_fetch_ssd_p50_ms": p["latency_ms"]["t_fetch_ssd_to_ram_med"]["median"],
                "t_fetch_ssd_p95_ms": p["latency_tails_ms"]["t_fetch_ssd_to_ram_p95"],
                "h2d_mib": p["traffic_mib"]["h2d_mib"]["median"],
                "ssd_to_ram_mib": p["traffic_mib"]["ssd_to_ram_mib"]["median"],
                "ssd_hit_rate": p["tier_rates"]["ssd_hit_rate"]["median"],
                "h2d_multiplier_vs_l0": "",
                "fact_recall": r["recall"]["fact_recall"],
            }
        )
    for ctx_k in ("ctx_16k", "ctx_32k"):
        for r in abl_b[ctx_k]:
            p = r["perf"]
            rows_out.append(
                {
                    "ablation": r["ablation"],
                    "name": r["name"],
                    "context": "16k" if ctx_k == "ctx_16k" else "32k",
                    "block_size": 16,
                    "ssd_io_mode": "none",
                    "decode_peak_alloc_mib": p["memory_mib"]["decode_peak_allocated"]["median"],
                    "tpot_p50_ms": p["tpot_ms"]["median"]["median"],
                    "tpot_p95_ms": p["tpot_ms"]["p95"]["median"],
                    "tpot_p99_ms": p["tpot_ms"]["p99"]["median"],
                    "t_select_med_ms": p["latency_ms"]["t_select_med"]["median"],
                    "t_fetch_ssd_p50_ms": 0.0,
                    "t_fetch_ssd_p95_ms": 0.0,
                    "h2d_mib": p["traffic_mib"]["h2d_mib"]["median"],
                    "ssd_to_ram_mib": 0.0,
                    "ssd_hit_rate": 0.0,
                    "h2d_multiplier_vs_l0": r["h2d_multiplier_vs_layer0"],
                    "fact_recall": r["recall"]["fact_recall"] if "recall" in r else "",
                }
            )
    for r in abl_c:
        p = r["perf"]
        rows_out.append(
            {
                "ablation": r["ablation"],
                "name": r["name"],
                "context": "16k",
                "block_size": 16,
                "ssd_io_mode": r["ssd_io_mode"],
                "decode_peak_alloc_mib": p["memory_mib"]["decode_peak_allocated"]["median"],
                "tpot_p50_ms": p["tpot_ms"]["median"]["median"],
                "tpot_p95_ms": p["tpot_ms"]["p95"]["median"],
                "tpot_p99_ms": p["tpot_ms"]["p99"]["median"],
                "t_select_med_ms": p["latency_ms"]["t_select_med"]["median"],
                "t_fetch_ssd_p50_ms": p["latency_ms"]["t_fetch_ssd_to_ram_med"]["median"],
                "t_fetch_ssd_p95_ms": p["latency_tails_ms"]["t_fetch_ssd_to_ram_p95"],
                "h2d_mib": p["traffic_mib"]["h2d_mib"]["median"],
                "ssd_to_ram_mib": p["traffic_mib"]["ssd_to_ram_mib"]["median"],
                "ssd_hit_rate": p["tier_rates"]["ssd_hit_rate"]["median"],
                "h2d_multiplier_vs_l0": "",
                "fact_recall": "",
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M4 Exp-4: Key Mechanism Ablations A, B, and C.")
    parser.add_argument("--config", default="/workspace/configs/exp4_ablation.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    print("[Exp-4] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # GPU kernel warmup
    warm_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=bool(cfg["enable_thinking"]))
    _ = run_single_engine_trial(
        model,
        TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": _make_kv_spec(cfg["base_kv_spec"], 16),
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

    try:
        abl_a = run_ablation_a(model, tokenizer, cfg)
        abl_b = run_ablation_b(model, tokenizer, cfg)
        abl_c = run_ablation_c(model, tokenizer, cfg)
    finally:
        for leftover in Path("/workspace").glob("ssd_cache_exp4_*"):
            shutil.rmtree(leftover, ignore_errors=True)

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": cfg["model_path"],
        "dtype": cfg["dtype"],
        "seed": seed,
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
        "ablation_a_block_size": abl_a,
        "ablation_b_selection_variants": abl_b,
        "ablation_c_cold_media": abl_c,
    }
    json_path = Path(cfg["outputs"]["json_path"])
    csv_path = Path(cfg["outputs"]["csv_path"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_exp4_csv(abl_a, abl_b, abl_c, csv_path)
    print(f"[Exp-4] Saved {json_path} & {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
