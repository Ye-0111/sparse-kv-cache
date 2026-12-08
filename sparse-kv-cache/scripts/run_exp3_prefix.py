#!/usr/bin/env python3
"""Exp-3: Shared 16K prefix sequential multi-query reuse (LRU vs Ref-LRU across two quota regimes)."""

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
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_workloads import (  # noqa: E402
    build_shared_prefix_recall_session,
    evaluate_multineedle_output,
)
from m1_verify_alignment import build_exact_length_prompt, summarize_tpot  # noqa: E402
from tiered_kv import TieredKVConfig, TieredKVEngine  # noqa: E402


def _stat_3(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(vals), dtype=np.float64)
    return {
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def run_prefix_session_once(
    model: Any,
    tokenizer: Any,
    kv_cfg: TieredKVConfig,
    session_data: Dict[str, Any],
    decode_steps: int,
) -> Dict[str, Any]:
    """Execute one 6-request session reusing 16K shared prefix under constrained tiers."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    engine = TieredKVEngine(model=model, config=kv_cfg, device="cuda")
    prefix_blocks = int(session_data["prefix_blocks"])
    per_req: List[Dict[str, Any]] = []

    torch.cuda.synchronize()
    sess_t0 = time.perf_counter()
    try:
        for req in session_data["requests"]:
            req_idx = int(req["req_idx"])
            prompt_ids = req["input_ids"]
            tpot_ms: List[float] = []
            tokens: List[int] = []

            torch.cuda.synchronize()
            req_t0 = time.perf_counter()
            _, next_tok = engine.prefill(prompt_ids, seq_id=req_idx)
            tokens.append(next_tok)
            ret_pre = engine.get_prefix_retention_stats(prefix_blocks)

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
            req_total_ms = (time.perf_counter() - req_t0) * 1000.0
            ret_dec = engine.get_prefix_retention_stats(prefix_blocks)
            prof = engine.profiler.summary()
            gen_text = tokenizer.decode(tokens, skip_special_tokens=True)
            eval_res = evaluate_multineedle_output(gen_text, [req["target_fact"]])

            per_req.append(
                {
                    "req_idx": req_idx,
                    "target_subsystem": req["target_fact"]["name"],
                    "fact_recall": eval_res["fact_recall"],
                    "req_total_ms": round(req_total_ms, 2),
                    "tpot_summary": summarize_tpot(tpot_ms),
                    "retention_post_prefill": ret_pre,
                    "retention_post_decode": ret_dec,
                    "matched_prefix_blocks": prof["prefix_reuse"]["matched_prefix_blocks"],
                    "prefix_hbm_hits": prof["prefix_reuse"]["prefix_hbm_hits"],
                    "prefix_ram_hits": prof["prefix_reuse"]["prefix_ram_hits"],
                    "prefix_ssd_hits": prof["prefix_reuse"]["prefix_ssd_hits"],
                    "ssd_to_ram_mib": prof["traffic"]["ssd_to_ram_mib"],
                    "h2d_mib": prof["traffic"]["h2d_mib"],
                    "ram_to_ssd_mib": prof["traffic"]["ram_to_ssd_mib"],
                    "d2h_mib": prof["traffic"]["d2h_mib"],
                    "memory_mib": prof["memory_mib"],
                }
            )

        torch.cuda.synchronize()
        sess_total_ms = (time.perf_counter() - sess_t0) * 1000.0
        reused = per_req[1:]
        has_reuse = bool(reused) and prefix_blocks > 0
        return {
            "session_total_ms": round(sess_total_ms, 2),
            "reuse_mean_hbm_ret": (
                round(
                    float(
                        np.mean([r["retention_post_decode"]["hbm_blocks"] / prefix_blocks for r in reused])
                    ),
                    4,
                )
                if has_reuse
                else 0.0
            ),
            "reuse_mean_ram_only_ret": (
                round(
                    float(
                        np.mean(
                            [r["retention_post_decode"]["ram_only_blocks"] / prefix_blocks for r in reused]
                        )
                    ),
                    4,
                )
                if has_reuse
                else 0.0
            ),
            "reuse_mean_hbm_or_ram_ret": (
                round(float(np.mean([r["retention_post_decode"]["hbm_or_ram_rate"] for r in reused])), 4)
                if has_reuse
                else 0.0
            ),
            "reuse_cum_ssd_to_ram_mib": round(sum(r["ssd_to_ram_mib"] for r in reused), 2),
            "reuse_cum_h2d_mib": round(sum(r["h2d_mib"] for r in reused), 2),
            "reuse_cum_swap_total_mib": round(sum(r["ssd_to_ram_mib"] + r["h2d_mib"] for r in reused), 2),
            "reuse_mean_fact_recall": round(float(np.mean([r["fact_recall"] for r in per_req])), 4),
            "requests": per_req,
        }
    finally:
        engine.cleanup()
        if kv_cfg.ssd_cache_dir:
            shutil.rmtree(kv_cfg.ssd_cache_dir, ignore_errors=True)
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_sessions(
    regime: Dict[str, Any], policy_name: str, trials: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Aggregate 3 independent 6-request sessions cleanly."""
    num_q = len(trials[0]["requests"])
    per_req_agg: List[Dict[str, Any]] = []
    for q_idx in range(num_q):
        q_trials = [t["requests"][q_idx] for t in trials]
        pb = q_trials[0]["retention_post_decode"]["num_prefix_blocks"]
        per_req_agg.append(
            {
                "req_idx": q_idx,
                "target_subsystem": q_trials[0]["target_subsystem"],
                "fact_recall": q_trials[0]["fact_recall"],
                "matched_prefix_blocks": int(np.median([x["matched_prefix_blocks"] for x in q_trials])),
                "hbm_ret_rate_med": round(float(np.median([x["retention_post_decode"]["hbm_blocks"] / pb for x in q_trials])), 4),
                "ram_only_ret_rate_med": round(float(np.median([x["retention_post_decode"]["ram_only_blocks"] / pb for x in q_trials])), 4),
                "hbm_or_ram_ret_rate_med": round(float(np.median([x["retention_post_decode"]["hbm_or_ram_rate"] for x in q_trials])), 4),
                "ssd_to_ram_mib": _stat_3([x["ssd_to_ram_mib"] for x in q_trials]),
                "h2d_mib": _stat_3([x["h2d_mib"] for x in q_trials]),
                "tpot_med_ms": _stat_3([x["tpot_summary"]["median_ms"] for x in q_trials]),
                "req_total_ms": _stat_3([x["req_total_ms"] for x in q_trials]),
                "prefix_hits_first_trial": {
                    "hbm": q_trials[0]["prefix_hbm_hits"],
                    "ram": q_trials[0]["prefix_ram_hits"],
                    "ssd": q_trials[0]["prefix_ssd_hits"],
                },
            }
        )

    return {
        "regime_name": regime["name"],
        "hbm_max_blocks": int(regime["hbm_max_blocks"]),
        "ram_max_blocks": int(regime["ram_max_blocks"]),
        "eviction_policy": policy_name,
        "num_repeats": len(trials),
        "session_total_ms": _stat_3([t["session_total_ms"] for t in trials]),
        "reuse_mean_hbm_ret": _stat_3([t["reuse_mean_hbm_ret"] for t in trials]),
        "reuse_mean_ram_only_ret": _stat_3([t["reuse_mean_ram_only_ret"] for t in trials]),
        "reuse_mean_hbm_or_ram_ret": _stat_3([t["reuse_mean_hbm_or_ram_ret"] for t in trials]),
        "reuse_cum_ssd_to_ram_mib": _stat_3([t["reuse_cum_ssd_to_ram_mib"] for t in trials]),
        "reuse_cum_h2d_mib": _stat_3([t["reuse_cum_h2d_mib"] for t in trials]),
        "reuse_cum_swap_total_mib": _stat_3([t["reuse_cum_swap_total_mib"] for t in trials]),
        "mean_fact_recall": round(float(np.median([t["reuse_mean_fact_recall"] for t in trials])), 4),
        "per_request": per_req_agg,
    }


def write_exp3_csv(rows: Sequence[Dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "regime_name",
        "hbm_max_blocks",
        "ram_max_blocks",
        "eviction_policy",
        "session_total_ms_med",
        "reuse_mean_hbm_ret_med",
        "reuse_mean_ram_only_ret_med",
        "reuse_mean_hbm_or_ram_ret_med",
        "reuse_cum_ssd_to_ram_mib_med",
        "reuse_cum_h2d_mib_med",
        "reuse_cum_swap_total_mib_med",
        "mean_fact_recall",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "regime_name": r["regime_name"],
                    "hbm_max_blocks": r["hbm_max_blocks"],
                    "ram_max_blocks": r["ram_max_blocks"],
                    "eviction_policy": r["eviction_policy"],
                    "session_total_ms_med": r["session_total_ms"]["median"],
                    "reuse_mean_hbm_ret_med": r["reuse_mean_hbm_ret"]["median"],
                    "reuse_mean_ram_only_ret_med": r["reuse_mean_ram_only_ret"]["median"],
                    "reuse_mean_hbm_or_ram_ret_med": r["reuse_mean_hbm_or_ram_ret"]["median"],
                    "reuse_cum_ssd_to_ram_mib_med": r["reuse_cum_ssd_to_ram_mib"]["median"],
                    "reuse_cum_h2d_mib_med": r["reuse_cum_h2d_mib"]["median"],
                    "reuse_cum_swap_total_mib_med": r["reuse_cum_swap_total_mib"]["median"],
                    "mean_fact_recall": r["mean_fact_recall"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M4 Exp-3: Shared 16K Prefix LRU vs Ref-LRU.")
    parser.add_argument("--config", default="/workspace/configs/exp3_prefix_eviction.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    num_repeats = int(cfg["num_repeats"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    print("[Exp-3] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # GPU kernel warmup
    wl = cfg["workload"]
    warm_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=bool(cfg["enable_thinking"]))
    _ = run_prefix_session_once(
        model,
        tokenizer,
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
        {
            "prefix_blocks": 0,
            "requests": [{"req_idx": 0, "input_ids": warm_ids, "target_fact": {"name": "ALPHA", "code": "KX-0", "quota": "0", "bucket": "front", "needle_block_ids": [0]}}],
        },
        decode_steps=2,
    )

    session_data = build_shared_prefix_recall_session(
        tokenizer=tokenizer,
        prefix_tokens=int(wl["prefix_tokens"]),
        suffix_tokens=int(wl["suffix_tokens"]),
        num_queries=int(wl["num_queries"]),
        block_size=int(cfg["kv_spec"]["block_size"]),
        enable_thinking=bool(cfg["enable_thinking"]),
    )
    decode_steps = int(wl["decode_steps"])

    results: List[Dict[str, Any]] = []
    try:
        for reg in cfg["regimes"]:
            rname = str(reg["name"])
            for pol in cfg["eviction_policies"]:
                ssd_dir = f"/workspace/ssd_cache_exp3_{rname}_{pol}"
                kv_cfg = TieredKVConfig.from_dict(
                    {
                        "model_path": cfg["model_path"],
                        "kv_spec": cfg["kv_spec"],
                        "hbm_max_blocks": int(reg["hbm_max_blocks"]),
                        "ram_max_blocks": int(reg["ram_max_blocks"]),
                        "ssd_cache_dir": ssd_dir,
                        "ssd_io_mode": cfg["ssd_io_mode"],
                        "selection_policy": wl["selection_policy"],
                        "eviction_policy": pol,
                        "enable_prefix_cache": True,
                        "k_budget": int(wl["k_budget"]),
                        "sink_blocks": int(wl["sink_blocks"]),
                        "recent_window_blocks": int(wl["recent_window_blocks"]),
                        "seed": seed,
                        "enable_thinking": cfg["enable_thinking"],
                        "do_sample": cfg["do_sample"],
                    }
                )
                print(
                    f"[Exp-3] Running {rname} policy={pol} (hbm={reg['hbm_max_blocks']}, "
                    f"ram={reg['ram_max_blocks']}, {num_repeats}x6 reqs)...",
                    flush=True,
                )
                trials = [
                    run_prefix_session_once(model, tokenizer, kv_cfg, session_data, decode_steps)
                    for _ in range(num_repeats)
                ]
                agg = aggregate_sessions(reg, str(pol), trials)
                results.append(agg)
                print(
                    f"[Exp-3]   fast_ret={agg['reuse_mean_hbm_or_ram_ret']['median']:.4f} "
                    f"(HBM={agg['reuse_mean_hbm_ret']['median']:.4f}, RAM={agg['reuse_mean_ram_only_ret']['median']:.4f}), "
                    f"Req2-6 ssd={agg['reuse_cum_ssd_to_ram_mib']['median']}MiB, "
                    f"h2d={agg['reuse_cum_h2d_mib']['median']}MiB, "
                    f"sess_ms={agg['session_total_ms']['median']}, recall={agg['mean_fact_recall']}",
                    flush=True,
                )
    finally:
        for leftover in Path("/workspace").glob("ssd_cache_exp3_*"):
            shutil.rmtree(leftover, ignore_errors=True)

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": cfg["model_path"],
        "dtype": cfg["dtype"],
        "seed": seed,
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
        "num_repeats": num_repeats,
        "workload": wl,
        "records": results,
    }
    json_path = Path(cfg["outputs"]["json_path"])
    csv_path = Path(cfg["outputs"]["csv_path"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_exp3_csv(results, csv_path)
    print(f"[Exp-3] Saved {json_path} & {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
