#!/usr/bin/env python3
"""Exp-2: Multi-position long-decode fact recall, Pareto curves, and teacher-forced NLL/block-hit diagnosis."""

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_workloads import build_multineedle_prompt, evaluate_multineedle_output  # noqa: E402
from m1_verify_alignment import build_exact_length_prompt, summarize_tpot  # noqa: E402
from m2_verify_tiers_sw import _to_vocab_1d  # noqa: E402
from tiered_kv import TieredKVConfig, TieredKVEngine  # noqa: E402


def run_recall_sample(
    model: Any,
    tokenizer: Any,
    kv_cfg: TieredKVConfig,
    sample: Dict[str, Any],
    decode_steps: int,
    teacher_force_tokens: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run greedy generation or teacher-forced NLL/hit tracing on one multi-needle sample."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    engine = TieredKVEngine(model=model, config=kv_cfg, device="cuda")

    tokens: List[int] = []
    tpot_ms: List[float] = []
    tf_steps: List[Dict[str, Any]] = []

    try:
        l0, next_tok = engine.prefill(sample["input_ids"], seq_id=sample["sample_idx"])
        tokens.append(next_tok)
        if teacher_force_tokens is not None:
            logp0 = F.log_softmax(_to_vocab_1d(l0), dim=-1)
            tgt0 = int(teacher_force_tokens[0])
            tf_steps.append(
                {
                    "step": 0,
                    "ref_token_id": tgt0,
                    "ref_token_text": tokenizer.decode([tgt0]),
                    "nll": round(float(-logp0[tgt0].item()), 4),
                    "selected_block_ids": [],
                }
            )
            cur_tok = tgt0
            n_steps = len(teacher_force_tokens) - 1
        else:
            cur_tok = next_tok
            n_steps = decode_steps

        for s_idx in range(n_steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ls, next_tok = engine.decode_step(cur_tok)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            tpot_ms.append((t1 - t0) * 1000.0)
            tokens.append(next_tok)

            if teacher_force_tokens is not None:
                tgt = int(teacher_force_tokens[s_idx + 1])
                logp = F.log_softmax(_to_vocab_1d(ls), dim=-1)
                tf_steps.append(
                    {
                        "step": s_idx + 1,
                        "ref_token_id": tgt,
                        "ref_token_text": tokenizer.decode([tgt]),
                        "nll": round(float(-logp[tgt].item()), 4),
                        "selected_block_ids": list(engine.last_step_info.get("selected_block_ids", [])),
                    }
                )
                cur_tok = tgt
            else:
                cur_tok = next_tok

        gen_text = tokenizer.decode(tokens, skip_special_tokens=True)
        eval_res = evaluate_multineedle_output(gen_text, sample["facts"])
        return {
            "sample_idx": sample["sample_idx"],
            "tokens": tokens,
            "generated_text": gen_text,
            "eval": eval_res,
            "tpot": summarize_tpot(tpot_ms),
            "profiler": engine.profiler.summary(),
            "teacher_forced_steps": tf_steps,
        }
    finally:
        engine.cleanup()
        if kv_cfg.ssd_cache_dir:
            shutil.rmtree(kv_cfg.ssd_cache_dir, ignore_errors=True)
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def run_teacher_forced_diagnosis(
    model: Any,
    tokenizer: Any,
    cfg: Dict[str, Any],
    sample0_32k: Dict[str, Any],
    ref_tokens: Sequence[int],
) -> Dict[str, Any]:
    """Compare per-step NLL and target needle block hit rate on full's 32K Sample 0 continuation."""
    diag_configs = [
        (
            "full",
            {
                "selection_policy": "full",
                "hbm_max_blocks": 2176,
                "ram_max_blocks": 0,
                "ssd_cache_dir": None,
            },
        ),
        (
            "sw_12.5pct",
            {
                "selection_policy": "sliding_window",
                "hbm_max_blocks": 256,
                "ram_max_blocks": 820,
                "k_budget": 256,
                "sink_blocks": 4,
                "recent_window_blocks": 251,
                "ssd_cache_dir": "/workspace/ssd_cache_exp2_tf_sw",
            },
        ),
        (
            "dyn_l0_12.5pct",
            {
                "selection_policy": "dynamic_layer0",
                "hbm_max_blocks": 256,
                "ram_max_blocks": 820,
                "k_budget": 256,
                "sink_blocks": 4,
                "recent_window_blocks": 16,
                "ssd_cache_dir": "/workspace/ssd_cache_exp2_tf_dyn",
            },
        ),
        (
            "hybrid_first2_12.5pct",
            {
                "selection_policy": "hybrid_dense_first_k",
                "dense_first_k_layers": 2,
                "hbm_max_blocks": 512,
                "ram_max_blocks": 820,
                "k_budget": 256,
                "sink_blocks": 4,
                "recent_window_blocks": 16,
                "ssd_cache_dir": "/workspace/ssd_cache_exp2_tf_hyb",
            },
        ),
    ]

    runs: Dict[str, List[Dict[str, Any]]] = {}
    for pname, opts in diag_configs:
        print(f"[Exp-2 TF] Tracing {pname} over {len(ref_tokens)} reference tokens...", flush=True)
        kv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": cfg["model_path"],
                "kv_spec": cfg["kv_spec"],
                "ssd_io_mode": cfg["ssd_io_mode"],
                "seed": cfg["seed"],
                "enable_thinking": cfg["enable_thinking"],
                "do_sample": cfg["do_sample"],
                **opts,
            }
        )
        res = run_recall_sample(
            model, tokenizer, kv_cfg, sample0_32k, len(ref_tokens) - 1, teacher_force_tokens=ref_tokens
        )
        runs[pname] = res["teacher_forced_steps"]

    # Map each token step in ref continuation to its corresponding fact line
    facts_by_name = {f["name"]: f for f in sample0_32k["facts"]}
    merged_steps: List[Dict[str, Any]] = []
    cur_text = ""
    needle_steps = 0
    hits = {"sw_12.5pct": 0, "dyn_l0_12.5pct": 0, "hybrid_first2_12.5pct": 0}

    for step_idx in range(len(ref_tokens)):
        tok_txt = runs["full"][step_idx]["ref_token_text"]
        cur_text += tok_txt
        last_line = cur_text.splitlines()[-1] if cur_text.splitlines() else ""
        active_fact = None
        for fname, fobj in facts_by_name.items():
            if fname in last_line:
                active_fact = fobj
                break

        in_value_span = bool(
            active_fact is not None and ("Code=" in last_line or "Quota=" in last_line) and step_idx > 0
        )
        row: Dict[str, Any] = {
            "step": step_idx,
            "ref_token_text": tok_txt,
            "active_record": active_fact["name"] if active_fact else None,
            "active_bucket": active_fact["bucket"] if active_fact else None,
            "in_value_span": in_value_span,
            "target_blocks": active_fact["needle_block_ids"] if active_fact else [],
            "nll_full": runs["full"][step_idx]["nll"],
            "nll_sw": runs["sw_12.5pct"][step_idx]["nll"],
            "nll_dyn": runs["dyn_l0_12.5pct"][step_idx]["nll"],
            "nll_hyb": runs["hybrid_first2_12.5pct"][step_idx]["nll"],
        }
        if active_fact and step_idx > 0:
            tgt_set = set(active_fact["needle_block_ids"])
            for pn, hkey in (
                ("sw_12.5pct", "hit_sw"),
                ("dyn_l0_12.5pct", "hit_dyn"),
                ("hybrid_first2_12.5pct", "hit_hyb"),
            ):
                hit = bool(tgt_set & set(runs[pn][step_idx]["selected_block_ids"]))
                row[hkey] = hit
                if in_value_span:
                    hits[pn] += int(hit)
            if in_value_span:
                needle_steps += 1
        merged_steps.append(row)

    value_rows = [r for r in merged_steps if r["in_value_span"]]
    return {
        "num_steps": len(merged_steps),
        "num_value_span_steps": needle_steps,
        "summary": {
            "mean_nll_all": {
                "full": round(float(np.mean([r["nll_full"] for r in merged_steps])), 4),
                "sw_12.5pct": round(float(np.mean([r["nll_sw"] for r in merged_steps])), 4),
                "dyn_l0_12.5pct": round(float(np.mean([r["nll_dyn"] for r in merged_steps])), 4),
                "hybrid_first2_12.5pct": round(float(np.mean([r["nll_hyb"] for r in merged_steps])), 4),
            },
            "mean_nll_value_spans": {
                "full": round(float(np.mean([r["nll_full"] for r in value_rows])), 4) if value_rows else 0.0,
                "sw_12.5pct": round(float(np.mean([r["nll_sw"] for r in value_rows])), 4) if value_rows else 0.0,
                "dyn_l0_12.5pct": round(float(np.mean([r["nll_dyn"] for r in value_rows])), 4) if value_rows else 0.0,
                "hybrid_first2_12.5pct": round(float(np.mean([r["nll_hyb"] for r in value_rows])), 4) if value_rows else 0.0,
            },
            "value_span_target_block_hit_rate": {
                k: round(v / max(needle_steps, 1), 4) for k, v in hits.items()
            },
        },
        "per_step": merged_steps,
    }


def write_exp2_csv(rows: Sequence[Dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "context_label",
        "seq_len",
        "config_name",
        "method",
        "ratio",
        "hbm_max_blocks",
        "k_budget",
        "num_samples",
        "fact_recall",
        "exact_match_rate",
        "front_recall",
        "middle_recall",
        "back_recall",
        "paired_delta_vs_full_on_full_ok",
        "full_missed_facts_excluded",
        "decode_peak_alloc_mib",
        "e2e_peak_alloc_mib",
        "tpot_med_ms",
        "tpot_p95_ms",
        "hbm_hit_rate",
        "ram_hit_rate",
        "ssd_hit_rate",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "context_label": r["context_label"],
                    "seq_len": r["seq_len"],
                    "config_name": r["config_name"],
                    "method": r["method"],
                    "ratio": r["ratio"],
                    "hbm_max_blocks": r["hbm_max_blocks"],
                    "k_budget": r["k_budget"],
                    "num_samples": r["num_samples"],
                    "fact_recall": r["fact_recall"],
                    "exact_match_rate": r["exact_match_rate"],
                    "front_recall": r["bucket_recall"]["front"],
                    "middle_recall": r["bucket_recall"]["middle"],
                    "back_recall": r["bucket_recall"]["back"],
                    "paired_delta_vs_full_on_full_ok": r["paired_delta_vs_full_on_full_ok"],
                    "full_missed_facts_excluded": r["full_missed_facts_excluded"],
                    "decode_peak_alloc_mib": r["decode_peak_alloc_mib_med"],
                    "e2e_peak_alloc_mib": r["e2e_peak_alloc_mib_med"],
                    "tpot_med_ms": r["tpot_med_ms"],
                    "tpot_p95_ms": r["tpot_p95_ms"],
                    "hbm_hit_rate": r["hbm_hit_rate_med"],
                    "ram_hit_rate": r["ram_hit_rate_med"],
                    "ssd_hit_rate": r["ssd_hit_rate_med"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M4 Exp-2: Multi-Position Long-Decode Fact Recall.")
    parser.add_argument("--config", default="/workspace/configs/exp2_recall_eval.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    print("[Exp-2] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # GPU kernel warmup
    warm_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=bool(cfg["enable_thinking"]))
    _ = run_recall_sample(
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
        {"sample_idx": 999, "input_ids": warm_ids, "facts": []},
        decode_steps=2,
    )

    num_samples = int(cfg["num_samples"])
    s0_repeats = int(cfg["sample0_timing_repeats"])
    decode_steps = int(cfg["decode_steps"])
    block_size = int(cfg["kv_spec"]["block_size"])

    summary_rows: List[Dict[str, Any]] = []
    full_32k_sample0_tokens: Optional[List[int]] = None
    sample0_32k_obj: Optional[Dict[str, Any]] = None
    tf_diag: Dict[str, Any] = {}

    try:
        for ctx in cfg["contexts"]:
            c_lbl = str(ctx["label"])
            seq_len = int(ctx["seq_len"])
            samples = [
                build_multineedle_prompt(
                    tokenizer,
                    seq_len=seq_len,
                    sample_idx=idx,
                    block_size=block_size,
                    enable_thinking=bool(cfg["enable_thinking"]),
                )
                for idx in range(num_samples)
            ]
            if c_lbl == "32k":
                sample0_32k_obj = samples[0]

            full_fact_baseline: Dict[Tuple[int, str], bool] = {}

            for c_cfg in ctx["configs"]:
                cname = str(c_cfg["name"])
                ssd_dir = (
                    f"/workspace/ssd_cache_exp2_{c_lbl}_{cname}" if c_cfg["use_ssd"] else None
                )
                kv_cfg = TieredKVConfig.from_dict(
                    {
                        "model_path": cfg["model_path"],
                        "kv_spec": cfg["kv_spec"],
                        "hbm_max_blocks": int(c_cfg["hbm_max_blocks"]),
                        "ram_max_blocks": int(c_cfg["ram_max_blocks"]),
                        "ssd_cache_dir": ssd_dir,
                        "ssd_io_mode": cfg["ssd_io_mode"],
                        "seed": seed,
                        "enable_thinking": cfg["enable_thinking"],
                        "do_sample": cfg["do_sample"],
                        **c_cfg["policy_opts"],
                    }
                )
                print(
                    f"[Exp-2] Running {c_lbl} config={cname} (hbm={c_cfg['hbm_max_blocks']}, "
                    f"k={c_cfg['policy_opts'].get('k_budget', 'full')})...",
                    flush=True,
                )

                # Run 3 timing repeats on Sample 0
                s0_trials: List[Dict[str, Any]] = []
                for _ in range(s0_repeats):
                    s0_trials.append(run_recall_sample(model, tokenizer, kv_cfg, samples[0], decode_steps))
                s0_rep = s0_trials[0]

                if c_lbl == "32k" and cname == "full_100pct":
                    full_32k_sample0_tokens = s0_rep["tokens"]

                # Evaluate remaining samples 1..num_samples-1
                all_sample_evals = [s0_rep]
                for s_idx in range(1, num_samples):
                    all_sample_evals.append(
                        run_recall_sample(model, tokenizer, kv_cfg, samples[s_idx], decode_steps)
                    )

                # Fail fast on Exp-2 Re-plan trigger #1 if full baseline recalls < 70%
                total_rec = sum(s["eval"]["num_recalled"] for s in all_sample_evals)
                total_facts = sum(s["eval"]["num_total"] for s in all_sample_evals)
                fact_recall = round(total_rec / total_facts, 4)

                if cname == "full_100pct":
                    for s_res in all_sample_evals:
                        for pf in s_res["eval"]["per_fact"]:
                            full_fact_baseline[(s_res["sample_idx"], pf["name"])] = pf["recalled"]
                    if fact_recall < 0.70:
                        raise RuntimeError(
                            f"Exp-2 full baseline recall at {c_lbl} was {fact_recall:.4f} < 0.70 "
                            f"(triggering Re-plan #1). Sample 0 output:\n{s0_rep['generated_text']}"
                        )

                bucket_acc: Dict[str, List[int]] = {"front": [], "middle": [], "back": []}
                paired_full_ok = 0
                paired_cand_ok = 0
                full_missed_excl = 0

                for s_res in all_sample_evals:
                    for pf in s_res["eval"]["per_fact"]:
                        bucket_acc[pf["bucket"]].append(1 if pf["recalled"] else 0)
                        f_ok = full_fact_baseline[(s_res["sample_idx"], pf["name"])]
                        if f_ok:
                            paired_full_ok += 1
                            paired_cand_ok += 1 if pf["recalled"] else 0
                        else:
                            full_missed_excl += 1

                row = {
                    "context_label": c_lbl,
                    "seq_len": seq_len,
                    "config_name": cname,
                    "method": str(c_cfg["method"]),
                    "ratio": float(c_cfg["ratio"]),
                    "hbm_max_blocks": int(c_cfg["hbm_max_blocks"]),
                    "ram_max_blocks": int(c_cfg["ram_max_blocks"]),
                    "k_budget": int(c_cfg["policy_opts"].get("k_budget", c_cfg["hbm_max_blocks"])),
                    "num_samples": num_samples,
                    "fact_recall": fact_recall,
                    "exact_match_rate": round(
                        sum(1 for s in all_sample_evals if s["eval"]["exact_match"]) / num_samples, 4
                    ),
                    "bucket_recall": {
                        b: round(sum(v) / len(v), 4) for b, v in bucket_acc.items()
                    },
                    "paired_delta_vs_full_on_full_ok": round(
                        (paired_cand_ok / paired_full_ok) - 1.0, 4
                    )
                    if paired_full_ok > 0
                    else 0.0,
                    "full_missed_facts_excluded": full_missed_excl,
                    "decode_peak_alloc_mib_med": round(
                        float(np.median([t["profiler"]["memory_mib"]["decode_peak_allocated_mib"] for t in s0_trials])),
                        2,
                    ),
                    "e2e_peak_alloc_mib_med": round(
                        float(np.median([t["profiler"]["memory_mib"]["e2e_peak_allocated_mib"] for t in s0_trials])),
                        2,
                    ),
                    "tpot_med_ms": round(float(np.median([t["tpot"]["median_ms"] for t in s0_trials])), 3),
                    "tpot_p95_ms": round(float(np.median([t["tpot"]["p95_ms"] for t in s0_trials])), 3),
                    "hbm_hit_rate_med": round(
                        float(np.median([t["profiler"]["tier_hits"]["hbm_hit_rate"] for t in s0_trials])), 4
                    ),
                    "ram_hit_rate_med": round(
                        float(np.median([t["profiler"]["tier_hits"]["ram_hit_rate"] for t in s0_trials])), 4
                    ),
                    "ssd_hit_rate_med": round(
                        float(np.median([t["profiler"]["tier_hits"]["ssd_hit_rate"] for t in s0_trials])), 4
                    ),
                    "sample_details": [
                        {
                            "sample_idx": s["sample_idx"],
                            "eval": s["eval"],
                            "generated_preview": s["generated_text"][:260],
                        }
                        for s in all_sample_evals
                    ],
                }
                summary_rows.append(row)
                print(
                    f"[Exp-2]   {c_lbl}/{cname}: recall={fact_recall:.4f} (F={row['bucket_recall']['front']}, "
                    f"M={row['bucket_recall']['middle']}, B={row['bucket_recall']['back']}), "
                    f"EM={row['exact_match_rate']:.2f}, tpot={row['tpot_med_ms']}ms, dec_pk={row['decode_peak_alloc_mib_med']}MiB",
                    flush=True,
                )

        if sample0_32k_obj is not None and full_32k_sample0_tokens is not None:
            tf_diag = run_teacher_forced_diagnosis(
                model, tokenizer, cfg, sample0_32k_obj, full_32k_sample0_tokens
            )
            print(f"[Exp-2 TF] Summary: {tf_diag['summary']}", flush=True)
    finally:
        for leftover in Path("/workspace").glob("ssd_cache_exp2_*"):
            shutil.rmtree(leftover, ignore_errors=True)

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": cfg["model_path"],
        "dtype": cfg["dtype"],
        "seed": seed,
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
        "num_samples": num_samples,
        "decode_steps": decode_steps,
        "records": summary_rows,
        "teacher_forced_diagnosis_32k_sample0": tf_diag,
    }
    json_path = Path(cfg["outputs"]["json_path"])
    csv_path = Path(cfg["outputs"]["csv_path"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_exp2_csv(summary_rows, csv_path)
    print(f"[Exp-2] Saved {json_path} & {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
