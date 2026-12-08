#!/usr/bin/env python3
"""Stage M1: Verify 100% greedy token & logits alignment between PagedKVEngine (full) and Native HF."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from tiered_kv import PagedKVEngine, TieredKVConfig

MIB = 1024 ** 2


@contextlib.contextmanager
def _override_hf_sdpa_gqa(disable_gqa: bool = True):
    """Disable HF enable_gqa=True so Native HF uses repeat_kv + CK FlashAttention on K100_AI."""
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


def build_exact_length_prompt(
    tokenizer: Any,
    target_len: int,
    enable_thinking: bool = False,
) -> torch.Tensor:
    """Construct a deterministic chat prompt whose tokenized length equals target_len exactly."""
    header = (
        "Read the following structured architecture notes carefully and continue with a concise "
        "technical summary of the key invariants.\n\n"
    )
    paragraph = (
        "Architecture note: A paged key-value cache organizes sequence history into fixed-size "
        "blocks allocated from a pre-reserved device memory pool. Each token passes through "
        "QK-Norm and rotary position embedding at its true logical index before entering its "
        "assigned physical cache slot, guaranteeing position-invariant sparse attention."
    )
    para_words = paragraph.split()

    def encode_body(body: str) -> List[int]:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    base_len = len(encode_body(header))
    para_tokens_est = max(len(tokenizer.encode(" ".join(para_words), add_special_tokens=False)), 1)
    needed_paras = max(1, (target_len - base_len) // para_tokens_est + 4)
    words = para_words * needed_paras
    while len(encode_body(header + " ".join(words))) < target_len + 32:
        words.extend(para_words * 16)

    lo, hi = 1, len(words)
    best_words = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if len(encode_body(header + " ".join(words[:mid]))) <= target_len:
            best_words = mid
            lo = mid + 1
        else:
            hi = mid - 1

    body = header + " ".join(words[:best_words])
    cur_ids = encode_body(body)
    pad_idx = 0
    while len(cur_ids) < target_len:
        cand = body + (" data" if pad_idx % 2 == 0 else " item")
        cand_ids = encode_body(cand)
        if len(cand_ids) <= target_len:
            body = cand
            cur_ids = cand_ids
        else:
            body = body + " x"
            cur_ids = encode_body(body)
        pad_idx += 1
        if pad_idx > 64:
            raise RuntimeError(f"Failed to match target_len={target_len}, got {len(cur_ids)}")

    if len(cur_ids) != target_len:
        raise RuntimeError(f"Prompt length mismatch: expected {target_len}, got {len(cur_ids)}")
    return torch.tensor([cur_ids], dtype=torch.long)


def summarize_tpot(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_native_hf(
    model: Any,
    input_ids_cpu: torch.Tensor,
    decode_steps: int,
) -> Dict[str, Any]:
    """Run Native HF reference with repeat_kv SDPA, returning logits, tokens, and perf metrics."""
    input_ids = input_ids_cpu.to("cuda")
    past_key_values = None
    logits_history: List[torch.Tensor] = []
    tokens: List[int] = []
    tpot_ms: List[float] = []

    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        with _override_hf_sdpa_gqa(True), torch.inference_mode():
            t_p0 = time.perf_counter()
            out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            past_key_values = out.past_key_values
            step0_logits = out.logits[:, -1, :].detach().float().cpu()[0]
            next_tok = int(step0_logits.argmax().item())
            del out
            torch.cuda.synchronize()
            t_p1 = time.perf_counter()

            prefill_peak_alloc = torch.cuda.max_memory_allocated() / MIB
            prefill_peak_res = torch.cuda.max_memory_reserved() / MIB
            post_prefill_alloc = torch.cuda.memory_allocated() / MIB

            logits_history.append(step0_logits)
            tokens.append(next_tok)

            torch.cuda.reset_peak_memory_stats()
            cur_tok = torch.tensor([[next_tok]], device="cuda", dtype=torch.long)
            for _ in range(decode_steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(
                    input_ids=cur_tok,
                    past_key_values=past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past_key_values = out.past_key_values
                step_logits = out.logits[:, -1, :].detach().float().cpu()[0]
                next_tok = int(step_logits.argmax().item())
                del out
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                tpot_ms.append((t1 - t0) * 1000.0)
                logits_history.append(step_logits)
                tokens.append(next_tok)
                cur_tok = torch.tensor([[next_tok]], device="cuda", dtype=torch.long)

        decode_peak_alloc = torch.cuda.max_memory_allocated() / MIB
        decode_peak_res = torch.cuda.max_memory_reserved() / MIB
        return {
            "tokens": tokens,
            "logits": logits_history,
            "perf": {
                "prefill_ms": round((t_p1 - t_p0) * 1000.0, 2),
                "tpot": summarize_tpot(tpot_ms),
                "prefill_peak_allocated_mib": round(prefill_peak_alloc, 2),
                "prefill_peak_reserved_mib": round(prefill_peak_res, 2),
                "post_prefill_allocated_mib": round(post_prefill_alloc, 2),
                "decode_peak_allocated_mib": round(decode_peak_alloc, 2),
                "decode_peak_reserved_mib": round(decode_peak_res, 2),
                "e2e_peak_allocated_mib": round(max(prefill_peak_alloc, decode_peak_alloc), 2),
                "e2e_peak_reserved_mib": round(max(prefill_peak_res, decode_peak_res), 2),
            },
        }
    finally:
        del input_ids, past_key_values
        gc.collect()
        torch.cuda.empty_cache()


def run_prototype_paged(
    model: Any,
    kv_cfg: TieredKVConfig,
    input_ids_cpu: torch.Tensor,
    decode_steps: int,
) -> Dict[str, Any]:
    """Run Prototype PagedKVEngine (full mode), returning logits, tokens, step metadata, and perf."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    engine = PagedKVEngine(model=model, config=kv_cfg, device="cuda")
    pool_mib = engine.hbm_pool.pool_mib
    init_alloc = torch.cuda.memory_allocated() / MIB
    init_res = torch.cuda.memory_reserved() / MIB

    logits_history: List[torch.Tensor] = []
    tokens: List[int] = []
    step_infos: List[Dict[str, Any]] = []
    tpot_ms: List[float] = []

    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_p0 = time.perf_counter()
        logits0, next_tok = engine.prefill(input_ids_cpu, seq_id=0)
        logits0_cpu = logits0.detach().float().cpu()[0]
        torch.cuda.synchronize()
        t_p1 = time.perf_counter()

        prefill_peak_alloc = torch.cuda.max_memory_allocated() / MIB
        prefill_peak_res = torch.cuda.max_memory_reserved() / MIB
        post_prefill_alloc = torch.cuda.memory_allocated() / MIB

        logits_history.append(logits0_cpu)
        tokens.append(next_tok)
        step_infos.append(dict(engine.last_step_info))

        torch.cuda.reset_peak_memory_stats()
        cur_tok = next_tok
        for _ in range(decode_steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits_s, next_tok = engine.decode_step(cur_tok)
            logits_cpu = logits_s.detach().float().cpu()[0]
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            tpot_ms.append((t1 - t0) * 1000.0)
            logits_history.append(logits_cpu)
            tokens.append(next_tok)
            step_infos.append(dict(engine.last_step_info))
            cur_tok = next_tok

        decode_peak_alloc = torch.cuda.max_memory_allocated() / MIB
        decode_peak_res = torch.cuda.max_memory_reserved() / MIB

        return {
            "tokens": tokens,
            "logits": logits_history,
            "step_infos": step_infos,
            "final_total_blocks": len(engine.block_table),
            "final_total_tokens": engine.block_table.total_tokens,
            "sealed_blocks_count": sum(
                1 for b in engine.block_table.blocks if b.state.value == "SEALED"
            ),
            "perf": {
                "hbm_pool_mib": round(pool_mib, 2),
                "engine_init_allocated_mib": round(init_alloc, 2),
                "engine_init_reserved_mib": round(init_res, 2),
                "prefill_ms": round((t_p1 - t_p0) * 1000.0, 2),
                "tpot": summarize_tpot(tpot_ms),
                "prefill_peak_allocated_mib": round(prefill_peak_alloc, 2),
                "prefill_peak_reserved_mib": round(prefill_peak_res, 2),
                "post_prefill_allocated_mib": round(post_prefill_alloc, 2),
                "decode_peak_allocated_mib": round(decode_peak_alloc, 2),
                "decode_peak_reserved_mib": round(decode_peak_res, 2),
                "e2e_peak_allocated_mib": round(max(prefill_peak_alloc, decode_peak_alloc), 2),
                "e2e_peak_reserved_mib": round(max(prefill_peak_res, decode_peak_res), 2),
            },
        }
    finally:
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def compare_case(
    case_name: str,
    seq_len: int,
    decode_steps: int,
    tokenizer: Any,
    native_res: Dict[str, Any],
    proto_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute step-by-step logits alignment and token match metrics."""
    nat_tokens = native_res["tokens"]
    pro_tokens = proto_res["tokens"]
    nat_logits = native_res["logits"]
    pro_logits = proto_res["logits"]
    step_infos = proto_res["step_infos"]

    per_step: List[Dict[str, Any]] = []
    opened_steps: List[int] = []
    sealed_steps: List[int] = []

    for idx in range(len(nat_tokens)):
        diff = (nat_logits[idx] - pro_logits[idx]).abs()
        max_abs_diff = float(diff.max().item())
        mean_abs_diff = float(diff.mean().item())
        top2_nat = torch.topk(nat_logits[idx], k=2).values
        top2_pro = torch.topk(pro_logits[idx], k=2).values
        nat_margin = float((top2_nat[0] - top2_nat[1]).item())
        pro_margin = float((top2_pro[0] - top2_pro[1]).item())
        ratio = (max_abs_diff / nat_margin) if nat_margin > 0 else None

        info = step_infos[idx]
        opened = bool(info.get("opened_new_block", False))
        sealed = bool(info.get("sealed_block", False))
        if opened:
            opened_steps.append(idx)
        if sealed:
            sealed_steps.append(idx)

        per_step.append(
            {
                "step": idx,
                "phase": info.get("phase", "decode"),
                "logical_pos": info.get("logical_pos", seq_len - 1 if idx == 0 else None),
                "native_token_id": nat_tokens[idx],
                "proto_token_id": pro_tokens[idx],
                "token_match": nat_tokens[idx] == pro_tokens[idx],
                "max_abs_diff": round(max_abs_diff, 6),
                "mean_abs_diff": round(mean_abs_diff, 8),
                "native_top1_top2_margin": round(nat_margin, 6),
                "proto_top1_top2_margin": round(pro_margin, 6),
                "diff_over_margin_ratio": round(ratio, 6) if ratio is not None else None,
                "opened_new_block_this_step": opened,
                "sealed_block_this_step": sealed,
            }
        )

    matches = sum(1 for row in per_step if row["token_match"])
    decode_matches = sum(1 for row in per_step[1:] if row["token_match"])
    max_diffs = [row["max_abs_diff"] for row in per_step]
    margins = [row["native_top1_top2_margin"] for row in per_step]
    ratios = [row["diff_over_margin_ratio"] for row in per_step if row["diff_over_margin_ratio"] is not None]

    nat_text = tokenizer.decode(nat_tokens, skip_special_tokens=False)
    pro_text = tokenizer.decode(pro_tokens, skip_special_tokens=False)
    has_think = ("<think>" in nat_text or "</think>" in nat_text or "<think>" in pro_text or "</think>" in pro_text)

    max_diff_overall = float(max(max_diffs))
    min_margin = float(min(margins))
    positive_margins = [m for m in margins if m > 0.0]
    min_positive_margin = float(min(positive_margins)) if positive_margins else 0.0
    tied_steps = [row["step"] for row in per_step if row["native_top1_top2_margin"] == 0.0]
    logits_within_margin = all(
        (row["max_abs_diff"] == 0.0) or (row["max_abs_diff"] < row["native_top1_top2_margin"])
        for row in per_step
    )
    all_match = matches == len(per_step)
    pass_case = all_match and (not has_think) and logits_within_margin

    return {
        "case_name": case_name,
        "seq_len": seq_len,
        "decode_steps": decode_steps,
        "total_tokens_compared": len(per_step),
        "decode_steps_compared": len(per_step) - 1,
        "exact_token_matches": matches,
        "exact_token_match_rate": round(matches / len(per_step), 6),
        "decode_only_token_match_rate": round(decode_matches / (len(per_step) - 1), 6),
        "all_tokens_exact_match": all_match,
        "max_abs_diff_overall": round(max_diff_overall, 6),
        "median_max_abs_diff": round(float(np.median(max_diffs)), 6),
        "min_top1_top2_margin": round(min_margin, 6),
        "min_positive_top1_top2_margin": round(min_positive_margin, 6),
        "median_top1_top2_margin": round(float(np.median(margins)), 6),
        "native_tied_margin_steps": tied_steps,
        "max_diff_over_margin_ratio": round(float(max(ratios)), 6) if ratios else None,
        "contains_think_tag": has_think,
        "decoded_text_preview": pro_text[:300],
        "block_boundaries_crossed": {
            "opened_count": len(opened_steps),
            "sealed_count": len(sealed_steps),
            "opened_steps": opened_steps,
            "sealed_steps": sealed_steps,
            "final_total_blocks": proto_res["final_total_blocks"],
            "final_total_tokens": proto_res["final_total_tokens"],
            "sealed_blocks_count": proto_res["sealed_blocks_count"],
        },
        "native_perf": native_res["perf"],
        "proto_perf": proto_res["perf"],
        "pass_case": pass_case,
        "per_step": per_step,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M1 full paged KV cache alignment check.")
    parser.add_argument("--config", default="/workspace/configs/m1_align.yaml", help="Path to M1 YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_path = str(cfg["model_path"])
    enable_thinking = bool(cfg["enable_thinking"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    print("[M1] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # Tiny warmup so HIP/rocBLAS kernels are compiled before timing
    warmup_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=enable_thinking)
    _ = run_native_hf(model, warmup_ids, decode_steps=2)
    warmup_cfg = TieredKVConfig.from_dict(
        {
            "model_path": model_path,
            "kv_spec": cfg["kv_spec"],
            "hbm_max_blocks": 8,
            "seed": seed,
            "enable_thinking": enable_thinking,
            "do_sample": bool(cfg["do_sample"]),
        }
    )
    _ = run_prototype_paged(model, warmup_cfg, warmup_ids, decode_steps=2)

    results_cases: Dict[str, Any] = {}
    for case_name, case_cfg in cfg["test_cases"].items():
        seq_len = int(case_cfg["seq_len"])
        decode_steps = int(case_cfg["decode_steps"])
        hbm_max_blocks = int(case_cfg["hbm_max_blocks"])

        print(
            f"[M1] Running case={case_name} (seq_len={seq_len}, decode_steps={decode_steps}, "
            f"hbm_max_blocks={hbm_max_blocks})...",
            flush=True,
        )
        prompt_ids = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=enable_thinking)
        native_res = run_native_hf(model, prompt_ids, decode_steps=decode_steps)

        tv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": model_path,
                "kv_spec": cfg["kv_spec"],
                "hbm_max_blocks": hbm_max_blocks,
                "seed": seed,
                "enable_thinking": enable_thinking,
                "do_sample": bool(cfg["do_sample"]),
            }
        )
        proto_res = run_prototype_paged(model, tv_cfg, prompt_ids, decode_steps=decode_steps)

        summary = compare_case(
            case_name=case_name,
            seq_len=seq_len,
            decode_steps=decode_steps,
            tokenizer=tokenizer,
            native_res=native_res,
            proto_res=proto_res,
        )
        results_cases[case_name] = summary
        print(
            f"[M1] {case_name}: match={summary['exact_token_matches']}/{summary['total_tokens_compared']} "
            f"({summary['exact_token_match_rate'] * 100:.2f}%), "
            f"max_abs_diff={summary['max_abs_diff_overall']}, "
            f"min_margin={summary['min_top1_top2_margin']}, pass={summary['pass_case']}",
            flush=True,
        )

    pass_gate_m1 = all(c["pass_case"] for c in results_cases.values())
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": model_path,
        "dtype": str(cfg["dtype"]),
        "seed": seed,
        "enable_thinking": enable_thinking,
        "do_sample": bool(cfg["do_sample"]),
        "kv_spec": cfg["kv_spec"],
        "pass_gate_m1": pass_gate_m1,
        "cases": results_cases,
    }
    out_path = Path(cfg["outputs"]["alignment_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M1] Saved {out_path} | pass_gate_m1={pass_gate_m1}", flush=True)
    return 0 if pass_gate_m1 else 2


if __name__ == "__main__":
    raise SystemExit(main())
