#!/usr/bin/env python3
"""Stage M2: Verify 3-tier KV lifecycle, Archive & Switch, O_DIRECT SSD hits, and sliding_window sparse oracle alignment."""

from __future__ import annotations

import argparse
import gc
import json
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
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from m1_verify_alignment import (  # noqa: E402
    _override_hf_sdpa_gqa,
    build_exact_length_prompt,
    summarize_tpot,
)
from tiered_kv import TieredKVConfig, TieredKVEngine  # noqa: E402

MIB = 1024 ** 2


def _to_vocab_1d(logits: torch.Tensor) -> torch.Tensor:
    """Normalize [1, 1, V], [1, V], or [V] logits into CPU FP32 1D [V]."""
    t = logits.detach().float().cpu()
    if t.ndim == 3:
        t = t[0, -1, :]
    elif t.ndim == 2:
        t = t[0, :]
    return t.reshape(-1)


def compute_expected_sliding_blocks(
    total_tokens_before: int,
    block_size: int,
    sink_blocks: int,
    recent_window_blocks: int,
    static_anchors: Sequence[int],
    extra_anchors: Optional[Sequence[int]],
) -> List[int]:
    """Deterministically compute expected sliding_window + anchor block IDs for step at logical_pos=total_tokens_before."""
    tail_id = total_tokens_before // block_size
    sinks = range(0, min(sink_blocks, tail_id + 1))
    recent_start = max(0, tail_id - recent_window_blocks)
    recent = range(recent_start, tail_id)
    anchors = [
        int(b)
        for b in list(static_anchors) + list(extra_anchors or [])
        if 0 <= int(b) <= tail_id
    ]
    return sorted(set(sinks) | set(anchors) | set(recent) | {tail_id})


def resolve_step_anchors(
    step_anchors_cfg: Sequence[Dict[str, Any]], decode_step: int
) -> List[int]:
    """Return configured extra anchor block IDs active at 0-based decode_step."""
    out: List[int] = []
    for item in step_anchors_cfg:
        if int(item["start_step"]) <= decode_step <= int(item["end_step"]):
            out.extend(int(b) for b in item["blocks"])
    return sorted(set(out))


class DenseSparseOracleRunner:
    """Unpaged dense Post-RoPE KV oracle performing identical sliding_window block selection without tiering or eviction."""

    def __init__(self, model: Any, max_seq_len: int, block_size: int, device: str = "cuda") -> None:
        self.model = model
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.device = torch.device(device)
        self.num_layers = int(model.config.num_hidden_layers)
        self.num_kv_heads = int(model.config.num_key_value_heads)
        self.head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
        self.k_bufs: List[torch.Tensor] = []
        self.v_bufs: List[torch.Tensor] = []
        self.cur_len = 0

    def prefill(self, input_ids_cpu: torch.Tensor) -> Tuple[torch.Tensor, int]:
        input_ids = input_ids_cpu.to(self.device)
        seq_len = int(input_ids.shape[1])
        dtype = next(self.model.parameters()).dtype

        self.k_bufs = [
            torch.empty((1, self.num_kv_heads, self.max_seq_len, self.head_dim), dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_bufs = [
            torch.empty((1, self.num_kv_heads, self.max_seq_len, self.head_dim), dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

        with _override_hf_sdpa_gqa(True), torch.inference_mode():
            out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for l_idx in range(self.num_layers):
                if hasattr(pkv, "layers"):
                    k_l, v_l = pkv.layers[l_idx].keys, pkv.layers[l_idx].values
                else:
                    k_l, v_l = pkv[l_idx]
                self.k_bufs[l_idx][:, :, :seq_len, :].copy_(k_l)
                self.v_bufs[l_idx][:, :, :seq_len, :].copy_(v_l)
            logits0 = _to_vocab_1d(out.logits)
            next_tok = int(logits0.argmax().item())
            del out, pkv
        self.cur_len = seq_len
        return logits0, next_tok

    def decode_step(
        self, token_id: int, selected_block_ids: Sequence[int]
    ) -> Tuple[torch.Tensor, int]:
        logical_pos = self.cur_len
        new_total = self.cur_len + 1
        spans = [
            torch.arange(
                bid * self.block_size,
                min((bid + 1) * self.block_size, new_total),
                device=self.device,
                dtype=torch.long,
            )
            for bid in selected_block_ids
        ]
        idx = torch.cat(spans, dim=0)

        with torch.inference_mode():
            tok_t = torch.tensor([[token_id]], device=self.device, dtype=torch.long)
            pos_ids = torch.tensor([[logical_pos]], device=self.device, dtype=torch.long)
            hidden_states = self.model.model.embed_tokens(tok_t)
            cos, sin = self.model.model.rotary_emb(hidden_states, pos_ids)

            for l_idx, layer in enumerate(self.model.model.layers):
                residual = hidden_states
                normed = layer.input_layernorm(hidden_states)
                attn = layer.self_attn
                bsz, q_len, _ = normed.shape

                q = attn.q_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                k_new = attn.k_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                v_new = attn.v_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                q = attn.q_norm(q)
                k_new = attn.k_norm(k_new)
                q, k_new = apply_rotary_pos_emb(q, k_new, cos, sin)

                self.k_bufs[l_idx][:, :, logical_pos : logical_pos + 1, :].copy_(k_new)
                self.v_bufs[l_idx][:, :, logical_pos : logical_pos + 1, :].copy_(v_new)

                k_sel = self.k_bufs[l_idx][:, :, idx, :]
                v_sel = self.v_bufs[l_idx][:, :, idx, :]
                k_rep = repeat_kv(k_sel, attn.num_key_value_groups)
                v_rep = repeat_kv(v_sel, attn.num_key_value_groups)

                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_rep,
                    v_rep,
                    attn_mask=None,
                    dropout_p=0.0,
                    scale=attn.scaling,
                    is_causal=False,
                )
                attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
                hidden_states = residual + attn.o_proj(attn_out)

                residual = hidden_states
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

            hidden_states = self.model.model.norm(hidden_states)
            logits = _to_vocab_1d(self.model.lm_head(hidden_states[:, -1:, :]))
            next_tok = int(logits.argmax().item())

        self.cur_len = new_total
        return logits, next_tok

    def cleanup(self) -> None:
        self.k_bufs.clear()
        self.v_bufs.clear()
        gc.collect()
        torch.cuda.empty_cache()


def run_oracle_sparse(
    model: Any,
    input_ids_cpu: torch.Tensor,
    seq_len: int,
    decode_steps: int,
    block_size: int,
    sink_blocks: int,
    recent_window_blocks: int,
    static_anchors: Sequence[int],
    step_anchors_cfg: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute DenseSparseOracleRunner cleanly and release GPU oracle buffers immediately."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    oracle = DenseSparseOracleRunner(model=model, max_seq_len=seq_len + decode_steps + 2, block_size=block_size)
    tokens: List[int] = []
    logits_history: List[torch.Tensor] = []
    expected_selected: List[List[int]] = []

    try:
        logits0, next_tok = oracle.prefill(input_ids_cpu)
        logits_history.append(logits0)
        tokens.append(next_tok)
        expected_selected.append(list(range((seq_len + block_size - 1) // block_size)))

        cur_tok = next_tok
        for s_idx in range(decode_steps):
            extras = resolve_step_anchors(step_anchors_cfg, s_idx)
            sel = compute_expected_sliding_blocks(
                total_tokens_before=seq_len + s_idx,
                block_size=block_size,
                sink_blocks=sink_blocks,
                recent_window_blocks=recent_window_blocks,
                static_anchors=static_anchors,
                extra_anchors=extras,
            )
            logits_s, next_tok = oracle.decode_step(cur_tok, sel)
            logits_history.append(logits_s)
            tokens.append(next_tok)
            expected_selected.append(sel)
            cur_tok = next_tok

        return {
            "tokens": tokens,
            "logits": logits_history,
            "expected_selected": expected_selected,
        }
    finally:
        oracle.cleanup()


def run_tiered_gate(
    model: Any,
    kv_cfg: TieredKVConfig,
    input_ids_cpu: torch.Tensor,
    decode_steps: int,
    step_anchors_cfg: Sequence[Dict[str, Any]],
    expected_selected: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Execute TieredKVEngine with Archive & Switch, step anchors, and 4-phase memory profiling."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    engine = TieredKVEngine(model=model, config=kv_cfg, device="cuda")
    tokens: List[int] = []
    logits_history: List[torch.Tensor] = []
    step_infos: List[Dict[str, Any]] = []
    tpot_ms: List[float] = []
    selection_mismatch_steps: List[int] = []

    try:
        logits0, next_tok = engine.prefill(input_ids_cpu, seq_id=0)
        logits_history.append(_to_vocab_1d(logits0))
        tokens.append(next_tok)
        info0 = dict(engine.last_step_info)
        step_infos.append(info0)

        cur_tok = next_tok
        for s_idx in range(decode_steps):
            extras = resolve_step_anchors(step_anchors_cfg, s_idx)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits_s, next_tok = engine.decode_step(cur_tok, extra_anchor_block_ids=extras)
            logits_cpu = _to_vocab_1d(logits_s)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            tpot_ms.append((t1 - t0) * 1000.0)
            logits_history.append(logits_cpu)
            tokens.append(next_tok)
            info = dict(engine.last_step_info)
            step_infos.append(info)
            if list(info.get("selected_block_ids", [])) != list(expected_selected[s_idx + 1]):
                selection_mismatch_steps.append(s_idx)
            cur_tok = next_tok

        prof_summary = engine.profiler.summary()
        return {
            "tokens": tokens,
            "logits": logits_history,
            "step_infos": step_infos,
            "tpot": summarize_tpot(tpot_ms),
            "profiler": prof_summary,
            "selection_mismatch_steps": selection_mismatch_steps,
            "final_total_blocks": len(engine.block_table),
            "final_total_tokens": engine.block_table.total_tokens,
            "sealed_blocks_count": sum(
                1 for b in engine.block_table.blocks if b.state.value == "SEALED"
            ),
            "hbm_pool_mib": round(engine.hbm_pool.pool_mib, 2),
            "ram_pool_mib": round(engine.ram_pool.pool_mib, 2),
        }
    finally:
        engine.cleanup()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def evaluate_gate(
    gate_name: str,
    gate_cfg: Dict[str, Any],
    tokenizer: Any,
    oracle_res: Dict[str, Any],
    tiered_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare Oracle vs TieredKVEngine tokens/logits and check Pass Gate M2 assertions."""
    o_toks = oracle_res["tokens"]
    t_toks = tiered_res["tokens"]
    o_logits = oracle_res["logits"]
    t_logits = tiered_res["logits"]
    step_infos = tiered_res["step_infos"]

    per_step_max_diff: List[float] = []
    per_step_margins: List[float] = []
    opened_steps: List[int] = []
    sealed_steps: List[int] = []
    logits_within_margin = True

    for idx in range(len(o_toks)):
        diff = float((o_logits[idx] - t_logits[idx]).abs().max().item())
        top2 = torch.topk(o_logits[idx], k=2).values
        margin = float((top2[0] - top2[1]).item())
        per_step_max_diff.append(diff)
        per_step_margins.append(margin)
        if not ((diff == 0.0) or (diff < margin)):
            logits_within_margin = False

        info = step_infos[idx]
        if bool(info.get("opened_new_block", False)):
            opened_steps.append(idx)
        if bool(info.get("sealed_block", False)):
            sealed_steps.append(idx)

    matches = sum(1 for a, b in zip(o_toks, t_toks) if a == b)
    all_match = matches == len(o_toks)
    text_preview = tokenizer.decode(t_toks, skip_special_tokens=False)
    has_think = "<think>" in text_preview or "</think>" in text_preview

    prof = tiered_res["profiler"]
    mem = prof["memory_mib"]
    hits = prof["tier_hits"]
    traffic = prof["traffic"]
    selection_match = len(tiered_res["selection_mismatch_steps"]) == 0

    assertions: Dict[str, bool] = {
        "exact_token_match_100pct": all_match,
        "logits_within_margin": logits_within_margin,
        "no_think_tag": not has_think,
        "selection_ids_match_oracle": selection_match,
        "decode_peak_below_prefill_peak": mem["decode_peak_allocated_mib"] < mem["prefill_peak_allocated_mib"],
    }

    if gate_name == "gate1_8k_skip_blocks":
        assertions["ram_archive_populated"] = mem["prefill_peak_allocated_mib"] > mem["post_prefill_allocated_mib"]
    elif gate_name == "gate2_partial_tail_cross_boundaries":
        assertions["opened_at_least_3_blocks"] = len(opened_steps) >= 3
        assertions["sealed_at_least_3_blocks"] = len(sealed_steps) >= 3
    elif gate_name == "gate3_constrained_hbm_slot_reuse":
        assertions["hbm_slot_reuse_at_least_4"] = prof["hbm_slot_reuse_count"] >= 4
    elif gate_name == "gate4_cold_ssd_and_ram_swapback":
        ssd_dir = gate_cfg.get("ssd_cache_dir")
        assertions["ram_hits_at_least_2"] = hits["ram_hits"] >= 2
        assertions["ssd_hits_at_least_3"] = hits["ssd_hits"] >= 3
        assertions["ssd_to_ram_at_least_3"] = traffic["ssd_to_ram_blocks"] >= 3
        assertions["ram_to_ssd_positive"] = traffic["ram_to_ssd_blocks"] > 0
        assertions["ssd_dir_cleaned"] = (ssd_dir is None) or (not Path(ssd_dir).exists())

    pass_gate = all(assertions.values())
    return {
        "gate_name": gate_name,
        "description": gate_cfg["description"],
        "seq_len": int(gate_cfg["seq_len"]),
        "decode_steps": int(gate_cfg["decode_steps"]),
        "hbm_max_blocks": int(gate_cfg["hbm_max_blocks"]),
        "ram_max_blocks": int(gate_cfg["ram_max_blocks"]),
        "ssd_cache_dir": gate_cfg.get("ssd_cache_dir"),
        "ssd_io_mode": gate_cfg.get("ssd_io_mode"),
        "sink_blocks": int(gate_cfg["sink_blocks"]),
        "recent_window_blocks": int(gate_cfg["recent_window_blocks"]),
        "alignment": {
            "exact_token_matches": matches,
            "total_tokens_compared": len(o_toks),
            "exact_token_match_rate": round(matches / len(o_toks), 6),
            "max_abs_diff_overall": round(max(per_step_max_diff), 6),
            "median_max_abs_diff": round(float(np.median(per_step_max_diff)), 6),
            "min_top1_top2_margin": round(min(per_step_margins), 6),
            "logits_within_margin": logits_within_margin,
            "selection_mismatch_steps": tiered_res["selection_mismatch_steps"],
            "contains_think_tag": has_think,
            "decoded_text_preview": text_preview[:240],
        },
        "block_boundaries_crossed": {
            "opened_count": len(opened_steps),
            "sealed_count": len(sealed_steps),
            "opened_steps": opened_steps,
            "sealed_steps": sealed_steps,
            "final_total_blocks": tiered_res["final_total_blocks"],
            "final_total_tokens": tiered_res["final_total_tokens"],
            "sealed_blocks_count": tiered_res["sealed_blocks_count"],
        },
        "pool_mib": {
            "hbm_pool_mib": tiered_res["hbm_pool_mib"],
            "ram_pool_mib": tiered_res["ram_pool_mib"],
        },
        "profiler": prof,
        "tpot": tiered_res["tpot"],
        "assertions": assertions,
        "pass_gate": pass_gate,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M2 verification: 3-tier KV cache + sliding_window.")
    parser.add_argument("--config", default="/workspace/configs/m2_verify.yaml", help="Path to M2 YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_path = str(cfg["model_path"])
    enable_thinking = bool(cfg["enable_thinking"])
    do_sample = bool(cfg["do_sample"])
    block_size = int(cfg["kv_spec"]["block_size"])

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    print("[M2] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # Short GPU warmup so rocBLAS / CK FlashAttention kernels are compiled once before measurements
    warmup_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=enable_thinking)
    _ = run_oracle_sparse(model, warmup_ids, 64, 2, block_size, 1, 2, [], [])
    warm_kv = TieredKVConfig.from_dict(
        {
            "model_path": model_path,
            "kv_spec": cfg["kv_spec"],
            "hbm_max_blocks": 8,
            "ram_max_blocks": 8,
            "selection_policy": "sliding_window",
            "sink_blocks": 1,
            "recent_window_blocks": 2,
            "seed": seed,
            "enable_thinking": enable_thinking,
            "do_sample": do_sample,
        }
    )
    _ = run_tiered_gate(model, warm_kv, warmup_ids, 2, [], [[0, 1, 2, 3], [0, 2, 3, 4], [0, 3, 4]])

    gate_results: Dict[str, Any] = {}
    for gate_name, gcfg in cfg["gates"].items():
        seq_len = int(gcfg["seq_len"])
        decode_steps = int(gcfg["decode_steps"])
        step_anchors_cfg = gcfg.get("step_anchors", []) or []

        print(
            f"[M2] Running {gate_name} (seq_len={seq_len}, decode={decode_steps}, "
            f"hbm={gcfg['hbm_max_blocks']}, ram={gcfg['ram_max_blocks']}, ssd={gcfg.get('ssd_cache_dir')})...",
            flush=True,
        )
        prompt_ids = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=enable_thinking)
        oracle_res = run_oracle_sparse(
            model=model,
            input_ids_cpu=prompt_ids,
            seq_len=seq_len,
            decode_steps=decode_steps,
            block_size=block_size,
            sink_blocks=int(gcfg["sink_blocks"]),
            recent_window_blocks=int(gcfg["recent_window_blocks"]),
            static_anchors=gcfg.get("anchor_block_ids", []),
            step_anchors_cfg=step_anchors_cfg,
        )

        kv_cfg = TieredKVConfig.from_dict(
            {
                "model_path": model_path,
                "kv_spec": cfg["kv_spec"],
                "hbm_max_blocks": int(gcfg["hbm_max_blocks"]),
                "ram_max_blocks": int(gcfg["ram_max_blocks"]),
                "ssd_cache_dir": gcfg.get("ssd_cache_dir"),
                "ssd_io_mode": str(gcfg.get("ssd_io_mode", "o_direct_cold")),
                "selection_policy": str(gcfg.get("selection_policy", "sliding_window")),
                "eviction_policy": str(gcfg.get("eviction_policy", "lru")),
                "sink_blocks": int(gcfg["sink_blocks"]),
                "recent_window_blocks": int(gcfg["recent_window_blocks"]),
                "anchor_block_ids": gcfg.get("anchor_block_ids", []),
                "seed": seed,
                "enable_thinking": enable_thinking,
                "do_sample": do_sample,
            }
        )
        tiered_res = run_tiered_gate(
            model=model,
            kv_cfg=kv_cfg,
            input_ids_cpu=prompt_ids,
            decode_steps=decode_steps,
            step_anchors_cfg=step_anchors_cfg,
            expected_selected=oracle_res["expected_selected"],
        )

        summary = evaluate_gate(gate_name, gcfg, tokenizer, oracle_res, tiered_res)
        gate_results[gate_name] = summary
        prof = summary["profiler"]
        mem = prof["memory_mib"]
        hits = prof["tier_hits"]
        print(
            f"[M2] {gate_name}: match={summary['alignment']['exact_token_matches']}/{summary['alignment']['total_tokens_compared']}, "
            f"max_diff={summary['alignment']['max_abs_diff_overall']}, "
            f"prefill_peak={mem['prefill_peak_allocated_mib']}->{mem['post_prefill_allocated_mib']} MiB, "
            f"decode_peak={mem['decode_peak_allocated_mib']} MiB, "
            f"hits(H/R/S)={hits['hbm_hits']}/{hits['ram_hits']}/{hits['ssd_hits']}, "
            f"reuse={prof['hbm_slot_reuse_count']}, tpot_med={summary['tpot']['median_ms']}ms, "
            f"pass={summary['pass_gate']}",
            flush=True,
        )

    pass_gate_m2 = all(g["pass_gate"] for g in gate_results.values())
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": model_path,
        "dtype": str(cfg["dtype"]),
        "seed": seed,
        "enable_thinking": enable_thinking,
        "do_sample": do_sample,
        "kv_spec": cfg["kv_spec"],
        "pass_gate_m2": pass_gate_m2,
        "gates": gate_results,
    }
    out_path = Path(cfg["outputs"]["verification_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M2] Saved {out_path} | pass_gate_m2={pass_gate_m2}", flush=True)
    return 0 if pass_gate_m2 else 2


if __name__ == "__main__":
    raise SystemExit(main())
