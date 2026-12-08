#!/usr/bin/env python3
"""Stage M3: Verify dynamic block sparsity, adaptive full fallback, shared-prefix Ref-LRU, and 16K/32K E2E."""

from __future__ import annotations

import argparse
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
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from m1_verify_alignment import (  # noqa: E402
    _override_hf_sdpa_gqa,
    build_exact_length_prompt,
    run_native_hf,
    summarize_tpot,
)
from m2_verify_tiers_sw import _to_vocab_1d  # noqa: E402
from tiered_kv import TieredKVConfig, TieredKVEngine, score_quest_upper_bound  # noqa: E402
from tiered_kv.qwen3_adapter import Qwen3PagedAdapter  # noqa: E402


class DenseDynamicOracleRunner:
    """Unpaged dense Post-RoPE KV oracle computing unpaged (k_min, k_max) bounds and Quest scores."""

    def __init__(
        self,
        model: Any,
        max_seq_len: int,
        block_size: int,
        selection_policy: str,
        sink_blocks: int,
        recent_window_blocks: int,
        k_budget: int,
        hbm_max_blocks: int,
        score_agg: str = "max",
        adaptive_full_fallback: bool = False,
        dense_first_k_layers: int = 2,
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.selection_policy = selection_policy
        self.sink_blocks = sink_blocks
        self.recent_window_blocks = recent_window_blocks
        self.k_budget = k_budget
        self.hbm_max_blocks = hbm_max_blocks
        self.score_agg = score_agg
        self.adaptive_full_fallback = adaptive_full_fallback
        self.dense_first_k_layers = dense_first_k_layers if selection_policy == "hybrid_dense_first_k" else 0
        self.device = torch.device(device)

        self.num_layers = int(model.config.num_hidden_layers)
        self.num_kv_heads = int(model.config.num_key_value_heads)
        self.head_dim = int(
            getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
        )
        self.track_all_layers = selection_policy in ("hybrid_dense_first_k", "dynamic_per_layer")

        self.k_bufs: List[torch.Tensor] = []
        self.v_bufs: List[torch.Tensor] = []
        self.k_min_blocks: List[List[torch.Tensor]] = []
        self.k_max_blocks: List[List[torch.Tensor]] = []
        self.cur_len = 0

    def _summarize_layers_range(self) -> List[int]:
        return list(range(self.num_layers)) if self.track_all_layers else [0]

    def _append_sealed_summary(self, blk_idx: int) -> None:
        s_tok = blk_idx * self.block_size
        e_tok = s_tok + self.block_size
        for l_idx in self._summarize_layers_range():
            k_blk = self.k_bufs[l_idx][0, :, s_tok:e_tok, :]
            self.k_min_blocks[l_idx].append(k_blk.amin(dim=-2))
            self.k_max_blocks[l_idx].append(k_blk.amax(dim=-2))

    def _select_blocks_for_layer(
        self, layer_idx: int, q_rope: torch.Tensor, new_total_len: int
    ) -> Tuple[List[int], int]:
        num_total_blocks = (new_total_len + self.block_size - 1) // self.block_size
        if self.adaptive_full_fallback and num_total_blocks <= self.hbm_max_blocks:
            return list(range(num_total_blocks)), 0

        tail_id = num_total_blocks - 1
        num_sealed = num_total_blocks if (new_total_len % self.block_size == 0) else (num_total_blocks - 1)
        # During a decode step at index logical_pos, block tail_id was not yet sealed before commit.
        if (new_total_len - 1) // self.block_size == tail_id and (new_total_len % self.block_size == 0):
            # Tail reaches block_size right after this token, so prior to commit only 0..tail_id-1 were sealed.
            num_sealed = tail_id

        budget = min(self.k_budget, self.hbm_max_blocks)
        mandatory = set(range(min(self.sink_blocks, num_total_blocks)))
        mandatory.add(tail_id)

        recent_end = tail_id - 1
        recent_added = 0
        bid = recent_end
        while bid >= 0 and recent_added < self.recent_window_blocks and len(mandatory) < budget:
            if bid not in mandatory:
                mandatory.add(bid)
                recent_added += 1
            bid -= 1

        selected = set(mandatory)
        dyn_slots = budget - len(selected)
        non_win_picked = 0
        if dyn_slots > 0 and num_sealed > 0:
            sum_l = layer_idx if self.track_all_layers else 0
            k_min = torch.stack(self.k_min_blocks[sum_l][:num_sealed], dim=0)
            k_max = torch.stack(self.k_max_blocks[sum_l][:num_sealed], dim=0)
            scores = score_quest_upper_bound(q_rope, k_min, k_max, score_agg=self.score_agg)
            for b in selected:
                if 0 <= b < num_sealed:
                    scores[b] = -float("inf")
            avail = int(torch.isfinite(scores).sum().item())
            if avail > 0:
                k_pick = min(dyn_slots, avail)
                top_ids = torch.argsort(-scores, stable=True)[:k_pick].tolist()
                selected.update(int(x) for x in top_ids)
                non_win_picked = len(top_ids)

        return sorted(selected), non_win_picked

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
        self.k_min_blocks = [[] for _ in range(self.num_layers)]
        self.k_max_blocks = [[] for _ in range(self.num_layers)]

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
        full_blocks = seq_len // self.block_size
        for b in range(full_blocks):
            self._append_sealed_summary(b)
        return logits0, next_tok

    def decode_step(self, token_id: int) -> Tuple[torch.Tensor, int, List[int], int]:
        logical_pos = self.cur_len
        new_total = self.cur_len + 1
        num_total_blocks = (new_total + self.block_size - 1) // self.block_size

        def build_idx(block_ids: Sequence[int]) -> torch.Tensor:
            spans = [
                torch.arange(
                    bid * self.block_size,
                    min((bid + 1) * self.block_size, new_total),
                    device=self.device,
                    dtype=torch.long,
                )
                for bid in block_ids
            ]
            return torch.cat(spans, dim=0)

        shared_idx: Optional[torch.Tensor] = None
        repr_selected: List[int] = []
        non_win_picked = 0

        with torch.inference_mode():
            tok_t = torch.tensor([[token_id]], device=self.device, dtype=torch.long)
            pos_ids = torch.tensor([[logical_pos]], device=self.device, dtype=torch.long)
            hidden_states = self.model.model.embed_tokens(tok_t)
            cos, sin = self.model.model.rotary_emb(hidden_states, pos_ids)

            is_fallback = self.adaptive_full_fallback and num_total_blocks <= self.hbm_max_blocks
            if is_fallback:
                repr_selected = list(range(num_total_blocks))
                shared_idx = torch.arange(new_total, device=self.device, dtype=torch.long)

            for l_idx, layer in enumerate(self.model.model.layers):
                residual = hidden_states
                normed = layer.input_layernorm(hidden_states)
                attn = layer.self_attn
                bsz, q_len, _ = normed.shape

                q = attn.q_norm(attn.q_proj(normed).view(bsz, q_len, -1, attn.head_dim)).transpose(1, 2)
                k_new = attn.k_norm(attn.k_proj(normed).view(bsz, q_len, -1, attn.head_dim)).transpose(1, 2)
                v_new = attn.v_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                q, k_new = apply_rotary_pos_emb(q, k_new, cos, sin)

                self.k_bufs[l_idx][:, :, logical_pos : logical_pos + 1, :].copy_(k_new)
                self.v_bufs[l_idx][:, :, logical_pos : logical_pos + 1, :].copy_(v_new)

                if is_fallback:
                    assert shared_idx is not None
                    idx = shared_idx
                elif self.selection_policy == "dynamic_layer0":
                    if l_idx == 0:
                        repr_selected, non_win_picked = self._select_blocks_for_layer(0, q, new_total)
                        shared_idx = build_idx(repr_selected)
                    assert shared_idx is not None
                    idx = shared_idx
                elif self.selection_policy == "hybrid_dense_first_k":
                    if l_idx < self.dense_first_k_layers:
                        idx = torch.arange(new_total, device=self.device, dtype=torch.long)
                    else:
                        if l_idx == self.dense_first_k_layers:
                            repr_selected, non_win_picked = self._select_blocks_for_layer(l_idx, q, new_total)
                            shared_idx = build_idx(repr_selected)
                        assert shared_idx is not None
                        idx = shared_idx
                elif self.selection_policy == "dynamic_per_layer":
                    sel_l, nwp_l = self._select_blocks_for_layer(l_idx, q, new_total)
                    if l_idx == 0:
                        repr_selected = sel_l
                        non_win_picked = nwp_l
                    idx = build_idx(sel_l)
                else:
                    raise ValueError(f"Unsupported oracle policy '{self.selection_policy}'")

                k_sel = self.k_bufs[l_idx][:, :, idx, :]
                v_sel = self.v_bufs[l_idx][:, :, idx, :]
                k_rep = repeat_kv(k_sel, attn.num_key_value_groups)
                v_rep = repeat_kv(v_sel, attn.num_key_value_groups)

                attn_out = F.scaled_dot_product_attention(
                    q, k_rep, v_rep, attn_mask=None, dropout_p=0.0, scale=attn.scaling, is_causal=False
                )
                attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
                hidden_states = residual + attn.o_proj(attn_out)
                hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

            hidden_states = self.model.model.norm(hidden_states)
            logits = _to_vocab_1d(self.model.lm_head(hidden_states[:, -1:, :]))
            next_tok = int(logits.argmax().item())

        self.cur_len = new_total
        if (new_total % self.block_size) == 0:
            self._append_sealed_summary((new_total // self.block_size) - 1)
        return logits, next_tok, repr_selected, non_win_picked

    def cleanup(self) -> None:
        self.k_bufs.clear()
        self.v_bufs.clear()
        self.k_min_blocks.clear()
        self.k_max_blocks.clear()
        gc.collect()
        torch.cuda.empty_cache()


def _compare_sequences(
    ref_tokens: Sequence[int],
    ref_logits: Sequence[torch.Tensor],
    cand_tokens: Sequence[int],
    cand_logits: Sequence[torch.Tensor],
    tokenizer: Any,
) -> Dict[str, Any]:
    matches = sum(1 for a, b in zip(ref_tokens, cand_tokens) if a == b)
    max_diffs: List[float] = []
    margins: List[float] = []
    within_margin = True

    for r_l, c_l in zip(ref_logits, cand_logits):
        diff = float((r_l - c_l).abs().max().item())
        top2 = torch.topk(r_l, k=2).values
        margin = float((top2[0] - top2[1]).item())
        max_diffs.append(diff)
        margins.append(margin)
        if not ((diff == 0.0) or (diff < margin)):
            within_margin = False

    preview = tokenizer.decode(list(cand_tokens), skip_special_tokens=False)
    has_think = "<think>" in preview or "</think>" in preview
    return {
        "exact_token_matches": matches,
        "total_tokens_compared": len(ref_tokens),
        "exact_token_match_rate": round(matches / len(ref_tokens), 6),
        "max_abs_diff_overall": round(max(max_diffs), 6),
        "median_max_abs_diff": round(float(np.median(max_diffs)), 6),
        "min_top1_top2_margin": round(min(margins), 6),
        "logits_within_margin": within_margin,
        "contains_think_tag": has_think,
        "decoded_text_preview": preview[:220],
    }


def _run_oracle_dynamic(
    model: Any,
    input_ids_cpu: torch.Tensor,
    decode_steps: int,
    block_size: int,
    case_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    seq_len = int(input_ids_cpu.shape[1])
    oracle = DenseDynamicOracleRunner(
        model=model,
        max_seq_len=seq_len + decode_steps + 2,
        block_size=block_size,
        selection_policy=str(case_cfg["selection_policy"]),
        sink_blocks=int(case_cfg["sink_blocks"]),
        recent_window_blocks=int(case_cfg["recent_window_blocks"]),
        k_budget=int(case_cfg["k_budget"]),
        hbm_max_blocks=int(case_cfg["hbm_max_blocks"]),
        score_agg=str(case_cfg.get("score_agg", "max")),
        adaptive_full_fallback=bool(case_cfg.get("adaptive_full_fallback", False)),
        dense_first_k_layers=int(case_cfg.get("dense_first_k_layers", 2)),
    )
    tokens: List[int] = []
    logits: List[torch.Tensor] = []
    selected_per_step: List[List[int]] = []
    non_win_counts: List[int] = []

    try:
        l0, tok = oracle.prefill(input_ids_cpu)
        logits.append(l0)
        tokens.append(tok)
        cur_tok = tok
        for _ in range(decode_steps):
            l_s, tok, sel, nwp = oracle.decode_step(cur_tok)
            logits.append(l_s)
            tokens.append(tok)
            selected_per_step.append(sel)
            non_win_counts.append(nwp)
            cur_tok = tok
        return {
            "tokens": tokens,
            "logits": logits,
            "selected_per_step": selected_per_step,
            "non_window_dynamic_selections": sum(non_win_counts),
        }
    finally:
        oracle.cleanup()


def _run_engine_single(
    model: Any,
    kv_cfg: TieredKVConfig,
    input_ids_cpu: torch.Tensor,
    decode_steps: int,
    tokenizer: Any,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    engine = TieredKVEngine(model=model, config=kv_cfg, device="cuda")
    tokens: List[int] = []
    logits: List[torch.Tensor] = []
    selected_per_step: List[List[int]] = []
    tpot_ms: List[float] = []

    try:
        l0, tok = engine.prefill(input_ids_cpu, seq_id=0)
        logits.append(_to_vocab_1d(l0))
        tokens.append(tok)
        cur_tok = tok

        for _ in range(decode_steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            l_s, tok = engine.decode_step(cur_tok)
            l_cpu = _to_vocab_1d(l_s)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            tpot_ms.append((t1 - t0) * 1000.0)
            logits.append(l_cpu)
            tokens.append(tok)
            selected_per_step.append(list(engine.last_step_info.get("selected_block_ids", [])))
            cur_tok = tok

        preview = tokenizer.decode(tokens, skip_special_tokens=False)
        return {
            "tokens": tokens,
            "logits": logits,
            "selected_per_step": selected_per_step,
            "tpot": summarize_tpot(tpot_ms),
            "profiler": engine.profiler.summary(),
            "contains_think_tag": ("<think>" in preview or "</think>" in preview),
            "decoded_text_preview": preview[:220],
        }
    finally:
        engine.cleanup()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def build_shared_prefix_and_suffixes(
    tokenizer: Any, prefix_len: int, suffix_len: int, num_requests: int
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Construct exact prefix_len shared token IDs and num_requests exact suffix_len private token IDs."""
    tpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__SPLIT_MARKER__"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    chat_head, chat_tail = tpl.split("__SPLIT_MARKER__", 1)

    doc_sentence = (
        "Technical specification section: distributed storage controllers partition tensors into aligned "
        "blocks tracked by chained hashes and key interval bounds for high-recall sparse retrieval. "
    )
    prefix_text = chat_head + "Shared Long Document Archive:\n" + (doc_sentence * 260)
    prefix_ids_full = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    if len(prefix_ids_full) < prefix_len:
        raise RuntimeError(f"Shared prefix too short: {len(prefix_ids_full)} < {prefix_len}")
    shared_prefix = torch.tensor([prefix_ids_full[:prefix_len]], dtype=torch.long)

    questions = [
        "Summarize the block alignment and chained prefix hash invariants described above.",
        "Explain how interval summary bounds accelerate sparse retrieval across memory tiers.",
        "Describe why eviction protection helps repeated document queries maintain fast hit rates.",
        "List the main constraints separating device HBM slots, host pinned RAM, and cold SSD blocks.",
    ]
    filler_units = [" alpha", " beta", " gamma", " delta", " node"]
    suffix_list: List[torch.Tensor] = []

    for idx in range(num_requests):
        q_base = f"\n\nQuery #{idx + 1}: {questions[idx % len(questions)]}\nContext marker {idx + 1}:"
        # Grow filler binary-search style until encoding fits suffix_len cleanly
        lo, hi = 1, max(600, suffix_len * 2)
        best_n = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            pad = "".join(filler_units[k % len(filler_units)] for k in range(mid))
            cand_ids = tokenizer(q_base + pad + chat_tail, add_special_tokens=False)["input_ids"]
            if len(cand_ids) <= suffix_len:
                best_n = mid
                lo = mid + 1
            else:
                hi = mid - 1
        text = q_base + "".join(filler_units[k % len(filler_units)] for k in range(best_n))
        cur_ids = tokenizer(text + chat_tail, add_special_tokens=False)["input_ids"]
        guard = 0
        while len(cur_ids) < suffix_len:
            cand = text + (" x" if guard % 2 == 0 else " 1")
            cand_ids = tokenizer(cand + chat_tail, add_special_tokens=False)["input_ids"]
            if len(cand_ids) <= suffix_len:
                text = cand
                cur_ids = cand_ids
            else:
                text = text + " a"
                cur_ids = tokenizer(text + chat_tail, add_special_tokens=False)["input_ids"]
            guard += 1
            if guard > 64:
                raise RuntimeError(f"Failed suffix exact len {suffix_len}, got {len(cur_ids)}")
        if len(cur_ids) != suffix_len:
            raise RuntimeError(f"Suffix len mismatch: {len(cur_ids)} vs {suffix_len}")
        suffix_list.append(torch.tensor([cur_ids], dtype=torch.long))

    return shared_prefix, suffix_list


def run_gate1_dynamic_alignment(model: Any, tokenizer: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    base = {
        "model_path": cfg["model_path"],
        "kv_spec": cfg["kv_spec"],
        "seed": cfg["seed"],
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
    }
    bs = int(cfg["kv_spec"]["block_size"])
    sub_results: Dict[str, Any] = {}

    for name, ccfg in cfg["gate1_dynamic_oracle_alignment"].items():
        seq_len = int(ccfg["seq_len"])
        decode_steps = int(ccfg["decode_steps"])
        print(f"[M3 Gate1] Running {name} (seq_len={seq_len}, policy={ccfg['selection_policy']})...", flush=True)
        prompt = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=bool(cfg["enable_thinking"]))
        oracle_res = _run_oracle_dynamic(model, prompt, decode_steps, bs, ccfg)

        kv_cfg = TieredKVConfig.from_dict({**base, **ccfg})
        eng_res = _run_engine_single(model, kv_cfg, prompt, decode_steps, tokenizer)

        cmp_res = _compare_sequences(
            oracle_res["tokens"], oracle_res["logits"], eng_res["tokens"], eng_res["logits"], tokenizer
        )
        mismatch_steps = [
            idx
            for idx, (o_s, e_s) in enumerate(zip(oracle_res["selected_per_step"], eng_res["selected_per_step"]))
            if o_s != e_s
        ]
        ssd_dir = ccfg.get("ssd_cache_dir")
        ssd_cleaned = (ssd_dir is None) or (not Path(ssd_dir).exists())
        non_win = oracle_res["non_window_dynamic_selections"]
        passed = (
            cmp_res["exact_token_matches"] == cmp_res["total_tokens_compared"]
            and cmp_res["logits_within_margin"]
            and (not cmp_res["contains_think_tag"])
            and len(mismatch_steps) == 0
            and non_win > 0
            and ssd_cleaned
        )
        sub_results[name] = {
            **cmp_res,
            "selection_ids_match_oracle": len(mismatch_steps) == 0,
            "selection_mismatch_steps": mismatch_steps,
            "non_window_dynamic_selections": non_win,
            "ssd_dir_cleaned": ssd_cleaned,
            "tpot": eng_res["tpot"],
            "profiler": eng_res["profiler"],
            "pass_case": passed,
        }
        print(
            f"[M3 Gate1] {name}: match={cmp_res['exact_token_matches']}/{cmp_res['total_tokens_compared']}, "
            f"max_diff={cmp_res['max_abs_diff_overall']}, non_win={non_win}, pass={passed}",
            flush=True,
        )

    return {"pass_gate": all(v["pass_case"] for v in sub_results.values()), "cases": sub_results}


def run_gate2_adaptive_fallback(model: Any, tokenizer: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    base = {
        "model_path": cfg["model_path"],
        "kv_spec": cfg["kv_spec"],
        "seed": cfg["seed"],
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
    }
    bs = int(cfg["kv_spec"]["block_size"])
    g2 = cfg["gate2_adaptive_full_fallback"]

    # Primary: 8K full fallback vs Native HF
    c1 = g2["8k_full_fallback_vs_native"]
    print("[M3 Gate2] Running 8k_full_fallback_vs_native...", flush=True)
    p1 = build_exact_length_prompt(tokenizer, int(c1["seq_len"]), enable_thinking=bool(cfg["enable_thinking"]))
    nat_res = run_native_hf(model, p1, int(c1["decode_steps"]))
    kv_c1 = TieredKVConfig.from_dict({**base, **c1})
    eng_c1 = _run_engine_single(model, kv_c1, p1, int(c1["decode_steps"]), tokenizer)
    cmp1 = _compare_sequences(nat_res["tokens"], nat_res["logits"], eng_c1["tokens"], eng_c1["logits"], tokenizer)
    fb_steps_1 = eng_c1["profiler"]["fallback_full_steps"]
    pass1 = (
        cmp1["exact_token_matches"] == cmp1["total_tokens_compared"]
        and cmp1["logits_within_margin"]
        and (not cmp1["contains_think_tag"])
        and fb_steps_1 == int(c1["decode_steps"])
    )

    # Inflection sub-check: 1K prompt crossing hbm_max_blocks=65 mid-decode
    c2 = g2["1k_inflection_crossing"]
    print("[M3 Gate2] Running 1k_inflection_crossing...", flush=True)
    p2 = build_exact_length_prompt(tokenizer, int(c2["seq_len"]), enable_thinking=bool(cfg["enable_thinking"]))
    orc2 = _run_oracle_dynamic(model, p2, int(c2["decode_steps"]), bs, c2)
    kv_c2 = TieredKVConfig.from_dict({**base, **c2})
    eng_c2 = _run_engine_single(model, kv_c2, p2, int(c2["decode_steps"]), tokenizer)
    cmp2 = _compare_sequences(orc2["tokens"], orc2["logits"], eng_c2["tokens"], eng_c2["logits"], tokenizer)
    fb_steps_2 = eng_c2["profiler"]["fallback_full_steps"]
    mismatch2 = [
        idx for idx, (o_s, e_s) in enumerate(zip(orc2["selected_per_step"], eng_c2["selected_per_step"])) if o_s != e_s
    ]
    pass2 = (
        cmp2["exact_token_matches"] == cmp2["total_tokens_compared"]
        and cmp2["logits_within_margin"]
        and (not cmp2["contains_think_tag"])
        and fb_steps_2 == 16
        and len(mismatch2) == 0
    )

    print(
        f"[M3 Gate2] 8k_fb: {cmp1['exact_token_matches']}/{cmp1['total_tokens_compared']} fb={fb_steps_1}, "
        f"1k_inflect: {cmp2['exact_token_matches']}/{cmp2['total_tokens_compared']} fb={fb_steps_2}, "
        f"pass={pass1 and pass2}",
        flush=True,
    )
    return {
        "pass_gate": pass1 and pass2,
        "cases": {
            "8k_full_fallback_vs_native": {
                **cmp1,
                "fallback_full_steps": fb_steps_1,
                "profiler": eng_c1["profiler"],
                "tpot": eng_c1["tpot"],
                "pass_case": pass1,
            },
            "1k_inflection_crossing": {
                **cmp2,
                "fallback_full_steps": fb_steps_2,
                "selection_mismatch_steps": mismatch2,
                "profiler": eng_c2["profiler"],
                "tpot": eng_c2["tpot"],
                "pass_case": pass2,
            },
        },
    }


def _run_prefix_session(
    model: Any,
    kv_cfg: TieredKVConfig,
    requests: Sequence[torch.Tensor],
    decode_steps: int,
    prefix_blocks: int,
    tokenizer: Any,
) -> List[Dict[str, Any]]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    engine = TieredKVEngine(model=model, config=kv_cfg, device="cuda")
    per_req: List[Dict[str, Any]] = []

    try:
        for req_idx, prompt_ids in enumerate(requests):
            tokens: List[int] = []
            logits: List[torch.Tensor] = []
            tpot_ms: List[float] = []

            l0, tok = engine.prefill(prompt_ids, seq_id=req_idx)
            logits.append(_to_vocab_1d(l0))
            tokens.append(tok)
            ret_post_prefill = engine.get_prefix_retention_stats(prefix_blocks)

            cur_tok = tok
            for _ in range(decode_steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                l_s, tok = engine.decode_step(cur_tok)
                l_cpu = _to_vocab_1d(l_s)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                tpot_ms.append((t1 - t0) * 1000.0)
                logits.append(l_cpu)
                tokens.append(tok)
                cur_tok = tok

            ret_post_decode = engine.get_prefix_retention_stats(prefix_blocks)
            preview = tokenizer.decode(tokens, skip_special_tokens=False)
            per_req.append(
                {
                    "req_idx": req_idx,
                    "tokens": tokens,
                    "logits": logits,
                    "retention_post_prefill": ret_post_prefill,
                    "retention_post_decode": ret_post_decode,
                    "tpot": summarize_tpot(tpot_ms),
                    "profiler": engine.profiler.summary(),
                    "contains_think_tag": ("<think>" in preview or "</think>" in preview),
                }
            )
        return per_req
    finally:
        engine.cleanup()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def _run_unpaged_prefix_oracle(
    model: Any,
    prefix_ids_cpu: torch.Tensor,
    suffix_ids_cpu: torch.Tensor,
    decode_steps: int,
    block_size: int,
    case_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Unpaged dense oracle performing identical split prefix+suffix prefill with zero paging or eviction."""
    prefix_len = int(prefix_ids_cpu.shape[1])
    suffix_len = int(suffix_ids_cpu.shape[1])
    seq_len = prefix_len + suffix_len
    ad = Qwen3PagedAdapter(model)
    oracle = DenseDynamicOracleRunner(
        model=model,
        max_seq_len=seq_len + decode_steps + 2,
        block_size=block_size,
        selection_policy=str(case_cfg["selection_policy"]),
        sink_blocks=int(case_cfg["sink_blocks"]),
        recent_window_blocks=int(case_cfg["recent_window_blocks"]),
        k_budget=int(case_cfg["k_budget"]),
        hbm_max_blocks=int(case_cfg["hbm_max_blocks"]),
        score_agg=str(case_cfg.get("score_agg", "max")),
    )
    tokens: List[int] = []
    logits: List[torch.Tensor] = []

    try:
        gc.collect()
        torch.cuda.empty_cache()
        dtype = next(model.parameters()).dtype
        oracle.k_bufs = [
            torch.empty(
                (1, oracle.num_kv_heads, oracle.max_seq_len, oracle.head_dim),
                dtype=dtype,
                device=oracle.device,
            )
            for _ in range(oracle.num_layers)
        ]
        oracle.v_bufs = [
            torch.empty(
                (1, oracle.num_kv_heads, oracle.max_seq_len, oracle.head_dim),
                dtype=dtype,
                device=oracle.device,
            )
            for _ in range(oracle.num_layers)
        ]
        oracle.k_min_blocks = [[] for _ in range(oracle.num_layers)]
        oracle.k_max_blocks = [[] for _ in range(oracle.num_layers)]

        with torch.inference_mode():
            prefix_gpu = prefix_ids_cpu.to(oracle.device)
            suffix_gpu = suffix_ids_cpu.to(oracle.device)
            pos_prefix = torch.arange(prefix_len, device=oracle.device, dtype=torch.long).unsqueeze(0)
            pos_suffix = torch.arange(
                prefix_len, seq_len, device=oracle.device, dtype=torch.long
            ).unsqueeze(0)
            _, prefix_kv = ad.prefill_collect_kv(prefix_gpu, pos_prefix)
            l0_3d, suf_kv = ad.prefill_suffix_with_prefix_kv(suffix_gpu, pos_suffix, prefix_kv)
            l0 = _to_vocab_1d(l0_3d)
            tok0 = int(l0.argmax().item())
            for l_idx in range(oracle.num_layers):
                oracle.k_bufs[l_idx][:, :, :prefix_len, :].copy_(prefix_kv[l_idx][0])
                oracle.v_bufs[l_idx][:, :, :prefix_len, :].copy_(prefix_kv[l_idx][1])
                oracle.k_bufs[l_idx][:, :, prefix_len:seq_len, :].copy_(suf_kv[l_idx][0])
                oracle.v_bufs[l_idx][:, :, prefix_len:seq_len, :].copy_(suf_kv[l_idx][1])
            del prefix_kv, suf_kv, prefix_gpu, suffix_gpu

        oracle.cur_len = seq_len
        for b in range(seq_len // block_size):
            oracle._append_sealed_summary(b)

        logits.append(l0)
        tokens.append(tok0)
        cur_tok = tok0
        for _ in range(decode_steps):
            l_s, tok, _, _ = oracle.decode_step(cur_tok)
            logits.append(l_s)
            tokens.append(tok)
            cur_tok = tok
        return {"tokens": tokens, "logits": logits}
    finally:
        oracle.cleanup()


def run_gate3_shared_prefix(model: Any, tokenizer: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    g3 = cfg["gate3_shared_prefix_ref_lru"]
    bs = int(cfg["kv_spec"]["block_size"])
    prefix_len = int(g3["shared_prefix_tokens"])
    suffix_len = int(g3["suffix_tokens"])
    prefix_blocks = prefix_len // bs
    decode_steps = int(g3["decode_steps"])

    shared_prefix, suffixes = build_shared_prefix_and_suffixes(
        tokenizer, prefix_len, suffix_len, int(g3["num_requests"])
    )
    requests = [torch.cat([shared_prefix, s], dim=1) for s in suffixes]

    base = {
        "model_path": cfg["model_path"],
        "kv_spec": cfg["kv_spec"],
        "selection_policy": g3["selection_policy"],
        "hbm_max_blocks": int(g3["hbm_max_blocks"]),
        "ram_max_blocks": int(g3["ram_max_blocks"]),
        "k_budget": int(g3["k_budget"]),
        "sink_blocks": int(g3["sink_blocks"]),
        "recent_window_blocks": int(g3["recent_window_blocks"]),
        "ssd_io_mode": g3["ssd_io_mode"],
        "seed": cfg["seed"],
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
    }

    print("[M3 Gate3] Checking unpaged split-prefix oracle & monolithic full-prefill alignment on Request 2...", flush=True)
    oracle_req2 = _run_unpaged_prefix_oracle(model, shared_prefix, suffixes[1], decode_steps, bs, g3)
    fresh_cfg = TieredKVConfig.from_dict(
        {**base, "enable_prefix_cache": False, "eviction_policy": "lru", "ssd_cache_dir": g3["ssd_dir_align"]}
    )
    fresh_req2 = _run_engine_single(model, fresh_cfg, requests[1], decode_steps, tokenizer)

    def summarize_policy(policy_name: str, ssd_dir: str) -> Dict[str, Any]:
        pol_cfg = TieredKVConfig.from_dict(
            {**base, "enable_prefix_cache": True, "eviction_policy": policy_name, "ssd_cache_dir": ssd_dir}
        )
        runs = _run_prefix_session(model, pol_cfg, requests, decode_steps, prefix_blocks, tokenizer)
        req_summaries: List[Dict[str, Any]] = []
        for r in runs:
            req_summaries.append(
                {
                    "req_idx": r["req_idx"],
                    "matched_prefix_blocks": r["profiler"]["prefix_reuse"]["matched_prefix_blocks"],
                    "retention_post_prefill": r["retention_post_prefill"],
                    "retention_post_decode": r["retention_post_decode"],
                    "tpot": r["tpot"],
                    "profiler": r["profiler"],
                    "contains_think_tag": r["contains_think_tag"],
                }
            )
        reused = runs[1:]
        req3_4 = runs[2:]
        mean_ret_post_decode = float(
            np.mean([r["retention_post_decode"]["hbm_or_ram_rate"] for r in reused])
        )
        cum_swap_bytes = sum(
            r["profiler"]["traffic"]["ssd_to_ram_bytes"] + r["profiler"]["traffic"]["h2d_bytes"]
            for r in reused
        )
        req3_4_swap_bytes = sum(
            r["profiler"]["traffic"]["ssd_to_ram_bytes"] + r["profiler"]["traffic"]["h2d_bytes"]
            for r in req3_4
        )
        return {
            "eviction_policy": policy_name,
            "requests": req_summaries,
            "req2_raw": runs[1],
            "reuse_mean_hbm_ram_retention": round(mean_ret_post_decode, 4),
            "reuse_cum_ssd_and_h2d_bytes": cum_swap_bytes,
            "reuse_cum_ssd_and_h2d_mib": round(cum_swap_bytes / (1024 ** 2), 2),
            "reuse_req3_4_ssd_and_h2d_bytes": req3_4_swap_bytes,
            "reuse_req3_4_ssd_and_h2d_mib": round(req3_4_swap_bytes / (1024 ** 2), 2),
            "ssd_dir_cleaned": not Path(ssd_dir).exists(),
        }

    print("[M3 Gate3] Running 4-request sequence under eviction_policy='lru'...", flush=True)
    lru_res = summarize_policy("lru", g3["ssd_dir_lru"])
    print("[M3 Gate3] Running 4-request sequence under eviction_policy='ref_lru'...", flush=True)
    ref_res = summarize_policy("ref_lru", g3["ssd_dir_ref"])

    req2_oracle_cmp = _compare_sequences(
        oracle_req2["tokens"],
        oracle_req2["logits"],
        ref_res["req2_raw"]["tokens"],
        ref_res["req2_raw"]["logits"],
        tokenizer,
    )
    req2_mono_cmp = _compare_sequences(
        fresh_req2["tokens"],
        fresh_req2["logits"],
        ref_res["req2_raw"]["tokens"],
        ref_res["req2_raw"]["logits"],
        tokenizer,
    )
    lru_res.pop("req2_raw")
    ref_res.pop("req2_raw")

    matched_ok = all(
        r["matched_prefix_blocks"] == prefix_blocks for r in ref_res["requests"][1:]
    ) and all(r["matched_prefix_blocks"] == prefix_blocks for r in lru_res["requests"][1:])
    retention_ok = ref_res["reuse_mean_hbm_ram_retention"] > lru_res["reuse_mean_hbm_ram_retention"]
    traffic_ok = ref_res["reuse_cum_ssd_and_h2d_bytes"] < lru_res["reuse_cum_ssd_and_h2d_bytes"]
    oracle_align_ok = (
        req2_oracle_cmp["exact_token_matches"] == req2_oracle_cmp["total_tokens_compared"]
        and req2_oracle_cmp["logits_within_margin"]
        and (not req2_oracle_cmp["contains_think_tag"])
    )
    mono_tok_ok = (
        req2_mono_cmp["exact_token_matches"] == req2_mono_cmp["total_tokens_compared"]
        and (not req2_mono_cmp["contains_think_tag"])
    )
    ssd_cleaned = (
        (not Path(g3["ssd_dir_align"]).exists())
        and lru_res["ssd_dir_cleaned"]
        and ref_res["ssd_dir_cleaned"]
    )
    pass_gate = matched_ok and retention_ok and traffic_ok and oracle_align_ok and mono_tok_ok and ssd_cleaned

    print(
        f"[M3 Gate3] req2_unpaged_oracle={req2_oracle_cmp['exact_token_matches']}/{req2_oracle_cmp['total_tokens_compared']} "
        f"(max_diff={req2_oracle_cmp['max_abs_diff_overall']}), "
        f"req2_vs_mono={req2_mono_cmp['exact_token_matches']}/{req2_mono_cmp['total_tokens_compared']} "
        f"(med_diff={req2_mono_cmp['median_max_abs_diff']}, max_diff={req2_mono_cmp['max_abs_diff_overall']}), "
        f"ret LRU={lru_res['reuse_mean_hbm_ram_retention']:.4f} vs RefLRU={ref_res['reuse_mean_hbm_ram_retention']:.4f}, "
        f"swap LRU={lru_res['reuse_cum_ssd_and_h2d_mib']}M vs RefLRU={ref_res['reuse_cum_ssd_and_h2d_mib']}M, "
        f"pass={pass_gate}",
        flush=True,
    )
    return {
        "pass_gate": pass_gate,
        "req2_unpaged_prefix_oracle_alignment": req2_oracle_cmp,
        "req2_vs_monolithic_prefill": req2_mono_cmp,
        "lru": lru_res,
        "ref_lru": ref_res,
        "assertions": {
            "req2_unpaged_oracle_align_ok": oracle_align_ok,
            "req2_monolithic_token_match_100pct": mono_tok_ok,
            "matched_all_256_prefix_blocks": matched_ok,
            "ref_lru_higher_retention": retention_ok,
            "ref_lru_lower_swap_traffic": traffic_ok,
            "ssd_dirs_cleaned": ssd_cleaned,
        },
    }


def run_gate4_16k_32k(model: Any, tokenizer: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    base = {
        "model_path": cfg["model_path"],
        "kv_spec": cfg["kv_spec"],
        "seed": cfg["seed"],
        "enable_thinking": cfg["enable_thinking"],
        "do_sample": cfg["do_sample"],
    }
    required_latency_keys = {
        "t_prefill_ms",
        "t_archive_switch_ms",
        "t_select",
        "t_evict_d2h",
        "t_fetch_ssd_to_ram",
        "t_fetch_ram_to_hbm",
        "t_attention_and_mlp",
        "t_sync_wait",
    }

    ctx_results: Dict[str, Any] = {}
    all_passed = True

    for ctx_name, ccfg in cfg["gate4_16k_and_32k_e2e"].items():
        seq_len = int(ccfg["seq_len"])
        decode_steps = int(ccfg["decode_steps"])
        print(f"[M3 Gate4] Benchmarking {ctx_name} (seq_len={seq_len}, decode={decode_steps})...", flush=True)
        prompt = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=bool(cfg["enable_thinking"]))

        # Check constrained full -> capacity_exceeded
        cap_cfg = TieredKVConfig.from_dict(
            {
                **base,
                "selection_policy": "full",
                "hbm_max_blocks": int(ccfg["constrained_full_hbm"]),
                "ram_max_blocks": 0,
            }
        )
        cap_status = "unexpected_success"
        cap_msg = ""
        try:
            _ = _run_engine_single(model, cap_cfg, prompt, 1, tokenizer)
        except RuntimeError as exc:
            cap_status = "capacity_exceeded"
            cap_msg = str(exc)

        runs: Dict[str, Any] = {}
        policies = [
            (
                "full",
                {
                    "selection_policy": "full",
                    "hbm_max_blocks": int(ccfg["full_hbm"]),
                    "ram_max_blocks": 0,
                    "ssd_cache_dir": None,
                },
            ),
            (
                "sliding_window",
                {
                    "selection_policy": "sliding_window",
                    "hbm_max_blocks": int(ccfg["sparse_hbm"]),
                    "ram_max_blocks": int(ccfg["sparse_ram"]),
                    "k_budget": int(ccfg["k_budget"]),
                    "sink_blocks": int(ccfg["sink_blocks"]),
                    "recent_window_blocks": int(ccfg["recent_window_blocks"]),
                    "ssd_cache_dir": ccfg["ssd_dir_sw"],
                    "ssd_io_mode": "o_direct_cold",
                },
            ),
            (
                "dynamic_layer0",
                {
                    "selection_policy": "dynamic_layer0",
                    "hbm_max_blocks": int(ccfg["sparse_hbm"]),
                    "ram_max_blocks": int(ccfg["sparse_ram"]),
                    "k_budget": int(ccfg["k_budget"]),
                    "sink_blocks": int(ccfg["sink_blocks"]),
                    "recent_window_blocks": int(ccfg["recent_window_blocks"]),
                    "ssd_cache_dir": ccfg["ssd_dir_dyn"],
                    "ssd_io_mode": "o_direct_cold",
                },
            ),
        ]

        for p_name, p_opts in policies:
            print(f"[M3 Gate4]   -> {ctx_name} / {p_name}...", flush=True)
            kv_cfg = TieredKVConfig.from_dict({**base, **p_opts})
            res = _run_engine_single(model, kv_cfg, prompt, decode_steps, tokenizer)
            prof = res["profiler"]
            mem = prof["memory_mib"]
            lat = prof["latency_ms"]
            lat_ok = required_latency_keys.issubset(set(lat.keys()))
            mem_ok = True if p_name == "full" else (mem["decode_peak_allocated_mib"] < mem["prefill_peak_allocated_mib"])
            ssd_ok = (p_opts["ssd_cache_dir"] is None) or (not Path(p_opts["ssd_cache_dir"]).exists())
            case_ok = (not res["contains_think_tag"]) and lat_ok and mem_ok and ssd_ok
            all_passed = all_passed and case_ok
            runs[p_name] = {
                "tpot": res["tpot"],
                "profiler": prof,
                "contains_think_tag": res["contains_think_tag"],
                "decoded_text_preview": res["decoded_text_preview"],
                "decode_below_prefill_peak": mem_ok,
                "latency_keys_ok": lat_ok,
                "ssd_dir_cleaned": ssd_ok,
                "pass_case": case_ok,
            }
            print(
                f"[M3 Gate4]      {p_name}: prefill_pk={mem['prefill_peak_allocated_mib']} -> "
                f"decode_pk={mem['decode_peak_allocated_mib']} MiB, "
                f"tpot_med={res['tpot']['median_ms']}ms, "
                f"t_attn={lat['t_attention_and_mlp']['median_ms']}ms, "
                f"t_sel={lat['t_select']['median_ms']}ms, pass={case_ok}",
                flush=True,
            )

        ctx_ok = (cap_status == "capacity_exceeded") and all(r["pass_case"] for r in runs.values())
        all_passed = all_passed and ctx_ok
        ctx_results[ctx_name] = {
            "seq_len": seq_len,
            "decode_steps": decode_steps,
            "constrained_full_check": {"status": cap_status, "message": cap_msg},
            "runs": runs,
            "pass_ctx": ctx_ok,
        }

    return {"pass_gate": all_passed, "contexts": ctx_results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M3 verification script.")
    parser.add_argument("--config", default="/workspace/configs/m3_dynamic.yaml", help="Path to M3 YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_path = str(cfg["model_path"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    print("[M3] Loading Qwen3-8B (BF16, sdpa)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()

    # Tiny GPU kernel warmup before timing measurements
    warm_ids = build_exact_length_prompt(tokenizer, 64, enable_thinking=bool(cfg["enable_thinking"]))
    _ = run_native_hf(model, warm_ids, decode_steps=2)
    _ = _run_engine_single(
        model,
        TieredKVConfig.from_dict(
            {
                "model_path": model_path,
                "kv_spec": cfg["kv_spec"],
                "hbm_max_blocks": 8,
                "ram_max_blocks": 8,
                "selection_policy": "dynamic_layer0",
                "k_budget": 4,
                "sink_blocks": 1,
                "recent_window_blocks": 1,
                "seed": seed,
                "enable_thinking": bool(cfg["enable_thinking"]),
                "do_sample": bool(cfg["do_sample"]),
            }
        ),
        warm_ids,
        decode_steps=2,
        tokenizer=tokenizer,
    )

    try:
        gate1 = run_gate1_dynamic_alignment(model, tokenizer, cfg)
        gate2 = run_gate2_adaptive_fallback(model, tokenizer, cfg)
        gate3 = run_gate3_shared_prefix(model, tokenizer, cfg)
        gate4 = run_gate4_16k_32k(model, tokenizer, cfg)
    finally:
        for leftover in Path("/workspace").glob("ssd_cache_m3_*"):
            shutil.rmtree(leftover, ignore_errors=True)

    pass_gate_m3 = gate1["pass_gate"] and gate2["pass_gate"] and gate3["pass_gate"] and gate4["pass_gate"]
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": model_path,
        "dtype": str(cfg["dtype"]),
        "seed": seed,
        "enable_thinking": bool(cfg["enable_thinking"]),
        "do_sample": bool(cfg["do_sample"]),
        "kv_spec": cfg["kv_spec"],
        "pass_gate_m3": pass_gate_m3,
        "gates": {
            "gate1_dynamic_oracle_alignment": gate1,
            "gate2_adaptive_full_fallback": gate2,
            "gate3_shared_prefix_ref_lru": gate3,
            "gate4_16k_and_32k_e2e": gate4,
        },
    }
    out_path = Path(cfg["outputs"]["dynamic_check_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M3] Saved {out_path} | pass_gate_m3={pass_gate_m3}", flush=True)
    return 0 if pass_gate_m3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
