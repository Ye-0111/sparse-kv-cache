#!/usr/bin/env python3
"""Shared deterministic multi-needle haystack builders and fact-recall evaluators for Exp-2, Exp-3, and Exp-4."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence, Tuple

import torch

SUBSYSTEM_NAMES = ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT")

_HAYSTACK_PARAGRAPHS = (
    "Engineering bulletin: synchronous rack controllers sample thermal sensors at fixed intervals across redundant buses while archiving telemetry counters.",
    "Maintenance digest: fiber transceivers undergo periodic optical power calibration across long-haul relay stations under nominal ambient airflow.",
    "Protocol note: deterministic serialization frames validate packet headers before appending sequence records into ring-buffered persistent storage.",
    "Scheduling memo: background compaction threads balance NVMe wear leveling using striped erase-block allocation windows during low-traffic epochs.",
    "Architecture log: interleaved crossbar switches arbitrate memory controller lanes to prevent head-of-line blocking under bursty read traffic.",
)


def make_sample_facts(seq_len: int, sample_idx: int) -> List[Dict[str, Any]]:
    """Generate 6 deterministic records across front, middle, and back depth buckets."""
    # Rotate depth assignments per sample so alphabetical names span all depth buckets non-monotonically.
    buckets_and_depths = [
        ("front", 0.10),
        ("front", 0.22),
        ("middle", 0.43),
        ("middle", 0.56),
        ("back", 0.75),
        ("back", 0.86),
    ]
    perm = [(i * 2 + sample_idx) % 6 for i in range(6)]
    if len(set(perm)) != 6:
        order = [2, 0, 5, 1, 4, 3]
        perm = [order[(i + sample_idx) % 6] for i in range(6)]

    facts: List[Dict[str, Any]] = []
    for pos_slot, (bucket, depth) in enumerate(buckets_and_depths):
        subsys = SUBSYSTEM_NAMES[perm[pos_slot]]
        digest = hashlib.sha256(f"{seq_len}:{sample_idx}:{subsys}".encode("ascii")).hexdigest()
        val = int(digest[:8], 16)
        code = f"KX-{1000 + (val % 9000):04d}"
        quota = f"{1000 + ((val >> 13) % 9000):04d}"
        facts.append(
            {
                "name": subsys,
                "bucket": bucket,
                "target_depth": depth,
                "code": code,
                "quota": quota,
                "snippet": f"\n[REGISTRY_ENTRY] Subsystem={subsys} | Code={code} | Quota={quota}\n",
            }
        )
    return sorted(facts, key=lambda item: item["target_depth"])


def build_multineedle_prompt(
    tokenizer: Any,
    seq_len: int,
    sample_idx: int,
    block_size: int = 16,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Build exact-length prompt embedding 6 multi-position records with exact token/block spans."""
    tpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__SPLIT_USER__"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    chat_head, chat_tail = tpl.split("__SPLIT_USER__", 1)
    head_ids: List[int] = list(tokenizer(chat_head, add_special_tokens=False)["input_ids"])

    query_text = (
        "\n\nTASK: Extract all 6 [REGISTRY_ENTRY] records from the log above and output them "
        "sorted alphabetically (ALPHA, BRAVO, CHARLIE, DELTA, ECHO, FOXTROT), one record per line, "
        "using the exact format:\n"
        "ALPHA: Code=KX-XXXX, Quota=YYYY\n"
        "Output only the 6 lines and nothing else."
    )
    tail_ids: List[int] = list(tokenizer(query_text + chat_tail, add_special_tokens=False)["input_ids"])
    body_budget = seq_len - len(head_ids) - len(tail_ids)
    if body_budget <= 256:
        raise ValueError(f"seq_len={seq_len} too small for multineedle prompt")

    facts = make_sample_facts(seq_len, sample_idx)
    fact_token_lists: List[List[int]] = [
        list(tokenizer(f["snippet"], add_special_tokens=False)["input_ids"]) for f in facts
    ]
    pad_unit_ids: List[int] = list(
        tokenizer(" ".join(_HAYSTACK_PARAGRAPHS) + " ", add_special_tokens=False)["input_ids"]
    )
    filler_extra_ids: List[int] = list(tokenizer(" ok", add_special_tokens=False)["input_ids"])
    single_space_tok: List[int] = list(tokenizer(" .", add_special_tokens=False)["input_ids"])[:1]

    # Pre-construct filler pool slightly larger than body_budget so we can slice exact token chunks.
    repeated_pad = (pad_unit_ids * ((body_budget // max(len(pad_unit_ids), 1)) + 4))[: body_budget + 64]
    total_fact_toks = sum(len(tl) for tl in fact_token_lists)
    filler_needed = body_budget - total_fact_toks
    if filler_needed < len(facts) + 1:
        raise RuntimeError("Insufficient filler budget between needles")

    # Compute exact cumulative token start positions matching target depths
    body_tokens: List[int] = []
    pad_cursor = 0
    prev_end_in_body = 0
    enriched_facts: List[Dict[str, Any]] = []

    for idx, (fact, f_toks) in enumerate(zip(facts, fact_token_lists)):
        desired_body_pos = min(
            filler_needed + sum(len(x) for x in fact_token_lists[:idx]),
            max(prev_end_in_body + 16, int(fact["target_depth"] * body_budget)),
        )
        # Do not overshoot remaining filler budget needed for subsequent needles
        rem_fact_toks = sum(len(x) for x in fact_token_lists[idx:])
        max_start = body_budget - rem_fact_toks - (len(facts) - 1 - idx) * 8
        start_in_body = min(desired_body_pos, max_start)
        gap = max(0, start_in_body - len(body_tokens))
        if gap > 0:
            body_tokens.extend(repeated_pad[pad_cursor : pad_cursor + gap])
            pad_cursor += gap

        abs_start = len(head_ids) + len(body_tokens)
        body_tokens.extend(f_toks)
        abs_end = len(head_ids) + len(body_tokens)
        prev_end_in_body = len(body_tokens)

        needle_blocks = sorted(
            set(range(abs_start // block_size, (abs_end - 1) // block_size + 1))
        )
        enriched_facts.append(
            {
                **fact,
                "token_start": abs_start,
                "token_end": abs_end,
                "needle_block_ids": needle_blocks,
            }
        )

    remaining = body_budget - len(body_tokens)
    if remaining > 0:
        while pad_cursor + remaining > len(repeated_pad):
            repeated_pad.extend(filler_extra_ids * 32 + single_space_tok * 32)
        body_tokens.extend(repeated_pad[pad_cursor : pad_cursor + remaining])

    all_ids = head_ids + body_tokens[:body_budget] + tail_ids
    if len(all_ids) != seq_len:
        # Adjust body_budget slice carefully if rounding occurred
        diff = seq_len - len(all_ids)
        if diff > 0:
            all_ids = head_ids + body_tokens + (single_space_tok * diff) + tail_ids
        else:
            all_ids = head_ids + body_tokens[: body_budget + diff] + tail_ids
    assert len(all_ids) == seq_len, f"Expected {seq_len}, got {len(all_ids)}"

    return {
        "sample_idx": sample_idx,
        "seq_len": seq_len,
        "input_ids": torch.tensor([all_ids], dtype=torch.long),
        "facts": enriched_facts,
    }


def evaluate_multineedle_output(
    generated_text: str, facts: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Evaluate per-fact and front/middle/back bucket recall against parsed generated lines."""
    lines = [ln.strip() for ln in generated_text.splitlines() if ln.strip()]
    per_fact: List[Dict[str, Any]] = []
    bucket_hits: Dict[str, List[int]] = {"front": [], "middle": [], "back": []}

    for f in facts:
        name = f["name"]
        code = f["code"]
        quota = f["quota"]
        matched_line = ""
        for ln in lines:
            if name in ln:
                matched_line = ln
                break
        code_ok = code in matched_line
        quota_ok = quota in matched_line
        recalled = bool(code_ok and quota_ok)
        bucket_hits[f["bucket"]].append(1 if recalled else 0)
        per_fact.append(
            {
                "name": name,
                "bucket": f["bucket"],
                "code": code,
                "quota": quota,
                "code_ok": code_ok,
                "quota_ok": quota_ok,
                "recalled": recalled,
                "needle_block_ids": f["needle_block_ids"],
            }
        )

    total_ok = sum(1 for item in per_fact if item["recalled"])
    return {
        "num_recalled": total_ok,
        "num_total": len(per_fact),
        "fact_recall": round(total_ok / len(per_fact), 4) if per_fact else 0.0,
        "exact_match": (total_ok == len(per_fact)) if per_fact else False,
        "bucket_recall": {
            b: round(sum(v) / len(v), 4) if v else 0.0 for b, v in bucket_hits.items()
        },
        "per_fact": per_fact,
    }


def build_shared_prefix_recall_session(
    tokenizer: Any,
    prefix_tokens: int = 16384,
    suffix_tokens: int = 2048,
    num_queries: int = 6,
    block_size: int = 16,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Build exact 16K shared prefix with 6 subsystem facts + 6 private 2K queries asking one each."""
    tpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__SPLIT_USER__"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    chat_head, chat_tail = tpl.split("__SPLIT_USER__", 1)
    head_ids = list(tokenizer(chat_head, add_special_tokens=False)["input_ids"])

    facts = make_sample_facts(prefix_tokens, sample_idx=77)
    fact_toks = [list(tokenizer(f["snippet"], add_special_tokens=False)["input_ids"]) for f in facts]
    pad_unit = list(tokenizer(" ".join(_HAYSTACK_PARAGRAPHS) + " ", add_special_tokens=False)["input_ids"])
    prefix_budget = prefix_tokens - len(head_ids)
    repeated_pad = (pad_unit * ((prefix_budget // max(len(pad_unit), 1)) + 4))

    body_ids: List[int] = []
    pad_cur = 0
    total_fact_toks = sum(len(tl) for tl in fact_toks)
    filler_needed = prefix_budget - total_fact_toks

    enriched_facts: List[Dict[str, Any]] = []
    prev_end = 0
    for idx, (f, ft) in enumerate(zip(facts, fact_toks)):
        desired = min(
            filler_needed + sum(len(x) for x in fact_toks[:idx]),
            max(prev_end + 16, int(f["target_depth"] * prefix_budget)),
        )
        rem_f = sum(len(x) for x in fact_toks[idx:])
        max_s = prefix_budget - rem_f - (len(facts) - 1 - idx) * 8
        start_b = min(desired, max_s)
        gap = max(0, start_b - len(body_ids))
        if gap > 0:
            body_ids.extend(repeated_pad[pad_cur : pad_cur + gap])
            pad_cur += gap
        abs_s = len(head_ids) + len(body_ids)
        body_ids.extend(ft)
        abs_e = len(head_ids) + len(body_ids)
        prev_end = len(body_ids)
        enriched_facts.append(
            {
                **f,
                "token_start": abs_s,
                "token_end": abs_e,
                "needle_block_ids": sorted(set(range(abs_s // block_size, (abs_e - 1) // block_size + 1))),
            }
        )

    rem = prefix_budget - len(body_ids)
    if rem > 0:
        body_ids.extend(repeated_pad[pad_cur : pad_cur + rem])
    prefix_all = (head_ids + body_ids)[:prefix_tokens]
    assert len(prefix_all) == prefix_tokens
    prefix_tensor = torch.tensor([prefix_all], dtype=torch.long)

    # Order private queries across front/middle/back subsystems cleanly
    private_notes = (
        "Supplementary operator context note for standalone audit verification and independent queue trace. "
    )
    private_pad_ids = list(tokenizer(private_notes * 200, add_special_tokens=False)["input_ids"])

    requests: List[Dict[str, Any]] = []
    for q_idx in range(num_queries):
        target = enriched_facts[q_idx % len(enriched_facts)]
        q_head = (
            f"\n\n[QUERY_SESSION_{q_idx + 1}] Independent request focusing strictly on subsystem "
            f"{target['name']} from the archive above.\nAdditional runtime notes:\n"
        )
        q_tail = (
            f"\nBased strictly on the archive, report ONLY the Code and Quota of subsystem {target['name']} "
            f"using format: {target['name']}: Code=KX-XXXX, Quota=YYYY\n"
        ) + chat_tail
        qh_ids = list(tokenizer(q_head, add_special_tokens=False)["input_ids"])
        qt_ids = list(tokenizer(q_tail, add_special_tokens=False)["input_ids"])
        priv_needed = suffix_tokens - len(qh_ids) - len(qt_ids)
        if priv_needed <= 0:
            raise RuntimeError(f"suffix_tokens={suffix_tokens} too small")
        offset = q_idx * 37
        suf_ids = qh_ids + private_pad_ids[offset : offset + priv_needed] + qt_ids
        assert len(suf_ids) == suffix_tokens
        full_prompt = torch.cat([prefix_tensor, torch.tensor([suf_ids], dtype=torch.long)], dim=1)
        requests.append(
            {
                "req_idx": q_idx,
                "target_fact": target,
                "input_ids": full_prompt,
                "suffix_len": suffix_tokens,
            }
        )

    return {
        "prefix_tokens": prefix_tokens,
        "prefix_blocks": prefix_tokens // block_size,
        "facts": enriched_facts,
        "requests": requests,
    }
