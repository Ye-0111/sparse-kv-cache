#!/usr/bin/env python3
"""Stage P4 Live Benchmark: Unified Prefix-Aware Tiered Sparse Engine (P2 + P3 Fusion)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bench_p1_vllm_ck import _assert_gpu_idle  # noqa: E402
from bench_p3_full_system import (  # noqa: E402
    _compute_sweep_concurrency,
    _run_concurrent_burst,
    _shutdown_engine,
)
from bench_vllm_comparison import (  # noqa: E402
    VRAMMonitor,
    _load_m1_reference_tokens,
    _reset_prefix_cache_if_supported,
    read_drm_vram_used_mib,
    run_one_vllm_request,
    summarize_vals,
)
from eval_workloads import (  # noqa: E402
    _HAYSTACK_PARAGRAPHS,
    build_multineedle_prompt,
    evaluate_multineedle_output,
    make_sample_facts,
)
from m1_verify_alignment import build_exact_length_prompt  # noqa: E402

DEFAULT_MODEL_PATH = "/models/Qwen3-8B"
SSD_BENCH_ROOT = Path("/workspace/logs/p4_ssd_cache")
PARTS_DIR = Path("/workspace/logs/p4_parts")
RESULTS_DIR = Path("/workspace/results")


def _cleanup_ssd_dir(path: Path = SSD_BENCH_ROOT) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _list_bin_files(path: Path = SSD_BENCH_ROOT) -> List[str]:
    if not path.exists():
        return []
    return sorted(str(p) for p in path.rglob("*.bin"))


def _read_stats_file(stats_path: Path) -> Dict[str, Any]:
    if not stats_path.exists():
        return {}
    return json.loads(stats_path.read_text(encoding="utf-8"))


def _read_settled_stats(stats_path: Path, timeout_s: float = 2.0) -> Dict[str, Any]:
    """Wait briefly for EngineCoreProc post-EOS _update_states to flush settled stats."""
    deadline = time.perf_counter() + float(timeout_s)
    snap: Dict[str, Any] = _read_stats_file(stats_path)
    while time.perf_counter() < deadline:
        pl = snap.get("planner")
        if isinstance(pl, dict) and int(pl.get("hot_pool_tail_slots", -1)) == 0:
            return snap
        time.sleep(0.025)
        snap = _read_stats_file(stats_path)
    return snap


def _wait_ssd_writes_settled(
    ssd_dir: Path, *, stable_s: float = 1.5, timeout_s: float = 45.0
) -> None:
    """Wait until async Clean-Evict O_DIRECT writes in `ssd_dir` stop growing on disk."""
    deadline = time.perf_counter() + float(timeout_s)
    last_blocks = -1
    stable_since = time.perf_counter()
    while time.perf_counter() < deadline:
        cur_blocks = sum(p.stat().st_blocks for p in ssd_dir.glob("*.bin") if p.exists())
        now = time.perf_counter()
        if cur_blocks != last_blocks:
            last_blocks = cur_blocks
            stable_since = now
        elif cur_blocks > 0 and (now - stable_since) >= float(stable_s):
            return
        time.sleep(0.25)


def _build_indexed_24k_doc_sessions(
    tokenizer: Any,
    *,
    doc_idx: int,
    prefix_tokens: int = 24576,
    suffix_tokens: int = 1024,
    num_queries: int = 2,
    block_size: int = 64,
) -> Dict[str, Any]:
    """Build a unique 24K shared prefix + private 1K fact queries with deterministic tokens."""
    tpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__SPLIT_USER__"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    chat_head, chat_tail = tpl.split("__SPLIT_USER__", 1)
    head_ids: List[int] = list(tokenizer(chat_head, add_special_tokens=False)["input_ids"])
    doc_tag_ids: List[int] = list(
        tokenizer(f"[DOCUMENT_VOLUME_{doc_idx}_ARCHIVE] ", add_special_tokens=False)["input_ids"]
    )
    head_plus_tag = head_ids + doc_tag_ids

    facts = make_sample_facts(prefix_tokens, sample_idx=100 + doc_idx * 7)
    fact_toks = [list(tokenizer(f["snippet"], add_special_tokens=False)["input_ids"]) for f in facts]
    pad_unit = list(tokenizer(" ".join(_HAYSTACK_PARAGRAPHS) + " ", add_special_tokens=False)["input_ids"])
    prefix_budget = prefix_tokens - len(head_plus_tag)
    repeated_pad = pad_unit * ((prefix_budget // max(len(pad_unit), 1)) + 4)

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
        abs_s = len(head_plus_tag) + len(body_ids)
        body_ids.extend(ft)
        abs_e = len(head_plus_tag) + len(body_ids)
        prev_end = len(body_ids)
        enriched_facts.append(
            {
                **f,
                "token_start": abs_s,
                "token_end": abs_e,
                "needle_block_ids": sorted(
                    set(range(abs_s // block_size, (abs_e - 1) // block_size + 1))
                ),
            }
        )

    rem = prefix_budget - len(body_ids)
    if rem > 0:
        body_ids.extend(repeated_pad[pad_cur : pad_cur + rem])
    prefix_all = (head_plus_tag + body_ids)[:prefix_tokens]
    assert len(prefix_all) == prefix_tokens
    prefix_tensor = torch.tensor([prefix_all], dtype=torch.long)

    private_notes = (
        f"Standalone audit verification queue trace for volume {doc_idx} isolated worker context. "
    )
    private_pad_ids = list(tokenizer(private_notes * 200, add_special_tokens=False)["input_ids"])

    requests: List[Dict[str, Any]] = []
    for q_idx in range(num_queries):
        # Cycle middle/front/back subsystems across queries (default index 1/2/0/3/4/5)
        target = enriched_facts[(doc_idx + q_idx * 2) % len(enriched_facts)]
        q_head = (
            f"\n\n[DOC_{doc_idx}_QUERY_{q_idx}] Focusing strictly on subsystem "
            f"{target['name']} from volume {doc_idx}.\nVerification notes:\n"
        )
        q_tail = (
            f"\nBased strictly on volume {doc_idx}, report the Code and Quota of subsystem "
            f"{target['name']} on the FIRST line in exact format: "
            f"{target['name']}: Code=KX-XXXX, Quota=YYYY\n"
        ) + chat_tail
        qh_ids = list(tokenizer(q_head, add_special_tokens=False)["input_ids"])
        qt_ids = list(tokenizer(q_tail, add_special_tokens=False)["input_ids"])
        priv_needed = suffix_tokens - len(qh_ids) - len(qt_ids)
        if priv_needed <= 0:
            raise RuntimeError(f"suffix_tokens={suffix_tokens} too small for query prompt")
        offset = (doc_idx * 17 + q_idx * 37) % max(1, len(private_pad_ids) - priv_needed)
        suf_ids = qh_ids + private_pad_ids[offset : offset + priv_needed] + qt_ids
        assert len(suf_ids) == suffix_tokens
        full_prompt = torch.cat([prefix_tensor, torch.tensor([suf_ids], dtype=torch.long)], dim=1)
        requests.append(
            {
                "doc_idx": doc_idx,
                "req_idx": q_idx,
                "target_fact": target,
                "facts": [target],
                "input_ids": full_prompt,
                "prompt_ids": list(full_prompt[0].tolist()),
            }
        )

    return {
        "doc_idx": doc_idx,
        "prefix_tokens": prefix_tokens,
        "prefix_ids": prefix_all,
        "prime_prompt_ids": prefix_all + [prefix_all[-1]],  # 24,577 toks -> seals all 384 prefix blocks
        "facts": enriched_facts,
        "requests": requests,
    }


def _build_engine_p4(
    model_path: str,
    *,
    hub_id: str,
    max_model_len: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    ssd_dir: Path,
    stats_out_path: Path,
    ddr_gib: float,
    ssd_gib: float,
    max_virtual_blocks: int,
    hot_pool_slots: int,
    k_budget: int = 80,
    sparse_prefix_prefill_k: int = 0,
    decode_select_stride: int = 1,
    headroom_gib: float = 1.5,
    async_clean_ssd: bool = True,
) -> tuple[Any, Dict[str, Any]]:
    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ["HYGON_AUTO_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_STRICT_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_CK_PREFILL_ENABLE"] = "1"
    os.environ["HYGON_CK_PREFILL_MIN_QLEN"] = "1"
    os.environ["HYGON_P3_SPARSE_ENABLE"] = "0"
    os.environ["HYGON_P4_UNIFIED_ENABLE"] = "1"
    os.environ["HYGON_P4_DENSE_LAYERS"] = "2"
    os.environ["HYGON_P4_VIRTUAL_BLOCKS"] = str(int(max_virtual_blocks))
    os.environ["HYGON_P4_HOT_SLOTS"] = str(int(hot_pool_slots))
    os.environ["HYGON_P4_K_BUDGET"] = str(int(k_budget))
    os.environ["HYGON_P4_PREFILL_K_BUDGET"] = str(int(sparse_prefix_prefill_k))
    os.environ["HYGON_P4_SINK_BLOCKS"] = "2"
    os.environ["HYGON_P4_RECENT_BLOCKS"] = "16"
    os.environ["HYGON_P4_TAIL_WARMUP"] = "64"
    os.environ["HYGON_P4_DECODE_SELECT_STRIDE"] = str(int(decode_select_stride))
    os.environ["HYGON_P4_LOOKAHEAD"] = "1"
    os.environ["HYGON_P4_DDR_GIB"] = str(float(ddr_gib))
    os.environ["HYGON_P4_SSD_GIB"] = str(float(ssd_gib))
    os.environ["HYGON_P4_SSD_DIR"] = str(ssd_dir)
    os.environ["HYGON_P4_SSD_QD"] = "8"
    os.environ["HYGON_P4_SSD_IO_MODE"] = "o_direct"
    os.environ["HYGON_P4_EVICTION"] = "ref_lru"
    os.environ["HYGON_P4_ASYNC_CLEAN_SSD"] = "1" if async_clean_ssd else "0"
    os.environ["HYGON_P4_STATS_OUT"] = str(stats_out_path)
    os.environ["HYGON_P4_HEADROOM_GIB"] = str(float(headroom_gib))

    from tiered_kv.vllm_ext import clear_p4_planners, install_hygon_vllm_optimizations
    from tiered_kv.vllm_ext.p4_unified_sparse_connector import clear_unified_hubs

    clear_p4_planners()
    clear_unified_hubs()
    install_hygon_vllm_optimizations()

    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from vllm.config import KVTransferConfig
    from vllm.platforms import current_platform

    vram_idle = _assert_gpu_idle()
    ssd_dir.mkdir(parents=True, exist_ok=True)
    ktc = KVTransferConfig(
        kv_connector="HygonUnifiedSparseKVConnector",
        kv_connector_module_path="tiered_kv.vllm_ext.p4_unified_sparse_connector",
        kv_role="kv_both",
        engine_id=hub_id,
        kv_connector_extra_config={"hub_id": hub_id, "cleanup_ssd_on_close": True},
    )
    t0 = time.perf_counter()
    eargs = AsyncEngineArgs(
        model=model_path,
        tokenizer=model_path,
        dtype="bfloat16",
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_memory_utilization),
        block_size=None,
        enforce_eager=False,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=int(max_num_batched_tokens),
        max_num_seqs=int(max_num_seqs),
        kv_transfer_config=ktc,
        seed=42,
    )
    engine = AsyncLLMEngine.from_engine_args(eargs)
    init_s = time.perf_counter() - t0
    vram_post = read_drm_vram_used_mib()
    resolved_backend = current_platform.get_attn_backend_cls(
        None, 128, torch.bfloat16, "auto", 64, True, False
    )
    return engine, {
        "hub_id": hub_id,
        "kv_connector": "HygonUnifiedSparseKVConnector",
        "resolved_attn_backend": resolved_backend,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": int(max_model_len),
        "max_virtual_blocks": int(max_virtual_blocks),
        "hot_pool_slots_cfg": int(hot_pool_slots),
        "k_budget": int(k_budget),
        "sparse_prefix_prefill_k": int(sparse_prefix_prefill_k),
        "decode_select_stride": int(decode_select_stride),
        "ddr_gib": float(ddr_gib),
        "ssd_gib": float(ssd_gib),
        "init_seconds": round(init_s, 3),
        "vram_idle_mib": vram_idle,
        "vram_post_init_mib": vram_post,
    }


def _build_engine_p2(
    model_path: str,
    *,
    hub_id: str,
    max_model_len: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    ssd_dir: Path,
    stats_out_path: Path,
    ddr_max_blocks: int,
    ssd_max_blocks: int,
) -> tuple[Any, Dict[str, Any]]:
    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ["HYGON_AUTO_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_STRICT_BLOCK_SIZE_64"] = "1"
    os.environ["HYGON_CK_PREFILL_ENABLE"] = "1"
    os.environ["HYGON_CK_PREFILL_MIN_QLEN"] = "1"
    os.environ["HYGON_P3_SPARSE_ENABLE"] = "0"
    os.environ["HYGON_P4_UNIFIED_ENABLE"] = "0"

    from tiered_kv.vllm_ext import install_hygon_vllm_optimizations
    from tiered_kv.vllm_ext.vllm_tiered_connector import clear_tiered_hubs

    clear_tiered_hubs()
    install_hygon_vllm_optimizations()

    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from vllm.config import KVTransferConfig

    vram_idle = _assert_gpu_idle()
    ssd_dir.mkdir(parents=True, exist_ok=True)
    ktc = KVTransferConfig(
        kv_connector="HygonTieredKVConnector",
        kv_connector_module_path="tiered_kv.vllm_ext.vllm_tiered_connector",
        kv_role="kv_both",
        engine_id=hub_id,
        kv_connector_extra_config={
            "hub_id": hub_id,
            "ddr_max_blocks": int(ddr_max_blocks),
            "ssd_max_blocks": int(ssd_max_blocks),
            "ssd_cache_dir": str(ssd_dir),
            "ssd_queue_depth": 8,
            "ssd_max_coalesce_bytes": 4 * 1024 * 1024,
            "ssd_io_mode": "o_direct",
            "eviction_policy": "ref_lru",
            "async_clean_ssd": True,
            "staging_ring_layers": 8,
            "max_batch_blocks": 576,
            "stats_out_path": str(stats_out_path),
            "cleanup_ssd_on_close": True,
        },
    )
    t0 = time.perf_counter()
    eargs = AsyncEngineArgs(
        model=model_path,
        tokenizer=model_path,
        dtype="bfloat16",
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_memory_utilization),
        block_size=None,
        enforce_eager=False,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=int(max_num_batched_tokens),
        max_num_seqs=int(max_num_seqs),
        kv_transfer_config=ktc,
        seed=42,
    )
    engine = AsyncLLMEngine.from_engine_args(eargs)
    init_s = time.perf_counter() - t0
    vram_post = read_drm_vram_used_mib()
    return engine, {
        "hub_id": hub_id,
        "kv_connector": "HygonTieredKVConnector",
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": int(max_model_len),
        "ddr_max_blocks": int(ddr_max_blocks),
        "ssd_max_blocks": int(ssd_max_blocks),
        "init_seconds": round(init_s, 3),
        "vram_idle_mib": vram_idle,
        "vram_post_init_mib": vram_post,
    }


def _spawn_subrun(
    subrun_name: str,
    model_path: str,
    out_json: Path,
    extra_args: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--subrun",
        subrun_name,
        "--model-path",
        model_path,
        "--subrun-out",
        str(out_json),
        *(extra_args or []),
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    avail_kv_gib: Optional[float] = None
    kv_toks: Optional[int] = None
    p4_line_info: Dict[str, Any] = {}
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        m_avail = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", line)
        if m_avail:
            avail_kv_gib = float(m_avail.group(1))
        m_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", line)
        if m_tok:
            kv_toks = int(m_tok.group(1).replace(",", ""))
        m_p4 = re.search(
            r"Stage P4 Asymmetric KV:\s*V=(\d+).*P_hot=(\d+)\s*\(([0-9.]+)\s*GiB\).*dense_layers=(\d+),.*subblock_idx=([0-9.]+)\s*GiB",
            line,
        )
        if m_p4:
            p4_line_info = {
                "v_blocks": int(m_p4.group(1)),
                "p_hot": int(m_p4.group(2)),
                "hot_pool_gib": float(m_p4.group(3)),
                "dense_layers": int(m_p4.group(4)),
                "subblock_idx_gib": float(m_p4.group(5)),
            }
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Subrun {subrun_name} failed with exit code {rc}")
    res = json.loads(out_json.read_text(encoding="utf-8"))
    res.setdefault("engine_log_metrics", {})
    res["engine_log_metrics"]["available_kv_cache_gib"] = avail_kv_gib
    res["engine_log_metrics"]["gpu_kv_cache_tokens"] = kv_toks
    if kv_toks is not None and "p4_layout" not in res["engine_log_metrics"]:
        # 144 KiB per Qwen3-8B token
        res["engine_log_metrics"]["dense_kv_pool_gib"] = round(
            kv_toks * 144.0 / (1024.0 * 1024.0), 4
        )
    if p4_line_info:
        res["engine_log_metrics"]["p4_layout"] = p4_line_info
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _match_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(1 for x, y in zip(a, b) if x == y)


# ---------------------------------------------------------------------------
# Subruns
# ---------------------------------------------------------------------------


async def _subrun_mode1(model_path: str, variant: str) -> Dict[str, Any]:
    """Run Mode 1 variant: `ddr`, `ssd_exact`, or `ssd_sparse`."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    m1_ref = _load_m1_reference_tokens()
    p_8k = build_exact_length_prompt(tokenizer, 8192, enable_thinking=False)
    ids_8k = list(p_8k[0].tolist())
    assert len(ids_8k) == 8192
    exp2_32k = build_multineedle_prompt(
        tokenizer, 32768, sample_idx=0, block_size=64, enable_thinking=False
    )
    ids_32k = list(exp2_32k["input_ids"][0].tolist())

    sub_dir = SSD_BENCH_ROOT / f"mode1_{variant}"
    _cleanup_ssd_dir(sub_dir)
    stats_path = sub_dir / "stats.json"

    is_ddr = variant == "ddr"
    k_pf = 128 if variant == "ssd_sparse" else 0
    ddr_gib = 16.0 if is_ddr else 0.0

    engine, init_info = _build_engine_p4(
        model_path,
        hub_id=f"p4_m1_{variant}",
        max_model_len=33024,
        max_num_batched_tokens=33280,
        max_num_seqs=4,
        gpu_memory_utilization=0.85,
        ssd_dir=sub_dir,
        stats_out_path=stats_path,
        ddr_gib=ddr_gib,
        ssd_gib=32.0,
        max_virtual_blocks=1024,
        hot_pool_slots=4096,
        k_budget=80,
        sparse_prefix_prefill_k=k_pf,
        headroom_gib=1.5,
        async_clean_ssd=True,
    )
    mon = VRAMMonitor()
    mon.start()
    vram_stopped = False
    try:
        out: Dict[str, Any] = {"variant": variant, "engine_info": init_info}

        if variant in ("ddr", "ssd_exact"):
            cold_8k = await run_one_vllm_request(engine, ids_8k, max_tokens=33)
            ok_rst = await _reset_prefix_cache_if_supported(engine)
            assert ok_rst, "reset_prefix_cache must succeed"
            st_before_8k = _read_stats_file(stats_path)
            res_8k = await run_one_vllm_request(engine, ids_8k, max_tokens=33)
            st_after_8k = _read_settled_stats(stats_path)
            await _reset_prefix_cache_if_supported(engine)

            ref_8k = m1_ref.get(8192)
            ref_33 = list(ref_8k[:33]) if ref_8k else list(cold_8k["token_ids"][:33])
            out["parity_8k"] = {
                "cold_match": _match_prefix_len(cold_8k["token_ids"][:33], ref_33),
                "restore_match": _match_prefix_len(res_8k["token_ids"][:33], ref_33),
                "cold_ttft_ms": round(cold_8k["ttft_ms"], 2),
                "restore_ttft_ms": round(res_8k["ttft_ms"], 2),
                "ddr_fetches_delta": int(st_after_8k.get("ddr_fetches", 0))
                - int(st_before_8k.get("ddr_fetches", 0)),
                "ssd_fetches_delta": int(st_after_8k.get("ssd_fetches", 0))
                - int(st_before_8k.get("ssd_fetches", 0)),
                "tail_slots_after": int(st_after_8k.get("planner", {}).get("hot_pool_tail_slots", -1)),
            }

        # Prime 32K prefix and measure cold prefill TTFT
        cold_32k = await run_one_vllm_request(engine, ids_32k, max_tokens=1)
        ok_rst2 = await _reset_prefix_cache_if_supported(engine)
        assert ok_rst2, "reset_prefix_cache must succeed"

        # Pure prefill-only restore probe (isolates exact 32K prefix restore TTFT & SSD I/O)
        st_pf0 = _read_settled_stats(stats_path)
        probe_32k = await run_one_vllm_request(engine, ids_32k, max_tokens=1)
        st_pf1 = _read_settled_stats(stats_path)
        ok_rst3 = await _reset_prefix_cache_if_supported(engine)
        assert ok_rst3, "reset_prefix_cache must succeed"

        # Full 120-step decode restore run for Exp-2 32K fact recall parity under tight P_hot=1.0 GiB
        st_before_32k = _read_settled_stats(stats_path)
        res_32k = await run_one_vllm_request(engine, ids_32k, max_tokens=120)
        st_after_32k = _read_settled_stats(stats_path)
        rest_eval = evaluate_multineedle_output(res_32k["text"], exp2_32k["facts"])

        pl_pf0 = st_pf0.get("planner", {})
        pl_pf1 = st_pf1.get("planner", {})
        pl_after = st_after_32k.get("planner", {})
        prefill_ssd_read_bytes = int(st_pf1.get("ssd_read_bytes", 0)) - int(
            st_pf0.get("ssd_read_bytes", 0)
        )
        ssd_read_delta = int(st_after_32k.get("ssd_read_bytes", 0)) - int(
            st_before_32k.get("ssd_read_bytes", 0)
        )
        ddr_fetches_delta = int(st_pf1.get("ddr_fetches", 0)) - int(st_pf0.get("ddr_fetches", 0))
        ssd_fetches_delta = int(st_pf1.get("ssd_fetches", 0)) - int(st_pf0.get("ssd_fetches", 0))

        out["exp2_32k"] = {
            "cold_ttft_ms": round(cold_32k["ttft_ms"], 2),
            "restore_ttft_ms": round(probe_32k["ttft_ms"], 2),
            "restore_ttft_recall_run_ms": round(res_32k["ttft_ms"], 2),
            "restore_tpot_ms": round(res_32k["mean_tpot_ms"], 2),
            "restore_recall": rest_eval["fact_recall"],
            "prefill_ssd_read_bytes": prefill_ssd_read_bytes,
            "prefill_ssd_read_gib": round(prefill_ssd_read_bytes / (1024 ** 3), 4),
            "ssd_read_bytes_with_decode": ssd_read_delta,
            "ssd_read_gib": round(prefill_ssd_read_bytes / (1024 ** 3), 4),
            "ddr_fetches": ddr_fetches_delta,
            "ssd_fetches": ssd_fetches_delta,
            "sparse_prefix_skipped_blocks": int(pl_pf1.get("sparse_prefix_skipped_blocks", 0))
            - int(pl_pf0.get("sparse_prefix_skipped_blocks", 0)),
            "tail_slots_after": int(pl_after.get("hot_pool_tail_slots", -1)),
            "hot_pool_gib": float(pl_after.get("hot_pool_gib", 0.0)),
        }
        out["vram_peak_mib"] = mon.stop()
        vram_stopped = True
        print(
            f"[Mode 1 {variant}] 8K={out.get('parity_8k', {}).get('restore_match', 'skip')}/33, "
            f"32K cold_ttft={out['exp2_32k']['cold_ttft_ms']}ms, "
            f"restore_ttft={out['exp2_32k']['restore_ttft_ms']}ms, "
            f"prefill_ssd={out['exp2_32k']['prefill_ssd_read_gib']}GiB, "
            f"recall={out['exp2_32k']['restore_recall']}",
            flush=True,
        )
        return out
    finally:
        if not vram_stopped:
            mon.stop()
        _shutdown_engine(engine)
        _cleanup_ssd_dir(sub_dir)


async def _subrun_mode2_rag(model_path: str) -> Dict[str, Any]:
    """4 x 24K shared docs (13.5 GiB) + 8 concurrent 1K queries under 1.5 GiB DDR -> SSD overflow."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    sessions = [
        _build_indexed_24k_doc_sessions(
            tokenizer, doc_idx=d, prefix_tokens=24576, suffix_tokens=1024, num_queries=2
        )
        for d in range(4)
    ]
    all_prompts = [req for sess in sessions for req in sess["requests"]]
    assert len(all_prompts) == 8

    sub_dir = SSD_BENCH_ROOT / "mode2_rag"
    _cleanup_ssd_dir(sub_dir)
    stats_path = sub_dir / "stats.json"

    engine, init_info = _build_engine_p4(
        model_path,
        hub_id="p4_m2_rag",
        max_model_len=26624,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.55,
        ssd_dir=sub_dir,
        stats_out_path=stats_path,
        ddr_gib=1.5,
        ssd_gib=32.0,
        max_virtual_blocks=4096,
        hot_pool_slots=20480,  # 5.0 GiB hot pool fits 8x34x64=17,408 active decode blocks cleanly
        k_budget=48,
        sparse_prefix_prefill_k=128,
        headroom_gib=1.2,
        async_clean_ssd=True,
    )
    try:
        # Round 1: Cold 8-way concurrent RAG burst (archives 4 x 24K = 13.5 GiB across 1.5 GiB DDR)
        r1_sum, r1_rows = await _run_concurrent_burst(
            engine, all_prompts, max_tokens=64, min_tokens=64, eval_recall=True
        )
        st_r1 = _read_settled_stats(stats_path)

        ok_rst = await _reset_prefix_cache_if_supported(engine)
        assert ok_rst, "reset_prefix_cache must succeed"

        # Round 2: DDR+SSD Prefix-Aware Tiered 8-way Reuse Burst
        r2_sum, r2_rows = await _run_concurrent_burst(
            engine, all_prompts, max_tokens=64, min_tokens=64, eval_recall=True
        )
        st_r2 = _read_settled_stats(stats_path)

        r1_ttft_med = float(r1_sum["ttft_ms"]["median"])
        r2_ttft_med = float(r2_sum["ttft_ms"]["median"])
        r2_ssd_read_bytes = int(st_r2.get("ssd_read_bytes", 0)) - int(st_r1.get("ssd_read_bytes", 0))
        out_m2 = {
            "engine_info": init_info,
            "num_docs": 4,
            "num_concurrent_requests": 8,
            "total_prefix_gib": round(4 * 384 * 36 * 256 * 1024 / (1024 ** 3), 3),
            "round1_cold": r1_sum,
            "round1_rows": r1_rows,
            "stats_after_round1": st_r1,
            "round2_reuse": r2_sum,
            "round2_rows": r2_rows,
            "stats_after_round2": st_r2,
            "ttft_speedup_vs_cold": round(r1_ttft_med / max(r2_ttft_med, 1e-6), 2),
            "r2_ssd_read_gib": round(r2_ssd_read_bytes / (1024 ** 3), 4),
            "r2_clean_evict_drops": int(st_r2.get("clean_evict_drops", 0)),
            "r2_dirty_evict_spills": int(st_r2.get("dirty_evict_spills", 0)),
            "tail_slots_after": int(st_r2.get("planner", {}).get("hot_pool_tail_slots", -1)),
        }
        print(
            f"[Mode 2 RAG] cold_ttft_med={r1_ttft_med:.1f}ms -> reuse_ttft_med={r2_ttft_med:.1f}ms "
            f"({out_m2['ttft_speedup_vs_cold']}x), r2_ssd_read={out_m2['r2_ssd_read_gib']}GiB, "
            f"clean_evicts={out_m2['r2_clean_evict_drops']}, dirty_spills={out_m2['r2_dirty_evict_spills']}, "
            f"peak_sim={r2_sum['peak_simultaneous_decoding_reqs']}/8, recall={r2_sum['mean_fact_recall']}",
            flush=True,
        )
        return out_m2
    finally:
        _shutdown_engine(engine)
        _cleanup_ssd_dir(sub_dir)


async def _subrun_mode3_iso(
    model_path: str, mode_tag: str, gpu_util: float
) -> Dict[str, Any]:
    """Iso-workload 8-way 24K+1K reuse burst (`dense_p2` vs `unified_p4`)."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    sessions = [
        _build_indexed_24k_doc_sessions(
            tokenizer, doc_idx=d, prefix_tokens=24576, suffix_tokens=1024, num_queries=1
        )
        for d in range(8)
    ]
    all_prompts = [sess["requests"][0] for sess in sessions]
    assert len(all_prompts) == 8

    sub_dir = SSD_BENCH_ROOT / f"mode3_{mode_tag}_{int(round(gpu_util * 100))}"
    _cleanup_ssd_dir(sub_dir)
    stats_path = sub_dir / "stats.json"

    ddr_gib = 12.0
    ssd_gib = 34.0
    if mode_tag == "dense_p2":
        ddr_blocks = int((ddr_gib * (1024 ** 3)) // (36 * 262144))
        ssd_blocks = int((ssd_gib * (1024 ** 3)) // (36 * 262144))
        engine, init_info = _build_engine_p2(
            model_path,
            hub_id=f"p2_m3_{int(round(gpu_util * 100))}",
            max_model_len=26624,
            max_num_batched_tokens=4096,
            max_num_seqs=16,
            gpu_memory_utilization=gpu_util,
            ssd_dir=sub_dir,
            stats_out_path=stats_path,
            ddr_max_blocks=ddr_blocks,
            ssd_max_blocks=ssd_blocks,
        )
    else:
        engine, init_info = _build_engine_p4(
            model_path,
            hub_id=f"p4_m3_{int(round(gpu_util * 100))}",
            max_model_len=26624,
            max_num_batched_tokens=4096,
            max_num_seqs=16,
            gpu_memory_utilization=gpu_util,
            ssd_dir=sub_dir,
            stats_out_path=stats_path,
            ddr_gib=ddr_gib,
            ssd_gib=ssd_gib,
            max_virtual_blocks=3264,
            hot_pool_slots=0,
            k_budget=40,
            sparse_prefix_prefill_k=68,
            decode_select_stride=256,
            headroom_gib=0.55,
            async_clean_ssd=True,
        )

    try:
        # Untimed Prime Phase: populate all 8 distinct 24K prefixes (27.0 GiB) into DDR + SSD
        t_prime0 = time.perf_counter()
        for sess in sessions:
            await run_one_vllm_request(engine, sess["prime_prompt_ids"], max_tokens=1)
        prime_s = time.perf_counter() - t_prime0
        _wait_ssd_writes_settled(sub_dir, stable_s=1.5, timeout_s=45.0)
        st_after_prime = _read_stats_file(stats_path)

        ok_rst = await _reset_prefix_cache_if_supported(engine)
        assert ok_rst, "reset_prefix_cache must succeed"

        # Timed 8-way concurrent reuse burst
        burst_sum, burst_rows = await _run_concurrent_burst(
            engine, all_prompts, max_tokens=256, min_tokens=256, eval_recall=True
        )
        st_after_burst = (
            _read_settled_stats(stats_path)
            if mode_tag == "unified_p4"
            else _read_stats_file(stats_path)
        )
        burst_ssd_read_bytes = int(
            st_after_burst.get("ssd_read_bytes", st_after_burst.get("ssd_store", {}).get("read_bytes", 0))
        ) - int(
            st_after_prime.get("ssd_read_bytes", st_after_prime.get("ssd_store", {}).get("read_bytes", 0))
        )
        pl = st_after_burst.get("planner", {})
        out_m3 = {
            "config_tag": f"{mode_tag}_util_{gpu_util:.2f}",
            "mode_tag": mode_tag,
            "gpu_memory_utilization": float(gpu_util),
            "engine_info": init_info,
            "prime_seconds": round(prime_s, 3),
            "stats_after_prime": st_after_prime,
            "burst_summary": burst_sum,
            "burst_rows": burst_rows,
            "stats_after_burst": st_after_burst,
            "burst_ssd_read_gib": round(burst_ssd_read_bytes / (1024 ** 3), 4),
            "tail_slots_after": int(pl.get("hot_pool_tail_slots", 0)) if mode_tag == "unified_p4" else 0,
        }
        print(
            f"[Mode 3 {out_m3['config_tag']}] peak_sim={burst_sum['peak_simultaneous_decoding_reqs']}/8, "
            f"wall={burst_sum['wall_seconds']}s, ttft_med={burst_sum['ttft_ms']['median']}ms, "
            f"vram_pk={burst_sum['vram_peak_mib']}MiB, recall={burst_sum['mean_fact_recall']}, "
            f"ssd_read={out_m3['burst_ssd_read_gib']}GiB",
            flush=True,
        )
        return out_m3
    finally:
        _shutdown_engine(engine)
        _cleanup_ssd_dir(sub_dir)


# ---------------------------------------------------------------------------
# Pass Gate P4 & Mode Drivers
# ---------------------------------------------------------------------------


def evaluate_pass_gate_p4(
    results: Dict[str, Any],
    *,
    remaining_bins: List[str],
) -> Dict[str, Any]:
    m1 = results.get("tiered_prefix_parity_and_synergy", {})
    m2 = results.get("shared_prefix_overflow_and_concurrent_rag", {})
    m3 = results.get("iso_workload_low_hbm_comparison", {})

    ddr_p8 = m1.get("ddr", {}).get("parity_8k", {})
    ssd_p8 = m1.get("ssd_exact", {}).get("parity_8k", {})
    ddr_32k = m1.get("ddr", {}).get("exp2_32k", {})
    ssd_ex_32k = m1.get("ssd_exact", {}).get("exp2_32k", {})
    ssd_sp_32k = m1.get("ssd_sparse", {}).get("exp2_32k", {})

    r2_m2 = m2.get("round2_reuse", {})

    cfg_a = m3.get("config_a_dense_high_hbm", {})
    cfg_b = m3.get("config_b_dense_low_hbm", {})
    cfg_c = m3.get("config_c_p4_low_hbm", {})

    checks: Dict[str, bool] = {}

    if m1:
        checks["ddr_restore_8k_match_33_33"] = (
            int(ddr_p8.get("restore_match", -1)) == 33
            and int(ddr_p8.get("ddr_fetches_delta", 0)) > 0
            and int(ddr_p8.get("ssd_fetches_delta", -1)) == 0
        )
        checks["ssd_odirect_restore_8k_match_33_33"] = (
            int(ssd_p8.get("restore_match", -1)) == 33
            and int(ssd_p8.get("ssd_fetches_delta", 0)) > 0
            and int(ssd_p8.get("ddr_fetches_delta", -1)) == 0
        )
        checks["p4_32k_exp2_recall_parity_ge_08333"] = (
            min(
                float(ddr_32k.get("restore_recall", 0.0)),
                float(ssd_ex_32k.get("restore_recall", 0.0)),
                float(ssd_sp_32k.get("restore_recall", 0.0)),
            )
            >= 0.8333
        )
        full_b = float(ssd_ex_32k.get("prefill_ssd_read_bytes", 0))
        sp_b = float(ssd_sp_32k.get("prefill_ssd_read_bytes", 0))
        checks["sparse_prefix_ssd_read_reduction_ge_2_2x"] = (
            sp_b > 0
            and full_b > 0
            and sp_b <= (full_b / 2.2)
            and float(ssd_sp_32k.get("restore_ttft_ms", 1e9))
            < float(ssd_ex_32k.get("restore_ttft_ms", 0.0))
        )

    if m2:
        checks["rag_overflow_zero_dirty_spills_and_odirect_io"] = (
            int(m2.get("r2_dirty_evict_spills", -1)) == 0
            and int(m2.get("r2_clean_evict_drops", 0)) > 0
            and float(m2.get("r2_ssd_read_gib", 0.0)) >= 4.0
        )
        checks["rag_8way_reuse_ttft_speedup_ge_2_5x_and_recall_100"] = (
            float(m2.get("ttft_speedup_vs_cold", 0.0)) >= 2.5
            and float(r2_m2.get("mean_fact_recall", 0.0)) == 1.0
            and int(r2_m2.get("peak_simultaneous_decoding_reqs", 0)) >= 8
        )

    if m3:
        a_kv = float(cfg_a.get("kv_hbm_allocated_gib", 0.0))
        c_kv = float(cfg_c.get("kv_hbm_total_with_index_gib", 1e9))
        vram_saved_gib = (
            float(cfg_a.get("vram_peak_mib", 0.0)) - float(cfg_c.get("vram_peak_mib", 0.0))
        ) / 1024.0
        checks["low_hbm_kv_pool_reduction_ge_3x_vs_dense_085"] = (
            a_kv > 0 and c_kv > 0 and c_kv <= (a_kv / 3.0) and vram_saved_gib >= 25.0
        )
        b_peak = int(cfg_b.get("peak_simultaneous", 99))
        c_peak = int(cfg_c.get("peak_simultaneous", 0))
        checks["low_hbm_8way_simultaneous_online_vs_dense_queuing"] = c_peak >= 8 and b_peak <= 3
        b_wall = float(cfg_b.get("burst_wall_s", 0.0))
        c_wall = float(cfg_c.get("burst_wall_s", 1e9))
        b_ttft = float(cfg_b.get("ttft_med_ms", 0.0))
        c_ttft = float(cfg_c.get("ttft_med_ms", 1e9))
        checks["low_hbm_wall_time_beats_dense_low_hbm_1_5x_and_recall_100"] = (
            c_wall > 0
            and (b_wall / c_wall) >= 1.5
            and c_ttft < b_ttft
            and float(cfg_c.get("mean_fact_recall", 0.0)) == 1.0
        )

    tail_vals: List[int] = []
    if m1:
        tail_vals.extend(
            [
                int(ddr_p8.get("tail_slots_after", -1)),
                int(ssd_p8.get("tail_slots_after", -1)),
                int(ddr_32k.get("tail_slots_after", -1)),
                int(ssd_ex_32k.get("tail_slots_after", -1)),
                int(ssd_sp_32k.get("tail_slots_after", -1)),
            ]
        )
    if m2:
        tail_vals.append(int(m2.get("tail_slots_after", -1)))
    if m3:
        tail_vals.append(int(cfg_c.get("tail_slots_after", -1)))
    checks["zero_tail_leak_and_ssd_dir_cleaned"] = (
        bool(tail_vals) and all(v == 0 for v in tail_vals) and len(remaining_bins) == 0
    )

    return {
        "pass_gate_p4": bool(checks) and all(checks.values()),
        "passed_count": sum(1 for v in checks.values() if v),
        "total_checks": len(checks),
        "checks": checks,
        "remaining_bin_files": remaining_bins,
    }


def _summarize_iso_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    log_m = raw.get("engine_log_metrics", {})
    burst = raw["burst_summary"]
    init_i = raw["engine_info"]
    vram_pk_mib = float(burst.get("vram_peak_mib") or init_i.get("vram_post_init_mib") or 0.0)
    if raw["mode_tag"] == "unified_p4":
        p4_l = log_m.get("p4_layout", {})
        pl = raw.get("stats_after_burst", {}).get("planner", {})
        dense_gib = round(
            2 * int(p4_l.get("v_blocks", pl.get("max_virtual_blocks", 4096))) * 262144 / (1024 ** 3),
            4,
        )
        hot_gib = float(pl.get("hot_pool_gib", p4_l.get("hot_pool_gib", 0.0)))
        idx_gib = round(float(pl.get("summary_index_mib", 0.0)) / 1024.0, 4)
        kv_alloc_gib = round(dense_gib + hot_gib, 4)
        kv_with_idx_gib = round(kv_alloc_gib + idx_gib, 4)
    else:
        kv_alloc_gib = float(
            log_m.get("dense_kv_pool_gib") or log_m.get("available_kv_cache_gib") or 0.0
        )
        kv_with_idx_gib = kv_alloc_gib

    return {
        "config_tag": raw["config_tag"],
        "mode_tag": raw["mode_tag"],
        "gpu_memory_utilization": raw["gpu_memory_utilization"],
        "kv_hbm_allocated_gib": kv_alloc_gib,
        "kv_hbm_total_with_index_gib": kv_with_idx_gib,
        "vram_post_init_mib": round(float(init_i.get("vram_post_init_mib", 0.0)), 2),
        "vram_peak_mib": round(vram_pk_mib, 2),
        "vram_peak_gib": round(vram_pk_mib / 1024.0, 3),
        "peak_simultaneous": int(burst["peak_simultaneous_decoding_reqs"]),
        "burst_wall_s": round(float(burst["wall_seconds"]), 3),
        "ttft_med_ms": round(float(burst["ttft_ms"]["median"]), 2),
        "ttft_mean_ms": round(float(burst["ttft_ms"]["mean"]), 2),
        "mean_fact_recall": round(float(burst["mean_fact_recall"]), 4),
        "burst_ssd_read_gib": float(raw["burst_ssd_read_gib"]),
        "tail_slots_after": int(raw["tail_slots_after"]),
        "raw": raw,
    }


def run_mode1(model_path: str) -> Dict[str, Any]:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "ddr": _spawn_subrun("mode1_ddr", model_path, PARTS_DIR / "m1_ddr.json"),
        "ssd_exact": _spawn_subrun("mode1_ssd_exact", model_path, PARTS_DIR / "m1_ssd_exact.json"),
        "ssd_sparse": _spawn_subrun("mode1_ssd_sparse", model_path, PARTS_DIR / "m1_ssd_sparse.json"),
    }


def run_mode2(model_path: str) -> Dict[str, Any]:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    return _spawn_subrun("mode2_rag", model_path, PARTS_DIR / "m2_rag.json")


def run_mode3(model_path: str, low_gpu_util: float) -> Dict[str, Any]:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_a = _spawn_subrun(
        "mode3_dense_p2",
        model_path,
        PARTS_DIR / "m3_a.json",
        extra_args=["--gpu-util", "0.85"],
    )
    raw_b = _spawn_subrun(
        "mode3_dense_p2",
        model_path,
        PARTS_DIR / "m3_b.json",
        extra_args=["--gpu-util", str(low_gpu_util)],
    )
    raw_c = _spawn_subrun(
        "mode3_unified_p4",
        model_path,
        PARTS_DIR / "m3_c.json",
        extra_args=["--gpu-util", str(low_gpu_util)],
    )
    cfg_a = _summarize_iso_config(raw_a)
    cfg_b = _summarize_iso_config(raw_b)
    cfg_c = _summarize_iso_config(raw_c)
    return {
        "low_gpu_utilization": float(low_gpu_util),
        "workload": "8 x (24K prefix + 1K suffix), 256 decode steps, 12 GiB DDR + 34 GiB O_DIRECT SSD",
        "config_a_dense_high_hbm": cfg_a,
        "config_b_dense_low_hbm": cfg_b,
        "config_c_p4_low_hbm": cfg_c,
        "comparisons": {
            "p4_kv_pool_reduction_vs_cfg_a": round(
                cfg_a["kv_hbm_allocated_gib"] / max(cfg_c["kv_hbm_total_with_index_gib"], 1e-6), 2
            ),
            "p4_kv_only_reduction_vs_cfg_a": round(
                cfg_a["kv_hbm_allocated_gib"] / max(cfg_c["kv_hbm_allocated_gib"], 1e-6), 2
            ),
            "p4_vram_saved_gib_vs_cfg_a": round(
                cfg_a["vram_peak_gib"] - cfg_c["vram_peak_gib"], 2
            ),
            "p4_wall_speedup_vs_cfg_b": round(
                cfg_b["burst_wall_s"] / max(cfg_c["burst_wall_s"], 1e-6), 2
            ),
            "p4_ttft_med_speedup_vs_cfg_b": round(
                cfg_b["ttft_med_ms"] / max(cfg_c["ttft_med_ms"], 1e-6), 2
            ),
        },
    }


def _write_csv(path: Path, results: Dict[str, Any]) -> None:
    rows: List[List[Any]] = []
    m1 = results.get("tiered_prefix_parity_and_synergy", {})
    if m1:
        for var in ("ddr", "ssd_exact", "ssd_sparse"):
            d = m1.get(var, {})
            e32 = d.get("exp2_32k", {})
            p8 = d.get("parity_8k", {})
            rows.append(
                [
                    "mode1",
                    var,
                    p8.get("restore_match", ""),
                    e32.get("restore_ttft_ms", ""),
                    e32.get("restore_recall", ""),
                    e32.get("ssd_read_gib", ""),
                    "",
                    d.get("vram_peak_mib", ""),
                ]
            )
    m2 = results.get("shared_prefix_overflow_and_concurrent_rag", {})
    if m2:
        rows.append(
            [
                "mode2",
                "round1_cold_8way",
                "",
                m2["round1_cold"]["ttft_ms"]["median"],
                m2["round1_cold"]["mean_fact_recall"],
                "",
                m2["round1_cold"]["peak_simultaneous_decoding_reqs"],
                m2["round1_cold"].get("vram_peak_mib", ""),
            ]
        )
        rows.append(
            [
                "mode2",
                "round2_reuse_8way",
                "",
                m2["round2_reuse"]["ttft_ms"]["median"],
                m2["round2_reuse"]["mean_fact_recall"],
                m2["r2_ssd_read_gib"],
                m2["round2_reuse"]["peak_simultaneous_decoding_reqs"],
                m2["round2_reuse"].get("vram_peak_mib", ""),
            ]
        )
    m3 = results.get("iso_workload_low_hbm_comparison", {})
    if m3:
        for key in ("config_a_dense_high_hbm", "config_b_dense_low_hbm", "config_c_p4_low_hbm"):
            c = m3.get(key, {})
            rows.append(
                [
                    "mode3",
                    c.get("config_tag", key),
                    c.get("kv_hbm_total_with_index_gib", ""),
                    c.get("ttft_med_ms", ""),
                    c.get("mean_fact_recall", ""),
                    c.get("burst_wall_s", ""),
                    c.get("peak_simultaneous", ""),
                    c.get("vram_peak_mib", ""),
                ]
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "mode",
                "label",
                "match_or_kv_gib",
                "ttft_med_ms",
                "recall",
                "ssd_read_gib_or_wall_s",
                "peak_simultaneous",
                "vram_peak_mib",
            ]
        )
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage P4 Unified Prefix-Sparse Benchmark")
    parser.add_argument(
        "--mode",
        choices=[
            "tiered_prefix_parity_and_synergy",
            "shared_prefix_overflow_and_concurrent_rag",
            "iso_workload_low_hbm_comparison",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--subrun", default="")
    parser.add_argument("--subrun-out", default="")
    parser.add_argument("--gpu-util", type=float, default=0.368)
    parser.add_argument("--low-gpu-util", type=float, default=0.368)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    if args.subrun:
        if args.subrun == "mode1_ddr":
            res = asyncio.run(_subrun_mode1(args.model_path, "ddr"))
        elif args.subrun == "mode1_ssd_exact":
            res = asyncio.run(_subrun_mode1(args.model_path, "ssd_exact"))
        elif args.subrun == "mode1_ssd_sparse":
            res = asyncio.run(_subrun_mode1(args.model_path, "ssd_sparse"))
        elif args.subrun == "mode2_rag":
            res = asyncio.run(_subrun_mode2_rag(args.model_path))
        elif args.subrun == "mode3_dense_p2":
            res = asyncio.run(_subrun_mode3_iso(args.model_path, "dense_p2", args.gpu_util))
        elif args.subrun == "mode3_unified_p4":
            res = asyncio.run(_subrun_mode3_iso(args.model_path, "unified_p4", args.gpu_util))
        else:
            raise ValueError(f"Unknown --subrun {args.subrun!r}")
        out_p = Path(args.subrun_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    _cleanup_ssd_dir(SSD_BENCH_ROOT)
    results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": args.model_path,
        "dtype": "bfloat16",
        "seed": 42,
    }
    try:
        if args.mode in ("tiered_prefix_parity_and_synergy", "all"):
            results["tiered_prefix_parity_and_synergy"] = run_mode1(args.model_path)
        if args.mode in ("shared_prefix_overflow_and_concurrent_rag", "all"):
            results["shared_prefix_overflow_and_concurrent_rag"] = run_mode2(args.model_path)
        if args.mode in ("iso_workload_low_hbm_comparison", "all"):
            results["iso_workload_low_hbm_comparison"] = run_mode3(
                args.model_path, args.low_gpu_util
            )
    finally:
        _cleanup_ssd_dir(SSD_BENCH_ROOT)

    remaining_bins = _list_bin_files(SSD_BENCH_ROOT)
    gate = evaluate_pass_gate_p4(results, remaining_bins=remaining_bins)
    results["pass_gate"] = gate

    json_path = RESULTS_DIR / "p4_unified_prefix_sparse.json"
    csv_path = RESULTS_DIR / "p4_unified_prefix_sparse.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _write_csv(csv_path, results)

    print(
        f"\n=== Stage P4 Pass Gate: {'PASS' if gate['pass_gate_p4'] else 'FAIL'} "
        f"({gate['passed_count']}/{gate['total_checks']}) ==="
    )
    for k, v in gate["checks"].items():
        print(f"  - {k}: {'PASS' if v else 'FAIL'}")

    if args.mode == "all" and not gate["pass_gate_p4"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
