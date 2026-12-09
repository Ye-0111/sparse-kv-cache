#!/usr/bin/env python3
"""Stage P2 live DCU benchmark: FlatSSDBlockStore (High-QD O_DIRECT) + HygonTieredKVConnector."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_p1_vllm_ck import _assert_gpu_idle  # noqa: E402
from bench_vllm_comparison import (  # noqa: E402
    VRAMMonitor,
    _load_m1_reference_tokens,
    _reset_prefix_cache_if_supported,
    _stat_trials,
    read_drm_vram_used_mib,
    run_one_vllm_request,
)
from eval_workloads import (  # noqa: E402
    _HAYSTACK_PARAGRAPHS,
    build_shared_prefix_recall_session,
    evaluate_multineedle_output,
    make_sample_facts,
)
from m1_verify_alignment import build_exact_length_prompt  # noqa: E402

SSD_BENCH_ROOT = Path("/workspace/logs/p2_ssd_cache")


def _cleanup_ssd_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _read_hub_stats(stats_path: Path) -> Dict[str, Any]:
    if not stats_path.exists():
        return {}
    return json.loads(stats_path.read_text(encoding="utf-8"))


def _build_engine_p2(
    model_path: str,
    *,
    max_model_len: int,
    max_num_batched_tokens: int,
    enable_prefix_caching: bool,
    hub_id: str,
    ddr_max_blocks: int,
    ssd_max_blocks: int,
    ssd_cache_dir: Path,
    stats_out_path: Path,
    ssd_queue_depth: int = 8,
    eviction_policy: str = "ref_lru",
    async_clean_ssd: bool = True,
    staging_ring_layers: int = 8,
    max_batch_blocks: int = 576,
    gpu_memory_utilization: float = 0.85,
) -> tuple[Any, Dict[str, Any]]:
    from tiered_kv.vllm_ext import install_hygon_vllm_optimizations

    install_hygon_vllm_optimizations()
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from vllm.config import KVTransferConfig
    from vllm.platforms import current_platform

    vram_idle = _assert_gpu_idle()
    ssd_cache_dir.mkdir(parents=True, exist_ok=True)
    ktc = KVTransferConfig(
        kv_connector="HygonTieredKVConnector",
        kv_connector_module_path="tiered_kv.vllm_ext.vllm_tiered_connector",
        kv_role="kv_both",
        engine_id=hub_id,
        kv_connector_extra_config={
            "hub_id": hub_id,
            "ddr_max_blocks": int(ddr_max_blocks),
            "ssd_max_blocks": int(ssd_max_blocks),
            "ssd_cache_dir": str(ssd_cache_dir),
            "ssd_queue_depth": int(ssd_queue_depth),
            "ssd_max_coalesce_bytes": 4 * 1024 * 1024,
            "ssd_io_mode": "o_direct",
            "eviction_policy": eviction_policy,
            "async_clean_ssd": bool(async_clean_ssd),
            "staging_ring_layers": int(staging_ring_layers),
            "max_batch_blocks": int(max_batch_blocks),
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
        block_size=None,  # Auto-resolves to 64 via Hygon guard
        enforce_eager=False,
        enable_prefix_caching=bool(enable_prefix_caching),
        enable_chunked_prefill=True,
        max_num_batched_tokens=int(max_num_batched_tokens),
        kv_transfer_config=ktc,
        seed=42,
    )
    engine = AsyncLLMEngine.from_engine_args(eargs)
    init_s = time.perf_counter() - t0
    vram_post = read_drm_vram_used_mib()

    vllm_cfg = getattr(engine, "vllm_config", None)
    eff_bs = int(vllm_cfg.cache_config.block_size) if vllm_cfg is not None else 64
    resolved_backend = current_platform.get_attn_backend_cls(
        None, 128, torch.bfloat16, "auto", eff_bs, True, False
    )
    assert eff_bs == 64, f"Expected block_size=64, got {eff_bs}"
    assert "HygonCKFlashAttentionBackend" in resolved_backend, resolved_backend

    info = {
        "engine_gen": "v1",
        "resolved_attn_backend": resolved_backend,
        "kv_connector": "HygonTieredKVConnector",
        "block_size": eff_bs,
        "ddr_max_blocks": int(ddr_max_blocks),
        "ssd_max_blocks": int(ssd_max_blocks),
        "ssd_queue_depth": int(ssd_queue_depth),
        "eviction_policy": eviction_policy,
        "async_clean_ssd": bool(async_clean_ssd),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "enable_prefix_caching": bool(enable_prefix_caching),
        "init_seconds": round(init_s, 2),
        "vram_idle_mib": vram_idle,
        "vram_post_init_mib": vram_post,
    }
    return engine, info


def run_ssd_microbench(repeats: int = 10) -> Dict[str, Any]:
    """Compare FlatSSDBlockStore High-QD coalesced O_DIRECT against serial and M0 baselines."""
    from tiered_kv.vllm_ext.flat_ssd_io import FlatSSDBlockStore, allocate_aligned_pinned_bytes

    tdir = SSD_BENCH_ROOT / "microbench"
    _cleanup_ssd_dir(tdir)
    slot_bytes = 256 * 1024  # Single-layer block_size=64 BF16 = 256 KiB
    n_slots = 576            # 144 MiB (= 16 full 36-layer bs=64 blocks = 1024 tokens)
    total_mib = (n_slots * slot_bytes) / (1024 ** 2)

    m0_path = Path("/workspace/results/m0_microbench.json")
    m0_1blk_mib_s = 1584.32
    m0_32blk_mib_s = 1785.89
    if m0_path.exists():
        m0 = json.loads(m0_path.read_text(encoding="utf-8"))
        od = m0.get("nvme_ssd", {}).get("modes", {}).get("o_direct_cold", {})
        m0_1blk_mib_s = float(od.get("1_blocks", {}).get("read", {}).get("bandwidth_median_mib_s", m0_1blk_mib_s))
        m0_32blk_mib_s = float(od.get("32_blocks", {}).get("read", {}).get("bandwidth_median_mib_s", m0_32blk_mib_s))

    results: Dict[str, Any] = {
        "slot_bytes": slot_bytes,
        "num_slots": n_slots,
        "total_mib": total_mib,
        "repeats": repeats,
        "io_mode": "o_direct",
        "m0_reference": {
            "m0_1blk_2_25m_o_direct_mib_s": m0_1blk_mib_s,
            "m0_32blk_72m_o_direct_mib_s": m0_32blk_mib_s,
        },
        "configs": {},
    }

    try:
        b_src, v_src, ptr_src = allocate_aligned_pinned_bytes(n_slots * slot_bytes, pin_memory=True)
        b_dst, v_dst, ptr_dst = allocate_aligned_pinned_bytes(n_slots * slot_bytes, pin_memory=True)
        torch.manual_seed(42)
        src_u8 = v_src.view(n_slots, slot_bytes)
        src_u8.copy_(torch.randint(0, 256, (n_slots, slot_bytes), dtype=torch.uint8))
        dst_u8 = v_dst.view(n_slots, slot_bytes)
        perm_ram = [(i * 97) % n_slots for i in range(n_slots)]

        # Test matrix: (label, qd, coalesce, lba_step_pattern)
        cases = [
            ("scattered_256k_qd1_uncoalesced", 1, False, True),
            ("scattered_256k_qd8_uncoalesced", 8, False, True),
            ("coalesced_extent_qd1", 1, True, False),
            ("coalesced_extent_qd4", 4, True, False),
            ("coalesced_extent_qd8", 8, True, False),
            ("coalesced_extent_qd16", 16, True, False),
        ]

        for label, qd, coalesce, scatter_lba in cases:
            store = FlatSSDBlockStore(
                tdir,
                slot_bytes=slot_bytes,
                max_slots=n_slots + 64,
                queue_depth=qd,
                max_coalesce_bytes=4 * 1024 * 1024,
                io_mode="o_direct",
                filename=f"mb_{label}.bin",
                cleanup_on_close=True,
            )
            try:
                ssd_slots = store.allocate_extent(n_slots)
                w_items = [(ssd_slots[i], ptr_src + i * slot_bytes) for i in range(n_slots)]
                w_ms = store.write_batch(w_items, coalesce=True, sync_on_finish=True)

                if scatter_lba:
                    read_order = [(i * 73) % n_slots for i in range(n_slots)]
                    r_items = [(ssd_slots[read_order[i]], ptr_dst + perm_ram[read_order[i]] * slot_bytes) for i in range(n_slots)]
                else:
                    r_items = [(ssd_slots[i], ptr_dst + perm_ram[i] * slot_bytes) for i in range(n_slots)]

                # Warmup (still true O_DIRECT cold from SSD, just primes ThreadPool)
                dst_u8.zero_()
                store.read_batch(r_items, coalesce=coalesce)
                integrity_ok = bool(all(torch.equal(src_u8[i], dst_u8[perm_ram[i]]) for i in range(n_slots)))

                lat_ms_list: List[float] = []
                bw_list: List[float] = []
                for _ in range(repeats):
                    dt_ms = store.read_batch(r_items, coalesce=coalesce)
                    lat_ms_list.append(dt_ms)
                    bw_list.append(total_mib / (dt_ms / 1000.0))

                st = store.get_stats()
                arr_bw = np.asarray(bw_list, dtype=np.float64)
                arr_ms = np.asarray(lat_ms_list, dtype=np.float64)
                rec = {
                    "queue_depth": qd,
                    "coalesce": coalesce,
                    "scatter_lba": scatter_lba,
                    "integrity_ok": integrity_ok,
                    "write_ms": round(w_ms, 2),
                    "read_ms_median": round(float(np.median(arr_ms)), 2),
                    "read_bw_mib_s_median": round(float(np.median(arr_bw)), 2),
                    "read_bw_mib_s_p95": round(float(np.percentile(arr_bw, 5)), 2),
                    "read_bw_mib_s_max": round(float(np.max(arr_bw)), 2),
                    "syscalls_per_144mib": round(st["read_syscalls"] / (repeats + 1), 1),
                }
                results["configs"][label] = rec
                print(
                    f"[P2 Microbench] {label}: bw_med={rec['read_bw_mib_s_median']:.2f} MiB/s "
                    f"(lat={rec['read_ms_median']:.2f}ms, syscalls={rec['syscalls_per_144mib']}, ok={integrity_ok})",
                    flush=True,
                )
            finally:
                store.close()
        del b_src, b_dst
    finally:
        _cleanup_ssd_dir(tdir)

    return results


async def run_ddr_and_exp3_mode(model_path: str) -> Dict[str, Any]:
    """Sub-run 1: Tier-1 Pinned DDR restore (8K & 32K) + Exp-3 16K+2K 6-request tiered restore."""
    tdir = SSD_BENCH_ROOT / "ddr_and_exp3"
    _cleanup_ssd_dir(tdir)
    stats_path = tdir / "stats.json"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    m1_refs = _load_m1_reference_tokens()

    engine, init_info = _build_engine_p2(
        model_path=model_path,
        max_model_len=33024,
        max_num_batched_tokens=33024,
        enable_prefix_caching=True,
        hub_id="p2_ddr_and_exp3",
        ddr_max_blocks=800,
        ssd_max_blocks=2560,
        ssd_cache_dir=tdir,
        stats_out_path=stats_path,
        ssd_queue_depth=8,
        eviction_policy="ref_lru",
        async_clean_ssd=True,
        staging_ring_layers=8,
        max_batch_blocks=576,
    )

    try:
        # Warmup HIPGraph / PyTorch CK SDPA cleanly on dummy 64-tok prompt (will save 0 full blocks since 64-1->0!)
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await run_one_vllm_request(engine, warm64, max_tokens=4)
        await _reset_prefix_cache_if_supported(engine)

        restore_records: List[Dict[str, Any]] = []
        for seq_len in (8192, 32768):
            prompt_ids = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=False)[0].tolist()
            await _reset_prefix_cache_if_supported(engine)

            mon = VRAMMonitor()
            mon.start()
            try:
                # Trial 0: Cold Prefill + Clean-Evict save
                tr_cold = await run_one_vllm_request(engine, prompt_ids, max_tokens=33)
                # Trials 1..3: Wipe HBM prefix cache before each trial -> forces Tier-1 Pinned DDR Restore
                ddr_trials: List[Dict[str, Any]] = []
                for _ in range(3):
                    ok_rst = await _reset_prefix_cache_if_supported(engine)
                    assert ok_rst, "reset_prefix_cache must succeed"
                    tr_hit = await run_one_vllm_request(engine, prompt_ids, max_tokens=33)
                    ddr_trials.append(tr_hit)
            finally:
                vram_pk = mon.stop()

            ref_33 = m1_refs[seq_len][:33] if seq_len in m1_refs else tr_cold["token_ids"][:33]
            cold_match = sum(1 for a, b in zip(ref_33, tr_cold["token_ids"][:33]) if a == b)
            ddr_match = sum(1 for a, b in zip(ref_33, ddr_trials[0]["token_ids"][:33]) if a == b)
            ttft_ddr_stat = _stat_trials([t["ttft_ms"] for t in ddr_trials])
            itl_ddr_stat = _stat_trials([t["itl_median_ms"] for t in ddr_trials])

            rec = {
                "tier": "ddr",
                "seq_len": int(seq_len),
                "cold_ttft_ms": tr_cold["ttft_ms"],
                "cold_itl_med_ms": tr_cold["itl_median_ms"],
                "cold_exact_match": cold_match,
                "restore_ttft_ms": ttft_ddr_stat,
                "restore_itl_med_ms": itl_ddr_stat,
                "restore_exact_match": ddr_match,
                "speedup_vs_cold": round(tr_cold["ttft_ms"] / ttft_ddr_stat["median"], 2),
                "vram_peak_mib": vram_pk,
            }
            restore_records.append(rec)
            print(
                f"[P2 DDR] seq={seq_len}: cold={tr_cold['ttft_ms']:.1f}ms (match={cold_match}/33) -> "
                f"DDR_restore={ttft_ddr_stat['median']:.1f}ms ({rec['speedup_vs_cold']}x, match={ddr_match}/33)",
                flush=True,
            )

        # Part B: Exp-3 (16K shared prefix + 6 x 2K queries x 64 decode tokens, 3 repeats)
        stats_pre_exp3 = _read_hub_stats(stats_path)
        session = build_shared_prefix_recall_session(
            tokenizer=tokenizer,
            prefix_tokens=16384,
            suffix_tokens=2048,
            num_queries=6,
            block_size=16,
            enable_thinking=False,
        )
        repeat_runs: List[Dict[str, Any]] = []
        mon3 = VRAMMonitor()
        mon3.start()
        try:
            for rep in range(3):
                req_rows: List[Dict[str, Any]] = []
                t_sess0 = time.perf_counter()
                for req in session["requests"]:
                    await _reset_prefix_cache_if_supported(engine)
                    prompt_list = req["input_ids"][0].tolist()
                    # Salt token 0 per repeat so Repeat 1 & 2 also start Req 0 genuinely cold
                    if rep > 0:
                        prompt_list = [int(prompt_list[0]) + rep] + prompt_list[1:]
                    tr = await run_one_vllm_request(engine, prompt_list, max_tokens=65)
                    ev = evaluate_multineedle_output(tr["text"], [req["target_fact"]])
                    req_rows.append(
                        {
                            "req_idx": int(req["req_idx"]),
                            "target_subsystem": req["target_fact"]["name"],
                            "fact_recall": ev["fact_recall"],
                            "ttft_ms": tr["ttft_ms"],
                            "itl_median_ms": tr["itl_median_ms"],
                            "e2e_ms": tr["e2e_ms"],
                        }
                    )
                sess_ms = round((time.perf_counter() - t_sess0) * 1000.0, 2)
                repeat_runs.append(
                    {
                        "repeat": rep,
                        "session_total_ms": sess_ms,
                        "req0_cold_ttft_ms": req_rows[0]["ttft_ms"],
                        "req1_5_tiered_ttft_med_ms": round(float(np.median([r["ttft_ms"] for r in req_rows[1:]])), 3),
                        "mean_fact_recall": round(float(np.mean([r["fact_recall"] for r in req_rows])), 4),
                        "requests": req_rows,
                    }
                )
        finally:
            exp3_vram = mon3.stop()

        stats_post_exp3 = _read_hub_stats(stats_path)
        exp3_summary = {
            "vram_peak_mib": exp3_vram,
            "session_total_ms": _stat_trials([r["session_total_ms"] for r in repeat_runs], digits=2),
            "req0_cold_ttft_ms": _stat_trials([r["req0_cold_ttft_ms"] for r in repeat_runs]),
            "req1_5_tiered_ttft_ms": _stat_trials([r["req1_5_tiered_ttft_med_ms"] for r in repeat_runs]),
            "mean_fact_recall": round(float(np.median([r["mean_fact_recall"] for r in repeat_runs])), 4),
            "blocks_loaded_ddr_delta": stats_post_exp3.get("blocks_loaded_ddr", 0) - stats_pre_exp3.get("blocks_loaded_ddr", 0),
            "blocks_loaded_ssd_delta": stats_post_exp3.get("blocks_loaded_ssd", 0) - stats_pre_exp3.get("blocks_loaded_ssd", 0),
        }
        print(
            f"[P2 Exp-3] session={exp3_summary['session_total_ms']['median']}ms, "
            f"req0_cold={exp3_summary['req0_cold_ttft_ms']['median']}ms -> "
            f"req1_5_tiered={exp3_summary['req1_5_tiered_ttft_ms']['median']}ms, "
            f"recall={exp3_summary['mean_fact_recall']}",
            flush=True,
        )
        return {
            "engine_info": init_info,
            "restore_records": restore_records,
            "exp3_tiered_prefix_cache": exp3_summary,
            "final_hub_stats": stats_post_exp3,
        }
    finally:
        if hasattr(engine, "shutdown"):
            engine.shutdown()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        _cleanup_ssd_dir(tdir)


async def run_pure_ssd_restore_mode(model_path: str) -> Dict[str, Any]:
    """Sub-run 2: Pure Tier-2 O_DIRECT SSD Restore (ddr_max_blocks=0, 8-layer pinned ring pipeline)."""
    tdir = SSD_BENCH_ROOT / "pure_ssd_restore"
    _cleanup_ssd_dir(tdir)
    stats_path = tdir / "stats.json"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    m1_refs = _load_m1_reference_tokens()

    engine, init_info = _build_engine_p2(
        model_path=model_path,
        max_model_len=33024,
        max_num_batched_tokens=33024,
        enable_prefix_caching=True,
        hub_id="p2_pure_ssd",
        ddr_max_blocks=0,
        ssd_max_blocks=1024,
        ssd_cache_dir=tdir,
        stats_out_path=stats_path,
        ssd_queue_depth=8,
        eviction_policy="ref_lru",
        async_clean_ssd=True,
        staging_ring_layers=8,
        max_batch_blocks=576,
    )

    try:
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await run_one_vllm_request(engine, warm64, max_tokens=4)
        await _reset_prefix_cache_if_supported(engine)

        restore_records: List[Dict[str, Any]] = []
        for seq_len in (8192, 32768):
            prompt_ids = build_exact_length_prompt(tokenizer, seq_len, enable_thinking=False)[0].tolist()
            await _reset_prefix_cache_if_supported(engine)

            mon = VRAMMonitor()
            mon.start()
            try:
                tr_cold = await run_one_vllm_request(engine, prompt_ids, max_tokens=33)
                ssd_trials: List[Dict[str, Any]] = []
                for _ in range(3):
                    ok_rst = await _reset_prefix_cache_if_supported(engine)
                    assert ok_rst, "reset_prefix_cache must succeed"
                    tr_hit = await run_one_vllm_request(engine, prompt_ids, max_tokens=33)
                    ssd_trials.append(tr_hit)
            finally:
                vram_pk = mon.stop()

            ref_33 = m1_refs[seq_len][:33] if seq_len in m1_refs else tr_cold["token_ids"][:33]
            cold_match = sum(1 for a, b in zip(ref_33, tr_cold["token_ids"][:33]) if a == b)
            ssd_match = sum(1 for a, b in zip(ref_33, ssd_trials[0]["token_ids"][:33]) if a == b)
            ttft_ssd_stat = _stat_trials([t["ttft_ms"] for t in ssd_trials])
            itl_ssd_stat = _stat_trials([t["itl_median_ms"] for t in ssd_trials])

            rec = {
                "tier": "ssd_o_direct",
                "seq_len": int(seq_len),
                "cold_ttft_ms": tr_cold["ttft_ms"],
                "cold_itl_med_ms": tr_cold["itl_median_ms"],
                "cold_exact_match": cold_match,
                "restore_ttft_ms": ttft_ssd_stat,
                "restore_itl_med_ms": itl_ssd_stat,
                "restore_exact_match": ssd_match,
                "speedup_vs_cold": round(tr_cold["ttft_ms"] / ttft_ssd_stat["median"], 2),
                "vram_peak_mib": vram_pk,
            }
            restore_records.append(rec)
            print(
                f"[P2 Pure-SSD] seq={seq_len}: cold={tr_cold['ttft_ms']:.1f}ms (match={cold_match}/33) -> "
                f"SSD_O_DIRECT_restore={ttft_ssd_stat['median']:.1f}ms ({rec['speedup_vs_cold']}x, match={ssd_match}/33)",
                flush=True,
            )

        return {
            "engine_info": init_info,
            "restore_records": restore_records,
            "final_hub_stats": _read_hub_stats(stats_path),
        }
    finally:
        if hasattr(engine, "shutdown"):
            engine.shutdown()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        _cleanup_ssd_dir(tdir)


def _build_distinct_24k_doc_request(
    tokenizer: Any,
    doc_idx: int,
    prefix_tokens: int = 24576,
    suffix_tokens: int = 512,
) -> Dict[str, Any]:
    """Build a unique 24K multi-needle archive + 512-token query asking one embedded fact."""
    tpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__SPLIT_USER__"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    chat_head, chat_tail = tpl.split("__SPLIT_USER__", 1)
    head_ids = list(tokenizer(chat_head, add_special_tokens=False)["input_ids"])
    doc_tag = list(tokenizer(f"[DOCUMENT_VOLUME_{doc_idx}] ", add_special_tokens=False)["input_ids"])

    facts = make_sample_facts(prefix_tokens + doc_idx * 17, sample_idx=100 + doc_idx)
    fact_toks = [list(tokenizer(f["snippet"], add_special_tokens=False)["input_ids"]) for f in facts]
    pad_unit = list(tokenizer(" ".join(_HAYSTACK_PARAGRAPHS) + " ", add_special_tokens=False)["input_ids"])
    prefix_budget = prefix_tokens - len(head_ids) - len(doc_tag)
    repeated_pad = pad_unit * ((prefix_budget // max(len(pad_unit), 1)) + 4)

    body_ids: List[int] = []
    pad_cur = 0
    total_fact_toks = sum(len(tl) for tl in fact_toks)
    filler_needed = prefix_budget - total_fact_toks
    prev_end = 0
    enriched_facts: List[Dict[str, Any]] = []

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
        abs_s = len(head_ids) + len(doc_tag) + len(body_ids)
        body_ids.extend(ft)
        abs_e = len(head_ids) + len(doc_tag) + len(body_ids)
        prev_end = len(body_ids)
        enriched_facts.append(
            {
                **f,
                "token_start": abs_s,
                "token_end": abs_e,
                "needle_block_ids": sorted(set(range(abs_s // 64, (abs_e - 1) // 64 + 1))),
            }
        )

    rem = prefix_budget - len(body_ids)
    if rem > 0:
        body_ids.extend(repeated_pad[pad_cur : pad_cur + rem])
    prefix_all = (head_ids + doc_tag + body_ids)[:prefix_tokens]
    assert len(prefix_all) == prefix_tokens

    target = enriched_facts[(doc_idx * 2) % len(enriched_facts)]
    q_head = (
        f"\n\n[DOC_{doc_idx}_QUERY] Based strictly on DOCUMENT_VOLUME_{doc_idx} above, "
        f"extract subsystem {target['name']}.\nNotes:\n"
    )
    q_tail = (
        f"\nReport ONLY the Code and Quota of subsystem {target['name']} using format: "
        f"{target['name']}: Code=KX-XXXX, Quota=YYYY\n"
    ) + chat_tail
    qh_ids = list(tokenizer(q_head, add_special_tokens=False)["input_ids"])
    qt_ids = list(tokenizer(q_tail, add_special_tokens=False)["input_ids"])
    priv_pad = list(
        tokenizer("Verification padding for independent document lookup query. " * 60, add_special_tokens=False)[
            "input_ids"
        ]
    )
    priv_need = suffix_tokens - len(qh_ids) - len(qt_ids)
    assert priv_need > 0
    suf_ids = qh_ids + priv_pad[:priv_need] + qt_ids
    assert len(suf_ids) == suffix_tokens
    return {
        "doc_idx": doc_idx,
        "target_fact": target,
        "prompt_ids": prefix_all + suf_ids,
    }


async def run_ddr_overflow_ssd_mode(model_path: str) -> Dict[str, Any]:
    """4 x 24K docs (13.5 GiB prefixes) overflowing 1.41 GiB DDR (160 blks) -> multi-GiB O_DIRECT SSD reads."""
    tdir = SSD_BENCH_ROOT / "ddr_overflow_ssd"
    _cleanup_ssd_dir(tdir)
    stats_path = tdir / "stats.json"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    engine, init_info = _build_engine_p2(
        model_path=model_path,
        max_model_len=25600,
        max_num_batched_tokens=4096,  # 64 blks/step <= ddr_max_blocks=160 -> every chunk enters DDR & triggers Clean-Evict
        enable_prefix_caching=True,
        hub_id="p2_overflow_ssd",
        ddr_max_blocks=160,           # 1.406 GiB Pinned DDR (< 1 single 24K doc = 384 blks = 3.375 GiB!)
        ssd_max_blocks=2048,          # 18.0 GiB Flat NVMe SSD
        ssd_cache_dir=tdir,
        stats_out_path=stats_path,
        ssd_queue_depth=8,
        eviction_policy="ref_lru",
        async_clean_ssd=True,
        staging_ring_layers=8,
        max_batch_blocks=512,
    )

    try:
        warm64 = build_exact_length_prompt(tokenizer, 64, enable_thinking=False)[0].tolist()
        await run_one_vllm_request(engine, warm64, max_tokens=4)
        await _reset_prefix_cache_if_supported(engine)

        docs = [_build_distinct_24k_doc_request(tokenizer, d_i) for d_i in range(4)]

        # Round 1: Cold Prefill + Clean-Evict across 4 distinct 24K+512 docs (13.78 GiB total -> overflows 1.41 GiB DDR)
        round1_rows: List[Dict[str, Any]] = []
        mon = VRAMMonitor()
        mon.start()
        try:
            for doc in docs:
                await _reset_prefix_cache_if_supported(engine)
                tr = await run_one_vllm_request(engine, doc["prompt_ids"], max_tokens=65)
                ev = evaluate_multineedle_output(tr["text"], [doc["target_fact"]])
                round1_rows.append(
                    {
                        "round": 1,
                        "doc_idx": doc["doc_idx"],
                        "ttft_ms": tr["ttft_ms"],
                        "itl_median_ms": tr["itl_median_ms"],
                        "fact_recall": ev["fact_recall"],
                    }
                )
            stats_after_r1 = _read_hub_stats(stats_path)

            # Rounds 2 & 3: Reset HBM prefix cache before every query -> forces multi-GiB O_DIRECT SSD cold reads
            reuse_rows: List[Dict[str, Any]] = []
            for rnd in (2, 3):
                for doc in docs:
                    await _reset_prefix_cache_if_supported(engine)
                    tr = await run_one_vllm_request(engine, doc["prompt_ids"], max_tokens=65)
                    ev = evaluate_multineedle_output(tr["text"], [doc["target_fact"]])
                    reuse_rows.append(
                        {
                            "round": rnd,
                            "doc_idx": doc["doc_idx"],
                            "ttft_ms": tr["ttft_ms"],
                            "itl_median_ms": tr["itl_median_ms"],
                            "fact_recall": ev["fact_recall"],
                        }
                    )
        finally:
            vram_pk = mon.stop()

        stats_end = _read_hub_stats(stats_path)
        cold_ttft_med = round(float(np.median([r["ttft_ms"] for r in round1_rows])), 3)
        hit_ttft_med = round(float(np.median([r["ttft_ms"] for r in reuse_rows])), 3)
        cold_recall = round(float(np.mean([r["fact_recall"] for r in round1_rows])), 4)
        hit_recall = round(float(np.mean([r["fact_recall"] for r in reuse_rows])), 4)
        ssd_read_gib = float(stats_end.get("ssd_store", {}).get("read_gib", 0.0))

        print(
            f"[P2 Overflow-SSD] Round1 cold_ttft={cold_ttft_med:.1f}ms (recall={cold_recall}) -> "
            f"Round2-3 hit_ttft={hit_ttft_med:.1f}ms ({cold_ttft_med / hit_ttft_med:.2f}x, recall={hit_recall}), "
            f"O_DIRECT_read={ssd_read_gib:.2f} GiB, clean_drops={stats_end.get('clean_evict_drops', 0)}",
            flush=True,
        )

        return {
            "engine_info": init_info,
            "vram_peak_mib": vram_pk,
            "num_docs": 4,
            "doc_prefix_tokens": 24576,
            "doc_suffix_tokens": 512,
            "ddr_capacity_gib": round(160 * 36 * 256 * 1024 / (1024 ** 3), 3),
            "total_prefix_gib": round(4 * 384 * 36 * 256 * 1024 / (1024 ** 3), 3),
            "round1_cold_ttft_med_ms": cold_ttft_med,
            "round2_3_hit_ttft_med_ms": hit_ttft_med,
            "hit_speedup_vs_cold": round(cold_ttft_med / hit_ttft_med, 2),
            "round1_cold_recall": cold_recall,
            "round2_3_hit_recall": hit_recall,
            "round1_rows": round1_rows,
            "reuse_rows": reuse_rows,
            "stats_after_round1": stats_after_r1,
            "final_hub_stats": stats_end,
        }
    finally:
        if hasattr(engine, "shutdown"):
            engine.shutdown()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        _cleanup_ssd_dir(tdir)


def evaluate_pass_gate_p2(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Programmatically verify all 10 Stage P2 Pass Gate criteria."""
    mb = payload.get("ssd_microbench", {}).get("configs", {})
    m0_ref = payload.get("ssd_microbench", {}).get("m0_reference", {})
    ddr_exp3 = payload.get("ddr_and_exp3", {})
    pure_ssd = payload.get("pure_ssd_restore", {})
    overflow = payload.get("ddr_overflow_ssd", {})

    serial_qd1 = mb["scattered_256k_qd1_uncoalesced"]
    coal_qd8 = mb["coalesced_extent_qd8"]
    m0_peak = float(m0_ref.get("m0_32blk_72m_o_direct_mib_s", 1785.89))

    ddr_8k = next(r for r in ddr_exp3["restore_records"] if int(r["seq_len"]) == 8192)
    ddr_32k = next(r for r in ddr_exp3["restore_records"] if int(r["seq_len"]) == 32768)
    ssd_32k = next(r for r in pure_ssd["restore_records"] if int(r["seq_len"]) == 32768)
    exp3 = ddr_exp3["exp3_tiered_prefix_cache"]

    ov_ssd_read_gib = float(overflow["final_hub_stats"].get("ssd_store", {}).get("read_gib", 0.0))
    ov_cold_ttft = float(overflow["round1_cold_ttft_med_ms"])
    ov_hit_ttft = float(overflow["round2_3_hit_ttft_med_ms"])

    checks = {
        "flat_ssd_high_qd_beats_serial_256k_1_5x": (
            float(coal_qd8["read_bw_mib_s_median"]) >= 1.5 * float(serial_qd1["read_bw_mib_s_median"])
        ),
        "flat_ssd_high_qd_beats_m0_serial_peak": (
            bool(coal_qd8["integrity_ok"]) and float(coal_qd8["read_bw_mib_s_median"]) > m0_peak
        ),
        "clean_evict_32k_ttft_under_11_5s": float(ddr_32k["cold_ttft_ms"]) < 11500.0,
        "ddr_restore_8k_match_33_33": int(ddr_8k["restore_exact_match"]) == 33,
        "ddr_restore_32k_match_33_33": int(ddr_32k["restore_exact_match"]) == 33,
        "ssd_odirect_restore_32k_match_33_33": int(ssd_32k["restore_exact_match"]) == 33,
        "ssd_odirect_32k_ttft_speedup_ge_2_2x": (
            float(ssd_32k["cold_ttft_ms"]) / float(ssd_32k["restore_ttft_ms"]["median"]) >= 2.2
        ),
        "exp3_tiered_restore_recall_100": float(exp3["mean_fact_recall"]) == 1.0,
        "overflow_triggered_multi_gib_ssd_odirect_read": ov_ssd_read_gib >= 8.0,
        "overflow_ssd_hit_ttft_speedup_ge_2x_and_recall_parity": (
            (ov_cold_ttft / ov_hit_ttft) >= 2.0
            and float(overflow["round2_3_hit_recall"]) >= float(overflow["round1_cold_recall"])
        ),
    }
    return {
        "pass_gate_p2": all(checks.values()),
        "checks": checks,
        "summary_metrics": {
            "serial_256k_qd1_mib_s": serial_qd1["read_bw_mib_s_median"],
            "coalesced_qd8_mib_s": coal_qd8["read_bw_mib_s_median"],
            "m0_32blk_o_direct_mib_s": m0_peak,
            "ddr_32k_cold_ttft_ms": ddr_32k["cold_ttft_ms"],
            "ddr_32k_restore_ttft_ms": ddr_32k["restore_ttft_ms"]["median"],
            "ssd_32k_restore_ttft_ms": ssd_32k["restore_ttft_ms"]["median"],
            "ssd_32k_speedup": ssd_32k["speedup_vs_cold"],
            "exp3_cold_ttft_ms": exp3["req0_cold_ttft_ms"]["median"],
            "exp3_tiered_ttft_ms": exp3["req1_5_tiered_ttft_ms"]["median"],
            "exp3_recall": exp3["mean_fact_recall"],
            "overflow_ssd_read_gib": ov_ssd_read_gib,
            "overflow_cold_ttft_ms": ov_cold_ttft,
            "overflow_hit_ttft_ms": ov_hit_ttft,
            "overflow_speedup": overflow["hit_speedup_vs_cold"],
            "overflow_hit_recall": overflow["round2_3_hit_recall"],
        },
    }


def write_p2_csv(payload: Dict[str, Any], csv_path: Path) -> None:
    fieldnames = [
        "section",
        "case",
        "seq_len",
        "cold_ttft_ms",
        "restore_ttft_med_ms",
        "speedup",
        "itl_med_ms",
        "bw_mib_s",
        "exact_match_or_recall",
        "ssd_read_gib",
        "notes",
    ]
    rows: List[Dict[str, Any]] = []
    for lbl, cfg in payload.get("ssd_microbench", {}).get("configs", {}).items():
        rows.append(
            {
                "section": "ssd_microbench",
                "case": lbl,
                "seq_len": cfg["queue_depth"],
                "cold_ttft_ms": "",
                "restore_ttft_med_ms": cfg["read_ms_median"],
                "speedup": "",
                "itl_med_ms": "",
                "bw_mib_s": cfg["read_bw_mib_s_median"],
                "exact_match_or_recall": cfg["integrity_ok"],
                "ssd_read_gib": "",
                "notes": f"syscalls={cfg['syscalls_per_144mib']}",
            }
        )
    for sec in ("ddr_and_exp3", "pure_ssd_restore"):
        for r in payload.get(sec, {}).get("restore_records", []):
            rows.append(
                {
                    "section": sec,
                    "case": r["tier"],
                    "seq_len": r["seq_len"],
                    "cold_ttft_ms": r["cold_ttft_ms"],
                    "restore_ttft_med_ms": r["restore_ttft_ms"]["median"],
                    "speedup": r["speedup_vs_cold"],
                    "itl_med_ms": r["restore_itl_med_ms"]["median"],
                    "bw_mib_s": "",
                    "exact_match_or_recall": f"{r['restore_exact_match']}/33",
                    "ssd_read_gib": payload[sec].get("final_hub_stats", {}).get("ssd_store", {}).get("read_gib", ""),
                    "notes": f"vram_pk={r['vram_peak_mib']}MiB",
                }
            )
    exp3 = payload.get("ddr_and_exp3", {}).get("exp3_tiered_prefix_cache")
    if exp3:
        rows.append(
            {
                "section": "exp3_tiered",
                "case": "16k_6req_3rep",
                "seq_len": 18432,
                "cold_ttft_ms": exp3["req0_cold_ttft_ms"]["median"],
                "restore_ttft_med_ms": exp3["req1_5_tiered_ttft_ms"]["median"],
                "speedup": round(exp3["req0_cold_ttft_ms"]["median"] / exp3["req1_5_tiered_ttft_ms"]["median"], 2),
                "itl_med_ms": "",
                "bw_mib_s": "",
                "exact_match_or_recall": exp3["mean_fact_recall"],
                "ssd_read_gib": "",
                "notes": f"session_med={exp3['session_total_ms']['median']}ms",
            }
        )
    ov = payload.get("ddr_overflow_ssd")
    if ov:
        rows.append(
            {
                "section": "ddr_overflow_ssd",
                "case": "4x24k_1.41G_ddr",
                "seq_len": 25088,
                "cold_ttft_ms": ov["round1_cold_ttft_med_ms"],
                "restore_ttft_med_ms": ov["round2_3_hit_ttft_med_ms"],
                "speedup": ov["hit_speedup_vs_cold"],
                "itl_med_ms": "",
                "bw_mib_s": ov["final_hub_stats"].get("ssd_store", {}).get("cumulative_read_bw_mib_s", ""),
                "exact_match_or_recall": ov["round2_3_hit_recall"],
                "ssd_read_gib": ov["final_hub_stats"].get("ssd_store", {}).get("read_gib", ""),
                "notes": f"clean_drops={ov['final_hub_stats'].get('clean_evict_drops', 0)}",
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Stage P2 FlatSSD + HygonTieredKVConnector.")
    parser.add_argument(
        "--mode",
        choices=("ssd_microbench", "ddr_and_exp3", "pure_ssd_restore", "ddr_overflow_ssd", "all"),
        default="all",
    )
    parser.add_argument("--model", default="/models/Qwen3-8B")
    parser.add_argument("--part-out", default="")
    parser.add_argument("--json-out", default="/workspace/results/p2_vllm_tiered_connector.json")
    parser.add_argument("--csv-out", default="/workspace/results/p2_vllm_tiered_connector.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "all":
        _assert_gpu_idle()
        tmp_dir = Path("/workspace/logs/p2_parts")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        merged: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_path": args.model,
            "dtype": "bfloat16",
            "seed": 42,
            "vllm_version": __import__("vllm").__version__,
        }
        modes = ["ssd_microbench", "ddr_and_exp3", "pure_ssd_restore", "ddr_overflow_ssd"]
        child_env = {
            **os.environ,
            "HYGON_VLLM_EXT_ENABLE": "1",
            "HYGON_AUTO_BLOCK_SIZE_64": "1",
            "HYGON_STRICT_BLOCK_SIZE_64": "1",
            "HYGON_CK_PREFILL_ENABLE": "1",
            "VLLM_USE_V1": "1",
        }
        for sub_mode in modes:
            part_file = tmp_dir / f"{sub_mode}.json"
            if part_file.exists() and not args.force:
                print(f"[P2 Bench] Reusing completed {part_file}", flush=True)
                merged[sub_mode] = json.loads(part_file.read_text(encoding="utf-8"))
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
            print(f"[P2 Bench] Launching isolated subprocess for mode={sub_mode}...", flush=True)
            proc = subprocess.run(cmd, env=child_env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Subprocess mode={sub_mode} exited with code {proc.returncode}")
            merged[sub_mode] = json.loads(part_file.read_text(encoding="utf-8"))

        gate = evaluate_pass_gate_p2(merged)
        merged["pass_gate"] = gate

        j_out = Path(args.json_out)
        c_out = Path(args.csv_out)
        j_out.parent.mkdir(parents=True, exist_ok=True)
        j_out.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_p2_csv(merged, c_out)
        print(f"[P2 Bench] Saved {j_out} & {c_out}", flush=True)
        print(f"[P2 GATE] pass_gate_p2={gate['pass_gate_p2']} | checks={gate['checks']}", flush=True)
        return 0 if gate["pass_gate_p2"] else 1

    import asyncio

    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ.setdefault("HYGON_AUTO_BLOCK_SIZE_64", "1")
    os.environ.setdefault("HYGON_STRICT_BLOCK_SIZE_64", "1")
    os.environ.setdefault("HYGON_CK_PREFILL_ENABLE", "1")
    os.environ["VLLM_USE_V1"] = "1"

    try:
        if args.mode == "ssd_microbench":
            res = run_ssd_microbench(repeats=10)
        elif args.mode == "ddr_and_exp3":
            res = asyncio.run(run_ddr_and_exp3_mode(args.model))
        elif args.mode == "pure_ssd_restore":
            res = asyncio.run(run_pure_ssd_restore_mode(args.model))
        else:
            res = asyncio.run(run_ddr_overflow_ssd_mode(args.model))
    finally:
        _cleanup_ssd_dir(SSD_BENCH_ROOT)

    if args.part_out:
        p = Path(args.part_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
