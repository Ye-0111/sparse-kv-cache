"""Unit & integration tests for Stage P3 SubBlockSummaryIndex and GlobalSingleLayerLRUPlanner."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tiered_kv.selector import score_quest_upper_bound
from tiered_kv.vllm_ext import clear_p3_planners, install_hygon_vllm_optimizations
from tiered_kv.vllm_ext.global_lru_planner import GlobalSingleLayerLRUPlanner
from tiered_kv.vllm_ext.hygon_ck_attn_backend import gather_paged_kv_to_hnd, run_ck_hnd_attention
from tiered_kv.vllm_ext.subblock_summary import SubBlockSummaryIndex


def _make_p3_test_dir(tag: str) -> Path:
    root = Path("/workspace/logs/p3_ssd_cache") / f"test_{tag}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else 1.0


def test_subblock_int8_summary_accuracy_and_memory_footprint() -> None:
    """Verify 32K 34-layer index footprint < 160 MiB, Spearman >= 0.99, and Top-64 >= 0.94."""
    mib_32k = SubBlockSummaryIndex.mib_for_blocks(512, num_sparse_layers=34, num_kv_heads=8, head_dim=128)
    assert 130.0 < mib_32k < 160.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    m_blocks = 128
    block_size = 64
    h_kv, h_q, head_dim = 8, 32, 128
    idx = SubBlockSummaryIndex(
        num_sparse_layers=2,
        max_virtual_blocks=m_blocks + 8,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        device=device,
    )
    assert idx.allocated_bytes == SubBlockSummaryIndex.bytes_for_blocks(
        m_blocks + 8, num_sparse_layers=2, num_kv_heads=h_kv, head_dim=head_dim
    )

    k_nhd = torch.randn((m_blocks * block_size, h_kv, head_dim), dtype=torch.bfloat16, device=device) * 0.4
    q = torch.randn((h_q, head_dim), dtype=torch.bfloat16, device=device)

    # Plant strong needle signals inside narrow 16-token sub-blocks in arbitrary physical blocks
    needle_blocks = [11, 29, 44, 67, 83, 102, 119]
    q_kv_dir = q.view(h_kv, h_q // h_kv, head_dim).mean(dim=1)
    for bi in needle_blocks:
        sub_offset = (bi * 16 + 7) % 4 * 16
        tok0 = bi * block_size + sub_offset
        k_nhd[tok0 : tok0 + 16] += q_kv_dir.unsqueeze(0) * 1.5

    v_blks = torch.arange(m_blocks, dtype=torch.long, device=device)
    idx.update_from_contiguous_nhd(0, v_blks, k_nhd)
    scores_int8 = idx.score_queries(0, q.unsqueeze(0), v_blks).squeeze(0).cpu().numpy()

    # Exact FP32 16-token Quest reference
    k_sub = k_nhd.view(m_blocks * 4, 16, h_kv, head_dim).float()
    k_min_fp32 = k_sub.amin(dim=1)
    k_max_fp32 = k_sub.amax(dim=1)
    sub_exact = score_quest_upper_bound(q, k_min_fp32, k_max_fp32, score_agg="max")
    exact_scores = sub_exact.view(m_blocks, 4).amax(dim=1).cpu().numpy()

    corr = _spearman_corr(scores_int8, exact_scores)
    top64_int8 = set(np.argsort(-scores_int8)[:64].tolist())
    top64_exact = set(np.argsort(-exact_scores)[:64].tolist())
    overlap64 = len(top64_int8 & top64_exact) / 64.0
    assert corr >= 0.99, f"Spearman={corr}"
    assert overlap64 >= 0.94, f"Top-64 overlap={overlap64}"

    # Top-16 must recall all planted 16-token needle blocks cleanly
    top16_int8 = set(np.argsort(-scores_int8)[:16].tolist())
    assert set(needle_blocks).issubset(top16_int8)

    # Batched selection must match per-query select_blocks_for_query bitwise across mixed short+long rows
    q_batch = torch.randn((6, h_q, head_dim), dtype=torch.bfloat16, device=device)
    v_blks_2d = torch.full((6, m_blocks), -1, dtype=torch.long, device=device)
    ns_list = [10, 64, 80, 96, 128, 32]  # includes <= k_budget=48 and > k_budget=48 rows
    for r, ns in enumerate(ns_list):
        perm = torch.randperm(m_blocks, device=device)[:ns]
        v_blks_2d[r, :ns] = perm
    sel_b, valid_b = idx.select_blocks_for_batch(
        0, q_batch, v_blks_2d, ns_list, k_budget=48, sink_blocks=2, recent_blocks=16
    )
    for r, ns in enumerate(ns_list):
        ref_r = idx.select_blocks_for_query(
            0, q_batch[r], v_blks_2d[r, :ns], num_sealed=ns, k_budget=48, sink_blocks=2, recent_blocks=16
        )
        got_r = sel_b[r, valid_b[r]]
        assert torch.equal(got_r, ref_r), f"Row {r} (ns={ns}) batched mismatch!"


def test_tail_query_warmup_lifts_step1_hit_rate() -> None:
    """Verify 64-token recency-weighted Prefill Tail Warm-Up lifts Step-1 HBM hit rate."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    num_blocks = 128
    block_size = 64
    h_kv, h_q, d = 8, 32, 128
    tdir = _make_p3_test_dir("warmup")
    try:
        seq_len = num_blocks * block_size
        k_req = torch.randn((seq_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.25
        v_req = torch.randn((seq_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.25

        # Semantic cluster keys planted at distant blocks; prompt tail queries attend to them
        target_blks = [10, 35, 62, 88, 99]
        anchor_dir = torch.randn((h_kv, d), dtype=torch.bfloat16, device=device)
        anchor_dir = anchor_dir / (anchor_dir.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
        for b in target_blks:
            t0 = b * block_size + 16
            k_req[t0 : t0 + 16] += anchor_dir.unsqueeze(0)

        q_req = torch.randn((seq_len, h_q, d), dtype=torch.bfloat16, device=device) * 0.25
        q_dir = anchor_dir.repeat_interleave(h_q // h_kv, dim=0)
        q_req[-64:] = q_dir.unsqueeze(0) + torch.randn((64, h_q, d), dtype=torch.bfloat16, device=device) * 0.05
        q_dec1 = q_dir.unsqueeze(0) + torch.randn((1, h_q, d), dtype=torch.bfloat16, device=device) * 0.03

        def _measure_step1_hit_rate(tail_warmup: int) -> float:
            planner = GlobalSingleLayerLRUPlanner(
                num_layers=3,
                dense_first_k=2,
                max_virtual_blocks=256,
                hot_pool_slots=96,
                block_size=block_size,
                num_kv_heads=h_kv,
                num_q_heads=h_q,
                head_dim=d,
                dtype=torch.bfloat16,
                device=device,
                k_budget=32,
                sink_blocks=2,
                recent_blocks=16,
                tail_warmup_tokens=tail_warmup,
                enable_lookahead_prefetch=False,
                ddr_max_slots=256,
                ssd_max_slots=0,
                ssd_cache_dir=tdir,
                slab_bytes=16 * 1024 * 1024,
            )
            hot_k = torch.zeros((96, h_kv, block_size, d), dtype=torch.bfloat16, device=device)
            hot_v = torch.zeros((96, h_kv, d, block_size), dtype=torch.bfloat16, device=device)
            planner.bind_hot_kv_cache((hot_k, hot_v))

            vblks_list = list(range(num_blocks + 1))
            if device.type == "cpu":
                # Quantize & test directly on index without ROCm kernel dependency when CPU-only
                vblks_t = torch.arange(num_blocks, dtype=torch.long, device=device)
                planner.summary_index.update_from_contiguous_nhd(0, vblks_t, k_req)
                if tail_warmup > 0:
                    warm = planner.summary_index.select_tail_warmup_blocks(
                        0, q_req[-tail_warmup:], vblks_t, num_sealed=num_blocks, k_budget=32
                    )
                    planner.allocate_hot_slots(0, warm)
                sel = planner.summary_index.select_blocks_for_query(
                    0, q_dec1[0], vblks_t, num_sealed=num_blocks, k_budget=32
                )
                hits = int((planner.v2p[0, sel] >= 0).sum().item())
                rate = hits / float(sel.numel())
            else:
                meta = SimpleNamespace(
                    hygon_p3_req_ids=["r0"],
                    hygon_p3_q_starts_np=np.array([0, seq_len], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([seq_len], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                    hygon_p3_block_table_np=np.array([vblks_list], dtype=np.int32),
                    hygon_p3_prompt_lens_np=np.array([seq_len], dtype=np.int32),
                )
                out_p = torch.zeros_like(q_req)
                planner.handle_layer_forward(
                    layer_idx=2,
                    query=q_req,
                    key=k_req,
                    value=v_req,
                    kv_cache=(hot_k, hot_v),
                    attn_metadata=meta,
                    output=out_p,
                    scale=d ** -0.5,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=None,
                    v_scale=None,
                )
                k1 = torch.randn((1, h_kv, d), dtype=torch.bfloat16, device=device)
                v1 = torch.randn((1, h_kv, d), dtype=torch.bfloat16, device=device)
                out1 = torch.zeros_like(q_dec1)
                meta1 = SimpleNamespace(
                    hygon_p3_req_ids=["r0"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([seq_len + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([seq_len], dtype=np.int32),
                    hygon_p3_block_table_np=np.array([vblks_list], dtype=np.int32),
                    hygon_p3_prompt_lens_np=np.array([seq_len], dtype=np.int32),
                )
                planner.handle_layer_forward(
                    layer_idx=2,
                    query=q_dec1,
                    key=k1,
                    value=v1,
                    kv_cache=(hot_k, hot_v),
                    attn_metadata=meta1,
                    output=out1,
                    scale=d ** -0.5,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=None,
                    v_scale=None,
                )
                rate = float(planner.get_stats()["step1_hbm_hit_rate"])
            planner.close()
            return rate

        hit_cold = _measure_step1_hit_rate(0)
        hit_warm = _measure_step1_hit_rate(64)
        assert hit_cold <= 0.30, f"Expected cold Step-1 hit rate <= 0.30, got {hit_cold}"
        assert hit_warm >= 0.80, f"Expected warmed Step-1 hit rate >= 0.80, got {hit_warm}"
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def test_global_single_layer_exact_lru_gen_release_2layer_pin_and_ssd_spill() -> None:
    """Verify cross-layer Exact-LRU, 2-layer hot pin immunity, O(1) gen release, and O_DIRECT SSD spill."""
    tdir = _make_p3_test_dir("lru_spill")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        planner = GlobalSingleLayerLRUPlanner(
            num_layers=6,
            dense_first_k=2,
            max_virtual_blocks=32,
            hot_pool_slots=6,
            block_size=64,
            num_kv_heads=8,
            num_q_heads=32,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
            k_budget=4,
            tail_warmup_tokens=0,
            enable_lookahead_prefetch=False,
            ddr_max_slots=6,
            ssd_max_slots=32,
            ssd_cache_dir=tdir,
            ssd_queue_depth=4,
            ssd_io_mode="o_direct",
            slab_bytes=2 * 1024 * 1024,
        )
        hot_k = torch.zeros((6, 8, 64, 128), dtype=torch.bfloat16, device=device)
        hot_v = torch.zeros((6, 8, 128, 64), dtype=torch.bfloat16, device=device)
        planner.bind_hot_kv_cache((hot_k, hot_v))

        # Test Exact-LRU & 2-layer pin immunity across layers 0..3
        # Epoch 10 protects `pin_epoch >= 10` (blocks on layer 0 + 1); unpinned layer 0 gets evicted first.
        planner.allocate_hot_slots(0, torch.tensor([0, 1], device=device), pin_epoch=8, min_keep_epoch=9)
        planner.allocate_hot_slots(1, torch.tensor([2, 3], device=device), pin_epoch=10, min_keep_epoch=10)
        # Fill remaining 2 free slots on layer 2 (hot tick)
        planner.allocate_hot_slots(2, torch.tensor([4, 5], device=device), pin_epoch=10, min_keep_epoch=10)
        assert planner.v2p[0, 0].item() >= 0 and planner.v2p[1, 2].item() >= 0

        # Allocate 2 more slots with `min_keep_epoch=10`: MUST evict `(0, 0)` and `(0, 1)` (pin=8 < 10)
        # while keeping `(1, 2..3)` and `(2, 4..5)` intact!
        planner.allocate_hot_slots(3, torch.tensor([6, 7], device=device), pin_epoch=10, min_keep_epoch=10)
        assert planner.v2p[0, 0].item() == -1 and planner.v2p[0, 1].item() == -1
        assert planner.v2p[1, 2].item() >= 0 and planner.v2p[2, 5].item() >= 0

        # Test O(1) Generation-Counter release for virtual blocks [2..5]
        planner.sync_request_vblks("reqA", [2, 3, 4, 5])
        assert int(planner.vblk_gen[2].item()) == 0
        released = planner.release_request("reqA")
        assert released == 4
        assert planner.v2p[1, 2].item() == -1 and planner.v2p[2, 5].item() == -1
        assert int(planner.vblk_gen[2].item()) == 1

        # Test Exclusive DDR (6 slots) -> O_DIRECT SSD spill for 10 unique blocks (1..10 at s_idx=0)
        torch.manual_seed(42)
        gt_kv = (
            torch.randint(-500, 500, (10, 2, planner.half_elems), dtype=torch.int16, device=device)
            .view(torch.bfloat16)
        )
        planner.sync_request_vblks("reqB", list(range(10, 20)))
        # Archive first 6 blocks to fill DDR (6/6), then 4 more to trigger exclusive DDR -> SSD spill
        planner.backing_store.archive_from_gpu(0, list(range(10, 16)), gt_kv[:6, 0], gt_kv[:6, 1])
        planner.backing_store.archive_from_gpu(0, list(range(16, 20)), gt_kv[6:, 0], gt_kv[6:, 1])
        b_stats = planner.backing_store.get_stats()
        assert b_stats["ssd_spills"] > 0 and b_stats["ssd_used_slots"] > 0

        # Fetch all 10 blocks (mix of SSD and DDR) back to GPU buffer and verify 0.0 bit-exactness
        dst_kv = torch.zeros_like(gt_kv)
        ddr_blks = [vb for vb in range(10, 20) if planner.backing_store.has_ddr_key(0, vb)]
        ssd_blks = [vb for vb in range(10, 20) if not planner.backing_store.has_ddr_key(0, vb)]
        assert len(ddr_blks) > 0 and len(ssd_blks) > 0
        planner.backing_store.fetch_to_contiguous_gpu(0, list(range(10, 20)), dst_kv)
        assert torch.equal(gt_kv.view(torch.int16), dst_kv.view(torch.int16))

        # Releasing reqB must reclaim ALL DDR and SSD slots in O(1)
        planner.release_request("reqB")
        b_after = planner.backing_store.get_stats()
        assert b_after["ddr_used_slots"] == 0
        assert b_after["ssd_used_slots"] == 0
        planner.close()
    finally:
        clear_p3_planners()
        shutil.rmtree(tdir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_sparse_paged_decode_adaptive_fallback_and_lookahead_zero_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0.0 bitwise parity for adaptive fallback vs dense PagedAttn and lookahead vs sync sparse."""
    from vllm.attention.utils.fa_utils import reshape_and_cache_cuda
    import flash_attn_2_cuda as _fa2_cuda

    install_hygon_vllm_optimizations()
    # Ensure isolation when HYGON_P3_SPARSE_ENABLE=0
    monkeypatch.setenv("HYGON_P3_SPARSE_ENABLE", "0")
    from tiered_kv.vllm_ext.global_lru_planner import parse_p3_env_config
    assert parse_p3_env_config()["enabled"] is False

    device = torch.device("cuda")
    torch.manual_seed(42)
    h_kv, h_q, block_size, d = 8, 32, 64, 128
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    tdir = _make_p3_test_dir("decode_parity")
    try:
        # Part A: Adaptive Fallback (505 prompt tokens = 7 sealed + 57 tail <= k_budget=16) vs Dense Reference
        p_len = 505
        n_total_blks = (p_len + 10 + block_size - 1) // block_size
        n_sparse = 4
        q_pref = torch.randn((n_sparse, p_len, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
        k_pref = torch.randn((n_sparse, p_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        v_pref = torch.randn((n_sparse, p_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2

        dec_steps = 8  # crosses 505 -> 512 seal -> 513 next tail boundary!
        q_decs = torch.randn((dec_steps, n_sparse, 1, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
        k_decs = torch.randn((dec_steps, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        v_decs = torch.randn((dec_steps, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2

        # Dense ground truth across 4 sparse layers
        dense_k = torch.zeros((n_sparse, n_total_blks, h_kv, block_size, d), dtype=torch.bfloat16, device=device)
        dense_v = torch.zeros((n_sparse, n_total_blks, h_kv, d, block_size), dtype=torch.bfloat16, device=device)
        ref_out_pref = []
        bt_dense = torch.arange(n_total_blks, dtype=torch.int32, device=device)
        for s_idx in range(n_sparse):
            reshape_and_cache_cuda(
                k_pref[s_idx], v_pref[s_idx], dense_k[s_idx], dense_v[s_idx],
                torch.arange(p_len, dtype=torch.int64, device=device), "auto", dummy_scale, dummy_scale,
            )
            k_hnd, v_hnd = gather_paged_kv_to_hnd(dense_k[s_idx], dense_v[s_idx], bt_dense, p_len, h_q // h_kv)
            ref_out_pref.append(run_ck_hnd_attention(q_pref[s_idx], k_hnd, v_hnd, scale))

        ref_out_decs = []
        for t in range(dec_steps):
            step_outs = []
            cur_s = p_len + t + 1
            s_t = torch.tensor([cur_s], dtype=torch.int32, device=device)
            sm = torch.tensor([p_len + t], dtype=torch.int64, device=device)
            for s_idx in range(n_sparse):
                reshape_and_cache_cuda(
                    k_decs[t, s_idx], v_decs[t, s_idx], dense_k[s_idx], dense_v[s_idx],
                    sm, "auto", dummy_scale, dummy_scale,
                )
                out_d = torch.zeros((1, h_q, d), dtype=torch.bfloat16, device=device)
                _fa2_cuda.paged_attention(
                    out_d, q_decs[t, s_idx].unsqueeze(1), dense_k[s_idx], dense_v[s_idx],
                    scale, bt_dense.unsqueeze(0), s_t, None, "auto", dummy_scale, dummy_scale, cur_s,
                )
                step_outs.append(out_d)
            ref_out_decs.append(step_outs)

        # Planner with k_budget=16 (> 8 blocks -> exact adaptive fallback) + SSD spill
        p_fb = GlobalSingleLayerLRUPlanner(
            num_layers=2 + n_sparse,
            dense_first_k=2,
            max_virtual_blocks=64,
            hot_pool_slots=64,
            block_size=block_size,
            num_kv_heads=h_kv,
            num_q_heads=h_q,
            head_dim=d,
            dtype=torch.bfloat16,
            device=device,
            k_budget=16,
            tail_warmup_tokens=0,
            enable_lookahead_prefetch=False,
            ddr_max_slots=32,
            ssd_max_slots=128,
            ssd_cache_dir=tdir / "fb",
            slab_bytes=16 * 1024 * 1024,
        )
        hk_fb = torch.zeros((64, h_kv, block_size, d), dtype=torch.bfloat16, device=device)
        hv_fb = torch.zeros((64, h_kv, d, block_size), dtype=torch.bfloat16, device=device)
        p_fb.bind_hot_kv_cache((hk_fb, hv_fb))
        vblks_fb = [5, 1, 9, 3, 12, 2, 14, 7, 15, 19]

        meta_p = SimpleNamespace(
            hygon_p3_req_ids=["r0"],
            hygon_p3_q_starts_np=np.array([0, p_len], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([p_len], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=np.array([vblks_fb], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([p_len], dtype=np.int32),
        )
        for s_idx in range(n_sparse):
            out_p = torch.zeros_like(q_pref[s_idx])
            p_fb.handle_layer_forward(
                layer_idx=2 + s_idx, query=q_pref[s_idx], key=k_pref[s_idx], value=v_pref[s_idx],
                kv_cache=(hk_fb, hv_fb), attn_metadata=meta_p, output=out_p,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            assert torch.equal(out_p, ref_out_pref[s_idx])

        for t in range(dec_steps):
            cur_s = p_len + t + 1
            meta_t = SimpleNamespace(
                hygon_p3_req_ids=["r0"],
                hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([cur_s], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([cur_s - 1], dtype=np.int32),
                hygon_p3_block_table_np=np.array([vblks_fb], dtype=np.int32),
                hygon_p3_prompt_lens_np=np.array([p_len], dtype=np.int32),
            )
            for s_idx in range(n_sparse):
                out_d = torch.zeros_like(q_decs[t, s_idx])
                p_fb.handle_layer_forward(
                    layer_idx=2 + s_idx, query=q_decs[t, s_idx], key=k_decs[t, s_idx], value=v_decs[t, s_idx],
                    kv_cache=(hk_fb, hv_fb), attn_metadata=meta_t, output=out_d,
                    scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
                )
                diff = float((out_d.float() - ref_out_decs[t][s_idx].float()).abs().max().item())
                assert diff == 0.0, f"Fallback step={t} layer={s_idx} diff={diff}"
        p_fb.close()

        # Part B: 1-Layer Hybrid Lookahead vs Synchronous Sparse (k_budget=10 < 32 blocks) -> 0.0 exact match
        s_len_b = 32 * block_size
        q_pb = torch.randn((n_sparse, s_len_b, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
        k_pb = torch.randn((n_sparse, s_len_b, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        v_pb = torch.randn((n_sparse, s_len_b, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        q_db = torch.randn((4, n_sparse, 1, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
        k_db = torch.randn((4, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        v_db = torch.randn((4, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        vblks_b = list(range(34))

        def _run_sparse_seq(lookahead: bool, sub: str) -> tuple[list[torch.Tensor], dict]:
            pl = GlobalSingleLayerLRUPlanner(
                num_layers=2 + n_sparse,
                dense_first_k=2,
                max_virtual_blocks=64,
                hot_pool_slots=96,
                block_size=block_size,
                num_kv_heads=h_kv,
                num_q_heads=h_q,
                head_dim=d,
                dtype=torch.bfloat16,
                device=device,
                k_budget=10,
                sink_blocks=2,
                recent_blocks=4,
                tail_warmup_tokens=0,
                enable_lookahead_prefetch=lookahead,
                ddr_max_slots=256,
                ssd_max_slots=0,
                ssd_cache_dir=tdir / sub,
                slab_bytes=16 * 1024 * 1024,
            )
            hk = torch.zeros((96, h_kv, block_size, d), dtype=torch.bfloat16, device=device)
            hv = torch.zeros((96, h_kv, d, block_size), dtype=torch.bfloat16, device=device)
            pl.bind_hot_kv_cache((hk, hv))

            mp = SimpleNamespace(
                hygon_p3_req_ids=["rb"],
                hygon_p3_q_starts_np=np.array([0, s_len_b], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([s_len_b], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=np.array([vblks_b], dtype=np.int32),
                hygon_p3_prompt_lens_np=np.array([s_len_b], dtype=np.int32),
            )
            for s_idx in range(n_sparse):
                op = torch.zeros_like(q_pb[s_idx])
                pl.handle_layer_forward(
                    layer_idx=2 + s_idx, query=q_pb[s_idx], key=k_pb[s_idx], value=v_pb[s_idx],
                    kv_cache=(hk, hv), attn_metadata=mp, output=op,
                    scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
                )

            outs = []
            for t in range(4):
                mt = SimpleNamespace(
                    hygon_p3_req_ids=["rb"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([s_len_b + t + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([s_len_b + t], dtype=np.int32),
                    hygon_p3_block_table_np=np.array([vblks_b], dtype=np.int32),
                    hygon_p3_prompt_lens_np=np.array([s_len_b], dtype=np.int32),
                )
                for s_idx in range(n_sparse):
                    od = torch.zeros_like(q_db[t, s_idx])
                    pl.handle_layer_forward(
                        layer_idx=2 + s_idx, query=q_db[t, s_idx], key=k_db[t, s_idx], value=v_db[t, s_idx],
                        kv_cache=(hk, hv), attn_metadata=mt, output=od,
                        scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
                    )
                    outs.append(od.clone())
            st = pl.get_stats()
            pl.close()
            return outs, st

        outs_sync, _ = _run_sparse_seq(False, "sync")
        outs_la, st_la = _run_sparse_seq(True, "la")
        assert st_la["lookahead_prefetched_blocks"] > 0
        for a, b in zip(outs_sync, outs_la):
            assert float((a.float() - b.float()).abs().max().item()) == 0.0
    finally:
        clear_p3_planners()
        shutil.rmtree(tdir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_multi_request_batched_sparse_decode_contiguous_block_table_parity() -> None:
    """Verify B=3 batched sparse decode matches per-request B=1 decode with 0.0 diff across all rows."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    h_kv, h_q, block_size, d = 8, 32, 64, 128
    n_sparse = 3
    k_budget = 10
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    prompt_lens = [20 * block_size + 17, 32 * block_size + 5, 14 * block_size + 63]
    vblks_per_req = [
        list(range(1, 23)),     # 22 blocks
        list(range(30, 64)),    # 34 blocks
        list(range(70, 86)),    # 16 blocks (crosses 64-tok seal on decode step 1)
    ]
    max_bt = max(len(v) for v in vblks_per_req)
    dec_steps = 4

    q_prefs = [
        torch.randn((n_sparse, plen, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
        for plen in prompt_lens
    ]
    k_prefs = [
        torch.randn((n_sparse, plen, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        for plen in prompt_lens
    ]
    v_prefs = [
        torch.randn((n_sparse, plen, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
        for plen in prompt_lens
    ]
    q_decs = torch.randn((dec_steps, 3, n_sparse, 1, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
    k_decs = torch.randn((dec_steps, 3, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_decs = torch.randn((dec_steps, 3, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2

    def _make_planner(sub: Path) -> tuple[GlobalSingleLayerLRUPlanner, torch.Tensor, torch.Tensor]:
        pl = GlobalSingleLayerLRUPlanner(
            num_layers=2 + n_sparse,
            dense_first_k=2,
            max_virtual_blocks=128,
            hot_pool_slots=512,
            block_size=block_size,
            num_kv_heads=h_kv,
            num_q_heads=h_q,
            head_dim=d,
            dtype=torch.bfloat16,
            device=device,
            k_budget=k_budget,
            sink_blocks=2,
            recent_blocks=4,
            tail_warmup_tokens=0,
            enable_lookahead_prefetch=True,
            ddr_max_slots=1024,
            ssd_max_slots=0,
            ssd_cache_dir=sub,
            slab_bytes=16 * 1024 * 1024,
        )
        hk = torch.zeros((512, h_kv, block_size, d), dtype=torch.bfloat16, device=device)
        hv = torch.zeros((512, h_kv, d, block_size), dtype=torch.bfloat16, device=device)
        pl.bind_hot_kv_cache((hk, hv))
        return pl, hk, hv

    def _pad_bt(rows: list[list[int]]) -> np.ndarray:
        arr = np.zeros((len(rows), max_bt), dtype=np.int32)
        for i, r in enumerate(rows):
            arr[i, : len(r)] = r
        return arr

    tdir = _make_p3_test_dir("batched_parity")
    ref_planners: list[tuple[GlobalSingleLayerLRUPlanner, torch.Tensor, torch.Tensor]] = []
    batch_planner: GlobalSingleLayerLRUPlanner | None = None
    try:
        # Reference: 3 independent B=1 planners
        ref_outs: list[list[list[torch.Tensor]]] = [[[] for _ in range(n_sparse)] for _ in range(3)]
        for r_idx, plen in enumerate(prompt_lens):
            pl, hk, hv = _make_planner(tdir / f"ref_{r_idx}")
            ref_planners.append((pl, hk, hv))
            mp = SimpleNamespace(
                hygon_p3_req_ids=[f"r{r_idx}"],
                hygon_p3_q_starts_np=np.array([0, plen], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([plen], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=_pad_bt([vblks_per_req[r_idx]]),
                hygon_p3_prompt_lens_np=np.array([plen], dtype=np.int32),
            )
            for s_idx in range(n_sparse):
                op = torch.zeros_like(q_prefs[r_idx][s_idx])
                pl.handle_layer_forward(
                    layer_idx=2 + s_idx,
                    query=q_prefs[r_idx][s_idx],
                    key=k_prefs[r_idx][s_idx],
                    value=v_prefs[r_idx][s_idx],
                    kv_cache=(hk, hv),
                    attn_metadata=mp,
                    output=op,
                    scale=scale,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=dummy_scale,
                    v_scale=dummy_scale,
                )
            for t in range(dec_steps):
                mt = SimpleNamespace(
                    hygon_p3_req_ids=[f"r{r_idx}"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([plen + t + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([plen + t], dtype=np.int32),
                    hygon_p3_block_table_np=_pad_bt([vblks_per_req[r_idx]]),
                    hygon_p3_prompt_lens_np=np.array([plen], dtype=np.int32),
                )
                for s_idx in range(n_sparse):
                    od = torch.zeros_like(q_decs[t, r_idx, s_idx])
                    pl.handle_layer_forward(
                        layer_idx=2 + s_idx,
                        query=q_decs[t, r_idx, s_idx],
                        key=k_decs[t, r_idx, s_idx],
                        value=v_decs[t, r_idx, s_idx],
                        kv_cache=(hk, hv),
                        attn_metadata=mt,
                        output=od,
                        scale=scale,
                        alibi_slopes=None,
                        kv_cache_dtype="auto",
                        k_scale=dummy_scale,
                        v_scale=dummy_scale,
                    )
                    ref_outs[r_idx][s_idx].append(od.clone())

        # Batched B=3 planner (k_budget=10 -> max_cols=11 != _bt_cols=12)
        batch_planner, b_hk, b_hv = _make_planner(tdir / "batch")
        for r_idx, plen in enumerate(prompt_lens):
            mp = SimpleNamespace(
                hygon_p3_req_ids=[f"r{r_idx}"],
                hygon_p3_q_starts_np=np.array([0, plen], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([plen], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=_pad_bt([vblks_per_req[r_idx]]),
                hygon_p3_prompt_lens_np=np.array([plen], dtype=np.int32),
            )
            for s_idx in range(n_sparse):
                op = torch.zeros_like(q_prefs[r_idx][s_idx])
                batch_planner.handle_layer_forward(
                    layer_idx=2 + s_idx,
                    query=q_prefs[r_idx][s_idx],
                    key=k_prefs[r_idx][s_idx],
                    value=v_prefs[r_idx][s_idx],
                    kv_cache=(b_hk, b_hv),
                    attn_metadata=mp,
                    output=op,
                    scale=scale,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=dummy_scale,
                    v_scale=dummy_scale,
                )

        bt_batch_np = _pad_bt(vblks_per_req)
        req_id_list = [f"r{r}" for r in range(3)]
        for t in range(dec_steps):
            mb = SimpleNamespace(
                hygon_p3_req_ids=req_id_list,
                hygon_p3_q_starts_np=np.array([0, 1, 2, 3], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([p + t + 1 for p in prompt_lens], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([p + t for p in prompt_lens], dtype=np.int32),
                hygon_p3_block_table_np=bt_batch_np,
                hygon_p3_prompt_lens_np=np.array(prompt_lens, dtype=np.int32),
            )
            for s_idx in range(n_sparse):
                qb = q_decs[t, :, s_idx, 0].contiguous()
                kb = k_decs[t, :, s_idx, 0].contiguous()
                vb = v_decs[t, :, s_idx, 0].contiguous()
                ob = torch.zeros_like(qb)
                batch_planner.handle_layer_forward(
                    layer_idx=2 + s_idx,
                    query=qb,
                    key=kb,
                    value=vb,
                    kv_cache=(b_hk, b_hv),
                    attn_metadata=mb,
                    output=ob,
                    scale=scale,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=dummy_scale,
                    v_scale=dummy_scale,
                )
                for r_idx in range(3):
                    diff = float((ob[r_idx : r_idx + 1].float() - ref_outs[r_idx][s_idx][t].float()).abs().max().item())
                    assert diff == 0.0, f"Batched decode mismatch step={t} layer={s_idx} req={r_idx} diff={diff}"

        for r_idx in range(3):
            batch_planner.release_request(f"r{r_idx}")
        st_b = batch_planner.get_stats()
        assert st_b["hot_pool_tail_slots"] == 0
        assert st_b["backing_store"]["ddr_used_slots"] == 0
    finally:
        for pl, _, _ in ref_planners:
            pl.close()
        if batch_planner is not None:
            batch_planner.close()
        clear_p3_planners()
        shutil.rmtree(tdir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_lookahead_speculative_topk_prefetch_and_misprediction_safety() -> None:
    """Verify same-layer Top-K DDR prefetching, false-positive cleanup, and 0.0 bitwise parity."""
    install_hygon_vllm_optimizations()
    device = torch.device("cuda")
    torch.manual_seed(123)
    h_kv, h_q, block_size, d = 8, 32, 64, 128
    n_sparse = 4
    k_budget = 8
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    s_len = 32 * block_size
    q_pref = torch.randn((n_sparse, s_len, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
    k_pref = torch.randn((n_sparse, s_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_pref = torch.randn((n_sparse, s_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2

    # Step 0: q0, Step 1: q0 (hits prior dynamic Top-K), Step 2: -q0 (forces mispredictions)
    q0 = torch.randn((n_sparse, 1, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
    q_decs = torch.stack([q0, q0.clone(), -q0.clone()], dim=0)
    k_decs = torch.randn((3, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_decs = torch.randn((3, n_sparse, 1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.2
    vblks = list(range(34))

    tdir = _make_p3_test_dir("spec_la")
    try:
        def _run_seq(lookahead: bool, sub: str) -> tuple[list[torch.Tensor], dict, dict]:
            pl = GlobalSingleLayerLRUPlanner(
                num_layers=2 + n_sparse,
                dense_first_k=2,
                max_virtual_blocks=64,
                hot_pool_slots=24,  # 4 tails + 20 non-tail < 4 * 8 -> cross-layer DDR eviction
                block_size=block_size,
                num_kv_heads=h_kv,
                num_q_heads=h_q,
                head_dim=d,
                dtype=torch.bfloat16,
                device=device,
                k_budget=k_budget,
                sink_blocks=1,
                recent_blocks=1,
                tail_warmup_tokens=0,
                enable_lookahead_prefetch=lookahead,
                ddr_max_slots=256,
                ssd_max_slots=0,
                ssd_cache_dir=tdir / sub,
                slab_bytes=16 * 1024 * 1024,
            )
            hk = torch.zeros((24, h_kv, block_size, d), dtype=torch.bfloat16, device=device)
            hv = torch.zeros((24, h_kv, d, block_size), dtype=torch.bfloat16, device=device)
            pl.bind_hot_kv_cache((hk, hv))

            mp = SimpleNamespace(
                hygon_p3_req_ids=["r_la"],
                hygon_p3_q_starts_np=np.array([0, s_len], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([s_len], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=np.array([vblks], dtype=np.int32),
                hygon_p3_prompt_lens_np=np.array([s_len], dtype=np.int32),
            )
            for s_idx in range(n_sparse):
                op = torch.zeros_like(q_pref[s_idx])
                pl.handle_layer_forward(
                    layer_idx=2 + s_idx,
                    query=q_pref[s_idx],
                    key=k_pref[s_idx],
                    value=v_pref[s_idx],
                    kv_cache=(hk, hv),
                    attn_metadata=mp,
                    output=op,
                    scale=scale,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=dummy_scale,
                    v_scale=dummy_scale,
                )

            outs = []
            st_after_step1: dict = {}
            for t in range(3):
                mt = SimpleNamespace(
                    hygon_p3_req_ids=["r_la"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([s_len + t + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([s_len + t], dtype=np.int32),
                    hygon_p3_block_table_np=np.array([vblks], dtype=np.int32),
                    hygon_p3_prompt_lens_np=np.array([s_len], dtype=np.int32),
                )
                for s_idx in range(n_sparse):
                    od = torch.zeros_like(q_decs[t, s_idx])
                    pl.handle_layer_forward(
                        layer_idx=2 + s_idx,
                        query=q_decs[t, s_idx],
                        key=k_decs[t, s_idx],
                        value=v_decs[t, s_idx],
                        kv_cache=(hk, hv),
                        attn_metadata=mt,
                        output=od,
                        scale=scale,
                        alibi_slopes=None,
                        kv_cache_dtype="auto",
                        k_scale=dummy_scale,
                        v_scale=dummy_scale,
                    )
                    outs.append(od.clone())
                if t == 1:
                    st_after_step1 = pl.get_stats()

            pl.release_request("r_la")
            st_end = pl.get_stats()
            pl.close()
            return outs, st_after_step1, st_end

        outs_sync, _, _ = _run_seq(False, "sync")
        outs_la, st_s1, st_end = _run_seq(True, "la")
        # Step 0 has <= 6 mandatory blocks; Step 1 additionally hits dynamic middle Top-K blocks
        assert st_s1["lookahead_hit_blocks"] > 12, f"Expected dynamic Top-K hits, got {st_s1}"
        assert st_end["lookahead_false_positives"] > 0, f"Expected misprediction cleanup, got {st_end}"
        assert st_end["hot_pool_tail_slots"] == 0
        assert st_end["backing_store"]["ddr_used_slots"] == 0
        for a, b in zip(outs_sync, outs_la):
            assert float((a.float() - b.float()).abs().max().item()) == 0.0
    finally:
        clear_p3_planners()
        shutil.rmtree(tdir, ignore_errors=True)
