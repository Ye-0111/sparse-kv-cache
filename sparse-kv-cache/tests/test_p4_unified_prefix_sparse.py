"""Unit & integration tests for Stage P4 Unified Prefix-Sparse Engine."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tiered_kv.vllm_ext import (
    clear_p4_planners,
    install_hygon_vllm_optimizations,
)
from tiered_kv.vllm_ext.hygon_ck_attn_backend import gather_paged_kv_to_hnd, run_ck_hnd_attention
from tiered_kv.vllm_ext.p4_unified_sparse_connector import (
    HygonUnifiedConnectorMetadata,
    HygonUnifiedSparseKVConnector,
    UnifiedPrefixSparsePlanner,
    UnifiedTieredSparseHub,
    clear_unified_hubs,
    parse_p4_env_config,
)


def _make_p4_test_dir(tag: str) -> Path:
    root = Path("/workspace/logs/p4_ssd_cache") / f"test_{tag}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _make_fake_p4_vllm_config(
    *,
    hub_id: str,
    num_layers: int,
    dense_first_k: int,
    block_size: int,
    ddr_max_slots: int,
    ssd_max_slots: int,
    ssd_cache_dir: Path,
    eviction_policy: str = "ref_lru",
    async_clean_ssd: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            get_num_layers=lambda pc: num_layers,
            get_num_kv_heads=lambda pc: 8,
            get_head_size=lambda: 128,
        ),
        cache_config=SimpleNamespace(block_size=block_size),
        parallel_config=SimpleNamespace(),
        kv_transfer_config=SimpleNamespace(
            kv_connector="HygonUnifiedSparseKVConnector",
            kv_role="kv_both",
            engine_id=hub_id,
            kv_connector_extra_config={
                "hub_id": hub_id,
                "dense_first_k": dense_first_k,
                "ddr_max_slots": ddr_max_slots,
                "ssd_max_slots": ssd_max_slots,
                "ssd_cache_dir": str(ssd_cache_dir),
                "ssd_queue_depth": 4,
                "ssd_io_mode": "o_direct",
                "eviction_policy": eviction_policy,
                "async_clean_ssd": async_clean_ssd,
                "slab_bytes": 16 * 1024 * 1024,
                "max_batch_blocks": 32,
                "cleanup_ssd_on_close": True,
            },
        ),
    )


def _make_mock_request(req_id: str, token_ids: list[int], num_computed: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        prompt_token_ids=token_ids,
        all_token_ids=list(token_ids),
        num_computed_tokens=num_computed,
    )


def _make_mock_blocks(blk_ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(get_block_ids=lambda: (list(blk_ids),))


def test_p4_isolation_and_connector_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HYGON_P4_UNIFIED_ENABLE=0 isolation and KVConnectorFactory lazy registration."""
    monkeypatch.delenv("HYGON_P4_UNIFIED_ENABLE", raising=False)
    assert parse_p4_env_config()["enabled"] is False
    monkeypatch.setenv("HYGON_P4_UNIFIED_ENABLE", "1")
    assert parse_p4_env_config()["enabled"] is True
    monkeypatch.setenv("HYGON_P4_UNIFIED_ENABLE", "0")

    install_hygon_vllm_optimizations()
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    assert "HygonUnifiedSparseKVConnector" in KVConnectorFactory._registry
    assert "HygonTieredKVConnector" in KVConnectorFactory._registry


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_p4_unified_hub_ref_lru_clean_evict_and_summary_restore() -> None:
    """Verify 36L-style Ref-LRU Clean-Evict, summary archiving, and 0.0 bit-exact DDR+SSD restore."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

    device = torch.device("cuda")
    torch.manual_seed(42)
    num_layers, dense_k, hkv, hq, bs, d = 6, 2, 8, 32, 64, 128
    n_sparse = num_layers - dense_k

    # Case 1: DDR holds 6 full 6-layer blocks (36 slices) -> overflow triggers Clean-Evict to O_DIRECT SSD
    tdir1 = _make_p4_test_dir("hub_case1")
    try:
        cfg = _make_fake_p4_vllm_config(
            hub_id="p4_unit_case1",
            num_layers=num_layers,
            dense_first_k=dense_k,
            block_size=bs,
            ddr_max_slots=6 * num_layers,
            ssd_max_slots=32 * num_layers,
            ssd_cache_dir=tdir1,
            eviction_policy="ref_lru",
            async_clean_ssd=True,
        )
        sched_conn = HygonUnifiedSparseKVConnector(cfg, KVConnectorRole.SCHEDULER)
        work_conn = HygonUnifiedSparseKVConnector(cfg, KVConnectorRole.WORKER)
        assert sched_conn.hub is work_conn.hub

        planner = UnifiedPrefixSparsePlanner(
            hub=work_conn.hub,
            num_layers=num_layers,
            dense_first_k=dense_k,
            max_virtual_blocks=32,
            hot_pool_slots=32,
            block_size=bs,
            num_kv_heads=hkv,
            num_q_heads=hq,
            head_dim=d,
            dtype=torch.bfloat16,
            device=device,
            k_budget=8,
            tail_warmup_tokens=0,
            enable_lookahead_prefetch=False,
        )
        hot_k = torch.zeros((32, hkv, bs, d), dtype=torch.bfloat16, device=device)
        hot_v = torch.zeros((32, hkv, d, bs), dtype=torch.bfloat16, device=device)
        planner.bind_hot_kv_cache((hot_k, hot_v))

        layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
        kv_caches = {}
        for l_i, name in enumerate(layer_names):
            if l_i < dense_k:
                kv_caches[name] = (
                    torch.zeros((32, hkv, bs, d), dtype=torch.bfloat16, device=device),
                    torch.zeros((32, hkv, d, bs), dtype=torch.bfloat16, device=device),
                )
            else:
                kv_caches[name] = (hot_k, hot_v)
        work_conn.register_kv_caches(kv_caches)

        gt_k = [torch.randn((8, hkv, bs, d), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        gt_v = [torch.randn((8, hkv, d, bs), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        for l_i in range(dense_k):
            kv_caches[layer_names[l_i]][0][:8].copy_(gt_k[l_i])
            kv_caches[layer_names[l_i]][1][:8].copy_(gt_v[l_i])

        toks = list(range(1000, 1000 + 8 * bs + 1))

        def _archive_sparse_chunk(v_list: list[int], hashes: list[str], start_pos: int) -> None:
            vb_t = torch.tensor(v_list, dtype=torch.long, device=device)
            cnt = len(v_list)
            for s_i in range(n_sparse):
                k_chunk = gt_k[dense_k + s_i][start_pos : start_pos + cnt]
                v_chunk = gt_v[dense_k + s_i][start_pos : start_pos + cnt]
                planner.summary_index.update_from_paged_4d(s_i, vb_t, k_chunk)
                planner._save_summary_layer_to_hub(s_i, vb_t, hashes)
                work_conn.hub.archive_layer_from_gpu(
                    dense_k + s_i, hashes, k_chunk, v_chunk, is_persistent_flags=[True] * cnt
                )

        # Save blocks 0..3
        req0 = _make_mock_request("req0", toks)
        assert sched_conn.get_num_new_matched_tokens(req0, 0) == (0, False)
        sched_conn.update_state_after_alloc(req0, _make_mock_blocks([0, 1, 2, 3]), 0)
        so0 = SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id="req0",
                    prompt_token_ids=toks,
                    mm_inputs=[],
                    mm_hashes=[],
                    mm_positions=[],
                    sampling_params=None,
                    pooling_params=None,
                    block_ids=([0, 1, 2, 3],),
                    num_computed_tokens=0,
                    lora_request=None,
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={"req0": 4 * bs},
            total_num_scheduled_tokens=4 * bs,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        m0 = sched_conn.build_connector_meta(so0)
        work_conn.bind_connector_metadata(m0)
        work_conn.start_load_kv(SimpleNamespace())
        for l_i, name in enumerate(layer_names):
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        _archive_sparse_chunk([0, 1, 2, 3], [h for h, _, _ in m0.save_blocks], 0)
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        # Save blocks 4..5 (fills 6/6 DDR blocks)
        so1 = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=["req0"],
                resumed_from_preemption=[False],
                new_token_ids=[[]],
                new_block_ids=[([4, 5],)],
                num_computed_tokens=[4 * bs],
            ),
            num_scheduled_tokens={"req0": 2 * bs},
            total_num_scheduled_tokens=2 * bs,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        m1 = sched_conn.build_connector_meta(so1)
        work_conn.bind_connector_metadata(m1)
        work_conn.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        _archive_sparse_chunk([4, 5], [h for h, _, _ in m1.save_blocks], 4)
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        # Touch blocks 0..3 via a second request match so Ref-LRU promotes 0..3 as shared prefix
        req_touch = _make_mock_request("req_touch", toks[: 4 * bs + 1])
        mt_toks, _ = sched_conn.get_num_new_matched_tokens(req_touch, 0)
        assert mt_toks == 4 * bs
        sched_conn.update_state_after_alloc(req_touch, _make_mock_blocks([10, 11, 12, 13, 14]), mt_toks)
        sched_conn.request_finished(req_touch, [])

        # Save blocks 6..7 -> overflows DDR (6 blocks) and MUST Clean-Evict private 4..5 while protecting shared 0..3
        so2 = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=["req0"],
                resumed_from_preemption=[False],
                new_token_ids=[[]],
                new_block_ids=[([6, 7],)],
                num_computed_tokens=[6 * bs],
            ),
            num_scheduled_tokens={"req0": 2 * bs},
            total_num_scheduled_tokens=2 * bs,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        m2 = sched_conn.build_connector_meta(so2)
        work_conn.bind_connector_metadata(m2)
        work_conn.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        _archive_sparse_chunk([6, 7], [h for h, _, _ in m2.save_blocks], 6)
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()
        sched_conn.request_finished(req0, [])
        planner.release_request("req0")

        st_mid = work_conn.hub.get_stats()
        assert st_mid["clean_evict_drops"] > 0
        assert st_mid["dirty_evict_spills"] == 0
        assert st_mid["shared_prefix_records"] == 4

        # Wipe HBM dense caches & summary index, then restore ALL 8 blocks onto [19..12]
        for l_i in range(dense_k):
            kv_caches[layer_names[l_i]][0].zero_()
            kv_caches[layer_names[l_i]][1].zero_()
        ref_k_min_q = planner.summary_index.k_min_q[:, :8].clone()
        planner.summary_index.valid_mask.zero_()
        planner.summary_index.k_min_q.zero_()

        req_rep = _make_mock_request("req_rep", toks)
        m_rep_toks, _ = sched_conn.get_num_new_matched_tokens(req_rep, 0)
        assert m_rep_toks == 8 * bs
        dst_blks = [19, 18, 17, 16, 15, 14, 13, 12, 11]
        sched_conn.update_state_after_alloc(req_rep, _make_mock_blocks(dst_blks), m_rep_toks)
        so_rep = SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id="req_rep",
                    prompt_token_ids=toks,
                    mm_inputs=[],
                    mm_hashes=[],
                    mm_positions=[],
                    sampling_params=None,
                    pooling_params=None,
                    block_ids=(dst_blks,),
                    num_computed_tokens=m_rep_toks,
                    lora_request=None,
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={"req_rep": 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        m_rep = sched_conn.build_connector_meta(so_rep)
        assert len(m_rep.load_blocks) == 8
        work_conn.bind_connector_metadata(m_rep)
        work_conn.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        torch.cuda.synchronize()
        # Verify Dense 0..1 restored 0.0 bitwise
        for l_i in range(dense_k):
            for orig_b in range(8):
                db = dst_blks[orig_b]
                assert torch.equal(kv_caches[layer_names[l_i]][0][db].view(torch.int16), gt_k[l_i][orig_b].view(torch.int16))
                assert torch.equal(kv_caches[layer_names[l_i]][1][db].view(torch.int16), gt_v[l_i][orig_b].view(torch.int16))

        # Verify summary_index on remapped virtual blocks [19..12] matches original [0..7] bitwise
        dst_t = torch.tensor(dst_blks[:8], dtype=torch.long, device=device)
        assert bool(planner.summary_index.valid_mask[:, dst_t].all().item())
        assert torch.equal(planner.summary_index.k_min_q[:, dst_t], ref_k_min_q)

        # Verify Sparse 2..5 slices fetched from hub (DDR + SSD mix) match bitwise 0.0
        for s_i in range(n_sparse):
            dst_kv = torch.zeros((8, 2, planner.half_elems), dtype=torch.bfloat16, device=device)
            keys_rep = [planner._vblk_hash[db] for db in dst_blks[:8]]
            assert all(k is not None for k in keys_rep)
            work_conn.hub.fetch_layer_to_contiguous_gpu(dense_k + s_i, keys_rep, dst_kv)  # type: ignore[arg-type]
            k_got = dst_kv[:, 0, :].view(8, hkv, bs, d)
            v_got = dst_kv[:, 1, :].view(8, hkv, d, bs)
            assert torch.equal(k_got.view(torch.int16), gt_k[dense_k + s_i].view(torch.int16))
            assert torch.equal(v_got.view(torch.int16), gt_v[dense_k + s_i].view(torch.int16))

        st_end = work_conn.hub.get_stats()
        assert st_end["ssd_fetches"] > 0 and st_end["ddr_fetches"] > 0
        assert st_end["ssd_to_ddr_promotions"] > 0
        assert st_end["dirty_evict_spills"] == 0
        # Verify promoted SSD-resident blocks (4..5) on most recently fetched layer now hit DDR with 0 extra SSD reads
        last_l = dense_k + n_sparse - 1
        dst_45 = torch.zeros((2, 2, planner.half_elems), dtype=torch.bfloat16, device=device)
        keys_45 = [planner._vblk_hash[db] for db in dst_blks[4:6]]
        assert all(k is not None for k in keys_45)
        ddr_cnt, ssd_cnt = work_conn.hub.fetch_layer_to_contiguous_gpu(last_l, keys_45, dst_45)  # type: ignore[arg-type]
        assert ddr_cnt == 2 and ssd_cnt == 0
        assert torch.equal(dst_45[:, 0, :].view(2, hkv, bs, d).view(torch.int16), gt_k[last_l][4:6].view(torch.int16))
        planner.close()
    finally:
        clear_p4_planners()
        clear_unified_hubs()
        shutil.rmtree(tdir1, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_p4_virtual_block_recycling_zero_crosstalk() -> None:
    """Verify recycling vblks [0..3] to uncached Request B has 0.0 crosstalk while Request C still reuses A."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    num_layers, dense_k, hkv, hq, bs, d = 4, 2, 8, 32, 64, 128
    n_sparse = num_layers - dense_k
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    tdir = _make_p4_test_dir("recycle_crosstalk")
    try:
        hub_main = UnifiedTieredSparseHub(
            hub_key="p4_recycle_main",
            num_layers=num_layers,
            dense_first_k=dense_k,
            ddr_max_slots=256,
            ssd_max_slots=0,
            ssd_cache_dir=tdir / "main",
            slab_bytes=8 * 1024 * 1024,
        )
        pl = UnifiedPrefixSparsePlanner(
            hub=hub_main,
            num_layers=num_layers,
            dense_first_k=dense_k,
            max_virtual_blocks=16,
            hot_pool_slots=32,
            block_size=bs,
            num_kv_heads=hkv,
            num_q_heads=hq,
            head_dim=d,
            dtype=torch.bfloat16,
            device=device,
            k_budget=8,
            tail_warmup_tokens=0,
            enable_lookahead_prefetch=False,
        )
        hk = torch.zeros((32, hkv, bs, d), dtype=torch.bfloat16, device=device)
        hv = torch.zeros((32, hkv, d, bs), dtype=torch.bfloat16, device=device)
        pl.bind_hot_kv_cache((hk, hv))

        # Request A: 4 sealed blocks + 16 tail tokens on vblks [0..4]
        len_a = 4 * bs + 16
        qa = torch.randn((n_sparse, len_a, hq, d), dtype=torch.bfloat16, device=device) * 0.2
        ka = torch.randn((n_sparse, len_a, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        va = torch.randn((n_sparse, len_a, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        hashes_a = [f"hash_reqA_{i}" for i in range(4)]

        pl.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                unbind_blocks=[0, 1, 2, 3, 4],
                req_sealed_hashes={"reqA": hashes_a},
            )
        )
        ma = SimpleNamespace(
            hygon_p3_req_ids=["reqA"],
            hygon_p3_q_starts_np=np.array([0, len_a], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([len_a], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=np.array([[0, 1, 2, 3, 4]], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([len_a], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            out_a = torch.zeros_like(qa[s_i])
            pl.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qa[s_i], key=ka[s_i], value=va[s_i],
                kv_cache=(hk, hv), attn_metadata=ma, output=out_a,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
        # Populate dense layers 0..1 dummy records so `is_persistent` prefix records remain valid in hub
        for b_i, h in enumerate(hashes_a):
            with hub_main.lock:
                rec = hub_main.records[h]
                for l_i in range(dense_k):
                    rec.layers_populated[l_i] = True
                    rec.populated_count += 1

        # Continue Req A decode 1 step to get ground-truth output for Req C prefix continuation
        qd = torch.randn((n_sparse, 1, hq, d), dtype=torch.bfloat16, device=device) * 0.2
        kd = torch.randn((n_sparse, 1, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        vd = torch.randn((n_sparse, 1, hkv, d), dtype=torch.bfloat16, device=device) * 0.2

        # Finish Request A -> tail block 4 freed, persistent hashes_a[0..3] kept in hub
        pl.release_request("reqA")
        assert pl.get_stats()["hot_pool_tail_slots"] == 0

        # Request B: completely unrelated tokens reusing recycled vblks [0..4] (unbind_blocks clears A's state!)
        len_b = 4 * bs + 8
        qb = torch.randn((n_sparse, len_b, hq, d), dtype=torch.bfloat16, device=device) * 0.2
        kb = torch.randn((n_sparse, len_b, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        vb = torch.randn((n_sparse, len_b, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        hashes_b = [f"hash_reqB_{i}" for i in range(4)]

        pl.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                unbind_blocks=[0, 1, 2, 3, 4],
                req_sealed_hashes={"reqB": hashes_b},
            )
        )
        mb = SimpleNamespace(
            hygon_p3_req_ids=["reqB"],
            hygon_p3_q_starts_np=np.array([0, len_b], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([len_b], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=np.array([[0, 1, 2, 3, 4]], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([len_b], dtype=np.int32),
        )
        out_b_main = []
        for s_i in range(n_sparse):
            ob = torch.zeros_like(qb[s_i])
            pl.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qb[s_i], key=kb[s_i], value=vb[s_i],
                kv_cache=(hk, hv), attn_metadata=mb, output=ob,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            out_b_main.append(ob)
        mb_dec = SimpleNamespace(
            hygon_p3_req_ids=["reqB"],
            hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([len_b + 1], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([len_b], dtype=np.int32),
            hygon_p3_block_table_np=np.array([[0, 1, 2, 3, 4]], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([len_b], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            ob_d = torch.zeros_like(qd[s_i])
            pl.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qd[s_i], key=kd[s_i], value=vd[s_i],
                kv_cache=(hk, hv), attn_metadata=mb_dec, output=ob_d,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            out_b_main.append(ob_d)
        pl.release_request("reqB")

        # Isolated clean reference for Request B -> must match 0.0
        hub_ref = UnifiedTieredSparseHub(
            hub_key="p4_recycle_ref", num_layers=num_layers, dense_first_k=dense_k,
            ddr_max_slots=256, ssd_max_slots=0, ssd_cache_dir=tdir / "ref", slab_bytes=8 * 1024 * 1024,
        )
        pl_ref = UnifiedPrefixSparsePlanner(
            hub=hub_ref, num_layers=num_layers, dense_first_k=dense_k, max_virtual_blocks=16,
            hot_pool_slots=32, block_size=bs, num_kv_heads=hkv, num_q_heads=hq, head_dim=d,
            dtype=torch.bfloat16, device=device, k_budget=8, tail_warmup_tokens=0, enable_lookahead_prefetch=False,
        )
        hk_r = torch.zeros_like(hk)
        hv_r = torch.zeros_like(hv)
        pl_ref.bind_hot_kv_cache((hk_r, hv_r))
        for s_i in range(n_sparse):
            or_p = torch.zeros_like(qb[s_i])
            pl_ref.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qb[s_i], key=kb[s_i], value=vb[s_i],
                kv_cache=(hk_r, hv_r), attn_metadata=mb, output=or_p,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            assert float((or_p.float() - out_b_main[s_i].float()).abs().max().item()) == 0.0
        for s_i in range(n_sparse):
            or_d = torch.zeros_like(qd[s_i])
            pl_ref.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qd[s_i], key=kd[s_i], value=vd[s_i],
                kv_cache=(hk_r, hv_r), attn_metadata=mb_dec, output=or_d,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            assert float((or_d.float() - out_b_main[n_sparse + s_i].float()).abs().max().item()) == 0.0

        # Request C: matches Request A's 4-block prefix onto NEW vblks [8, 9, 10, 11] + 16 suffix tokens -> 0.0 vs Req A
        pl.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                load_blocks=[(hashes_a[i], 8 + i) for i in range(4)],
                unbind_blocks=[12],
                req_sealed_hashes={"reqC": hashes_a},
            )
        )
        mc = SimpleNamespace(
            hygon_p3_req_ids=["reqC"],
            hygon_p3_q_starts_np=np.array([0, 16], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([len_a], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([4 * bs], dtype=np.int32),
            hygon_p3_block_table_np=np.array([[8, 9, 10, 11, 12]], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([len_a], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            oc = torch.zeros((16, hq, d), dtype=torch.bfloat16, device=device)
            pl.handle_layer_forward(
                layer_idx=dense_k + s_i,
                query=qa[s_i][4 * bs :],
                key=ka[s_i][4 * bs :],
                value=va[s_i][4 * bs :],
                kv_cache=(hk, hv),
                attn_metadata=mc,
                output=oc,
                scale=scale,
                alibi_slopes=None,
                kv_cache_dtype="auto",
                k_scale=dummy_scale,
                v_scale=dummy_scale,
            )
            # Compare against dense full causal attention over A's full 4*bs+16 sequence
            k_hnd = ka[s_i].transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1).contiguous()
            v_hnd = va[s_i].transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1).contiguous()
            ref_full = run_ck_hnd_attention(qa[s_i], k_hnd, v_hnd, scale)[4 * bs :]
            assert float((oc.float() - ref_full.float()).abs().max().item()) == 0.0

        pl.close()
        pl_ref.close()
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_p4_exact_vs_sparse_prefix_prefill_and_1tok_suffix_boundary() -> None:
    """Verify 1-token prompt suffix boundary routing (K_pf=0 bitwise exact) and K_pf=8 needle recall."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    num_layers, dense_k, hkv, hq, bs, d = 4, 2, 8, 32, 64, 128
    n_sparse = num_layers - dense_k
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    tdir = _make_p4_test_dir("prefill_modes")
    try:
        # Part A: 12 sealed prefix blocks + 1-token prompt suffix (num_computed=768 < prompt_len=769)
        n_pref_blks = 12
        seq_len = n_pref_blks * bs + 1
        q_all = torch.randn((n_sparse, seq_len, hq, d), dtype=torch.bfloat16, device=device) * 0.2
        k_all = torch.randn((n_sparse, seq_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        v_all = torch.randn((n_sparse, seq_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2

        hub_a = UnifiedTieredSparseHub(
            hub_key="p4_1tok", num_layers=num_layers, dense_first_k=dense_k,
            ddr_max_slots=512, ssd_max_slots=0, ssd_cache_dir=tdir / "a", slab_bytes=8 * 1024 * 1024,
        )
        pl_a = UnifiedPrefixSparsePlanner(
            hub=hub_a, num_layers=num_layers, dense_first_k=dense_k, max_virtual_blocks=64,
            hot_pool_slots=128, block_size=bs, num_kv_heads=hkv, num_q_heads=hq, head_dim=d,
            dtype=torch.bfloat16, device=device, k_budget=16, sparse_prefix_prefill_k=0,
            tail_warmup_tokens=64, enable_lookahead_prefetch=False,
        )
        hk = torch.zeros((128, hkv, bs, d), dtype=torch.bfloat16, device=device)
        hv = torch.zeros((128, hkv, d, bs), dtype=torch.bfloat16, device=device)
        pl_a.bind_hot_kv_cache((hk, hv))

        hashes_12 = [f"h12_{i}" for i in range(n_pref_blks)]
        pl_a.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                unbind_blocks=list(range(13)),
                req_sealed_hashes={"seed": hashes_12},
            )
        )
        m_seed = SimpleNamespace(
            hygon_p3_req_ids=["seed"],
            hygon_p3_q_starts_np=np.array([0, n_pref_blks * bs], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([n_pref_blks * bs], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=np.array([list(range(12))], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([n_pref_blks * bs], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            o_s = torch.zeros((n_pref_blks * bs, hq, d), dtype=torch.bfloat16, device=device)
            pl_a.handle_layer_forward(
                layer_idx=dense_k + s_i, query=q_all[s_i, :-1], key=k_all[s_i, :-1], value=v_all[s_i, :-1],
                kv_cache=(hk, hv), attn_metadata=m_seed, output=o_s,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
        pl_a.release_request("seed")

        # Now replay 12-block prefix onto [20..31] + 1-token prompt suffix onto tail 32
        pl_a.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                load_blocks=[(hashes_12[i], 20 + i) for i in range(12)],
                unbind_blocks=[32],
                req_sealed_hashes={"r1tok": hashes_12},
            )
        )
        m_1tok = SimpleNamespace(
            hygon_p3_req_ids=["r1tok"],
            hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([seq_len], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([n_pref_blks * bs], dtype=np.int32),
            hygon_p3_block_table_np=np.array([list(range(20, 33))], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([seq_len], dtype=np.int32),
        )
        pre_calls_before = pl_a.get_stats(include_hub=False)["prefill_calls"]
        for s_i in range(n_sparse):
            o1 = torch.zeros((1, hq, d), dtype=torch.bfloat16, device=device)
            pl_a.handle_layer_forward(
                layer_idx=dense_k + s_i, query=q_all[s_i, -1:], key=k_all[s_i, -1:], value=v_all[s_i, -1:],
                kv_cache=(hk, hv), attn_metadata=m_1tok, output=o1,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            k_hnd = k_all[s_i].transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1).contiguous()
            v_hnd = v_all[s_i].transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1).contiguous()
            ref_1 = run_ck_hnd_attention(q_all[s_i], k_hnd, v_hnd, scale)[-1:]
            assert float((o1.float() - ref_1.float()).abs().max().item()) == 0.0
        assert pl_a.get_stats(include_hub=False)["prefill_calls"] == pre_calls_before + n_sparse
        assert pl_a.get_stats(include_hub=False)["decode_calls"] == 0
        pl_a.close()

        # Part B: Sparse-Prefix Selective Restore (K_pf=8 on 24-block prefix) recalls needle & cuts H2D 3x
        n_pf24 = 24
        n_suf = 64
        tot2 = (n_pf24 + 1) * bs
        q2 = torch.randn((n_sparse, tot2, hq, d), dtype=torch.bfloat16, device=device) * 0.2
        k2 = torch.randn((n_sparse, tot2, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        v2 = torch.randn((n_sparse, tot2, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        needle_blk = 10
        anchor = torch.randn((hkv, d), dtype=torch.bfloat16, device=device)
        anchor = anchor / (anchor.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
        for s_i in range(n_sparse):
            k2[s_i, needle_blk * bs + 16 : needle_blk * bs + 32] += anchor.unsqueeze(0)
            q_dir = anchor.repeat_interleave(hq // hkv, dim=0)
            q2[s_i, -64:] = q_dir.unsqueeze(0) + torch.randn((64, hq, d), dtype=torch.bfloat16, device=device) * 0.05

        hub_b = UnifiedTieredSparseHub(
            hub_key="p4_kpf8", num_layers=num_layers, dense_first_k=dense_k,
            ddr_max_slots=512, ssd_max_slots=0, ssd_cache_dir=tdir / "b", slab_bytes=8 * 1024 * 1024,
        )
        pl_b = UnifiedPrefixSparsePlanner(
            hub=hub_b, num_layers=num_layers, dense_first_k=dense_k, max_virtual_blocks=80,
            hot_pool_slots=128, block_size=bs, num_kv_heads=hkv, num_q_heads=hq, head_dim=d,
            dtype=torch.bfloat16, device=device, k_budget=8, sparse_prefix_prefill_k=8,
            sink_blocks=2, recent_blocks=2, tail_warmup_tokens=64, enable_lookahead_prefetch=False,
        )
        hk2 = torch.zeros((128, hkv, bs, d), dtype=torch.bfloat16, device=device)
        hv2 = torch.zeros((128, hkv, d, bs), dtype=torch.bfloat16, device=device)
        pl_b.bind_hot_kv_cache((hk2, hv2))

        hashes_24 = [f"h24_{i}" for i in range(n_pf24)]
        pl_b.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(unbind_blocks=list(range(24)), req_sealed_hashes={"p24": hashes_24})
        )
        m24 = SimpleNamespace(
            hygon_p3_req_ids=["p24"],
            hygon_p3_q_starts_np=np.array([0, n_pf24 * bs], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([n_pf24 * bs], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=np.array([list(range(24))], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([n_pf24 * bs], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            o24 = torch.zeros((n_pf24 * bs, hq, d), dtype=torch.bfloat16, device=device)
            pl_b.handle_layer_forward(
                layer_idx=dense_k + s_i, query=q2[s_i, : n_pf24 * bs], key=k2[s_i, : n_pf24 * bs],
                value=v2[s_i, : n_pf24 * bs], kv_cache=(hk2, hv2), attn_metadata=m24, output=o24,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
        pl_b.release_request("p24")

        # Restore prefix on [30..53] + suffix block 54 with K_pf=8 (must skip 16/24 blocks per layer!)
        pl_b.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                load_blocks=[(hashes_24[i], 30 + i) for i in range(n_pf24)],
                unbind_blocks=[54],
                req_sealed_hashes={"q24": hashes_24 + ["h24_suf"]},
            )
        )
        m_suf = SimpleNamespace(
            hygon_p3_req_ids=["q24"],
            hygon_p3_q_starts_np=np.array([0, n_suf], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([tot2], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([n_pf24 * bs], dtype=np.int32),
            hygon_p3_block_table_np=np.array([list(range(30, 55))], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([tot2], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            osuf = torch.zeros((n_suf, hq, d), dtype=torch.bfloat16, device=device)
            pl_b.handle_layer_forward(
                layer_idx=dense_k + s_i, query=q2[s_i, -n_suf:], key=k2[s_i, -n_suf:], value=v2[s_i, -n_suf:],
                kv_cache=(hk2, hv2), attn_metadata=m_suf, output=osuf,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
        st_b = pl_b.get_stats()
        assert st_b["sparse_prefix_skipped_blocks"] == n_sparse * (n_pf24 - 8)
        # Needle block 30 + 10 = 40 must have been promoted to hot pool by tail warm-up
        assert int(pl_b.v2p[0, 30 + needle_blk].item()) >= 0

        # Part C: Cold chunked prefill with K_pf=8 MUST NOT trigger sparse_prefix (0 skipped, 0.0 bitwise)
        pl_b.release_request("q24")
        skip_before_cold = int(pl_b.get_stats(include_hub=False)["sparse_prefix_skipped_blocks"])
        cold_v = list(range(56, 72))  # 16 blocks = 2 chunks of 8 blocks
        c_len = 16 * bs
        qc = torch.randn((n_sparse, c_len, hq, d), dtype=torch.bfloat16, device=device) * 0.2
        kc = torch.randn((n_sparse, c_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        vc = torch.randn((n_sparse, c_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
        pl_b.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                unbind_blocks=cold_v,
                req_sealed_hashes={"cold_chk": [f"hc_{i}" for i in range(16)]},
            )
        )
        m_c0 = SimpleNamespace(
            hygon_p3_req_ids=["cold_chk"],
            hygon_p3_q_starts_np=np.array([0, 9 * bs], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([9 * bs], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=np.array([cold_v], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([c_len], dtype=np.int32),
        )
        m_c1 = SimpleNamespace(
            hygon_p3_req_ids=["cold_chk"],
            hygon_p3_q_starts_np=np.array([0, 7 * bs], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([c_len], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([9 * bs], dtype=np.int32),
            hygon_p3_block_table_np=np.array([cold_v], dtype=np.int32),
            hygon_p3_prompt_lens_np=np.array([c_len], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            o0 = torch.zeros((9 * bs, hq, d), dtype=torch.bfloat16, device=device)
            pl_b.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qc[s_i, : 9 * bs], key=kc[s_i, : 9 * bs],
                value=vc[s_i, : 9 * bs], kv_cache=(hk2, hv2), attn_metadata=m_c0, output=o0,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
        for s_i in range(n_sparse):
            o1 = torch.zeros((7 * bs, hq, d), dtype=torch.bfloat16, device=device)
            pl_b.handle_layer_forward(
                layer_idx=dense_k + s_i, query=qc[s_i, 9 * bs :], key=kc[s_i, 9 * bs :],
                value=vc[s_i, 9 * bs :], kv_cache=(hk2, hv2), attn_metadata=m_c1, output=o1,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )
            k_hnd = kc[s_i].transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1).contiguous()
            v_hnd = vc[s_i].transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1).contiguous()
            ref_chk = run_ck_hnd_attention(qc[s_i, 9 * bs :], k_hnd, v_hnd, scale)
            ref_full = run_ck_hnd_attention(qc[s_i], k_hnd, v_hnd, scale)[9 * bs :]
            assert float((o1.float() - ref_chk.float()).abs().max().item()) == 0.0
            assert float((o1.float() - ref_full.float()).abs().max().item()) <= 1e-4
        assert int(pl_b.get_stats(include_hub=False)["sparse_prefix_skipped_blocks"]) == skip_before_cold
        pl_b.release_request("cold_chk")
        pl_b.close()
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_p4_concurrent_shared_prefix_batched_sparse_decode() -> None:
    """Verify B=3 (2 sharing prefix vblks + 1 independent) matches B=1 0.0 and staggered release."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    num_layers, dense_k, hkv, hq, bs, d = 5, 2, 8, 32, 64, 128
    n_sparse = num_layers - dense_k
    k_budget = 10
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    prefix_len = 18 * bs
    suf_lens = [17, 2 * bs + 5]
    indep_len = 22 * bs + 63
    prompt_lens = [prefix_len + suf_lens[0], prefix_len + suf_lens[1], indep_len]
    vblks_per_req = [
        list(range(0, 19)),
        list(range(0, 18)) + [25, 26, 27],
        list(range(30, 54)),
    ]
    max_bt = max(len(v) for v in vblks_per_req)
    dec_steps = 4

    q_pref = torch.randn((n_sparse, prefix_len, hq, d), dtype=torch.bfloat16, device=device) * 0.2
    k_pref = torch.randn((n_sparse, prefix_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_pref = torch.randn((n_sparse, prefix_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    q_sufs = [torch.randn((n_sparse, sl, hq, d), dtype=torch.bfloat16, device=device) * 0.2 for sl in suf_lens]
    k_sufs = [torch.randn((n_sparse, sl, hkv, d), dtype=torch.bfloat16, device=device) * 0.2 for sl in suf_lens]
    v_sufs = [torch.randn((n_sparse, sl, hkv, d), dtype=torch.bfloat16, device=device) * 0.2 for sl in suf_lens]
    q_ind = torch.randn((n_sparse, indep_len, hq, d), dtype=torch.bfloat16, device=device) * 0.2
    k_ind = torch.randn((n_sparse, indep_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_ind = torch.randn((n_sparse, indep_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2

    q_decs = torch.randn((dec_steps, 3, n_sparse, 1, hq, d), dtype=torch.bfloat16, device=device) * 0.2
    k_decs = torch.randn((dec_steps, 3, n_sparse, 1, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_decs = torch.randn((dec_steps, 3, n_sparse, 1, hkv, d), dtype=torch.bfloat16, device=device) * 0.2

    def _pad_bt(rows: list[list[int]]) -> np.ndarray:
        arr = np.zeros((len(rows), max_bt), dtype=np.int32)
        for i, r in enumerate(rows):
            arr[i, : len(r)] = r
        return arr

    tdir = _make_p4_test_dir("batched_shared")
    ref_planners = []
    batch_pl = None
    try:
        def _make_pl(tag: str) -> tuple[UnifiedPrefixSparsePlanner, torch.Tensor, torch.Tensor]:
            hb = UnifiedTieredSparseHub(
                hub_key=tag, num_layers=num_layers, dense_first_k=dense_k,
                ddr_max_slots=1024, ssd_max_slots=0, ssd_cache_dir=tdir / tag, slab_bytes=16 * 1024 * 1024,
            )
            pl = UnifiedPrefixSparsePlanner(
                hub=hb, num_layers=num_layers, dense_first_k=dense_k, max_virtual_blocks=128,
                hot_pool_slots=512, block_size=bs, num_kv_heads=hkv, num_q_heads=hq, head_dim=d,
                dtype=torch.bfloat16, device=device, k_budget=k_budget, sink_blocks=2, recent_blocks=4,
                tail_warmup_tokens=0, enable_lookahead_prefetch=True,
            )
            hk = torch.zeros((512, hkv, bs, d), dtype=torch.bfloat16, device=device)
            hv = torch.zeros((512, hkv, d, bs), dtype=torch.bfloat16, device=device)
            pl.bind_hot_kv_cache((hk, hv))
            return pl, hk, hv

        # 1. Reference: 3 isolated B=1 planners
        full_q_seqs = [
            torch.cat([q_pref, q_sufs[0]], dim=1),
            torch.cat([q_pref, q_sufs[1]], dim=1),
            q_ind,
        ]
        full_k_seqs = [
            torch.cat([k_pref, k_sufs[0]], dim=1),
            torch.cat([k_pref, k_sufs[1]], dim=1),
            k_ind,
        ]
        full_v_seqs = [
            torch.cat([v_pref, v_sufs[0]], dim=1),
            torch.cat([v_pref, v_sufs[1]], dim=1),
            v_ind,
        ]
        ref_outs: list[list[list[torch.Tensor]]] = [[[] for _ in range(n_sparse)] for _ in range(3)]
        for r_i, plen in enumerate(prompt_lens):
            pl_r, hk_r, hv_r = _make_pl(f"ref_{r_i}")
            ref_planners.append(pl_r)
            mp = SimpleNamespace(
                hygon_p3_req_ids=[f"r{r_i}"],
                hygon_p3_q_starts_np=np.array([0, plen], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([plen], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=_pad_bt([vblks_per_req[r_i]]),
                hygon_p3_prompt_lens_np=np.array([plen], dtype=np.int32),
            )
            for s_i in range(n_sparse):
                op = torch.zeros_like(full_q_seqs[r_i][s_i])
                pl_r.handle_layer_forward(
                    layer_idx=dense_k + s_i, query=full_q_seqs[r_i][s_i], key=full_k_seqs[r_i][s_i],
                    value=full_v_seqs[r_i][s_i], kv_cache=(hk_r, hv_r), attn_metadata=mp, output=op,
                    scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
                )
            for t in range(dec_steps):
                mt = SimpleNamespace(
                    hygon_p3_req_ids=[f"r{r_i}"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([plen + t + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([plen + t], dtype=np.int32),
                    hygon_p3_block_table_np=_pad_bt([vblks_per_req[r_i]]),
                    hygon_p3_prompt_lens_np=np.array([plen], dtype=np.int32),
                )
                for s_i in range(n_sparse):
                    od = torch.zeros_like(q_decs[t, r_i, s_i])
                    pl_r.handle_layer_forward(
                        layer_idx=dense_k + s_i, query=q_decs[t, r_i, s_i], key=k_decs[t, r_i, s_i],
                        value=v_decs[t, r_i, s_i], kv_cache=(hk_r, hv_r), attn_metadata=mt, output=od,
                        scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
                    )
                    ref_outs[r_i][s_i].append(od.clone())

        # 2. Batched planner: r0 primes full sequence (caching prefix hashes_18 on [0..17]),
        #    r1 reuses [0..17] + runs suffix [25..27], r2 runs independent [30..53] -> batched decode!
        batch_pl, b_hk, b_hv = _make_pl("batch")
        hashes_18 = [f"shared18_{i}" for i in range(18)]

        batch_pl.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                unbind_blocks=vblks_per_req[0],
                req_sealed_hashes={"r0": hashes_18},
            )
        )
        m_r0 = SimpleNamespace(
            hygon_p3_req_ids=["r0"],
            hygon_p3_q_starts_np=np.array([0, prompt_lens[0]], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([prompt_lens[0]], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=_pad_bt([vblks_per_req[0]]),
            hygon_p3_prompt_lens_np=np.array([prompt_lens[0]], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            op = torch.zeros_like(full_q_seqs[0][s_i])
            batch_pl.handle_layer_forward(
                layer_idx=dense_k + s_i, query=full_q_seqs[0][s_i], key=full_k_seqs[0][s_i],
                value=full_v_seqs[0][s_i], kv_cache=(b_hk, b_hv), attn_metadata=m_r0, output=op,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )

        # r1 reuses [0..17] (bind_blocks) + unbind [25..27]
        batch_pl.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(
                bind_blocks=[(i, hashes_18[i]) for i in range(18)],
                unbind_blocks=[25, 26, 27],
                req_sealed_hashes={"r1": hashes_18 + ["r1_b18", "r1_b19"]},
            )
        )
        m_r1 = SimpleNamespace(
            hygon_p3_req_ids=["r1"],
            hygon_p3_q_starts_np=np.array([0, suf_lens[1]], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([prompt_lens[1]], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([prefix_len], dtype=np.int32),
            hygon_p3_block_table_np=_pad_bt([vblks_per_req[1]]),
            hygon_p3_prompt_lens_np=np.array([prompt_lens[1]], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            op = torch.zeros_like(q_sufs[1][s_i])
            batch_pl.handle_layer_forward(
                layer_idx=dense_k + s_i, query=q_sufs[1][s_i], key=k_sufs[1][s_i],
                value=v_sufs[1][s_i], kv_cache=(b_hk, b_hv), attn_metadata=m_r1, output=op,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )

        # r2 uncached on [30..53]
        batch_pl.apply_step_connector_meta(
            HygonUnifiedConnectorMetadata(unbind_blocks=vblks_per_req[2])
        )
        m_r2 = SimpleNamespace(
            hygon_p3_req_ids=["r2"],
            hygon_p3_q_starts_np=np.array([0, prompt_lens[2]], dtype=np.int32),
            hygon_p3_seq_lens_np=np.array([prompt_lens[2]], dtype=np.int32),
            hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
            hygon_p3_block_table_np=_pad_bt([vblks_per_req[2]]),
            hygon_p3_prompt_lens_np=np.array([prompt_lens[2]], dtype=np.int32),
        )
        for s_i in range(n_sparse):
            op = torch.zeros_like(q_ind[s_i])
            batch_pl.handle_layer_forward(
                layer_idx=dense_k + s_i, query=q_ind[s_i], key=k_ind[s_i], value=v_ind[s_i],
                kv_cache=(b_hk, b_hv), attn_metadata=m_r2, output=op,
                scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
            )

        # Batched sparse decode for 4 steps -> 0.0 bitwise parity across all 3 rows
        bt_batch_np = _pad_bt(vblks_per_req)
        req_id_list = ["r0", "r1", "r2"]
        for t in range(dec_steps):
            mb = SimpleNamespace(
                hygon_p3_req_ids=req_id_list,
                hygon_p3_q_starts_np=np.array([0, 1, 2, 3], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([p + t + 1 for p in prompt_lens], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([p + t for p in prompt_lens], dtype=np.int32),
                hygon_p3_block_table_np=bt_batch_np,
                hygon_p3_prompt_lens_np=np.array(prompt_lens, dtype=np.int32),
            )
            for s_i in range(n_sparse):
                qb = q_decs[t, :, s_i, 0].contiguous()
                kb = k_decs[t, :, s_i, 0].contiguous()
                vb = v_decs[t, :, s_i, 0].contiguous()
                ob = torch.zeros_like(qb)
                batch_pl.handle_layer_forward(
                    layer_idx=dense_k + s_i, query=qb, key=kb, value=vb,
                    kv_cache=(b_hk, b_hv), attn_metadata=mb, output=ob,
                    scale=scale, alibi_slopes=None, kv_cache_dtype="auto", k_scale=dummy_scale, v_scale=dummy_scale,
                )
                for r_i in range(3):
                    diff = float((ob[r_i : r_i + 1].float() - ref_outs[r_i][s_i][t].float()).abs().max().item())
                    assert diff == 0.0, f"Batched shared-prefix mismatch step={t} layer={s_i} req={r_i} diff={diff}"

        # Staggered release: releasing r0 keeps shared [0..17] intact for r1
        batch_pl.release_request("r0")
        assert all(batch_pl._vblk_refcount[b] == 1 for b in range(18))
        batch_pl.release_request("r1")
        batch_pl.release_request("r2")
        st_b = batch_pl.get_stats()
        assert st_b["hot_pool_tail_slots"] == 0
        # Persistent shared prefix blocks 0..17 stay in hub for future reuse while ephemeral r2 is freed
        assert st_b["hub"]["persistent_records"] >= 18

        # Stride selection reuse verification (decode_select_stride=4 across a block-seal boundary)
        stride_hub = UnifiedTieredSparseHub(
            hub_key="stride_test",
            num_layers=num_layers,
            dense_first_k=dense_k,
            ddr_max_slots=1024,
            ssd_max_slots=0,
            ssd_cache_dir=tdir / "stride_test",
            slab_bytes=16 * 1024 * 1024,
            ssd_queue_depth=2,
            cleanup_ssd_on_close=True,
        )
        stride_pl = UnifiedPrefixSparsePlanner(
            hub=stride_hub,
            num_layers=num_layers,
            dense_first_k=dense_k,
            max_virtual_blocks=64,
            hot_pool_slots=128,
            block_size=bs,
            num_kv_heads=hkv,
            num_q_heads=hq,
            head_dim=d,
            dtype=torch.bfloat16,
            device=device,
            k_budget=k_budget,
            tail_warmup_tokens=0,
            decode_select_stride=4,
            enable_lookahead_prefetch=False,
        )
        s_hk = torch.zeros((128, hkv, bs, d), dtype=torch.bfloat16, device=device)
        s_hv = torch.zeros((128, hkv, d, bs), dtype=torch.bfloat16, device=device)
        stride_pl.bind_hot_kv_cache((s_hk, s_hv))
        try:
            # Staggered seal boundary: s0 seals on step 2 (61+3=64) while s1 stays on block 18 (50+t)
            # so partial-batch (0 < len(recompute_rows) < bsz) and zero-sync full-reuse both fire!
            s_plens = [18 * bs + 61, 18 * bs + 50]
            s_vblks = [list(range(0, 20)), list(range(20, 40))]
            s_bt = np.array(s_vblks, dtype=np.int32)
            for idx_r, rid_s in enumerate(["s0", "s1"]):
                s_plen_r = s_plens[idx_r]
                stride_pl.apply_step_connector_meta(HygonUnifiedConnectorMetadata(unbind_blocks=s_vblks[idx_r]))
                m_s = SimpleNamespace(
                    hygon_p3_req_ids=[rid_s],
                    hygon_p3_q_starts_np=np.array([0, s_plen_r], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([s_plen_r], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                    hygon_p3_block_table_np=s_bt[idx_r : idx_r + 1],
                    hygon_p3_prompt_lens_np=np.array([s_plen_r], dtype=np.int32),
                )
                qs_p = torch.randn((n_sparse, s_plen_r, hq, d), dtype=torch.bfloat16, device=device) * 0.2
                ks_p = torch.randn((n_sparse, s_plen_r, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
                vs_p = torch.randn((n_sparse, s_plen_r, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
                for s_i in range(n_sparse):
                    op_s = torch.zeros_like(qs_p[s_i])
                    stride_pl.handle_layer_forward(
                        layer_idx=dense_k + s_i,
                        query=qs_p[s_i],
                        key=ks_p[s_i],
                        value=vs_p[s_i],
                        kv_cache=(s_hk, s_hv),
                        attn_metadata=m_s,
                        output=op_s,
                        scale=scale,
                        alibi_slopes=None,
                        kv_cache_dtype="auto",
                        k_scale=dummy_scale,
                        v_scale=dummy_scale,
                    )

            for step_t in range(7):
                m_dec_s = SimpleNamespace(
                    hygon_p3_req_ids=["s0", "s1"],
                    hygon_p3_q_starts_np=np.array([0, 1, 2], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([p + step_t + 1 for p in s_plens], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([p + step_t for p in s_plens], dtype=np.int32),
                    hygon_p3_block_table_np=s_bt,
                    hygon_p3_prompt_lens_np=np.array(s_plens, dtype=np.int32),
                )
                for s_i in range(n_sparse):
                    qd_s = torch.randn((2, hq, d), dtype=torch.bfloat16, device=device) * 0.2
                    kd_s = torch.randn((2, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
                    vd_s = torch.randn((2, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
                    od_s = torch.zeros_like(qd_s)
                    stride_pl.handle_layer_forward(
                        layer_idx=dense_k + s_i,
                        query=qd_s,
                        key=kd_s,
                        value=vd_s,
                        kv_cache=(s_hk, s_hv),
                        attn_metadata=m_dec_s,
                        output=od_s,
                        scale=scale,
                        alibi_slopes=None,
                        kv_cache_dtype="auto",
                        k_scale=dummy_scale,
                        v_scale=dummy_scale,
                    )
            stride_pl.release_request("s0")
            stride_pl.release_request("s1")
            st_stride = stride_pl.get_stats()
            assert st_stride["decode_select_stride"] == 4
            assert st_stride["decode_stride_reused_calls"] > 0
            assert st_stride["decode_zero_sync_calls"] > 0
            assert st_stride["hot_pool_tail_slots"] == 0
        finally:
            stride_pl.close()
    finally:
        for pl_r in ref_planners:
            pl_r.close()
        if batch_pl is not None:
            batch_pl.close()
        shutil.rmtree(tdir, ignore_errors=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_p4_lookahead_speculative_topk_and_zero_sync() -> None:
    """Verify P4 same-layer Top-K DDR prefetch, misprediction cleanup, 0.0 parity, and zero-sync."""
    install_hygon_vllm_optimizations()
    device = torch.device("cuda")
    torch.manual_seed(321)
    hkv, hq, bs, d = 8, 32, 64, 128
    dense_k, n_sparse = 2, 4
    num_layers = dense_k + n_sparse
    k_budget = 8
    scale = d ** -0.5
    dummy_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    s_len = 32 * bs
    q_pref = torch.randn((n_sparse, s_len, hq, d), dtype=torch.bfloat16, device=device) * 0.2
    k_pref = torch.randn((n_sparse, s_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_pref = torch.randn((n_sparse, s_len, hkv, d), dtype=torch.bfloat16, device=device) * 0.2

    q0 = torch.randn((n_sparse, 1, hq, d), dtype=torch.bfloat16, device=device) * 0.2
    q_decs = torch.stack([q0, q0.clone(), -q0.clone()], dim=0)
    k_decs = torch.randn((3, n_sparse, 1, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    v_decs = torch.randn((3, n_sparse, 1, hkv, d), dtype=torch.bfloat16, device=device) * 0.2
    vblks = list(range(34))

    tdir = _make_p4_test_dir("p4_spec_la")
    try:
        def _run_tight(lookahead: bool, tag: str) -> tuple[list[torch.Tensor], dict, dict]:
            hub = UnifiedTieredSparseHub(
                hub_key=f"p4_{tag}",
                num_layers=num_layers,
                dense_first_k=dense_k,
                ddr_max_slots=256,
                ssd_max_slots=0,
                ssd_cache_dir=tdir / tag,
                slab_bytes=16 * 1024 * 1024,
                ssd_queue_depth=2,
                cleanup_ssd_on_close=True,
            )
            pl = UnifiedPrefixSparsePlanner(
                hub=hub,
                num_layers=num_layers,
                dense_first_k=dense_k,
                max_virtual_blocks=64,
                hot_pool_slots=24,
                block_size=bs,
                num_kv_heads=hkv,
                num_q_heads=hq,
                head_dim=d,
                dtype=torch.bfloat16,
                device=device,
                k_budget=k_budget,
                sink_blocks=1,
                recent_blocks=1,
                tail_warmup_tokens=0,
                decode_select_stride=1,
                enable_lookahead_prefetch=lookahead,
            )
            hk = torch.zeros((24, hkv, bs, d), dtype=torch.bfloat16, device=device)
            hv = torch.zeros((24, hkv, d, bs), dtype=torch.bfloat16, device=device)
            pl.bind_hot_kv_cache((hk, hv))

            pl.apply_step_connector_meta(HygonUnifiedConnectorMetadata(unbind_blocks=vblks))
            mp = SimpleNamespace(
                hygon_p3_req_ids=["r_p4"],
                hygon_p3_q_starts_np=np.array([0, s_len], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([s_len], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=np.array([vblks], dtype=np.int32),
                hygon_p3_prompt_lens_np=np.array([s_len], dtype=np.int32),
            )
            for s_i in range(n_sparse):
                op = torch.zeros_like(q_pref[s_i])
                pl.handle_layer_forward(
                    layer_idx=dense_k + s_i,
                    query=q_pref[s_i],
                    key=k_pref[s_i],
                    value=v_pref[s_i],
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
            st_s1: dict = {}
            for t in range(3):
                mt = SimpleNamespace(
                    hygon_p3_req_ids=["r_p4"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([s_len + t + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([s_len + t], dtype=np.int32),
                    hygon_p3_block_table_np=np.array([vblks], dtype=np.int32),
                    hygon_p3_prompt_lens_np=np.array([s_len], dtype=np.int32),
                )
                for s_i in range(n_sparse):
                    od = torch.zeros_like(q_decs[t, s_i])
                    pl.handle_layer_forward(
                        layer_idx=dense_k + s_i,
                        query=q_decs[t, s_i],
                        key=k_decs[t, s_i],
                        value=v_decs[t, s_i],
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
                    st_s1 = pl.get_stats()

            pl.release_request("r_p4")
            st_end = pl.get_stats()
            pl.close()
            return outs, st_s1, st_end

        outs_sync, _, _ = _run_tight(False, "sync")
        outs_la, st_s1, st_end = _run_tight(True, "la")
        assert st_s1["lookahead_hit_blocks"] > 12, f"Expected dynamic Top-K hits, got {st_s1}"
        assert st_end["lookahead_false_positives"] > 0, f"Expected misprediction cleanup, got {st_end}"
        assert st_end["hot_pool_tail_slots"] == 0
        for a, b in zip(outs_sync, outs_la):
            assert float((a.float() - b.float()).abs().max().item()) == 0.0

        # Ample pool + stride=4 + lookahead enabled -> zero-sync fast path still triggers cleanly
        zs_hub = UnifiedTieredSparseHub(
            hub_key="p4_zs_la",
            num_layers=num_layers,
            dense_first_k=dense_k,
            ddr_max_slots=512,
            ssd_max_slots=0,
            ssd_cache_dir=tdir / "zs",
            slab_bytes=16 * 1024 * 1024,
            ssd_queue_depth=2,
            cleanup_ssd_on_close=True,
        )
        zs_pl = UnifiedPrefixSparsePlanner(
            hub=zs_hub,
            num_layers=num_layers,
            dense_first_k=dense_k,
            max_virtual_blocks=64,
            hot_pool_slots=128,
            block_size=bs,
            num_kv_heads=hkv,
            num_q_heads=hq,
            head_dim=d,
            dtype=torch.bfloat16,
            device=device,
            k_budget=k_budget,
            sink_blocks=1,
            recent_blocks=1,
            tail_warmup_tokens=0,
            decode_select_stride=4,
            enable_lookahead_prefetch=True,
        )
        z_hk = torch.zeros((128, hkv, bs, d), dtype=torch.bfloat16, device=device)
        z_hv = torch.zeros((128, hkv, d, bs), dtype=torch.bfloat16, device=device)
        zs_pl.bind_hot_kv_cache((z_hk, z_hv))
        try:
            zs_pl.apply_step_connector_meta(HygonUnifiedConnectorMetadata(unbind_blocks=vblks))
            mp_z = SimpleNamespace(
                hygon_p3_req_ids=["r_zs"],
                hygon_p3_q_starts_np=np.array([0, s_len], dtype=np.int32),
                hygon_p3_seq_lens_np=np.array([s_len], dtype=np.int32),
                hygon_p3_num_computed_np=np.array([0], dtype=np.int32),
                hygon_p3_block_table_np=np.array([vblks], dtype=np.int32),
                hygon_p3_prompt_lens_np=np.array([s_len], dtype=np.int32),
            )
            for s_i in range(n_sparse):
                op_z = torch.zeros_like(q_pref[s_i])
                zs_pl.handle_layer_forward(
                    layer_idx=dense_k + s_i,
                    query=q_pref[s_i],
                    key=k_pref[s_i],
                    value=v_pref[s_i],
                    kv_cache=(z_hk, z_hv),
                    attn_metadata=mp_z,
                    output=op_z,
                    scale=scale,
                    alibi_slopes=None,
                    kv_cache_dtype="auto",
                    k_scale=dummy_scale,
                    v_scale=dummy_scale,
                )
            for t in range(5):
                mt_z = SimpleNamespace(
                    hygon_p3_req_ids=["r_zs"],
                    hygon_p3_q_starts_np=np.array([0, 1], dtype=np.int32),
                    hygon_p3_seq_lens_np=np.array([s_len + t + 1], dtype=np.int32),
                    hygon_p3_num_computed_np=np.array([s_len + t], dtype=np.int32),
                    hygon_p3_block_table_np=np.array([vblks], dtype=np.int32),
                    hygon_p3_prompt_lens_np=np.array([s_len], dtype=np.int32),
                )
                for s_i in range(n_sparse):
                    od_z = torch.zeros_like(q_decs[0, s_i])
                    zs_pl.handle_layer_forward(
                        layer_idx=dense_k + s_i,
                        query=q_decs[0, s_i],
                        key=k_decs[0, s_i],
                        value=v_decs[0, s_i],
                        kv_cache=(z_hk, z_hv),
                        attn_metadata=mt_z,
                        output=od_z,
                        scale=scale,
                        alibi_slopes=None,
                        kv_cache_dtype="auto",
                        k_scale=dummy_scale,
                        v_scale=dummy_scale,
                    )
            zs_pl.release_request("r_zs")
            st_zs = zs_pl.get_stats()
            assert st_zs["decode_stride_reused_calls"] > 0
            assert st_zs["decode_zero_sync_calls"] > 0
            assert st_zs["hot_pool_tail_slots"] == 0
        finally:
            zs_pl.close()
    finally:
        clear_unified_hubs()
        clear_p4_planners()
        shutil.rmtree(tdir, ignore_errors=True)
