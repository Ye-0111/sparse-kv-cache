"""Unit & integration tests for Stage P2 FlatSSDBlockStore and HygonTieredKVConnector."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tiered_kv.vllm_ext import install_hygon_vllm_optimizations
from tiered_kv.vllm_ext.flat_ssd_io import (
    FlatSSDBlockStore,
    allocate_aligned_pinned_bytes,
    coalesce_slot_transfers,
)
from tiered_kv.vllm_ext.vllm_tiered_connector import (
    HygonTieredKVConnector,
    clear_tiered_hubs,
)


def _make_nvme_test_dir(tag: str) -> Path:
    root = Path("/workspace/logs/p2_ssd_cache") / f"test_{tag}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_aligned_pinned_allocator_and_extent_coalescing() -> None:
    """Verify 4 KiB pointer alignment, scatter-gather extent coalescing, and interval reuse."""
    backing, view, ptr = allocate_aligned_pinned_bytes(256 * 1024, pin_memory=True)
    assert view.numel() == 256 * 1024
    assert (ptr % 4096) == 0
    assert int(view.data_ptr()) == ptr
    del backing

    # Contiguous SSD slots [5,6,7] and [10,11] with scattered host pointers
    items = [(7, 3000), (5, 1000), (11, 5000), (6, 2000), (10, 4000)]
    extents = coalesce_slot_transfers(items, slot_bytes=256 * 1024, max_coalesce_bytes=4 * 1024 * 1024)
    assert len(extents) == 2
    assert extents[0].start_slot == 5 and extents[0].num_slots == 3
    assert extents[0].host_ptrs == (1000, 2000, 3000)
    assert extents[1].start_slot == 10 and extents[1].num_slots == 2
    assert extents[1].host_ptrs == (4000, 5000)

    # Cap coalescing at 512 KiB (2 slots)
    extents_capped = coalesce_slot_transfers(items, slot_bytes=256 * 1024, max_coalesce_bytes=512 * 1024)
    assert [e.num_slots for e in extents_capped] == [2, 1, 2]

    # Extent allocator & interval coalescing
    tdir = _make_nvme_test_dir("alloc")
    try:
        store = FlatSSDBlockStore(tdir, slot_bytes=256 * 1024, max_slots=32, io_mode="buffered_os_cache", cleanup_on_close=True)
        s_a = store.allocate_extent(4)
        s_b = store.allocate_extent(4)
        s_c = store.allocate_extent(4)
        assert s_a == [0, 1, 2, 3]
        assert s_b == [4, 5, 6, 7]
        assert s_c == [8, 9, 10, 11]
        store.free_slots(s_a)
        store.free_slots(s_b)
        # Adjacent freed extents [0..3] + [4..7] must coalesce into [0..7]
        s_reused = store.allocate_extent(8)
        assert s_reused == [0, 1, 2, 3, 4, 5, 6, 7]
        store.close()
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def test_flat_ssd_odirect_scattered_zero_copy_and_async_handle() -> None:
    """Verify O_DIRECT High-QD scatter-gather read/write into permuted 4K Pinned RAM is bit-exact."""
    tdir = _make_nvme_test_dir("odirect")
    slot_bytes = 256 * 1024
    n_slots = 32
    try:
        store = FlatSSDBlockStore(
            tdir,
            slot_bytes=slot_bytes,
            max_slots=64,
            queue_depth=8,
            max_coalesce_bytes=4 * 1024 * 1024,
            io_mode="o_direct",
            cleanup_on_close=True,
        )
        b_src, v_src, ptr_src = allocate_aligned_pinned_bytes(n_slots * slot_bytes, pin_memory=True)
        b_dst, v_dst, ptr_dst = allocate_aligned_pinned_bytes(n_slots * slot_bytes, pin_memory=True)

        torch.manual_seed(42)
        src_bf16 = v_src.view(torch.bfloat16).view(n_slots, -1)
        src_bf16.copy_(torch.randint(-1000, 1000, src_bf16.shape, dtype=torch.int16).view(torch.bfloat16))
        dst_bf16 = v_dst.view(torch.bfloat16).view(n_slots, -1)
        dst_bf16.zero_()

        # Permuted host pointers + contiguous SSD LBA extent
        ssd_slots = store.allocate_extent(n_slots)
        perm = [(i * 11) % n_slots for i in range(n_slots)]
        w_items = [(ssd_slots[i], ptr_src + i * slot_bytes) for i in range(n_slots)]
        w_handle = store.issue_write_batch(w_items, coalesce=True)
        w_ms = w_handle.wait()
        assert w_ms >= 0.0 and w_handle.is_done()

        r_items = [(ssd_slots[i], ptr_dst + perm[i] * slot_bytes) for i in range(n_slots)]
        r_handle = store.issue_read_batch(r_items, coalesce=True)
        r_ms = r_handle.wait()
        assert r_ms >= 0.0 and r_handle.is_done()

        for i in range(n_slots):
            assert torch.equal(
                src_bf16[i].view(torch.int16),
                dst_bf16[perm[i]].view(torch.int16),
            )

        stats = store.get_stats()
        assert stats["read_bytes"] == n_slots * slot_bytes
        assert stats["write_bytes"] == n_slots * slot_bytes
        assert stats["read_syscalls"] < n_slots  # coalesced into <= 2 scatter-gather extents
        store.close()
        del b_src, b_dst
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def _make_fake_vllm_config(
    *,
    hub_id: str,
    num_layers: int,
    block_size: int,
    ddr_max_blocks: int,
    ssd_max_blocks: int,
    ssd_cache_dir: Path,
    eviction_policy: str = "ref_lru",
    async_clean_ssd: bool = True,
    staging_ring_layers: int = 8,
    stats_out_path: Path | None = None,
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
            kv_connector="HygonTieredKVConnector",
            kv_role="kv_both",
            engine_id=hub_id,
            kv_connector_extra_config={
                "hub_id": hub_id,
                "ddr_max_blocks": ddr_max_blocks,
                "ssd_max_blocks": ssd_max_blocks,
                "ssd_cache_dir": str(ssd_cache_dir),
                "ssd_queue_depth": 4,
                "ssd_io_mode": "o_direct",
                "eviction_policy": eviction_policy,
                "async_clean_ssd": async_clean_ssd,
                "staging_ring_layers": staging_ring_layers,
                "max_batch_blocks": 16,
                "stats_out_path": str(stats_out_path) if stats_out_path else None,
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_tiered_connector_clean_evict_ddr_and_odirect_ssd_bitwise_exact() -> None:
    """Verify HygonTieredKVConnector factory registration, Ref-LRU DDR eviction, and 0.0 bit-exact DDR+SSD restore."""
    install_hygon_vllm_optimizations()
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

    assert "HygonTieredKVConnector" in KVConnectorFactory._registry

    device = torch.device("cuda")
    num_layers, hkv, bs, d = 8, 8, 64, 128
    num_hbm_blocks = 32
    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # Case 1: DDR (cap=6) + Clean-Evict O_DIRECT SSD with Ref-LRU protection
    # ------------------------------------------------------------------
    tdir1 = _make_nvme_test_dir("conn_case1")
    stats_file = tdir1 / "hub_stats.json"
    try:
        cfg = _make_fake_vllm_config(
            hub_id="p2_unit_case1",
            num_layers=num_layers,
            block_size=bs,
            ddr_max_blocks=6,
            ssd_max_blocks=32,
            ssd_cache_dir=tdir1,
            eviction_policy="ref_lru",
            async_clean_ssd=True,
            staging_ring_layers=4,
            stats_out_path=stats_file,
        )
        sched_conn = HygonTieredKVConnector(cfg, KVConnectorRole.SCHEDULER)
        work_conn = HygonTieredKVConnector(cfg, KVConnectorRole.WORKER)
        assert sched_conn.hub is work_conn.hub

        layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
        kv_caches = {
            name: (
                torch.zeros((num_hbm_blocks, hkv, bs, d), dtype=torch.bfloat16, device=device),
                torch.zeros((num_hbm_blocks, hkv, d, bs), dtype=torch.bfloat16, device=device),
            )
            for name in layer_names
        }
        work_conn.register_kv_caches(kv_caches)

        # Populate ground-truth blocks 0..11 in GPU blocks 0..11
        toks_req0 = list(range(1000, 1000 + 12 * bs + 1))  # 12 full blocks + 1 tail token
        gt_k = [torch.randn((12, hkv, bs, d), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        gt_v = [torch.randn((12, hkv, d, bs), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        for l_i, name in enumerate(layer_names):
            kv_caches[name][0][:12].copy_(gt_k[l_i])
            kv_caches[name][1][:12].copy_(gt_v[l_i])

        # Step A: Save first 4 blocks (0..3) in new_req, then blocks 4..7 in chunked cached_req
        req0 = _make_mock_request("req0", toks_req0)
        assert sched_conn.get_num_new_matched_tokens(req0, 0) == (0, False)
        sched_conn.update_state_after_alloc(req0, _make_mock_blocks([0, 1, 2, 3]), 0)
        so_0 = SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id="req0",
                    prompt_token_ids=toks_req0,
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
        meta_0 = sched_conn.build_connector_meta(so_0)
        assert len(meta_0.save_blocks) == 4 and len(meta_0.load_blocks) == 0
        work_conn.bind_connector_metadata(meta_0)
        work_conn.start_load_kv(SimpleNamespace())
        for l_i, name in enumerate(layer_names):
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        # Chunk 2: Save blocks 4..5 (fits DDR cap=6 alongside 0..3)
        so_1 = SchedulerOutput(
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
        meta_1 = sched_conn.build_connector_meta(so_1)
        assert len(meta_1.save_blocks) == 2
        work_conn.bind_connector_metadata(meta_1)
        work_conn.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        # Touch blocks 0..3 via a second request match so Ref-LRU marks 0..3 as shared prefix (ref_count>=2)
        toks_touch = toks_req0[: 4 * bs] + [99999]
        req_touch = _make_mock_request("req_touch", toks_touch)
        matched_toks, is_async = sched_conn.get_num_new_matched_tokens(req_touch, 0)
        assert matched_toks == 4 * bs and not is_async
        sched_conn.update_state_after_alloc(req_touch, _make_mock_blocks([20, 21, 22, 23, 24]), matched_toks)
        # Clear pending load for req_touch by finishing it without running forward
        sched_conn.request_finished(req_touch, [])

        # Chunk 3: Save blocks 6..7 -> overflows DDR (6 slots), MUST evict private blocks 4..5 via Clean-Evict
        # while protecting shared prefix 0..3 in DDR!
        so_2 = SchedulerOutput(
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
        meta_2 = sched_conn.build_connector_meta(so_2)
        assert len(meta_2.save_blocks) == 2
        work_conn.bind_connector_metadata(meta_2)
        work_conn.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        st_mid = work_conn.hub.get_stats()
        assert st_mid["shared_prefix_blocks_in_ddr"] == 4
        assert st_mid["clean_evict_drops"] >= 2

        # Now wipe GPU KV cache and restore ALL 8 blocks (0..3 from DDR + 4..7 from O_DIRECT SSD)
        # into permuted GPU block IDs [19, 18, 17, 16, 15, 14, 13, 12]
        for name in layer_names:
            kv_caches[name][0].zero_()
            kv_caches[name][1].zero_()

        toks_replay = toks_req0[: 8 * bs + 1]
        req_replay = _make_mock_request("req_replay", toks_replay)
        m_toks, is_async = sched_conn.get_num_new_matched_tokens(req_replay, 0)
        assert m_toks == 8 * bs and not is_async
        dst_blks = [19, 18, 17, 16, 15, 14, 13, 12, 11]
        sched_conn.update_state_after_alloc(req_replay, _make_mock_blocks(dst_blks), m_toks)
        so_rep = SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id="req_replay",
                    prompt_token_ids=toks_replay,
                    mm_inputs=[],
                    mm_hashes=[],
                    mm_positions=[],
                    sampling_params=None,
                    pooling_params=None,
                    block_ids=(dst_blks,),
                    num_computed_tokens=m_toks,
                    lora_request=None,
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={"req_replay": 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        meta_rep = sched_conn.build_connector_meta(so_rep)
        assert len(meta_rep.load_blocks) == 8
        work_conn.bind_connector_metadata(meta_rep)
        work_conn.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work_conn.wait_for_layer_load(name)
            work_conn.save_kv_layer(name, kv_caches[name], SimpleNamespace())
        work_conn.wait_for_save()
        work_conn.clear_connector_metadata()

        torch.cuda.synchronize()
        for l_i, name in enumerate(layer_names):
            for orig_b in range(8):
                dst_b = dst_blks[orig_b]
                assert (kv_caches[name][0][dst_b] - gt_k[l_i][orig_b]).abs().max().item() == 0.0
                assert (kv_caches[name][1][dst_b] - gt_v[l_i][orig_b]).abs().max().item() == 0.0

        st_end = work_conn.hub.get_stats()
        assert st_end["blocks_loaded_ddr"] == 6
        assert st_end["blocks_loaded_ssd"] == 2
        assert stats_file.exists()
    finally:
        clear_tiered_hubs()
        shutil.rmtree(tdir1, ignore_errors=True)

    # ------------------------------------------------------------------
    # Case 2: Pure Ring-Buffered O_DIRECT SSD mode (ddr_max_blocks=0, staging_ring_layers=3 < 8)
    # ------------------------------------------------------------------
    tdir2 = _make_nvme_test_dir("conn_case2")
    try:
        cfg2 = _make_fake_vllm_config(
            hub_id="p2_unit_case2",
            num_layers=num_layers,
            block_size=bs,
            ddr_max_blocks=0,
            ssd_max_blocks=16,
            ssd_cache_dir=tdir2,
            staging_ring_layers=3,
        )
        sched2 = HygonTieredKVConnector(cfg2, KVConnectorRole.SCHEDULER)
        work2 = HygonTieredKVConnector(cfg2, KVConnectorRole.WORKER)

        layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
        kv_caches2 = {
            name: (
                torch.zeros((16, hkv, bs, d), dtype=torch.bfloat16, device=device),
                torch.zeros((16, hkv, d, bs), dtype=torch.bfloat16, device=device),
            )
            for name in layer_names
        }
        work2.register_kv_caches(kv_caches2)

        gt_k2 = [torch.randn((6, hkv, bs, d), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        gt_v2 = [torch.randn((6, hkv, d, bs), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        for l_i, name in enumerate(layer_names):
            kv_caches2[name][0][:6].copy_(gt_k2[l_i])
            kv_caches2[name][1][:6].copy_(gt_v2[l_i])

        toks6 = list(range(5000, 5000 + 6 * bs + 1))
        r_save = _make_mock_request("r_save", toks6)
        assert sched2.get_num_new_matched_tokens(r_save, 0) == (0, False)
        sched2.update_state_after_alloc(r_save, _make_mock_blocks([0, 1, 2, 3, 4, 5, 6]), 0)
        so_s = SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id="r_save",
                    prompt_token_ids=toks6,
                    mm_inputs=[],
                    mm_hashes=[],
                    mm_positions=[],
                    sampling_params=None,
                    pooling_params=None,
                    block_ids=([0, 1, 2, 3, 4, 5, 6],),
                    num_computed_tokens=0,
                    lora_request=None,
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={"r_save": 6 * bs},
            total_num_scheduled_tokens=6 * bs,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        m_s = sched2.build_connector_meta(so_s)
        work2.bind_connector_metadata(m_s)
        work2.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work2.wait_for_layer_load(name)
            work2.save_kv_layer(name, kv_caches2[name], SimpleNamespace())
        work2.wait_for_save()
        work2.clear_connector_metadata()

        for name in layer_names:
            kv_caches2[name][0].zero_()
            kv_caches2[name][1].zero_()

        r_load = _make_mock_request("r_load", toks6)
        mt, _ = sched2.get_num_new_matched_tokens(r_load, 0)
        assert mt == 6 * bs
        dst6 = [15, 13, 11, 9, 7, 6, 8]
        sched2.update_state_after_alloc(r_load, _make_mock_blocks(dst6), mt)
        so_l = SchedulerOutput(
            scheduled_new_reqs=[
                NewRequestData(
                    req_id="r_load",
                    prompt_token_ids=toks6,
                    mm_inputs=[],
                    mm_hashes=[],
                    mm_positions=[],
                    sampling_params=None,
                    pooling_params=None,
                    block_ids=(dst6,),
                    num_computed_tokens=mt,
                    lora_request=None,
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={"r_load": 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0],
            finished_req_ids=set(),
            free_encoder_input_ids=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
        )
        m_l = sched2.build_connector_meta(so_l)
        work2.bind_connector_metadata(m_l)
        work2.start_load_kv(SimpleNamespace())
        for name in layer_names:
            work2.wait_for_layer_load(name)
            work2.save_kv_layer(name, kv_caches2[name], SimpleNamespace())
        work2.wait_for_save()
        work2.clear_connector_metadata()

        torch.cuda.synchronize()
        for l_i, name in enumerate(layer_names):
            for orig_b in range(6):
                db = dst6[orig_b]
                assert (kv_caches2[name][0][db] - gt_k2[l_i][orig_b]).abs().max().item() == 0.0
                assert (kv_caches2[name][1][db] - gt_v2[l_i][orig_b]).abs().max().item() == 0.0

        st2 = work2.hub.get_stats()
        assert st2["blocks_loaded_ddr"] == 0 and st2["blocks_loaded_ssd"] == 6
    finally:
        clear_tiered_hubs()
        shutil.rmtree(tdir2, ignore_errors=True)
