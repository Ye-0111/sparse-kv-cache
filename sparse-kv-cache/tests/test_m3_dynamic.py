"""Unit tests for Stage M3: Quest scoring, summaries, adaptive fallback, Ref-LRU, and prefix cache."""

from __future__ import annotations

from pathlib import Path

import torch

from tiered_kv import (
    BlockSelector,
    BlockState,
    BlockTable,
    HBMFixedPool,
    InferenceProfiler,
    PinnedRAMPool,
    PrefixBlockCache,
    RefLRUEvictor,
    TieredBlockManager,
    TieredKVConfig,
    score_quest_upper_bound,
)


def test_quest_upper_bound_exact_match_elementwise() -> None:
    torch.manual_seed(123)
    num_blocks = 12
    num_q_heads = 32
    num_kv_heads = 8
    block_size = 16
    head_dim = 128

    keys = torch.randn((num_blocks, num_kv_heads, block_size, head_dim), dtype=torch.bfloat16)
    # Plant a strongly aligned salient needle inside block 5 for query group 0
    q = torch.randn((1, num_q_heads, 1, head_dim), dtype=torch.bfloat16)
    keys[5, 0, 3, :] = q[0, 0, 0, :] * 4.0

    k_min = keys.amin(dim=-2)
    k_max = keys.amax(dim=-2)

    q_2d = q.reshape(num_q_heads, head_dim).float()
    q_grouped = q_2d.view(num_kv_heads, num_q_heads // num_kv_heads, head_dim)
    ref_heads = torch.where(
        q_grouped.unsqueeze(0) >= 0,
        q_grouped.unsqueeze(0) * k_max.unsqueeze(2).float(),
        q_grouped.unsqueeze(0) * k_min.unsqueeze(2).float(),
    ).sum(dim=-1).reshape(num_blocks, num_q_heads)

    scores_max = score_quest_upper_bound(q, k_min, k_max, score_agg="max")
    scores_mean = score_quest_upper_bound(q, k_min, k_max, score_agg="mean")

    assert torch.allclose(scores_max, ref_heads.amax(dim=-1), atol=1e-5, rtol=1e-5)
    assert torch.allclose(scores_mean, ref_heads.mean(dim=-1), atol=1e-5, rtol=1e-5)
    assert int(torch.argmax(scores_max).item()) == 5


def test_block_table_summaries_prefill_and_decode_seal() -> None:
    torch.manual_seed(7)
    bs, h_kv, head_dim = 16, 8, 64
    num_layers = 4
    tokens = list(range(bs * 3 - 1))  # 2 full SEALED blocks + 15-token WRITING_TAIL

    for sum_layers in (1, num_layers):
        bt = BlockTable(
            block_size=bs,
            seq_id=0,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            summary_layers=sum_layers,
            dtype=torch.bfloat16,
            device="cpu",
        )
        bt.register_prefill_blocks(tokens, [-1, -1, -1])

        layer_kv_list = [
            (
                torch.randn((1, h_kv, len(tokens), head_dim), dtype=torch.bfloat16),
                torch.randn((1, h_kv, len(tokens), head_dim), dtype=torch.bfloat16),
            )
            for _ in range(num_layers)
        ]
        bt.record_prefill_summaries_from_kv_list(layer_kv_list)

        assert bt.blocks[0].state == BlockState.SEALED
        assert bt.blocks[1].state == BlockState.SEALED
        assert bt.blocks[2].state == BlockState.WRITING_TAIL
        assert bt.blocks[2].k_min is None

        for b in (0, 1):
            k_min_l, k_max_l = bt.get_layer_summary_views(sum_layers - 1, 2)
            src = layer_kv_list[sum_layers - 1][0][0, :, b * bs : (b + 1) * bs, :]
            assert torch.equal(k_min_l[b], src.amin(dim=-2))
            assert torch.equal(k_max_l[b], src.amax(dim=-2))

        # Commit 1 more token -> block 2 seals -> summarize block 2
        tail_block_k = torch.randn((sum_layers, h_kv, bs, head_dim), dtype=torch.bfloat16)
        tail, sealed_now = bt.commit_decode_token(999, step=1)
        assert sealed_now and tail.logical_block_id == 2
        bt.record_sealed_block_summary(2, tail_block_k)
        assert bt.blocks[2].k_min is not None
        k_min_3, k_max_3 = bt.get_layer_summary_views(sum_layers - 1, 3)
        assert torch.equal(k_min_3[2], tail_block_k[sum_layers - 1].amin(dim=-2))
        assert torch.equal(k_max_3[2], tail_block_k[sum_layers - 1].amax(dim=-2))


def test_adaptive_full_fallback_and_inflection() -> None:
    torch.manual_seed(11)
    bs, h_kv, h_q, d = 16, 4, 8, 32
    bt = BlockTable(block_size=bs, seq_id=0, num_kv_heads=h_kv, head_dim=d)
    tokens = list(range(bs * 5))  # 5 sealed blocks (80 tokens)
    bt.register_prefill_blocks(tokens, list(range(5)))
    k_list = [
        (torch.randn((1, h_kv, len(tokens), d), dtype=torch.bfloat16), torch.zeros((1, h_kv, len(tokens), d), dtype=torch.bfloat16))
    ]
    bt.record_prefill_summaries_from_kv_list(k_list)

    cfg = TieredKVConfig(
        hbm_max_blocks=6,
        ram_max_blocks=8,
        selection_policy="dynamic_layer0",
        adaptive_full_fallback=True,
        sink_blocks=1,
        recent_window_blocks=1,
        k_budget=3,
    )
    sel = BlockSelector()
    q = torch.randn((1, h_q, 1, d), dtype=torch.bfloat16)

    # Opening block 5 -> total=6 <= hbm_max_blocks=6 -> full fallback
    assert sel.should_fallback_to_full(bt, cfg, include_new_tail_id=5) is True
    assert sel.select(bt, cfg, include_new_tail_id=5, query_post_rope=q) == [0, 1, 2, 3, 4, 5]

    # Seal block 5 (total=6 -> still fits), then open block 6 (total=7 > 6 -> sparse k_budget=3)
    bt.open_new_tail_block(hbm_slot=5, step=1)
    for idx in range(bs):
        bt.commit_decode_token(idx, step=1 + idx)
    bt.record_sealed_block_summary(5, torch.randn((1, h_kv, bs, d), dtype=torch.bfloat16))

    assert sel.should_fallback_to_full(bt, cfg, include_new_tail_id=6) is False
    picked = sel.select(bt, cfg, include_new_tail_id=6, query_post_rope=q)
    assert len(picked) == 3
    assert picked[0] == 0 and picked[-1] == 6


def test_ref_lru_evictor_protects_shared_prefix_over_private_blocks(tmp_path: Path) -> None:
    nl, nkh, bs, d = 2, 2, 16, 32
    block_bytes = nl * 2 * nkh * bs * d * 2
    hbm = HBMFixedPool(nl, nkh, max_blocks=3, block_size=bs, head_dim=d, device="cpu")
    ram = PinnedRAMPool(nl, nkh, max_blocks=2, block_size=bs, head_dim=d, pin_memory=False)
    prof = InferenceProfiler(device="cpu")
    evictor = RefLRUEvictor(sink_blocks=1)
    pcache = PrefixBlockCache()
    bt = BlockTable(block_size=bs, seq_id=1, num_kv_heads=nkh, head_dim=d)
    mgr = TieredBlockManager(
        bt,
        hbm,
        ram,
        None,
        evictor,
        prof,
        sink_blocks=1,
        all_blocks_fn=lambda: pcache.all_blocks,
    )

    from tiered_kv import BlockMeta

    # Active request is seq_id=1. Block 0 is sink (pinned), Block 1 is shared prefix (old access step=1),
    # Block 2 is recent private block of active request (step=5), Block 3 is dead private block of seq_id=0 (step=8).
    m0 = BlockMeta(0, seq_id=0, state=BlockState.SEALED, hbm_slot=hbm.allocate_slot(), resident_tiers={"HBM"}, last_access_step=1, ref_count=2, is_shared_prefix=True)
    m1 = BlockMeta(1, seq_id=0, state=BlockState.SEALED, hbm_slot=hbm.allocate_slot(), resident_tiers={"HBM"}, last_access_step=1, ref_count=2, is_shared_prefix=True)
    m2 = BlockMeta(2, seq_id=1, state=BlockState.SEALED, hbm_slot=hbm.allocate_slot(), resident_tiers={"HBM"}, last_access_step=5, ref_count=1, is_shared_prefix=False)
    m3 = BlockMeta(3, seq_id=0, state=BlockState.SEALED, ram_slot=ram.allocate_slot(), resident_tiers={"RAM"}, last_access_step=8, ref_count=1, is_shared_prefix=False)
    m4 = BlockMeta(4, seq_id=0, state=BlockState.SEALED, ram_slot=ram.allocate_slot(), resident_tiers={"RAM"}, last_access_step=2, ref_count=3, is_shared_prefix=True)
    for m in (m0, m1, m2, m3, m4):
        pcache.all_blocks.append(m)

    # HBM victim must be unshared active private block m2, NOT older shared block m1.
    assert evictor.select_hbm_victim(pcache.all_blocks, active_seq_id=1) is m2
    # RAM victim must be dead private block m3 even though shared m4 has earlier last_access_step.
    assert evictor.select_ram_victim(pcache.all_blocks, active_seq_id=1) is m3
    assert block_bytes > 0 and mgr is not None


def test_prefix_block_cache_chained_hash_matching() -> None:
    bs = 16
    bt1 = BlockTable(block_size=bs, seq_id=0, num_kv_heads=2, head_dim=16)
    prompt1 = [100 + i for i in range(bs * 3)]  # Exact 48 tokens (3 SEALED blocks)
    bt1.register_prefill_blocks(prompt1, [0, 1, 2])

    cache = PrefixBlockCache()
    for b in bt1.blocks:
        cache.register_block(b)

    # Identical 48-token prompt must leave >= 1 suffix token -> matches 2 blocks (32 tokens)
    cache.global_step = 5
    m_exact = cache.match_prefix(prompt1, bs)
    assert [m.logical_block_id for m in m_exact] == [0, 1]
    assert all(m.ref_count == 2 and m.is_shared_prefix and m.last_access_step == 5 for m in m_exact)

    # 3 blocks + 8 suffix tokens -> matches all 3 cached blocks
    prompt2 = prompt1 + [900 + i for i in range(8)]
    cache.global_step = 9
    m_ext = cache.match_prefix(prompt2, bs)
    assert [m.logical_block_id for m in m_ext] == [0, 1, 2]
    assert bt1.blocks[0].ref_count == 3 and bt1.blocks[2].ref_count == 2

    # Diverge inside block 1 -> only matches block 0
    prompt_div = list(prompt2)
    prompt_div[bs + 2] = 7777
    m_div = cache.match_prefix(prompt_div, bs)
    assert [m.logical_block_id for m in m_div] == [0]
