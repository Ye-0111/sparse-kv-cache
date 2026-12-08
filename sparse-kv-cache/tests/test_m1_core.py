"""Unit tests for M1 core modules: config, BlockTable, and HBMFixedPool."""

from __future__ import annotations

import pytest
import torch

from tiered_kv import (
    BlockState,
    BlockTable,
    HBMFixedPool,
    ModelKVSpec,
    TieredKVConfig,
    compute_prefix_hash,
)


def test_config_kv_ledger_and_validation() -> None:
    spec = ModelKVSpec()
    assert spec.num_kv_groups == 4
    assert spec.bytes_per_token == 147_456
    assert spec.bytes_per_block == 2_359_296
    assert spec.bytes_per_block / (1024 ** 2) == pytest.approx(2.25)

    with pytest.raises(ValueError):
        ModelKVSpec(num_attention_heads=30, num_kv_heads=8)
    with pytest.raises(ValueError):
        ModelKVSpec(dtype="int4")

    cfg = TieredKVConfig.from_dict(
        {
            "model_path": "/models/Qwen3-8B",
            "hbm_max_blocks": 64,
            "kv_spec": {"block_size": 16},
        }
    )
    assert cfg.hbm_max_blocks == 64
    assert cfg.kv_spec.bytes_per_block == 2_359_296
    with pytest.raises(ValueError):
        TieredKVConfig(hbm_max_blocks=0)


def test_block_table_exact_and_partial_tail_lifecycle() -> None:
    # 1) Exact multiple: 512 tokens = 32 full blocks
    bt_exact = BlockTable(block_size=16, seq_id=1)
    tokens_512 = list(range(100, 612))
    bt_exact.register_prefill_blocks(tokens_512, list(range(32)))
    assert len(bt_exact) == 32
    assert bt_exact.total_tokens == 512
    assert all(b.state == BlockState.SEALED and b.prefix_hash is not None for b in bt_exact.blocks)
    assert bt_exact.needs_new_tail_block() is True

    sealed_steps = []
    for step in range(1, 65):
        if bt_exact.needs_new_tail_block():
            bt_exact.open_new_tail_block(hbm_slot=32 + len(bt_exact) - 32, step=step)
        _, sealed_now = bt_exact.commit_decode_token(token_id=2000 + step, step=step)
        if sealed_now:
            sealed_steps.append(step)

    assert bt_exact.total_tokens == 576
    assert len(bt_exact) == 36
    assert sealed_steps == [16, 32, 48, 64]
    assert all(b.state == BlockState.SEALED and b.prefix_hash is not None for b in bt_exact.blocks)

    # 2) Partial tail: 505 tokens = 31 SEALED + 1 WRITING_TAIL (9 tokens)
    bt_part = BlockTable(block_size=16, seq_id=2)
    tokens_505 = list(range(100, 605))
    bt_part.register_prefill_blocks(tokens_505, list(range(32)))
    assert len(bt_part) == 32
    assert bt_part.total_tokens == 505
    assert bt_part.blocks[-1].state == BlockState.WRITING_TAIL
    assert bt_part.blocks[-1].num_valid_tokens == 9
    assert bt_part.blocks[-1].prefix_hash is None
    assert bt_part.needs_new_tail_block() is False

    sealed_steps_part = []
    opened_steps_part = []
    next_slot = 32
    for step in range(1, 65):
        if bt_part.needs_new_tail_block():
            bt_part.open_new_tail_block(hbm_slot=next_slot, step=step)
            next_slot += 1
            opened_steps_part.append(step)
        _, sealed_now = bt_part.commit_decode_token(token_id=3000 + step, step=step)
        if sealed_now:
            sealed_steps_part.append(step)

    assert bt_part.total_tokens == 569
    assert len(bt_part) == 36
    assert sealed_steps_part == [7, 23, 39, 55]
    assert opened_steps_part == [8, 24, 40, 56]
    assert bt_part.blocks[-1].state == BlockState.WRITING_TAIL
    assert bt_part.blocks[-1].num_valid_tokens == 9
    assert bt_part.blocks[-1].prefix_hash is None
    assert all(b.state == BlockState.SEALED and b.prefix_hash is not None for b in bt_part.blocks[:-1])

    # Chained hash determinism and prefix sensitivity
    h_a = compute_prefix_hash(None, [1, 2, 3])
    h_b = compute_prefix_hash(None, [1, 2, 3])
    h_c = compute_prefix_hash("prev", [1, 2, 3])
    assert h_a == h_b and h_a != h_c


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_hbm_fixed_pool_noncontiguous_write_gather_and_extract(device: str) -> None:
    num_layers, num_kv_heads, max_blocks, block_size, head_dim = 2, 4, 12, 16, 8
    pool = HBMFixedPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        max_blocks=max_blocks,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    assert pool.pool_bytes == num_layers * 2 * num_kv_heads * max_blocks * block_size * head_dim * 2

    # Prefill 41 tokens (2 full blocks + 9-token partial tail) into scrambled HBM slots
    seq_len = 41
    prefill_slots = [7, 2, 10]
    for s in prefill_slots:
        pool._free_slots.remove(s)
        pool._used_slots.add(s)

    torch.manual_seed(123)
    ref_k = []
    ref_v = []
    for l in range(num_layers):
        kl = torch.randn((1, num_kv_heads, seq_len, head_dim), dtype=torch.bfloat16, device=device)
        vl = torch.randn((1, num_kv_heads, seq_len, head_dim), dtype=torch.bfloat16, device=device)
        pool.write_prefill_layer(l, kl, vl, prefill_slots)
        ref_k.append(kl)
        ref_v.append(vl)

    # Decode 10 tokens: finishes block 2 (7 tokens -> 16) then opens block 3 (3 tokens)
    new_slot = pool.allocate_slot()
    active_slots = prefill_slots + [new_slot]
    for step in range(10):
        if step < 7:
            write_slot, write_offset = prefill_slots[-1], 9 + step
            used_slots = prefill_slots
            last_valid = 9 + step + 1
        else:
            write_slot, write_offset = new_slot, step - 7
            used_slots = active_slots
            last_valid = (step - 7) + 1

        slots_tensor = torch.tensor(used_slots, device=device, dtype=torch.long)
        for l in range(num_layers):
            kt = torch.randn((1, num_kv_heads, 1, head_dim), dtype=torch.bfloat16, device=device)
            vt = torch.randn((1, num_kv_heads, 1, head_dim), dtype=torch.bfloat16, device=device)
            ref_k[l] = torch.cat([ref_k[l], kt], dim=2)
            ref_v[l] = torch.cat([ref_v[l], vt], dim=2)
            pool.write_token_layer(l, kt, vt, write_slot, write_offset)

            gk, gv = pool.gather_layer(l, slots_tensor, last_valid)
            assert torch.equal(gk, ref_k[l])
            assert torch.equal(gv, ref_v[l])

    # Check extract_block / load_block roundtrip on slot 2 into slot 11
    blk = pool.extract_block(2)
    assert tuple(blk.shape) == (num_layers, 2, num_kv_heads, block_size, head_dim)
    assert blk.is_contiguous()
    dst_slot = pool.allocate_slot()
    pool.load_block(dst_slot, blk)
    assert torch.equal(pool.extract_block(dst_slot), blk)

    pool.free_slot(dst_slot)
    with pytest.raises(ValueError):
        pool.free_slot(dst_slot)
