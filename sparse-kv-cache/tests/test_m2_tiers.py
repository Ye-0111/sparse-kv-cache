"""Unit tests for M2 modules: PinnedRAMPool, NVMeSSDStore, LRUEvictor, TieredBlockManager, BlockSelector."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tiered_kv import (
    BlockSelector,
    BlockState,
    BlockTable,
    HBMFixedPool,
    InferenceProfiler,
    LRUEvictor,
    NVMeSSDStore,
    PinnedRAMPool,
    TieredBlockManager,
    TieredKVConfig,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_hbm_pinned_ram_roundtrip(device: str) -> None:
    num_layers, num_kv_heads, block_size, head_dim = 4, 8, 16, 128
    hbm = HBMFixedPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        max_blocks=4,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    ram = PinnedRAMPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        max_blocks=3,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        pin_memory=(device == "cuda"),
    )
    if device == "cuda":
        assert ram.pool is not None and ram.pool.is_pinned()
        assert ram.get_slot_tensor(0).data_ptr() % 4096 == 0

    torch.manual_seed(7)
    ref = torch.randn((num_layers, 2, num_kv_heads, block_size, head_dim), dtype=torch.bfloat16)
    hbm_slot = hbm.allocate_slot()
    ram_slot = ram.allocate_slot()
    hbm.load_block(hbm_slot, ref.to(device))

    hbm.copy_slot_to_host(hbm_slot, ram.get_slot_tensor(ram_slot))
    assert torch.equal(ram.get_slot_tensor(ram_slot), ref)

    hbm_slot_2 = hbm.allocate_slot()
    hbm.copy_slot_from_host(hbm_slot_2, ram.get_slot_tensor(ram_slot))
    assert torch.equal(hbm.extract_block(hbm_slot_2).cpu(), ref)


@pytest.mark.parametrize("io_mode", ["o_direct_cold", "posix_fadvise_cold", "buffered_os_cache"])
def test_nvme_ssd_store_all_io_modes_and_cleanup(tmp_path: Path, io_mode: str) -> None:
    # Match Qwen3 block geometry so block_bytes (2.25 MiB) is an exact multiple of 4096 bytes.
    num_layers, num_kv_heads, block_size, head_dim = 36, 8, 16, 128
    block_bytes = num_layers * 2 * num_kv_heads * block_size * head_dim * 2
    ssd_dir = tmp_path / f"ssd_{io_mode}"
    store = NVMeSSDStore(cache_dir=ssd_dir, block_bytes=block_bytes, io_mode=io_mode)

    try:
        ram = PinnedRAMPool(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            max_blocks=2,
            block_size=block_size,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            pin_memory=torch.cuda.is_available(),
        )
        torch.manual_seed(99)
        blk0 = torch.randn((num_layers, 2, num_kv_heads, block_size, head_dim), dtype=torch.bfloat16)
        blk1 = torch.randn((num_layers, 2, num_kv_heads, block_size, head_dim), dtype=torch.bfloat16)
        ram.get_slot_tensor(0).copy_(blk0)
        ram.get_slot_tensor(1).copy_(blk1)

        s0 = store.allocate_slot()
        s1 = store.allocate_slot()
        assert (s0, s1) == (0, 1)
        store.write_block(s0, ram.get_slot_tensor(0))
        store.write_block(s1, ram.get_slot_tensor(1))

        # Read back into cleared slot (pinned / aligned) and unaligned CPU tensor (bounce path)
        ram.get_slot_tensor(0).zero_()
        store.read_block(s1, ram.get_slot_tensor(0))
        assert torch.equal(ram.get_slot_tensor(0), blk1)

        unaligned_dst = torch.empty_like(blk0)
        store.read_block(s0, unaligned_dst)
        assert torch.equal(unaligned_dst, blk0)

        store.free_slot(s0)
        assert store.allocate_slot() == s0
    finally:
        store.cleanup(remove_dir=True)
    assert not ssd_dir.exists()


def test_tiered_block_manager_hard_pins_and_swap_lifecycle(tmp_path: Path) -> None:
    num_layers, num_kv_heads, block_size, head_dim = 36, 8, 16, 128
    device = "cuda" if torch.cuda.is_available() else "cpu"
    block_bytes = num_layers * 2 * num_kv_heads * block_size * head_dim * 2
    ssd_dir = tmp_path / "ssd_mgr"

    hbm = HBMFixedPool(num_layers, num_kv_heads, max_blocks=6, block_size=block_size, head_dim=head_dim, device=device)
    ram = PinnedRAMPool(num_layers, num_kv_heads, max_blocks=2, block_size=block_size, head_dim=head_dim, pin_memory=(device == "cuda"))
    ssd = NVMeSSDStore(ssd_dir, block_bytes=block_bytes, io_mode="o_direct_cold")
    profiler = InferenceProfiler(device=device)
    evictor = LRUEvictor(sink_blocks=2)
    bt = BlockTable(block_size=block_size, seq_id=0)
    mgr = TieredBlockManager(bt, hbm, ram, ssd, evictor, profiler, sink_blocks=2)

    try:
        # 10 blocks total: 0..1 sinks, 2..8 sealed middle, 9 open partial tail
        tokens = list(range(10 * block_size - 3))
        bt.register_prefill_blocks(tokens, [-1] * 10)
        assert bt.blocks[-1].state == BlockState.WRITING_TAIL

        torch.manual_seed(11)
        refs = [
            torch.randn((num_layers, 2, num_kv_heads, block_size, head_dim), dtype=torch.bfloat16)
            for _ in range(10)
        ]

        # Offload blocks 2..5 (oldest first -> 2,3 spill to SSD, 4,5 remain in RAM), keep 0,1,6,7,8,9 in HBM
        for bid in [2, 3, 4, 5]:
            stage_gpu = refs[bid].to(device)
            mgr._demote_stage_to_lower_tiers(bt.blocks[bid], stage_gpu)
        for bid in [0, 1, 6, 7, 8, 9]:
            slot = hbm.allocate_slot()
            hbm.load_block(slot, refs[bid].to(device))
            bt.blocks[bid].hbm_slot = slot
            bt.blocks[bid].resident_tiers.add("HBM")

        assert bt.blocks[2].ssd_offset is not None and bt.blocks[2].ram_slot == -1
        assert bt.blocks[4].ram_slot >= 0 and bt.blocks[4].hbm_slot == -1

        # Verify hard pinning refuses evicting sinks or tail
        mgr.set_step_pins([0, 1, 6, 7, 8, 9])
        with pytest.raises(RuntimeError):
            evictor.select_hbm_victim(bt.blocks)

        # Swap in block 4 (RAM hit) and block 2 (SSD hit), pinning sinks + block 9 + targets
        profiler.start_decode_step()
        selected = [0, 1, 2, 4, 8, 9]
        mgr.set_step_pins(selected)
        mgr.ensure_blocks_in_hbm(selected, step=1)
        mgr.clear_step_pins()

        assert profiler.ram_hits == 1
        assert profiler.ssd_hits == 1
        assert profiler.hbm_slot_reuse_count == 2
        assert bt.blocks[2].hbm_slot >= 0 and bt.blocks[4].hbm_slot >= 0
        assert torch.equal(hbm.extract_block(bt.blocks[2].hbm_slot).cpu(), refs[2])
        assert torch.equal(hbm.extract_block(bt.blocks[4].hbm_slot).cpu(), refs[4])
        # Tail block 9 and sink blocks 0,1 must never have been evicted
        assert bt.blocks[0].hbm_slot >= 0 and bt.blocks[1].hbm_slot >= 0 and bt.blocks[9].hbm_slot >= 0
    finally:
        ssd.cleanup(remove_dir=True)


def test_block_selector_sliding_window_and_anchors() -> None:
    bt = BlockTable(block_size=16, seq_id=0)
    bt.register_prefill_blocks(list(range(16 * 20 - 5)), list(range(20)))  # 20 blocks (0..19)
    cfg = TieredKVConfig(
        hbm_max_blocks=12,
        selection_policy="sliding_window",
        sink_blocks=4,
        recent_window_blocks=4,
        anchor_block_ids=(7,),
    )
    sel = BlockSelector()
    # Active tail is 19 -> sinks 0..3, anchor 7, recent 15..18, tail 19
    picked = sel.select(bt, cfg, extra_anchor_block_ids=[10])
    assert picked == [0, 1, 2, 3, 7, 10, 15, 16, 17, 18, 19]

    # When opening a new tail block 20
    picked_new = sel.select(bt, cfg, include_new_tail_id=20, extra_anchor_block_ids=[10])
    assert picked_new == [0, 1, 2, 3, 7, 10, 16, 17, 18, 19, 20]
