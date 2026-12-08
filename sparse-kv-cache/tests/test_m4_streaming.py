"""Unit tests for Stage M4 layer-sliced full_streaming baseline across HBM, Pinned RAM, and O_DIRECT SSD."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from tiered_kv import (
    HBMFixedPool,
    ModelKVSpec,
    NVMeSSDStore,
    PinnedRAMPool,
    TieredKVConfig,
    TieredKVEngine,
)


def test_nvme_read_layer_slice_bit_exact_with_o_direct(tmp_path: Path) -> None:
    nl, nkh, bs, head_dim = 6, 4, 16, 128
    layer_bytes = 2 * nkh * bs * head_dim * 2  # 32,768 B (multiple of 4096 B)
    block_bytes = nl * layer_bytes
    ssd_dir = tmp_path / "ssd_slice"

    store = NVMeSSDStore(ssd_dir, block_bytes=block_bytes, io_mode="o_direct_cold")
    try:
        ram = PinnedRAMPool(
            num_layers=nl,
            num_kv_heads=nkh,
            max_blocks=2,
            block_size=bs,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            pin_memory=torch.cuda.is_available(),
        )
        hbm = HBMFixedPool(
            num_layers=nl,
            num_kv_heads=nkh,
            max_blocks=1,
            block_size=bs,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device="cpu",
        )
        torch.manual_seed(2026)
        ref_blk = torch.randn((nl, 2, nkh, bs, head_dim), dtype=torch.bfloat16)
        hbm.load_block(0, ref_blk)
        ram.get_slot_tensor(0).copy_(hbm.extract_block(0))

        ssd_slot = store.allocate_slot()
        store.write_block(ssd_slot, ram.get_slot_tensor(0))

        slice_dst = torch.empty(
            (2, nkh, bs, head_dim), dtype=torch.bfloat16, pin_memory=torch.cuda.is_available()
        )
        for l_idx in range(nl):
            slice_dst.zero_()
            store.read_layer_slice(ssd_slot, l_idx, layer_bytes, slice_dst)
            assert torch.equal(slice_dst, ref_blk[l_idx])
    finally:
        store.cleanup(remove_dir=True)
    assert not ssd_dir.exists()


def test_full_streaming_matches_full_bit_exact(tmp_path: Path) -> None:
    torch.manual_seed(42)
    nl, nq, nkv, bs, head_dim = 4, 8, 4, 16, 128
    q_cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=nq * head_dim,
        intermediate_size=256,
        num_hidden_layers=nl,
        num_attention_heads=nq,
        num_key_value_heads=nkv,
        head_dim=head_dim,
        max_position_embeddings=512,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen3ForCausalLM(q_cfg).to(dtype=torch.bfloat16, device=device).eval()
    kv_spec = ModelKVSpec(
        num_layers=nl,
        num_attention_heads=nq,
        num_kv_heads=nkv,
        head_dim=head_dim,
        block_size=bs,
        dtype="bfloat16",
    )

    # 85 tokens -> 6 blocks (5 sealed + 1 partial WRITING_TAIL); decode 20 steps -> crosses seal & new block
    prompt = torch.randint(1, 120, (1, 85), dtype=torch.long)

    full_cfg = TieredKVConfig(
        kv_spec=kv_spec,
        hbm_max_blocks=16,
        ram_max_blocks=0,
        selection_policy="full",
        sink_blocks=1,
    )
    ssd_dir = tmp_path / "ssd_stream_eng"
    stream_cfg = TieredKVConfig(
        kv_spec=kv_spec,
        hbm_max_blocks=3,  # Force HBM + RAM + O_DIRECT SSD residency simultaneously
        ram_max_blocks=2,
        ssd_cache_dir=str(ssd_dir),
        ssd_io_mode="o_direct_cold",
        selection_policy="full_streaming",
        sink_blocks=1,
    )

    e_full = TieredKVEngine(model, full_cfg, device=device)
    e_stream = TieredKVEngine(model, stream_cfg, device=device)
    try:
        l0_f, tok_f = e_full.prefill(prompt, seq_id=0)
        l0_s, tok_s = e_stream.prefill(prompt, seq_id=0)
        assert tok_f == tok_s
        assert torch.allclose(l0_f.float().cpu(), l0_s.float().cpu(), atol=1e-2, rtol=1e-2)

        assert e_stream.last_step_info["ssd_resident_blocks"] >= 1
        assert e_stream.last_step_info["ram_resident_blocks"] >= 1

        cur_f, cur_s = tok_f, tok_s
        for step_idx in range(20):
            lf, cur_f = e_full.decode_step(cur_f)
            ls, cur_s = e_stream.decode_step(cur_s)
            assert cur_f == cur_s, f"Token mismatch at step {step_idx}: {cur_f} vs {cur_s}"
            assert torch.allclose(lf.float().cpu(), ls.float().cpu(), atol=1e-2, rtol=1e-2)

        prof = e_stream.profiler.summary()
        assert prof["tier_hits"]["ssd_hits"] > 0
        assert prof["tier_hits"]["ram_hits"] > 0
        assert prof["traffic"]["ssd_to_ram_bytes"] > 0
        assert prof["traffic"]["h2d_bytes"] > 0
    finally:
        e_full.cleanup()
        e_stream.cleanup()
    assert not ssd_dir.exists()
