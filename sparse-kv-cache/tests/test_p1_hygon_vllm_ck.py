"""Unit & numerical alignment tests for Stage P1 Hygon DCU vLLM optimizations."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from tiered_kv.vllm_ext import (
    install_hygon_vllm_optimizations,
    validate_or_default_hygon_block_size,
)
from tiered_kv.vllm_ext.hygon_ck_attn_backend import (
    HygonCKFlashAttentionBackend,
    HygonCKFlashAttentionImpl,
    HygonV0CKFlashAttentionBackend,
    gather_paged_kv_to_hnd,
    get_hygon_ck_stats,
    reset_hygon_ck_stats,
)


def test_sitecustomize_isolation() -> None:
    """When HYGON_VLLM_EXT_ENABLE is unset, importing sitecustomize must NOT import vllm."""
    env = dict(os.environ)
    env.pop("HYGON_VLLM_EXT_ENABLE", None)
    env["PYTHONPATH"] = "/workspace/src"
    cmd = [
        sys.executable,
        "-c",
        "import sitecustomize, sys; assert 'vllm' not in sys.modules; assert 'tiered_kv' not in sys.modules",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_block_size_64_guard_and_auto_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bs=16 silent corruption is blocked and bs=None auto-selects 64."""
    assert validate_or_default_hygon_block_size(None, use_v1=True) == 64
    assert validate_or_default_hygon_block_size(None, use_v1=False) == 64
    assert validate_or_default_hygon_block_size(64, use_v1=True) == 64
    assert validate_or_default_hygon_block_size(64, use_v1=False) == 64

    with pytest.raises(ValueError, match="silent decode KV corruption"):
        validate_or_default_hygon_block_size(16, use_v1=False, flash_attn_pa=True)

    with pytest.raises(ValueError, match="Triton fallback"):
        validate_or_default_hygon_block_size(
            16, use_v1=True, strict_bs64=True, allow_triton_bs16=False
        )

    assert (
        validate_or_default_hygon_block_size(
            16, use_v1=True, strict_bs64=True, allow_triton_bs16=True
        )
        == 16
    )

    # Verify live vLLM hooks
    install_hygon_vllm_optimizations()
    monkeypatch.delenv("HYGON_ALLOW_TRITON_BS16", raising=False)
    monkeypatch.setenv("HYGON_STRICT_BLOCK_SIZE_64", "1")
    monkeypatch.setenv("HYGON_AUTO_BLOCK_SIZE_64", "1")
    monkeypatch.setenv("HYGON_CK_PREFILL_ENABLE", "1")

    from vllm.config import CacheConfig
    from vllm.platforms.rocm import RocmPlatform

    with pytest.raises(ValueError):
        CacheConfig(block_size=16)

    cfg_none = CacheConfig(block_size=None)
    assert cfg_none.block_size == 64

    fake_vllm_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=None),
        parallel_config=SimpleNamespace(worker_cls="auto"),
        scheduler_config=SimpleNamespace(is_multi_step=False),
        speculative_config=None,
    )
    RocmPlatform.check_and_update_config(fake_vllm_cfg)
    assert fake_vllm_cfg.cache_config.block_size == 64

    assert (
        RocmPlatform.get_attn_backend_cls(
            None, 128, torch.bfloat16, "auto", 64, True, False
        )
        == "tiered_kv.vllm_ext.hygon_ck_attn_backend.HygonCKFlashAttentionBackend"
    )
    assert (
        RocmPlatform.get_attn_backend_cls(
            None, 128, torch.bfloat16, "auto", 64, False, False
        )
        == "tiered_kv.vllm_ext.hygon_ck_attn_backend.HygonV0CKFlashAttentionBackend"
    )
    assert HygonCKFlashAttentionBackend.get_name() == "FLASH_ATTN_VLLM_V1"
    assert HygonV0CKFlashAttentionBackend.get_name() == "ROCM_FLASH"


def _make_dummy_layer(device: str = "cuda") -> SimpleNamespace:
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    return SimpleNamespace(_k_scale=one, _v_scale=one, _q_scale=one)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_4d_paged_kv_gather_bitwise_exact() -> None:
    """Gathering 4D ROCm paged KV blocks with non-sequential IDs must be bitwise exact."""
    from vllm import _custom_ops as ops

    torch.manual_seed(42)
    device = "cuda"
    num_blocks, bs, hkv, d = 16, 64, 8, 128
    seq_len = 277  # 4 full blocks + 21-token partial tail
    k_cache = torch.zeros((num_blocks, hkv, bs, d), dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros((num_blocks, hkv, d, bs), dtype=torch.bfloat16, device=device)

    blk_order = [5, 2, 11, 1, 8, 0]
    slots = []
    for pos in range(seq_len):
        blk_id = blk_order[pos // bs]
        slots.append(blk_id * bs + (pos % bs))
    slot_t = torch.tensor(slots, dtype=torch.long, device=device)
    blk_row = torch.tensor(blk_order, dtype=torch.int32, device=device)

    k_in = torch.randn((seq_len, hkv, d), dtype=torch.bfloat16, device=device)
    v_in = torch.randn((seq_len, hkv, d), dtype=torch.bfloat16, device=device)
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    ops.reshape_and_cache_cuda(k_in, v_in, k_cache, v_cache, slot_t, "auto", one, one)

    k_hnd, v_hnd = gather_paged_kv_to_hnd(
        k_cache, v_cache, blk_row, seq_len=seq_len, num_queries_per_kv=4
    )
    assert k_hnd.shape == (1, 32, seq_len, d)
    assert v_hnd.shape == (1, 32, seq_len, d)
    assert k_hnd.is_contiguous() and v_hnd.is_contiguous()

    k_ref = k_in.transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1)
    v_ref = v_in.transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1)
    assert (k_hnd - k_ref).abs().max().item() == 0.0
    assert (v_hnd - v_ref).abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_hygon_ck_v1_impl_full_chunked_and_mixed_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate V1 HygonCK impl across uncached prefill, chunked/prefix suffix, mixed batch, and decode."""
    from vllm.attention.utils.fa_utils import vllm_flash_attn_varlen_func
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    monkeypatch.setenv("HYGON_CK_PREFILL_MIN_QLEN", "128")
    torch.manual_seed(42)
    device = "cuda"
    hq, hkv, d, bs = 32, 8, 128, 64
    scale = float(d) ** -0.5

    impl = HygonCKFlashAttentionImpl(
        num_heads=hq,
        head_size=d,
        scale=scale,
        num_kv_heads=hkv,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    layer = _make_dummy_layer(device)
    num_blocks = 64
    key_cache = torch.zeros((num_blocks, hkv, bs, d), dtype=torch.bfloat16, device=device)
    value_cache = torch.zeros((num_blocks, hkv, d, bs), dtype=torch.bfloat16, device=device)
    kv_cache = (key_cache, value_cache)

    def _ref_ck(q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, q_start: int) -> torch.Tensor:
        q_hnd = q_all[q_start:].transpose(0, 1).unsqueeze(0).contiguous()
        k_hnd = k_all.transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1).contiguous()
        v_hnd = v_all.transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1).contiguous()
        q_len = int(q_all.shape[0]) - q_start
        s_len = int(k_all.shape[0])
        if q_len == 1:
            mask, is_causal = None, False
        elif q_len == s_len:
            mask, is_causal = None, True
        else:
            mask, is_causal = causal_lower_right(q_len, s_len), False
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            o = F.scaled_dot_product_attention(
                q_hnd, k_hnd, v_hnd, attn_mask=mask, dropout_p=0.0, scale=scale, is_causal=is_causal
            )
        return o.squeeze(0).transpose(0, 1).contiguous()

    reset_hygon_ck_stats()

    # Case A: Uncached cold prefill (S=512), followed by Decode step (q=1, s=513)
    s_a = 512
    blks_a = list(range(10, 19))  # 9 blocks (576 slots)
    bt_a = torch.zeros((1, 16), dtype=torch.int32, device=device)
    bt_a[0, : len(blks_a)] = torch.tensor(blks_a, dtype=torch.int32, device=device)
    slots_a = torch.tensor(
        [blks_a[p // bs] * bs + (p % bs) for p in range(s_a)], dtype=torch.long, device=device
    )
    q_a = torch.randn((s_a, hq, d), dtype=torch.bfloat16, device=device)
    k_a = torch.randn((s_a, hkv, d), dtype=torch.bfloat16, device=device)
    v_a = torch.randn((s_a, hkv, d), dtype=torch.bfloat16, device=device)
    out_a = torch.empty_like(q_a)

    meta_a = FlashAttentionMetadata(
        num_actual_tokens=s_a,
        max_query_len=s_a,
        query_start_loc=torch.tensor([0, s_a], dtype=torch.int32, device=device),
        max_seq_len=s_a,
        seq_lens=torch.tensor([s_a], dtype=torch.int32, device=device),
        block_table=bt_a,
        slot_mapping=slots_a,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    meta_a.hygon_req_plans = [(0, 0, s_a, s_a)]  # type: ignore[attr-defined]
    impl.forward(layer, q_a, k_a, v_a, kv_cache, meta_a, output=out_a)

    ref_a = _ref_ck(q_a, k_a, v_a, 0)
    assert (out_a - ref_a).abs().max().item() == 0.0

    # Cross-check Case A against vllm_flash_attn_varlen_func
    fa_out_a = torch.empty_like(q_a)
    vllm_flash_attn_varlen_func(
        q=q_a,
        k=key_cache,
        v=value_cache,
        out=fa_out_a,
        cu_seqlens_q=meta_a.query_start_loc,
        max_seqlen_q=s_a,
        seqused_k=meta_a.seq_lens,
        max_seqlen_k=s_a,
        softmax_scale=scale,
        causal=True,
        block_table=bt_a,
        is_prefix_cache=True,
    )
    assert (out_a - fa_out_a).abs().max().item() < 2.5e-2
    assert F.cosine_similarity(out_a.float().flatten(), fa_out_a.float().flatten(), dim=0).item() > 0.9999

    # Decode step on req A (fast path, req_plans=None)
    q_dec = torch.randn((1, hq, d), dtype=torch.bfloat16, device=device)
    k_dec = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device)
    v_dec = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device)
    out_dec = torch.empty_like(q_dec)
    meta_dec = FlashAttentionMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        max_seq_len=s_a + 1,
        seq_lens=torch.tensor([s_a + 1], dtype=torch.int32, device=device),
        block_table=bt_a,
        slot_mapping=torch.tensor([blks_a[s_a // bs] * bs + (s_a % bs)], dtype=torch.long, device=device),
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    meta_dec.hygon_req_plans = None  # type: ignore[attr-defined]
    impl.forward(layer, q_dec, k_dec, v_dec, kv_cache, meta_dec, output=out_dec)
    ref_dec = _ref_ck(torch.cat([q_a, q_dec], dim=0), torch.cat([k_a, k_dec], dim=0), torch.cat([v_a, v_dec], dim=0), s_a)
    assert (out_dec - ref_dec).abs().max().item() < 2.5e-2

    # Case B + Case C mixed batch:
    # Req 0 continues as Decode (q_len=1, s_len=514);
    # Req 1 is prefix-cached/chunked suffix prefill (l_pre=640 already in blocks 20..29, q_len=384, s_len=1024 in blocks 20..35)
    blks_b = list(range(25, 41))
    bt_mix = torch.zeros((2, 20), dtype=torch.int32, device=device)
    bt_mix[0, : len(blks_a)] = torch.tensor(blks_a, dtype=torch.int32, device=device)
    bt_mix[1, : len(blks_b)] = torch.tensor(blks_b, dtype=torch.int32, device=device)

    from vllm import _custom_ops as ops

    k_b_full = torch.randn((1024, hkv, d), dtype=torch.bfloat16, device=device)
    v_b_full = torch.randn((1024, hkv, d), dtype=torch.bfloat16, device=device)
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    pre_slots_b = torch.tensor(
        [blks_b[p // bs] * bs + (p % bs) for p in range(640)], dtype=torch.long, device=device
    )
    ops.reshape_and_cache_cuda(
        k_b_full[:640], v_b_full[:640], key_cache, value_cache, pre_slots_b, "auto", one, one
    )

    q_a2 = torch.randn((1, hq, d), dtype=torch.bfloat16, device=device)
    k_a2 = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device)
    v_a2 = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device)
    slot_a2 = blks_a[(s_a + 1) // bs] * bs + ((s_a + 1) % bs)

    q_b_suf = torch.randn((384, hq, d), dtype=torch.bfloat16, device=device)
    suf_slots_b = [blks_b[p // bs] * bs + (p % bs) for p in range(640, 1024)]
    slots_mix = torch.tensor([slot_a2] + suf_slots_b, dtype=torch.long, device=device)

    q_mix = torch.cat([q_a2, q_b_suf], dim=0)
    k_mix = torch.cat([k_a2, k_b_full[640:]], dim=0)
    v_mix = torch.cat([v_a2, v_b_full[640:]], dim=0)
    out_mix = torch.empty_like(q_mix)

    meta_mix = FlashAttentionMetadata(
        num_actual_tokens=385,
        max_query_len=384,
        query_start_loc=torch.tensor([0, 1, 385], dtype=torch.int32, device=device),
        max_seq_len=1024,
        seq_lens=torch.tensor([514, 1024], dtype=torch.int32, device=device),
        block_table=bt_mix,
        slot_mapping=slots_mix,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    meta_mix.hygon_req_plans = [(0, 0, 1, 514), (1, 1, 385, 1024)]  # type: ignore[attr-defined]
    impl.forward(layer, q_mix, k_mix, v_mix, kv_cache, meta_mix, output=out_mix)

    # Verify Req 0 (Case C) & Req 1 (Case B) against exact CK reference
    ref_a2 = _ref_ck(
        torch.cat([q_a, q_dec, q_a2], dim=0),
        torch.cat([k_a, k_dec, k_a2], dim=0),
        torch.cat([v_a, v_dec, v_a2], dim=0),
        513,
    )
    ref_b_suf = _ref_ck(
        torch.cat([torch.zeros((640, hq, d), dtype=torch.bfloat16, device=device), q_b_suf], dim=0),
        k_b_full,
        v_b_full,
        640,
    )
    assert (out_mix[:1] - ref_a2).abs().max().item() < 2.5e-2
    assert (out_mix[1:] - ref_b_suf).abs().max().item() == 0.0

    stats = get_hygon_ck_stats()
    assert stats["ck_full_prefill_calls"] == 1
    assert stats["paged_decode_calls"] == 1
    assert stats["paged_mixed_short_calls"] == 1
    assert stats["ck_chunk_prefix_calls"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DCU/CUDA required")
def test_direct_paged_decode_short_and_long_bitwise_exact() -> None:
    """Verify direct PagedAttention decode fast-path matches varlen_func bitwise for <=8K, >8K, B=2, and padded q."""
    from vllm.attention.utils.fa_utils import vllm_flash_attn_varlen_func
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    torch.manual_seed(42)
    device = "cuda"
    hq, hkv, d, bs = 32, 8, 128, 64
    scale = float(d) ** -0.5

    impl = HygonCKFlashAttentionImpl(
        num_heads=hq,
        head_size=d,
        scale=scale,
        num_kv_heads=hkv,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    layer = _make_dummy_layer(device)

    # Allocate enough blocks for 513 (9 blks) + 16385 (257 blks) = 266 blocks
    num_blocks = 280
    key_cache = torch.randn((num_blocks, hkv, bs, d), dtype=torch.bfloat16, device=device)
    value_cache = torch.randn((num_blocks, hkv, d, bs), dtype=torch.bfloat16, device=device)
    kv_cache = (key_cache, value_cache)

    # Single-request cases: s_len=513 (<=8192 -> max_k=513) and s_len=16385 (>8192 -> max_k=0)
    for s_len in (513, 16385):
        n_blks = (s_len + bs - 1) // bs
        bt = torch.arange(n_blks, dtype=torch.int32, device=device).unsqueeze(0)
        q = torch.randn((1, hq, d), dtype=torch.bfloat16, device=device)
        k_new = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device)
        v_new = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device)
        slot = torch.tensor([(n_blks - 1) * bs + ((s_len - 1) % bs)], dtype=torch.long, device=device)
        seq_t = torch.tensor([s_len], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, 1], dtype=torch.int32, device=device)

        meta = FlashAttentionMetadata(
            num_actual_tokens=1,
            max_query_len=1,
            query_start_loc=cu_q,
            max_seq_len=s_len,
            seq_lens=seq_t,
            block_table=bt,
            slot_mapping=slot,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )
        meta.hygon_req_plans = None  # type: ignore[attr-defined]
        out_fast = torch.empty_like(q)
        impl.forward(layer, q, k_new, v_new, kv_cache, meta, output=out_fast)

        out_ref = torch.empty_like(q)
        vllm_flash_attn_varlen_func(
            q=q,
            k=key_cache,
            v=value_cache,
            out=out_ref,
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            seqused_k=seq_t,
            max_seqlen_k=s_len,
            softmax_scale=scale,
            causal=True,
            block_table=bt,
            is_prefix_cache=True,
        )
        assert (out_fast - out_ref).abs().max().item() == 0.0

    # Multi-request B=2 with seq_lens=[513, 16385] and padded query (shape[0]=4, num_actual_tokens=2)
    blks_0 = list(range(0, 9))
    blks_1 = list(range(10, 267))
    bt_2 = torch.zeros((2, len(blks_1)), dtype=torch.int32, device=device)
    bt_2[0, : len(blks_0)] = torch.tensor(blks_0, dtype=torch.int32, device=device)
    bt_2[1, : len(blks_1)] = torch.tensor(blks_1, dtype=torch.int32, device=device)

    q_pad = torch.randn((4, hq, d), dtype=torch.bfloat16, device=device)
    k_pad = torch.randn((4, hkv, d), dtype=torch.bfloat16, device=device)
    v_pad = torch.randn((4, hkv, d), dtype=torch.bfloat16, device=device)
    # Note: slot_mapping length determines how many tokens reshape_and_cache_cuda writes
    slots_2 = torch.tensor(
        [blks_0[512 // bs] * bs + (512 % bs), blks_1[16384 // bs] * bs + (16384 % bs)],
        dtype=torch.long,
        device=device,
    )
    seqs_2 = torch.tensor([513, 16385], dtype=torch.int32, device=device)
    cu_q2 = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)

    meta_2 = FlashAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=1,
        query_start_loc=cu_q2,
        max_seq_len=16385,
        seq_lens=seqs_2,
        block_table=bt_2,
        slot_mapping=slots_2,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    meta_2.hygon_req_plans = None  # type: ignore[attr-defined]
    out_fast_pad = torch.empty_like(q_pad)
    impl.forward(layer, q_pad, k_pad, v_pad, kv_cache, meta_2, output=out_fast_pad)

    out_ref_2 = torch.empty((2, hq, d), dtype=torch.bfloat16, device=device)
    vllm_flash_attn_varlen_func(
        q=q_pad[:2],
        k=key_cache,
        v=value_cache,
        out=out_ref_2,
        cu_seqlens_q=cu_q2,
        max_seqlen_q=1,
        seqused_k=seqs_2,
        max_seqlen_k=16385,
        softmax_scale=scale,
        causal=True,
        block_table=bt_2,
        is_prefix_cache=True,
    )
    assert (out_fast_pad[:2] - out_ref_2).abs().max().item() == 0.0
