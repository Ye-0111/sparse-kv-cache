"""Hygon DCU Attention Backends routing long prefills to contiguous HND CK FlashAttention.

Root cause addressed on K100_AI (DTK-25.04.2):
- Standalone `flash_attn 2.6.1+das.opt1` in NHD layout (`[S, H, D]`) runs at
  ~1,581 ms/layer for 32K causal attention (56.9s across 36 layers -> 92.5s V0 TTFT),
  while V1 default Triton fallback runs at ~438s at 32K.
- PyTorch's built-in CK FlashAttention (`SDPBackend.FLASH_ATTENTION`) with
  contiguous HND layout (`[1, num_heads, S, head_dim]`) executes the identical 32K
  causal op in ~85.3 ms/layer (3.07s across 36 layers -> ~10-12s full-model TTFT),
  while `vllm_flash_attn_varlen_func` / `vllm_flash_attn_with_kvcache` with
  `block_size=64` delivers fast fused GQA PagedAttention Decode inside HIPGraph.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from vllm.attention.backends.abstract import AttentionType
from vllm.attention.backends.rocm_flash_attn import (
    ROCmFlashAttentionBackend,
    ROCmFlashAttentionImpl,
    ROCmFlashAttentionMetadata,
    ROCmFlashAttentionMetadataBuilder,
)
from vllm.attention.utils.fa_utils import (
    reshape_and_cache_cuda,
    vllm_flash_attn_varlen_func,
)
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import CommonAttentionMetadata

try:
    import flash_attn_2_cuda as _fa2_cuda
except ImportError:  # pragma: no cover
    _fa2_cuda = None

ReqPlan = Tuple[int, int, int, int]  # (req_idx, q_start, q_end, total_kv_len)

_CK_STATS: Dict[str, int] = {
    "ck_full_prefill_calls": 0,
    "ck_chunk_prefix_calls": 0,
    "paged_mixed_short_calls": 0,
    "paged_decode_calls": 0,
    "v0_ck_prefill_calls": 0,
}


def get_hygon_ck_stats() -> Dict[str, int]:
    """Return a copy of kernel routing telemetry counters."""
    return dict(_CK_STATS)


def reset_hygon_ck_stats() -> None:
    """Reset kernel routing telemetry counters to zero."""
    for k in _CK_STATS:
        _CK_STATS[k] = 0


def _get_min_ck_qlen() -> int:
    return int(os.environ.get("HYGON_CK_PREFILL_MIN_QLEN", "128"))


def _get_pa_zero_maxk_threshold() -> int:
    return int(os.environ.get("HYGON_PA_ZERO_MAXK_THRESHOLD", "8192"))


def _sdpa_ck_context():
    if os.environ.get("HYGON_CK_FORCE_SDPA_KERNEL", "1") == "1" and torch.cuda.is_available():
        return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION)
    return nullcontext()


def gather_paged_kv_to_hnd(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    seq_len: int,
    num_queries_per_kv: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather `seq_len` cached KV tokens from vLLM ROCm 4D blocks into contiguous HND tensors.

    Args:
        key_cache: `[num_blocks, num_kv_heads, block_size, head_dim]`
        value_cache: `[num_blocks, num_kv_heads, head_dim, block_size]`
        block_table_row: `[max_blocks]` block IDs for a single sequence
        seq_len: valid KV token length to materialize
        num_queries_per_kv: GQA repetition ratio (`num_q_heads // num_kv_heads`)

    Returns:
        `(k_hnd, v_hnd)` with contiguous shape `[1, num_kv_heads * num_queries_per_kv, seq_len, head_dim]`.
    """
    block_size = int(key_cache.shape[2])
    num_kv_heads = int(key_cache.shape[1])
    head_dim = int(key_cache.shape[3])
    n_blks = (seq_len + block_size - 1) // block_size
    blk_ids = block_table_row[:n_blks].to(torch.long)

    # key_cache[blk_ids]: [n_blks, Hkv, bs, D] -> [1, Hkv, n_blks*bs, D]
    k_hnd = (
        key_cache[blk_ids]
        .permute(1, 0, 2, 3)
        .reshape(1, num_kv_heads, n_blks * block_size, head_dim)[:, :, :seq_len, :]
    )
    # value_cache[blk_ids]: [n_blks, Hkv, D, bs] -> [1, Hkv, n_blks*bs, D]
    v_hnd = (
        value_cache[blk_ids]
        .permute(1, 0, 3, 2)
        .reshape(1, num_kv_heads, n_blks * block_size, head_dim)[:, :, :seq_len, :]
    )

    if num_queries_per_kv > 1:
        k_hnd = k_hnd.repeat_interleave(num_queries_per_kv, dim=1)
        v_hnd = v_hnd.repeat_interleave(num_queries_per_kv, dim=1)

    return k_hnd.contiguous(), v_hnd.contiguous()


def run_ck_hnd_attention(
    q_nhd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Execute PyTorch CK FlashAttention on contiguous HND tensors and return NHD output `[q_len, Hq, D]`."""
    q_len = int(q_nhd.shape[0])
    s_len = int(k_hnd.shape[2])
    q_hnd = q_nhd.transpose(0, 1).unsqueeze(0).contiguous()

    if q_len == 1:
        attn_mask = None
        is_causal = False
    elif q_len == s_len:
        attn_mask = None
        is_causal = True
    else:
        attn_mask = causal_lower_right(q_len, s_len)
        is_causal = False

    with _sdpa_ck_context():
        out_hnd = F.scaled_dot_product_attention(
            q_hnd,
            k_hnd,
            v_hnd,
            attn_mask=attn_mask,
            dropout_p=0.0,
            scale=scale,
            is_causal=is_causal,
        )
    return out_hnd.squeeze(0).transpose(0, 1)


def _plan_requests_from_cpu_arrays(
    q_starts_cpu: Any,
    s_lens_cpu: Any,
    num_reqs: int,
    num_actual_tokens: int,
    min_q_len: int,
) -> Optional[List[ReqPlan]]:
    """Build per-request slice plans from CPU NumPy arrays with zero GPU->CPU sync."""
    if int(q_starts_cpu[num_reqs]) != int(num_actual_tokens):
        return None
    plans: List[ReqPlan] = []
    has_long = False
    for idx in range(num_reqs):
        q0 = int(q_starts_cpu[idx])
        q1 = int(q_starts_cpu[idx + 1])
        s_len = int(s_lens_cpu[idx])
        if (q1 - q0) > min_q_len:
            has_long = True
        plans.append((idx, q0, q1, s_len))
    return plans if has_long else None


class HygonCKFlashAttentionMetadataBuilder(FlashAttentionMetadataBuilder):
    """V1 metadata builder attaching zero-sync CPU request plans for long prefill routing."""

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> FlashAttentionMetadata:
        meta = super().build_for_cudagraph_capture(common_attn_metadata)
        # Never enter dynamic Python prefill routing during HIPGraph capture (_dummy_run)
        meta.hygon_req_plans = None  # type: ignore[attr-defined]
        meta.hygon_p3_capture = True  # type: ignore[attr-defined]
        return meta

    def can_run_in_cudagraph(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> bool:
        if common_attn_metadata.max_query_len > _get_min_ck_qlen():
            return False
        return super().can_run_in_cudagraph(common_attn_metadata)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> FlashAttentionMetadata:
        meta = super().build(common_prefix_len, common_attn_metadata)
        num_reqs = common_attn_metadata.num_reqs
        if hasattr(self, "runner") and getattr(self.runner, "_hygon_p3_planner", None) is not None:
            meta.hygon_p3_capture = False  # type: ignore[attr-defined]
            req_ids = list(self.runner.input_batch.req_ids[:num_reqs])
            meta.hygon_p3_req_ids = req_ids  # type: ignore[attr-defined]
            q_starts = self.runner.query_start_loc_np[: num_reqs + 1].copy()
            s_lens = self.runner.seq_lens_np[:num_reqs].copy()
            meta.hygon_p3_q_starts_np = q_starts  # type: ignore[attr-defined]
            meta.hygon_p3_seq_lens_np = s_lens  # type: ignore[attr-defined]
            meta.hygon_p3_num_computed_np = s_lens - (q_starts[1:] - q_starts[:-1])  # type: ignore[attr-defined]
            meta.hygon_p3_block_table_np = (  # type: ignore[attr-defined]
                self.block_table.get_cpu_tensor()[:num_reqs].numpy().copy()
            )
            meta.hygon_p3_block_table_gpu = meta.block_table  # type: ignore[attr-defined]
            reqs_map = getattr(self.runner, "requests", {})
            meta.hygon_p3_prompt_lens_np = np.array(  # type: ignore[attr-defined]
                [
                    len(reqs_map[rid].prompt_token_ids)
                    if rid in reqs_map
                    else int(meta.hygon_p3_seq_lens_np[i])  # type: ignore[attr-defined]
                    for i, rid in enumerate(req_ids)
                ],
                dtype=np.int32,
            )

        min_q_len = _get_min_ck_qlen()
        if (
            common_attn_metadata.max_query_len > min_q_len
            and hasattr(self, "runner")
            and hasattr(self.runner, "query_start_loc_np")
            and hasattr(self.runner, "seq_lens_np")
        ):
            plans = _plan_requests_from_cpu_arrays(
                self.runner.query_start_loc_np[: num_reqs + 1],
                self.runner.seq_lens_np[:num_reqs],
                num_reqs=num_reqs,
                num_actual_tokens=common_attn_metadata.num_actual_tokens,
                min_q_len=min_q_len,
            )
            meta.hygon_req_plans = plans  # type: ignore[attr-defined]
        else:
            meta.hygon_req_plans = None  # type: ignore[attr-defined]
        return meta


class HygonCKFlashAttentionImpl(FlashAttentionImpl):
    """V1 attention implementation: contiguous-HND CK FlashAttention for prefill + Paged FA for decode."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._can_direct_paged_decode: bool = (
            _fa2_cuda is not None
            and hasattr(_fa2_cuda, "paged_attention")
            and not self.kv_cache_dtype.startswith("fp8")
            and self.sliding_window == (-1, -1)
            and self.logits_soft_cap == 0
            and self.head_size in (64, 128, 256)
        )
        self._pa_zero_maxk_threshold: int = _get_pa_zero_maxk_threshold()

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."

        if attn_metadata is None:
            return output

        p3_planner = getattr(self, "_hygon_p3_planner", None)
        if p3_planner is not None and getattr(attn_metadata, "hygon_p3_capture", False):
            return output
        if (
            p3_planner is not None
            and not getattr(attn_metadata, "hygon_p3_capture", False)
            and hasattr(attn_metadata, "hygon_p3_req_ids")
            and isinstance(kv_cache, (tuple, list))
            and len(kv_cache) == 2
            and kv_cache[0].numel() > 0
        ):
            return p3_planner.handle_layer_forward(
                layer_idx=getattr(layer, "_hygon_layer_idx", 0),
                query=query,
                key=key,
                value=value,
                kv_cache=(kv_cache[0], kv_cache[1]),
                attn_metadata=attn_metadata,
                output=output,
                scale=self.scale,
                alibi_slopes=self.alibi_slopes,
                kv_cache_dtype=self.kv_cache_dtype,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
            )

        req_plans: Optional[List[ReqPlan]] = getattr(attn_metadata, "hygon_req_plans", None)
        use_local_attn = (
            self.use_irope
            and getattr(attn_metadata, "local_attn_metadata", None) is not None
        )

        # Direct PagedAttention pure-decode fast path (eliminates varlen wrapper CPU overhead
        # and uses max_seqlen_k=0 split heuristic for >8K contexts, matching V0 speed bitwise).
        if (
            req_plans is None
            and attn_metadata.max_query_len == 1
            and self._can_direct_paged_decode
            and output_scale is None
            and not attn_metadata.use_cascade
            and not use_local_attn
            and isinstance(kv_cache, (tuple, list))
            and len(kv_cache) == 2
            and kv_cache[0].numel() > 0
            and attn_metadata.seq_lens.shape[0] == attn_metadata.num_actual_tokens
        ):
            _CK_STATS["paged_decode_calls"] += 1
            key_cache, value_cache = kv_cache
            if self.kv_sharing_target_layer_name is None and key is not None and value is not None:
                reshape_and_cache_cuda(
                    key,
                    value,
                    key_cache,
                    value_cache,
                    attn_metadata.slot_mapping,
                    self.kv_cache_dtype,
                    layer._k_scale,
                    layer._v_scale,
                )
            n = attn_metadata.num_actual_tokens
            q_dec = query if query.shape[0] == n else query[:n]
            if q_dec.stride(-1) != 1:
                q_dec = q_dec.contiguous()
            out_dec = output if output.shape[0] == n else output[:n]
            max_s = attn_metadata.max_seq_len
            max_k = 0 if max_s > self._pa_zero_maxk_threshold else max_s
            bt_pa = (
                attn_metadata.block_table
                if attn_metadata.block_table.is_contiguous()
                else attn_metadata.block_table.contiguous()
            )
            _fa2_cuda.paged_attention(
                out_dec,
                q_dec.unsqueeze(1),
                key_cache,
                value_cache,
                self.scale,
                bt_pa,
                attn_metadata.seq_lens,
                self.alibi_slopes,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
                max_k,
            )
            return output

        # Fallback fast path for profiling, HIPGraph capture (>1 tokens), or unsupported flags
        if (
            req_plans is None
            or output_scale is not None
            or self.kv_cache_dtype.startswith("fp8")
            or self.alibi_slopes is not None
            or self.sliding_window != (-1, -1)
            or self.logits_soft_cap != 0
            or attn_metadata.use_cascade
            or use_local_attn
        ):
            _CK_STATS["paged_decode_calls"] += 1
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output=output,
                output_scale=output_scale,
            )

        has_cache = isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 2 and kv_cache[0].numel() > 0
        key_cache = kv_cache[0] if has_cache else None
        value_cache = kv_cache[1] if has_cache else None

        if has_cache and self.kv_sharing_target_layer_name is None and key is not None and value is not None:
            reshape_and_cache_cuda(
                key,
                value,
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

        min_q_len = _get_min_ck_qlen()
        for req_idx, q0, q1, s_len in req_plans:
            q_len = q1 - q0
            if q_len <= 0:
                continue

            if q_len > min_q_len and q_len == s_len and key is not None and value is not None:
                # Case A: Uncached cold full or chunk-0 prefill directly from incoming NHD K/V
                k_hnd = key[q0:q1].transpose(0, 1).unsqueeze(0)
                v_hnd = value[q0:q1].transpose(0, 1).unsqueeze(0)
                if self.num_queries_per_kv > 1:
                    k_hnd = k_hnd.repeat_interleave(self.num_queries_per_kv, dim=1)
                    v_hnd = v_hnd.repeat_interleave(self.num_queries_per_kv, dim=1)
                k_hnd = k_hnd.contiguous()
                v_hnd = v_hnd.contiguous()
                attn_out = run_ck_hnd_attention(query[q0:q1], k_hnd, v_hnd, self.scale)
                output[q0:q1].copy_(attn_out)
                _CK_STATS["ck_full_prefill_calls"] += 1

            elif q_len > min_q_len and has_cache:
                # Case B: Chunked prefill pass 2..N or prefix-cached suffix prefill from 4D cache
                assert key_cache is not None and value_cache is not None
                k_hnd, v_hnd = gather_paged_kv_to_hnd(
                    key_cache,
                    value_cache,
                    attn_metadata.block_table[req_idx],
                    seq_len=s_len,
                    num_queries_per_kv=self.num_queries_per_kv,
                )
                attn_out = run_ck_hnd_attention(query[q0:q1], k_hnd, v_hnd, self.scale)
                output[q0:q1].copy_(attn_out)
                _CK_STATS["ck_chunk_prefix_calls"] += 1

            else:
                # Case C: Piggybacked short/decode request inside a mixed chunked-prefill batch
                assert key_cache is not None and value_cache is not None
                if q_len == 1 and self._can_direct_paged_decode:
                    q_slice = query[q0:q1]
                    if q_slice.stride(-1) != 1:
                        q_slice = q_slice.contiguous()
                    max_k = 0 if s_len > self._pa_zero_maxk_threshold else s_len
                    bt_row = attn_metadata.block_table[req_idx : req_idx + 1]
                    if not bt_row.is_contiguous():
                        bt_row = bt_row.contiguous()
                    _fa2_cuda.paged_attention(
                        output[q0:q1],
                        q_slice.unsqueeze(1),
                        key_cache,
                        value_cache,
                        self.scale,
                        bt_row,
                        attn_metadata.seq_lens[req_idx : req_idx + 1],
                        self.alibi_slopes,
                        self.kv_cache_dtype,
                        layer._k_scale,
                        layer._v_scale,
                        max_k,
                    )
                else:
                    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=query.device)
                    vllm_flash_attn_varlen_func(
                        q=query[q0:q1],
                        k=key_cache,
                        v=value_cache,
                        out=output[q0:q1],
                        cu_seqlens_q=cu_q,
                        max_seqlen_q=q_len,
                        seqused_k=attn_metadata.seq_lens[req_idx : req_idx + 1],
                        max_seqlen_k=s_len,
                        softmax_scale=self.scale,
                        causal=True,
                        alibi_slopes=self.alibi_slopes,
                        window_size=self.sliding_window,
                        block_table=attn_metadata.block_table[req_idx : req_idx + 1],
                        softcap=self.logits_soft_cap,
                        scheduler_metadata=None,
                        is_prefix_cache=True,
                    )
                _CK_STATS["paged_mixed_short_calls"] += 1

        return output


class HygonCKFlashAttentionBackend(FlashAttentionBackend):
    """V1 AttentionBackend preserving FLASH_ATTN_VLLM_V1 name/layout with CK prefill speedup."""

    @staticmethod
    def get_name() -> str:
        # Must remain FLASH_ATTN_VLLM_V1 so Attention -> backend_name_to_enum matches _Backend
        return "FLASH_ATTN_VLLM_V1"

    @staticmethod
    def get_impl_cls() -> Type["HygonCKFlashAttentionImpl"]:
        return HygonCKFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> Type["HygonCKFlashAttentionMetadataBuilder"]:
        return HygonCKFlashAttentionMetadataBuilder


class HygonV0CKFlashAttentionImpl(ROCmFlashAttentionImpl):
    """V0 attention implementation routing uncached long prefills via contiguous HND CK FlashAttention."""

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: ROCmFlashAttentionMetadata,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        min_q_len = _get_min_ck_qlen()
        prefill_meta = attn_metadata.prefill_metadata if attn_metadata is not None else None
        decode_meta = attn_metadata.decode_metadata if attn_metadata is not None else None

        can_fast_v0_prefill = (
            prefill_meta is not None
            and decode_meta is None
            and output_scale is None
            and self.attn_type == AttentionType.DECODER
            and not self.kv_cache_dtype.startswith("fp8")
            and self.alibi_slopes is None
            and self.sliding_window == (-1, -1)
            and self.logits_soft_cap == 0.0
            and not self.use_triton_flash_attn
            and not self.use_naive_attn
            and prefill_meta.max_prefill_seq_len > min_q_len
            and (
                kv_cache.numel() == 0
                or prefill_meta.block_tables is None
                or prefill_meta.block_tables.numel() == 0
            )
            and prefill_meta.seq_lens is not None
            and key is not None
            and value is not None
        )
        if not can_fast_v0_prefill:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output=output,
                output_scale=output_scale,
            )

        q3 = query.view(-1, self.num_heads, self.head_size)
        k3 = key.view(-1, self.num_kv_heads, self.head_size)
        v3 = value.view(-1, self.num_kv_heads, self.head_size)
        out3 = output.view(-1, self.num_heads, self.head_size)

        if kv_cache.numel() > 0:
            paged_attn = self.paged_attn_module
            key_cache, value_cache = paged_attn.split_kv_cache(
                kv_cache, self.num_kv_heads, self.head_size
            )
            paged_attn.write_to_paged_cache(
                k3,
                v3,
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

        assert prefill_meta is not None and prefill_meta.seq_lens is not None
        start = 0
        for s_len in prefill_meta.seq_lens:
            s_i = int(s_len)
            end = start + s_i
            if s_i <= 0:
                continue
            k_hnd = k3[start:end].transpose(0, 1).unsqueeze(0)
            v_hnd = v3[start:end].transpose(0, 1).unsqueeze(0)
            if self.num_queries_per_kv > 1:
                k_hnd = k_hnd.repeat_interleave(self.num_queries_per_kv, dim=1)
                v_hnd = v_hnd.repeat_interleave(self.num_queries_per_kv, dim=1)
            out_slice = run_ck_hnd_attention(
                q3[start:end], k_hnd.contiguous(), v_hnd.contiguous(), self.scale
            )
            out3[start:end].copy_(out_slice)
            _CK_STATS["v0_ck_prefill_calls"] += 1
            start = end

        return output.view(-1, self.num_heads * self.head_size)


class HygonV0CKFlashAttentionBackend(ROCmFlashAttentionBackend):
    """V0 AttentionBackend preserving ROCM_FLASH name with CK prefill speedup."""

    @staticmethod
    def get_impl_cls() -> Type["HygonV0CKFlashAttentionImpl"]:
        return HygonV0CKFlashAttentionImpl


__all__ = [
    "HygonCKFlashAttentionBackend",
    "HygonCKFlashAttentionImpl",
    "HygonCKFlashAttentionMetadataBuilder",
    "HygonV0CKFlashAttentionBackend",
    "HygonV0CKFlashAttentionImpl",
    "gather_paged_kv_to_hnd",
    "get_hygon_ck_stats",
    "reset_hygon_ck_stats",
    "run_ck_hnd_attention",
]
