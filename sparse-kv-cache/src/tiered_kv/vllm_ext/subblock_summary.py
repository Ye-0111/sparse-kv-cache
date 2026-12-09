"""HBM-resident 4x16 affine INT8 sub-block summary index (MFlashKV §5.3).

Maintains a compact GPU-resident quantized key-bound index for sparse layers
(`layer_idx >= dense_first_k`), keeping physical PagedAttention / storage at
`block_size=64` on Hygon DCU while scoring 4 x 16-token sub-blocks per physical
block for `bs=16`-equivalent retrieval sensitivity (< 3% of KV memory footprint).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch


def _quantize_affine_int8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[..., D]` FP32 tensor symmetrically per head into affine INT8 + FP16 scale/offset."""
    lo = x.amin(dim=-1)
    hi = x.amax(dim=-1)
    scale = ((hi - lo) / 255.0).clamp(min=1e-6)
    offset = lo + 128.0 * scale
    q = torch.clamp(
        torch.round((x - offset.unsqueeze(-1)) / scale.unsqueeze(-1)),
        min=-128,
        max=127,
    ).to(torch.int8)
    return q, scale.to(torch.float16), offset.to(torch.float16)


class SubBlockSummaryIndex:
    """Per-layer, per-virtual-block 4x16 INT8 `[k_min, k_max]` summary index in HBM."""

    def __init__(
        self,
        *,
        num_sparse_layers: int,
        max_virtual_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        block_size: int = 64,
        sub_block_size: int = 16,
        score_agg: str = "max",
    ) -> None:
        if block_size % sub_block_size != 0:
            raise ValueError(
                f"block_size={block_size} must be divisible by sub_block_size={sub_block_size}"
            )
        if score_agg not in ("max", "mean"):
            raise ValueError(f"Unsupported score_agg={score_agg!r}")

        self.num_sparse_layers = int(num_sparse_layers)
        self.max_virtual_blocks = int(max_virtual_blocks)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.block_size = int(block_size)
        self.sub_block_size = int(sub_block_size)
        self.num_sub_blocks = self.block_size // self.sub_block_size
        self.score_agg = score_agg

        shape_q = (
            self.num_sparse_layers,
            self.max_virtual_blocks,
            self.num_sub_blocks,
            self.num_kv_heads,
            self.head_dim,
        )
        shape_s = (
            self.num_sparse_layers,
            self.max_virtual_blocks,
            self.num_sub_blocks,
            self.num_kv_heads,
        )
        self.k_min_q = torch.zeros(shape_q, dtype=torch.int8, device=device)
        self.k_max_q = torch.zeros(shape_q, dtype=torch.int8, device=device)
        self.k_min_scale = torch.ones(shape_s, dtype=torch.float16, device=device)
        self.k_min_offset = torch.zeros(shape_s, dtype=torch.float16, device=device)
        self.k_max_scale = torch.ones(shape_s, dtype=torch.float16, device=device)
        self.k_max_offset = torch.zeros(shape_s, dtype=torch.float16, device=device)
        self.valid_mask = torch.zeros(
            (self.num_sparse_layers, self.max_virtual_blocks),
            dtype=torch.bool,
            device=device,
        )

    @staticmethod
    def bytes_for_blocks(
        num_blocks: int,
        *,
        num_sparse_layers: int = 34,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        num_sub_blocks: int = 4,
    ) -> int:
        """Exact HBM byte footprint for `num_blocks` blocks across `num_sparse_layers`."""
        entries = int(num_sparse_layers) * int(num_blocks)
        int8_bytes = 2 * entries * int(num_sub_blocks) * int(num_kv_heads) * int(head_dim)
        fp16_bytes = 4 * entries * int(num_sub_blocks) * int(num_kv_heads) * 2
        mask_bytes = entries
        return int8_bytes + fp16_bytes + mask_bytes

    @staticmethod
    def mib_for_blocks(
        num_blocks: int,
        *,
        num_sparse_layers: int = 34,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        num_sub_blocks: int = 4,
    ) -> float:
        return SubBlockSummaryIndex.bytes_for_blocks(
            num_blocks,
            num_sparse_layers=num_sparse_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_sub_blocks=num_sub_blocks,
        ) / (1024.0 * 1024.0)

    @property
    def allocated_bytes(self) -> int:
        tensors = (
            self.k_min_q,
            self.k_max_q,
            self.k_min_scale,
            self.k_min_offset,
            self.k_max_scale,
            self.k_max_offset,
            self.valid_mask,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)

    def _store_quantized(
        self,
        sparse_layer_idx: int,
        v_blks: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
    ) -> None:
        idx = v_blks.to(device=self.device, dtype=torch.long)
        q_min, s_min, o_min = _quantize_affine_int8(k_min)
        q_max, s_max, o_max = _quantize_affine_int8(k_max)
        self.k_min_q[sparse_layer_idx, idx] = q_min
        self.k_max_q[sparse_layer_idx, idx] = q_max
        self.k_min_scale[sparse_layer_idx, idx] = s_min
        self.k_min_offset[sparse_layer_idx, idx] = o_min
        self.k_max_scale[sparse_layer_idx, idx] = s_max
        self.k_max_offset[sparse_layer_idx, idx] = o_max
        self.valid_mask[sparse_layer_idx, idx] = True

    def update_from_contiguous_nhd(
        self,
        sparse_layer_idx: int,
        v_blks: torch.Tensor,
        k_nhd: torch.Tensor,
    ) -> None:
        """Compute and store 4x16 INT8 bounds from `[M * 64, H_kv, D]` contiguous NHD keys."""
        m = int(v_blks.numel())
        if m <= 0:
            return
        k_view = k_nhd[: m * self.block_size].view(
            m, self.num_sub_blocks, self.sub_block_size, self.num_kv_heads, self.head_dim
        )
        k_min = k_view.amin(dim=2).float()
        k_max = k_view.amax(dim=2).float()
        self._store_quantized(sparse_layer_idx, v_blks, k_min, k_max)

    def update_from_paged_4d(
        self,
        sparse_layer_idx: int,
        v_blks: torch.Tensor,
        k_paged_blocks: torch.Tensor,
    ) -> None:
        """Compute and store 4x16 INT8 bounds from `[M, H_kv, 64, D]` ROCm 4D blocks."""
        m = int(v_blks.numel())
        if m <= 0:
            return
        k_view = k_paged_blocks[:m].view(
            m, self.num_kv_heads, self.num_sub_blocks, self.sub_block_size, self.head_dim
        )
        k_min = k_view.amin(dim=3).permute(0, 2, 1, 3).contiguous().float()
        k_max = k_view.amax(dim=3).permute(0, 2, 1, 3).contiguous().float()
        self._store_quantized(sparse_layer_idx, v_blks, k_min, k_max)

    def invalidate_blocks(self, v_blks: torch.Tensor) -> None:
        if v_blks.numel() == 0:
            return
        idx = v_blks.to(device=self.device, dtype=torch.long)
        self.valid_mask[:, idx] = False

    def score_queries(
        self,
        sparse_layer_idx: int,
        queries_nhd: torch.Tensor,
        v_blks: torch.Tensor,
    ) -> torch.Tensor:
        """Score `[Q_len, H_q, D]` queries against `M` sealed blocks (`[Q_len, M]` FP32)."""
        m = int(v_blks.numel())
        squeezed = queries_nhd.dim() == 2
        if squeezed:
            queries_nhd = queries_nhd.unsqueeze(0)
        q_len = int(queries_nhd.shape[0])
        if m == 0 or q_len == 0:
            out_empty = torch.empty((q_len, m), dtype=torch.float32, device=self.device)
            return out_empty.squeeze(0) if squeezed else out_empty

        num_q_heads = int(queries_nhd.shape[1])
        if num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"Query head count ({num_q_heads}) must be divisible by num_kv_heads={self.num_kv_heads}"
            )
        groups = num_q_heads // self.num_kv_heads
        idx = v_blks.to(device=self.device, dtype=torch.long)
        n_sub = self.num_sub_blocks
        h_kv = self.num_kv_heads
        d = self.head_dim
        ms = m * n_sub

        # Use BF16 on CUDA/DCU (exact for int8 values -128..127), FP32 on CPU for portability.
        mm_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        q_grouped = queries_nhd.to(device=self.device).view(q_len, h_kv, groups, d)
        q_pos = q_grouped.clamp(min=0.0)
        q_neg = q_grouped.clamp(max=0.0)

        qpos_mat = q_pos.permute(1, 3, 0, 2).reshape(h_kv, d, q_len * groups).to(mm_dtype)
        qneg_mat = q_neg.permute(1, 3, 0, 2).reshape(h_kv, d, q_len * groups).to(mm_dtype)

        kmax_mat = (
            self.k_max_q[sparse_layer_idx, idx]
            .permute(2, 0, 1, 3)
            .reshape(h_kv, ms, d)
            .to(mm_dtype)
        )
        kmin_mat = (
            self.k_min_q[sparse_layer_idx, idx]
            .permute(2, 0, 1, 3)
            .reshape(h_kv, ms, d)
            .to(mm_dtype)
        )

        dot_max = torch.bmm(kmax_mat, qpos_mat).float()
        dot_min = torch.bmm(kmin_mat, qneg_mat).float()

        s_max = (
            self.k_max_scale[sparse_layer_idx, idx]
            .permute(2, 0, 1)
            .reshape(h_kv, ms, 1)
            .float()
        )
        o_max = (
            self.k_max_offset[sparse_layer_idx, idx]
            .permute(2, 0, 1)
            .reshape(h_kv, ms, 1)
            .float()
        )
        s_min = (
            self.k_min_scale[sparse_layer_idx, idx]
            .permute(2, 0, 1)
            .reshape(h_kv, ms, 1)
            .float()
        )
        o_min = (
            self.k_min_offset[sparse_layer_idx, idx]
            .permute(2, 0, 1)
            .reshape(h_kv, ms, 1)
            .float()
        )

        qpos_sum = q_pos.float().sum(dim=-1).permute(1, 0, 2).reshape(h_kv, 1, q_len * groups)
        qneg_sum = q_neg.float().sum(dim=-1).permute(1, 0, 2).reshape(h_kv, 1, q_len * groups)

        # Factorized Quest sub-block upper bounds: [H_kv, M * 4, Q_len * G]
        sub_logits = (s_max * dot_max + o_max * qpos_sum) + (s_min * dot_min + o_min * qneg_sum)
        # Reduce over all H_q heads (H_kv * G) -> [M * 4, Q_len]
        sub_logits_hq = sub_logits.view(h_kv, ms, q_len, groups).permute(1, 2, 0, 3).reshape(
            ms, q_len, num_q_heads
        )
        if self.score_agg == "max":
            sub_scores = sub_logits_hq.amax(dim=-1)
        else:
            sub_scores = sub_logits_hq.mean(dim=-1)

        # Max across the 4 x 16-token sub-blocks inside each 64-token physical block -> [Q_len, M]
        block_scores = sub_scores.view(m, n_sub, q_len).amax(dim=1).transpose(0, 1).contiguous()
        return block_scores.squeeze(0) if squeezed else block_scores

    @staticmethod
    def _mandatory_mask(
        num_sealed: int,
        *,
        sink_blocks: int,
        recent_blocks: int,
        k_budget: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Boolean mask of mandatory sink + recent positions within `0 .. num_sealed-1`."""
        mask = torch.zeros(num_sealed, dtype=torch.bool, device=device)
        if num_sealed == 0 or k_budget <= 0:
            return mask
        n_sink = min(max(0, int(sink_blocks)), num_sealed, int(k_budget))
        if n_sink > 0:
            mask[:n_sink] = True
        rem = int(k_budget) - n_sink
        if rem > 0 and recent_blocks > 0:
            n_recent = min(int(recent_blocks), num_sealed - n_sink, rem)
            if n_recent > 0:
                mask[num_sealed - n_recent :] = True
        return mask

    def score_queries_batch(
        self,
        sparse_layer_idx: int,
        queries_nhd: torch.Tensor,
        v_blks_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Score `[B, H_q, D]` queries against per-request `[B, M]` virtual blocks (`[B, M]` FP32)."""
        bsz = int(v_blks_2d.shape[0])
        m = int(v_blks_2d.shape[1])
        if bsz == 0 or m == 0:
            return torch.empty((bsz, m), dtype=torch.float32, device=self.device)
        if bsz == 1:
            return self.score_queries(sparse_layer_idx, queries_nhd[0].unsqueeze(0), v_blks_2d[0])

        num_q_heads = int(queries_nhd.shape[1])
        if num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"Query head count ({num_q_heads}) must be divisible by num_kv_heads={self.num_kv_heads}"
            )
        groups = num_q_heads // self.num_kv_heads
        idx = v_blks_2d.to(device=self.device, dtype=torch.long)
        n_sub = self.num_sub_blocks
        h_kv = self.num_kv_heads
        d = self.head_dim
        ms = m * n_sub
        mm_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        q_grouped = queries_nhd.to(device=self.device).view(bsz, h_kv, groups, d)
        q_pos = q_grouped.clamp(min=0.0)
        q_neg = q_grouped.clamp(max=0.0)

        qpos_mat = q_pos.permute(0, 1, 3, 2).reshape(bsz * h_kv, d, groups).to(mm_dtype)
        qneg_mat = q_neg.permute(0, 1, 3, 2).reshape(bsz * h_kv, d, groups).to(mm_dtype)

        kmax_mat = (
            self.k_max_q[sparse_layer_idx, idx]
            .permute(0, 3, 1, 2, 4)
            .reshape(bsz * h_kv, ms, d)
            .to(mm_dtype)
        )
        kmin_mat = (
            self.k_min_q[sparse_layer_idx, idx]
            .permute(0, 3, 1, 2, 4)
            .reshape(bsz * h_kv, ms, d)
            .to(mm_dtype)
        )

        dot_max = torch.bmm(kmax_mat, qpos_mat).float()
        dot_min = torch.bmm(kmin_mat, qneg_mat).float()

        s_max = (
            self.k_max_scale[sparse_layer_idx, idx]
            .permute(0, 3, 1, 2)
            .reshape(bsz * h_kv, ms, 1)
            .float()
        )
        o_max = (
            self.k_max_offset[sparse_layer_idx, idx]
            .permute(0, 3, 1, 2)
            .reshape(bsz * h_kv, ms, 1)
            .float()
        )
        s_min = (
            self.k_min_scale[sparse_layer_idx, idx]
            .permute(0, 3, 1, 2)
            .reshape(bsz * h_kv, ms, 1)
            .float()
        )
        o_min = (
            self.k_min_offset[sparse_layer_idx, idx]
            .permute(0, 3, 1, 2)
            .reshape(bsz * h_kv, ms, 1)
            .float()
        )

        qpos_sum = q_pos.float().sum(dim=-1).reshape(bsz * h_kv, 1, groups)
        qneg_sum = q_neg.float().sum(dim=-1).reshape(bsz * h_kv, 1, groups)

        sub_logits = (s_max * dot_max + o_max * qpos_sum) + (s_min * dot_min + o_min * qneg_sum)
        sub_logits_b = sub_logits.view(bsz, h_kv, m, n_sub, groups)
        if self.score_agg == "max":
            return sub_logits_b.amax(dim=(1, 3, 4)).contiguous()
        sub_scores = (
            sub_logits_b.permute(0, 2, 3, 1, 4)
            .reshape(bsz, m, n_sub, num_q_heads)
            .mean(dim=-1)
        )
        return sub_scores.amax(dim=2).contiguous()

    def select_blocks_for_batch(
        self,
        sparse_layer_idx: int,
        queries_nhd: torch.Tensor,
        v_blks_2d: torch.Tensor,
        num_sealed_list: Sequence[int],
        *,
        k_budget: int,
        sink_blocks: int = 2,
        recent_blocks: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched 4x16 INT8 Quest selection with zero `.item()` GPU syncs.

        Returns `(sel_vblks_2d, sel_valid_2d)` of shape `[B, K_out]` (`int64`, `bool`).
        """
        bsz = len(num_sealed_list)
        max_sealed = max(num_sealed_list, default=0)
        if bsz == 0 or max_sealed <= 0 or k_budget <= 0:
            return (
                torch.empty((bsz, 0), dtype=torch.long, device=self.device),
                torch.empty((bsz, 0), dtype=torch.bool, device=self.device),
            )

        if max_sealed <= int(k_budget):
            cols = torch.arange(max_sealed, dtype=torch.long, device=self.device).unsqueeze(0)
            ns_dev = torch.tensor(num_sealed_list, dtype=torch.long, device=self.device).unsqueeze(1)
            sel_valid = cols < ns_dev
            sel_vblks = v_blks_2d[:, :max_sealed].to(device=self.device, dtype=torch.long)
            sel_vblks = torch.where(sel_valid, sel_vblks, torch.zeros_like(sel_vblks))
            return sel_vblks, sel_valid

        min_sealed = min(num_sealed_list)
        if min_sealed > int(k_budget):
            k_bud = int(k_budget)
            n_sink = min(max(0, int(sink_blocks)), k_bud)
            n_recent = (
                min(max(0, int(recent_blocks)), k_bud - n_sink)
                if (recent_blocks > 0 and k_bud > n_sink)
                else 0
            )
            n_mand = n_sink + n_recent
            k_pick = k_bud - n_mand

            cols = torch.arange(max_sealed, dtype=torch.long, device=self.device).unsqueeze(0)
            ns_dev = torch.tensor(num_sealed_list, dtype=torch.long, device=self.device).unsqueeze(1)
            valid = cols < ns_dev
            v_sub = v_blks_2d[:, :max_sealed].to(device=self.device, dtype=torch.long)
            v_sub = torch.where(valid, v_sub, torch.zeros_like(v_sub))

            mand = torch.zeros_like(valid)
            if n_sink > 0:
                mand[:, :n_sink] = True
            if n_recent > 0:
                mand |= valid & (cols >= (ns_dev - n_recent))

            if k_pick > 0:
                scores = self.score_queries_batch(sparse_layer_idx, queries_nhd, v_sub)
                scores = scores.masked_fill((~valid) | mand, -float("inf"))
                _, top_pos = torch.topk(scores, k=k_pick, dim=1, largest=True)
                mand.scatter_(1, top_pos, True)

            sel_cols = torch.nonzero(mand, as_tuple=False)[:, 1].view(bsz, k_bud)
            sel_vblks = torch.gather(v_sub, 1, sel_cols)
            sel_valid = torch.ones((bsz, k_bud), dtype=torch.bool, device=self.device)
            return sel_vblks, sel_valid

        # Mixed short (<= k_budget) and long (> k_budget) requests in one batch
        k_out = int(k_budget)
        sel_vblks = torch.zeros((bsz, k_out), dtype=torch.long, device=self.device)
        sel_valid = torch.zeros((bsz, k_out), dtype=torch.bool, device=self.device)
        long_rows: list[int] = []
        long_ns: list[int] = []
        v_src = v_blks_2d[:, :max_sealed].to(device=self.device, dtype=torch.long)
        for r, ns in enumerate(num_sealed_list):
            if ns <= 0:
                continue
            if ns <= k_out:
                sel_vblks[r, :ns] = v_src[r, :ns]
                sel_valid[r, :ns] = True
            else:
                long_rows.append(r)
                long_ns.append(ns)
        if long_rows:
            lr_t = torch.tensor(long_rows, dtype=torch.long, device=self.device)
            l_v, l_m = self.select_blocks_for_batch(
                sparse_layer_idx,
                queries_nhd[lr_t],
                v_src[lr_t],
                long_ns,
                k_budget=k_budget,
                sink_blocks=sink_blocks,
                recent_blocks=recent_blocks,
            )
            sel_vblks[lr_t] = l_v
            sel_valid[lr_t] = l_m
        return sel_vblks, sel_valid

    def select_blocks_for_query(
        self,
        sparse_layer_idx: int,
        query_1d: torch.Tensor,
        req_vblks: torch.Tensor,
        *,
        num_sealed: int,
        k_budget: int,
        sink_blocks: int = 2,
        recent_blocks: int = 16,
    ) -> torch.Tensor:
        """Select ascending virtual block IDs for one decode query via 4x16 INT8 Quest scoring."""
        if num_sealed <= 0:
            return req_vblks[:0]
        sealed_vblks = req_vblks[:num_sealed]
        if num_sealed <= k_budget:
            return sealed_vblks

        n_sink = min(max(0, int(sink_blocks)), num_sealed, int(k_budget))
        rem = int(k_budget) - n_sink
        n_recent = (
            min(int(recent_blocks), num_sealed - n_sink, rem)
            if (rem > 0 and recent_blocks > 0)
            else 0
        )
        n_mand = n_sink + n_recent
        k_dyn = int(k_budget) - n_mand
        mand_mask = self._mandatory_mask(
            num_sealed,
            sink_blocks=sink_blocks,
            recent_blocks=recent_blocks,
            k_budget=k_budget,
            device=sealed_vblks.device,
        )
        if k_dyn <= 0:
            return sealed_vblks[mand_mask]

        scores = self.score_queries(sparse_layer_idx, query_1d.unsqueeze(0), sealed_vblks).squeeze(0)
        scores = scores.masked_fill(mand_mask, -float("inf"))
        avail = num_sealed - n_mand
        k_pick = min(k_dyn, avail)
        if k_pick > 0:
            _, top_pos = torch.topk(scores, k=k_pick, largest=True)
            mand_mask[top_pos] = True
        return sealed_vblks[mand_mask]

    def select_tail_warmup_blocks(
        self,
        sparse_layer_idx: int,
        tail_queries_nhd: torch.Tensor,
        req_vblks: torch.Tensor,
        *,
        num_sealed: int,
        k_budget: int,
        sink_blocks: int = 2,
        recent_blocks: int = 16,
    ) -> torch.Tensor:
        """MFlashKV §6.3 recency-weighted union over trailing prompt queries for Step-1 warm-up."""
        if num_sealed <= 0:
            return req_vblks[:0]
        sealed_vblks = req_vblks[:num_sealed]
        if num_sealed <= k_budget or tail_queries_nhd.shape[0] <= 1:
            return self.select_blocks_for_query(
                sparse_layer_idx,
                tail_queries_nhd[-1],
                sealed_vblks,
                num_sealed=num_sealed,
                k_budget=k_budget,
                sink_blocks=sink_blocks,
                recent_blocks=recent_blocks,
            )

        n_sink = min(max(0, int(sink_blocks)), num_sealed, int(k_budget))
        rem = int(k_budget) - n_sink
        n_recent = (
            min(int(recent_blocks), num_sealed - n_sink, rem)
            if (rem > 0 and recent_blocks > 0)
            else 0
        )
        n_mand = n_sink + n_recent
        k_dyn = int(k_budget) - n_mand
        mand_mask = self._mandatory_mask(
            num_sealed,
            sink_blocks=sink_blocks,
            recent_blocks=recent_blocks,
            k_budget=k_budget,
            device=sealed_vblks.device,
        )
        if k_dyn <= 0:
            return sealed_vblks[mand_mask]

        scores = self.score_queries(sparse_layer_idx, tail_queries_nhd, sealed_vblks)  # [W, M]
        scores = scores.masked_fill(mand_mask.unsqueeze(0), -float("inf"))
        avail = num_sealed - n_mand
        k_pick = min(k_dyn, avail)
        w_len = int(scores.shape[0])

        _, top_per_q = torch.topk(scores, k=k_pick, dim=1, largest=True)  # [W, k_pick]

        # Recency priority: blocks selected by later prompt queries (`t -> W - 1`) win ties
        # via atomic-max semantics (`priority = latest_q * 1e3 + normalized_score`).
        recency_priority = torch.full((num_sealed,), -1.0, dtype=torch.float32, device=self.device)
        q_idx = torch.arange(w_len, dtype=torch.float32, device=self.device).unsqueeze(1).expand_as(top_per_q)
        recency_priority.scatter_reduce_(
            0,
            top_per_q.reshape(-1),
            q_idx.reshape(-1),
            reduce="amax",
            include_self=True,
        )

        # Normalize max raw score into [0, 1) as tie-breaker within the same latest query step
        finite_scores = torch.where(torch.isfinite(scores), scores, torch.full_like(scores, -1e9))
        max_score_b = finite_scores.amax(dim=0)
        s_lo = max_score_b[~mand_mask].min()
        s_hi = max_score_b[~mand_mask].max()
        norm_tie = (max_score_b - s_lo) / (s_hi - s_lo + 1e-6) * 0.5
        combined = torch.where(recency_priority >= 0.0, recency_priority + norm_tie, norm_tie - 10.0)
        combined = combined.masked_fill(mand_mask, -float("inf"))

        _, final_dyn = torch.topk(combined, k=k_pick, largest=True)
        mand_mask[final_dyn] = True
        return sealed_vblks[mand_mask]


__all__ = ["SubBlockSummaryIndex"]
