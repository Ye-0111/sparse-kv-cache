"""Block selection policies: full, sliding_window, dynamic_layer0, hybrid_dense_first_k, dynamic_per_layer."""

from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

import torch

from .block_meta import BlockState, BlockTable
from .config import TieredKVConfig


def score_quest_upper_bound(
    query_post_rope: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    score_agg: str = "max",
) -> torch.Tensor:
    """Compute Quest-style block interval upper-bound scores with GQA head grouping.

    Args:
        query_post_rope: Query tensor of shape [..., num_q_heads, ..., head_dim] or [num_q_heads, head_dim].
        k_min: Sealed block min Key tensor of shape [num_blocks, num_kv_heads, head_dim].
        k_max: Sealed block max Key tensor of shape [num_blocks, num_kv_heads, head_dim].
        score_agg: Reduction over query heads ("max" or "mean").

    Returns:
        1D FP32 score tensor of shape [num_blocks].
    """
    num_blocks, num_kv_heads, head_dim = k_min.shape
    if num_blocks == 0:
        return torch.empty((0,), device=k_min.device, dtype=torch.float32)

    q_2d = query_post_rope.reshape(-1, head_dim).to(device=k_min.device, dtype=torch.float32)
    num_q_heads = q_2d.shape[0]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Query head count ({num_q_heads}) must be divisible by KV head count ({num_kv_heads})"
        )
    num_kv_groups = num_q_heads // num_kv_heads
    q_grouped = q_2d.view(num_kv_heads, num_kv_groups, head_dim)
    q_pos = q_grouped.clamp(min=0.0)
    q_neg = q_grouped.clamp(max=0.0)

    scores_nhg = torch.einsum("hgd,nhd->nhg", q_pos, k_max.float()) + torch.einsum(
        "hgd,nhd->nhg", q_neg, k_min.float()
    )
    scores_flat = scores_nhg.reshape(num_blocks, num_q_heads)
    if score_agg == "max":
        return scores_flat.amax(dim=-1)
    if score_agg == "mean":
        return scores_flat.mean(dim=-1)
    raise ValueError(f"Unsupported score_agg '{score_agg}'")


class BlockSelector:
    """Control-plane selector determining active logical block IDs for each decode step."""

    @staticmethod
    def should_fallback_to_full(
        block_table: BlockTable,
        config: TieredKVConfig,
        include_new_tail_id: Optional[int] = None,
    ) -> bool:
        """Return True when adaptive fallback bypasses sparse selection because all blocks fit in HBM."""
        total_blocks = len(block_table) + (1 if include_new_tail_id is not None else 0)
        return bool(config.adaptive_full_fallback and total_blocks <= config.hbm_max_blocks)

    @staticmethod
    def _build_mandatory_and_recent(
        block_table: BlockTable,
        config: TieredKVConfig,
        tail_id: int,
        include_new_tail_id: Optional[int],
        extra_anchor_block_ids: Optional[Sequence[int]],
    ) -> Tuple[Set[int], int]:
        """Collect sinks, active tail, anchors, and recent-window blocks up to budget."""
        num_existing = len(block_table)
        budget = min(config.k_budget or config.hbm_max_blocks, config.hbm_max_blocks)

        mandatory: Set[int] = set(range(min(config.sink_blocks, num_existing)))
        mandatory.add(tail_id)
        for raw_anchors in (config.anchor_block_ids, extra_anchor_block_ids or ()):
            for aid in raw_anchors:
                if 0 <= int(aid) < num_existing:
                    mandatory.add(int(aid))

        if len(mandatory) > config.hbm_max_blocks:
            raise RuntimeError(
                f"Mandatory blocks ({len(mandatory)}) exceed hbm_max_blocks={config.hbm_max_blocks}"
            )

        selected_set = set(mandatory)
        recent_end = (num_existing - 1) if include_new_tail_id is not None else (num_existing - 2)
        recent_added = 0
        bid = recent_end
        while bid >= 0 and recent_added < config.recent_window_blocks:
            if bid not in selected_set:
                if len(selected_set) >= budget:
                    break
                selected_set.add(bid)
                recent_added += 1
            bid -= 1

        return selected_set, budget

    def select_mandatory_and_recent(
        self,
        block_table: BlockTable,
        config: TieredKVConfig,
        include_new_tail_id: Optional[int] = None,
        extra_anchor_block_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Return sorted mandatory + recent-window blocks prior to per-step dynamic scoring."""
        num_existing = len(block_table)
        if num_existing == 0 and include_new_tail_id is None:
            raise RuntimeError("Cannot select blocks from an empty BlockTable")
        if self.should_fallback_to_full(block_table, config, include_new_tail_id):
            total_blocks = num_existing + (1 if include_new_tail_id is not None else 0)
            return list(range(total_blocks))
        tail_id = include_new_tail_id if include_new_tail_id is not None else (num_existing - 1)
        selected_set, _ = self._build_mandatory_and_recent(
            block_table=block_table,
            config=config,
            tail_id=tail_id,
            include_new_tail_id=include_new_tail_id,
            extra_anchor_block_ids=extra_anchor_block_ids,
        )
        return sorted(selected_set)

    def select(
        self,
        block_table: BlockTable,
        config: TieredKVConfig,
        include_new_tail_id: Optional[int] = None,
        extra_anchor_block_ids: Optional[Sequence[int]] = None,
        query_post_rope: Optional[torch.Tensor] = None,
        summary_layer_idx: int = 0,
    ) -> List[int]:
        """Return sorted logical block IDs to attend over in the current decode step."""
        num_existing = len(block_table)
        if num_existing == 0 and include_new_tail_id is None:
            raise RuntimeError("Cannot select blocks from an empty BlockTable")

        total_blocks = num_existing + (1 if include_new_tail_id is not None else 0)
        if self.should_fallback_to_full(block_table, config, include_new_tail_id):
            return list(range(total_blocks))

        policy = config.selection_policy
        if policy == "full":
            if total_blocks > config.hbm_max_blocks:
                raise RuntimeError(
                    f"selection_policy='full' requires {total_blocks} blocks, exceeding "
                    f"hbm_max_blocks={config.hbm_max_blocks}"
                )
            return list(range(total_blocks))
        if policy == "full_streaming":
            return list(range(total_blocks))

        tail_id = include_new_tail_id if include_new_tail_id is not None else (num_existing - 1)
        if policy in (
            "sliding_window",
            "dynamic_layer0",
            "hybrid_dense_first_k",
            "dynamic_per_layer",
        ):
            selected_set, budget = self._build_mandatory_and_recent(
                block_table=block_table,
                config=config,
                tail_id=tail_id,
                include_new_tail_id=include_new_tail_id,
                extra_anchor_block_ids=extra_anchor_block_ids,
            )
            if policy == "sliding_window":
                return sorted(selected_set)

            dynamic_slots = budget - len(selected_set)
            if num_existing == 0:
                num_sealed = 0
            elif block_table.blocks[-1].state == BlockState.SEALED:
                num_sealed = num_existing
            else:
                num_sealed = num_existing - 1

            if dynamic_slots > 0 and num_sealed > 0:
                if query_post_rope is None:
                    raise ValueError(
                        f"selection_policy='{policy}' requires query_post_rope for dynamic scoring"
                    )
                k_min, k_max = block_table.get_layer_summary_views(
                    summary_layer_idx, num_sealed
                )
                scores = score_quest_upper_bound(
                    query_post_rope=query_post_rope,
                    k_min=k_min,
                    k_max=k_max,
                    score_agg=config.score_agg,
                )
                for bid in selected_set:
                    if 0 <= bid < num_sealed:
                        scores[bid] = -float("inf")

                avail = int(torch.isfinite(scores).sum().item())
                if avail > 0:
                    k_pick = min(dynamic_slots, avail)
                    top_ids = torch.argsort(-scores, stable=True)[:k_pick].tolist()
                    selected_set.update(int(x) for x in top_ids)

            return sorted(selected_set)

        raise ValueError(f"Unsupported selection_policy '{policy}'")
