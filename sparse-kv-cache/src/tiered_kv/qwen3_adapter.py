"""Qwen3 dynamic-graph adapter managing Post-RoPE KV writes, chunked prefix-reuse prefill, and paged attention."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from .storage_tiers import HBMFixedPool


class Qwen3PagedAdapter:
    """Executes Qwen3ForCausalLM prefill and layer-decomposed decode against paged HBMFixedPool."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.backbone = model.model
        self.embed_tokens = self.backbone.embed_tokens
        self.rotary_emb = self.backbone.rotary_emb
        self.layers = self.backbone.layers
        self.norm = self.backbone.norm
        self.lm_head = model.lm_head
        self.num_layers = int(model.config.num_hidden_layers)

    @staticmethod
    def _project_qkv_rope(
        attn: torch.nn.Module,
        normed_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Q/K/V projections, QK-Norm, and RoPE in Qwen3's exact Post-RoPE order."""
        input_shape = normed_hidden.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)

        q = attn.q_norm(attn.q_proj(normed_hidden).view(hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed_hidden).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(normed_hidden).view(hidden_shape).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    @staticmethod
    def _attend_and_mlp(
        decoder_layer: torch.nn.Module,
        residual: torch.Tensor,
        q: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        is_causal: bool,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute repeat_kv + SDPA, output projection, residual, and post-attention MLP."""
        attn = decoder_layer.self_attn
        k_rep = repeat_kv(k_ctx, attn.num_key_value_groups)
        v_rep = repeat_kv(v_ctx, attn.num_key_value_groups)

        attn_out = F.scaled_dot_product_attention(
            q,
            k_rep,
            v_rep,
            attn_mask=attn_mask,
            dropout_p=0.0,
            scale=attn.scaling,
            is_causal=is_causal if attn_mask is None else False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(*residual.shape[:-1], -1)
        hidden = residual + attn.o_proj(attn_out)

        residual = hidden
        hidden = decoder_layer.post_attention_layernorm(hidden)
        hidden = residual + decoder_layer.mlp(hidden)
        return hidden

    def embed_and_rotary(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed tokens and compute RoPE (cos, sin) tables for given logical position_ids."""
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(hidden, position_ids)
        return hidden, cos, sin

    def project_layer_qkv(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply pre-attention norm and project Post-RoPE Q, K, and V for one layer."""
        decoder_layer = self.layers[layer_idx]
        residual = hidden
        normed = decoder_layer.input_layernorm(hidden)
        q, k, v = self._project_qkv_rope(decoder_layer.self_attn, normed, cos, sin)
        return residual, q, k, v

    def attend_and_mlp_layer(
        self,
        layer_idx: int,
        residual: torch.Tensor,
        q: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """Finish attention, output projection, and MLP for one layer."""
        return self._attend_and_mlp(
            decoder_layer=self.layers[layer_idx],
            residual=residual,
            q=q,
            k_ctx=k_ctx,
            v_ctx=v_ctx,
            is_causal=is_causal,
        )

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply final RMSNorm and LM head to obtain last-token logits [B, 1, vocab]."""
        hidden = self.norm(hidden)
        return self.lm_head(hidden[:, -1:, :])

    def prefill(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hbm_pool: HBMFixedPool,
        slot_ids: Sequence[int],
    ) -> torch.Tensor:
        """Run full-context prefill directly into hbm_pool and return last-token logits."""
        hidden, cos, sin = self.embed_and_rotary(input_ids, position_ids)
        is_causal = hidden.shape[1] > 1

        for layer_idx in range(self.num_layers):
            residual, q, k, v = self.project_layer_qkv(layer_idx, hidden, cos, sin)
            hbm_pool.write_prefill_layer(layer_idx, k, v, slot_ids)
            hidden = self.attend_and_mlp_layer(
                layer_idx=layer_idx,
                residual=residual,
                q=q,
                k_ctx=k,
                v_ctx=v,
                is_causal=is_causal,
            )

        return self.compute_logits(hidden)

    def prefill_collect_kv(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run full-context prefill and return (last-token logits, per-layer Post-RoPE K/V list)."""
        hidden, cos, sin = self.embed_and_rotary(input_ids, position_ids)
        is_causal = hidden.shape[1] > 1
        layer_kv_list: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for layer_idx in range(self.num_layers):
            residual, q, k, v = self.project_layer_qkv(layer_idx, hidden, cos, sin)
            layer_kv_list.append((k.detach(), v.detach()))
            hidden = self.attend_and_mlp_layer(
                layer_idx=layer_idx,
                residual=residual,
                q=q,
                k_ctx=k,
                v_ctx=v,
                is_causal=is_causal,
            )

        return self.compute_logits(hidden), layer_kv_list

    def prefill_suffix_with_prefix_kv(
        self,
        suffix_ids: torch.Tensor,
        suffix_position_ids: torch.Tensor,
        prefix_kv_list: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        chunk_size: int = 256,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Prefill uncached suffix tokens conditioning on cached Post-RoPE prefix K/V."""
        hidden, cos, sin = self.embed_and_rotary(suffix_ids, suffix_position_ids)
        bsz, s_suf, _ = hidden.shape
        l_pre = int(prefix_kv_list[0][0].shape[2])
        suffix_kv_list: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for layer_idx in range(self.num_layers):
            decoder_layer = self.layers[layer_idx]
            attn = decoder_layer.self_attn
            residual, q_suf, k_suf, v_suf = self.project_layer_qkv(layer_idx, hidden, cos, sin)
            suffix_kv_list.append((k_suf.detach(), v_suf.detach()))

            k_pre, v_pre = prefix_kv_list[layer_idx]
            k_all = torch.cat([k_pre, k_suf], dim=2)
            v_all = torch.cat([v_pre, v_suf], dim=2)

            if s_suf == 1:
                k_rep = repeat_kv(k_all, attn.num_key_value_groups)
                v_rep = repeat_kv(v_all, attn.num_key_value_groups)
                attn_out = F.scaled_dot_product_attention(
                    q_suf,
                    k_rep,
                    v_rep,
                    attn_mask=None,
                    dropout_p=0.0,
                    scale=attn.scaling,
                    is_causal=False,
                )
            elif hidden.device.type == "cuda":
                k_rep = repeat_kv(k_all, attn.num_key_value_groups)
                v_rep = repeat_kv(v_all, attn.num_key_value_groups)
                attn_out = F.scaled_dot_product_attention(
                    q_suf,
                    k_rep,
                    v_rep,
                    attn_mask=causal_lower_right(s_suf, l_pre + s_suf),
                    dropout_p=0.0,
                    scale=attn.scaling,
                    is_causal=False,
                )
            else:
                attn_chunks: List[torch.Tensor] = []
                for c0 in range(0, s_suf, chunk_size):
                    c1 = min(c0 + chunk_size, s_suf)
                    q_chunk = q_suf[:, :, c0:c1, :]
                    k_ctx = k_all[:, :, : l_pre + c1, :]
                    v_ctx = v_all[:, :, : l_pre + c1, :]
                    k_rep = repeat_kv(k_ctx, attn.num_key_value_groups)
                    v_rep = repeat_kv(v_ctx, attn.num_key_value_groups)

                    q_pos = (
                        torch.arange(c0, c1, device=hidden.device, dtype=torch.long).unsqueeze(1)
                        + l_pre
                    )
                    k_pos = torch.arange(l_pre + c1, device=hidden.device, dtype=torch.long).unsqueeze(0)
                    causal_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)

                    chunk_out = F.scaled_dot_product_attention(
                        q_chunk,
                        k_rep,
                        v_rep,
                        attn_mask=causal_mask,
                        dropout_p=0.0,
                        scale=attn.scaling,
                        is_causal=False,
                    )
                    attn_chunks.append(chunk_out)
                attn_out = torch.cat(attn_chunks, dim=2)

            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, s_suf, -1)
            hidden = residual + attn.o_proj(attn_out)
            hidden = hidden + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden))

        return self.compute_logits(hidden), suffix_kv_list

    def decode_step(
        self,
        input_id: torch.Tensor,
        logical_pos: int,
        hbm_pool: HBMFixedPool,
        write_slot: int,
        write_offset: int,
        selected_slots_tensor: torch.Tensor,
        last_block_valid_tokens: int,
    ) -> torch.Tensor:
        """Run single-token autoregressive decode at true logical_pos against selected HBM blocks."""
        position_ids = torch.tensor([[logical_pos]], device=input_id.device, dtype=torch.long)
        hidden, cos, sin = self.embed_and_rotary(input_id, position_ids)

        for layer_idx in range(self.num_layers):
            residual, q, k, v = self.project_layer_qkv(layer_idx, hidden, cos, sin)
            hbm_pool.write_token_layer(layer_idx, k, v, write_slot, write_offset)
            k_ctx, v_ctx = hbm_pool.gather_layer(
                layer_idx, selected_slots_tensor, last_block_valid_tokens
            )
            hidden = self.attend_and_mlp_layer(
                layer_idx=layer_idx,
                residual=residual,
                q=q,
                k_ctx=k_ctx,
                v_ctx=v_ctx,
                is_causal=False,
            )

        return self.compute_logits(hidden)
