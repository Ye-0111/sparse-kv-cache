"""Configuration dataclasses and validation for tiered sparse KV cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

_DTYPE_MAP = {
    "bfloat16": (torch.bfloat16, 2),
    "float16": (torch.float16, 2),
    "float32": (torch.float32, 4),
}

_VALID_SSD_IO_MODES = ("buffered_os_cache", "posix_fadvise_cold", "o_direct_cold")
_VALID_SELECTION_POLICIES = (
    "full",
    "full_streaming",
    "sliding_window",
    "dynamic_layer0",
    "hybrid_dense_first_k",
    "dynamic_per_layer",
)
_VALID_EVICTION_POLICIES = ("lru", "ref_lru")
_VALID_SUMMARY_MODES = ("layer0", "all_layers")
_VALID_SCORE_AGGS = ("max", "mean")


@dataclass
class ModelKVSpec:
    """KV cache geometry and dtype specification for a causal transformer model."""

    num_layers: int = 36
    num_attention_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    block_size: int = 16
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.num_layers <= 0 or self.num_attention_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("Layer and head counts must be positive")
        if self.head_dim <= 0 or self.block_size <= 0:
            raise ValueError("head_dim and block_size must be positive")
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        if self.dtype not in _DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{self.dtype}', expected one of {tuple(_DTYPE_MAP)}")

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_kv_heads

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPE_MAP[self.dtype][0]

    @property
    def dtype_bytes(self) -> int:
        return _DTYPE_MAP[self.dtype][1]

    @property
    def bytes_per_token(self) -> int:
        """Total bytes across all layers (K + V) for one token."""
        return self.num_layers * 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def bytes_per_block(self) -> int:
        """Total bytes across all layers (K + V) for one logical block."""
        return self.block_size * self.bytes_per_token

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelKVSpec":
        return cls(**{k: data[k] for k in data if k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TieredKVConfig:
    """Top-level configuration for the tiered sparse KV cache engine."""

    model_path: str = "/models/Qwen3-8B"
    kv_spec: ModelKVSpec = field(default_factory=ModelKVSpec)
    hbm_max_blocks: int = 544
    ram_max_blocks: int = 0
    ssd_cache_dir: Optional[str] = None
    ssd_io_mode: str = "o_direct_cold"
    selection_policy: str = "full"
    eviction_policy: str = "lru"
    adaptive_full_fallback: bool = False
    sink_blocks: int = 4
    recent_window_blocks: int = 32
    k_budget: Optional[int] = None
    anchor_block_ids: Tuple[int, ...] = ()
    summary_mode: str = "layer0"
    score_agg: str = "max"
    dense_first_k_layers: int = 2
    enable_prefix_cache: bool = False
    seed: int = 42
    enable_thinking: bool = False
    do_sample: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.kv_spec, dict):
            self.kv_spec = ModelKVSpec.from_dict(self.kv_spec)
        if not isinstance(self.anchor_block_ids, tuple):
            self.anchor_block_ids = tuple(int(x) for x in self.anchor_block_ids)
        if self.hbm_max_blocks < 1:
            raise ValueError(f"hbm_max_blocks must be >= 1, got {self.hbm_max_blocks}")
        if self.ram_max_blocks < 0:
            raise ValueError(f"ram_max_blocks must be >= 0, got {self.ram_max_blocks}")
        if self.sink_blocks < 0 or self.recent_window_blocks < 0:
            raise ValueError("sink_blocks and recent_window_blocks must be >= 0")
        if self.k_budget is not None and self.k_budget < 1:
            raise ValueError(f"k_budget must be >= 1 when set, got {self.k_budget}")
        if self.ssd_io_mode not in _VALID_SSD_IO_MODES:
            raise ValueError(f"Invalid ssd_io_mode '{self.ssd_io_mode}'")
        if self.selection_policy not in _VALID_SELECTION_POLICIES:
            raise ValueError(f"Invalid selection_policy '{self.selection_policy}'")
        if self.eviction_policy not in _VALID_EVICTION_POLICIES:
            raise ValueError(f"Invalid eviction_policy '{self.eviction_policy}'")
        if self.summary_mode not in _VALID_SUMMARY_MODES:
            raise ValueError(f"Invalid summary_mode '{self.summary_mode}'")
        if self.score_agg not in _VALID_SCORE_AGGS:
            raise ValueError(f"Invalid score_agg '{self.score_agg}'")
        if self.dense_first_k_layers < 0:
            raise ValueError(f"dense_first_k_layers must be >= 0, got {self.dense_first_k_layers}")
        if self.selection_policy in ("dynamic_per_layer", "hybrid_dense_first_k"):
            self.summary_mode = "all_layers"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TieredKVConfig":
        kwargs = dict(data)
        if "kv_spec" in kwargs and isinstance(kwargs["kv_spec"], dict):
            kwargs["kv_spec"] = ModelKVSpec.from_dict(kwargs["kv_spec"])
        valid = {k: v for k, v in kwargs.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["kv_spec"] = self.kv_spec.to_dict()
        out["anchor_block_ids"] = list(self.anchor_block_ids)
        return out
