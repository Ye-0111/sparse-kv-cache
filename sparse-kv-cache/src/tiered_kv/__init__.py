"""Core package for 3-tier sparse KV cache research prototype."""

from .block_meta import BlockMeta, BlockState, BlockTable, PrefixBlockCache, compute_prefix_hash
from .config import ModelKVSpec, TieredKVConfig
from .engine import PagedKVEngine, TieredKVEngine
from .eviction import LRUEvictor, RefLRUEvictor, TieredBlockManager
from .profiler import FourPhaseMemoryStats, InferenceProfiler
from .selector import BlockSelector, score_quest_upper_bound
from .storage_tiers import HBMFixedPool, NVMeSSDStore, PinnedRAMPool

__all__ = [
    "BlockMeta",
    "BlockSelector",
    "BlockState",
    "BlockTable",
    "FourPhaseMemoryStats",
    "HBMFixedPool",
    "InferenceProfiler",
    "LRUEvictor",
    "ModelKVSpec",
    "NVMeSSDStore",
    "PagedKVEngine",
    "PinnedRAMPool",
    "PrefixBlockCache",
    "RefLRUEvictor",
    "TieredBlockManager",
    "TieredKVConfig",
    "TieredKVEngine",
    "compute_prefix_hash",
    "score_quest_upper_bound",
]

__version__ = "0.3.0"
