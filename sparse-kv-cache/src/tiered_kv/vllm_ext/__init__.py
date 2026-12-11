"""Non-invasive runtime optimizations and safety guards for Hygon DCU vLLM 0.9.2."""

from __future__ import annotations

import os
import weakref
from typing import Any, List, Optional

_INSTALLED: bool = False
_ACTIVE_P3_PLANNERS: List[Any] = []
_ACTIVE_P4_PLANNERS: List[Any] = []


def clear_p3_planners() -> None:
    """Close and release all active Stage P3 planners."""
    while _ACTIVE_P3_PLANNERS:
        p = _ACTIVE_P3_PLANNERS.pop()
        try:
            p.close()
        except Exception:
            pass


def clear_p4_planners() -> None:
    """Close and release all active Stage P4 unified planners and hubs."""
    while _ACTIVE_P4_PLANNERS:
        p = _ACTIVE_P4_PLANNERS.pop()
        try:
            p.close()
        except Exception:
            pass
    from tiered_kv.vllm_ext.p4_unified_sparse_connector import clear_unified_hubs

    clear_unified_hubs()


def validate_or_default_hygon_block_size(
    block_size: Optional[int],
    *,
    use_v1: Optional[bool] = None,
    flash_attn_pa: Optional[bool] = None,
    auto_bs64: Optional[bool] = None,
    strict_bs64: Optional[bool] = None,
    allow_triton_bs16: Optional[bool] = None,
) -> int:
    """Enforce safe block_size=64 on Hygon DCU and prevent silent decode corruption.

    Empirical verification on K100_AI (vllm 0.9.2+das.opt1.dtk25042) showed:
    - V0 + ROCmFlashAttention + block_size=16 silently corrupts KV addressing
      starting at Decode step 1 (1/33 token match, 0.0 multi-needle recall) and
      crashes prefix caching inside `vllm_mha_varlen_fwd`.
    - V1 + block_size=16 silently falls back to un-tuned TritonAttentionBackend,
      inflating 32K cold prefill TTFT to ~438s.
    """
    import vllm.envs as envs

    if use_v1 is None:
        use_v1 = bool(envs.VLLM_USE_V1)
    if flash_attn_pa is None:
        flash_attn_pa = bool(envs.VLLM_USE_FLASH_ATTN_PA)
    if auto_bs64 is None:
        auto_bs64 = os.environ.get("HYGON_AUTO_BLOCK_SIZE_64", "1") == "1"
    if strict_bs64 is None:
        strict_bs64 = os.environ.get("HYGON_STRICT_BLOCK_SIZE_64", "1") == "1"
    if allow_triton_bs16 is None:
        allow_triton_bs16 = os.environ.get("HYGON_ALLOW_TRITON_BS16", "0") == "1"

    if block_size is None:
        return 64 if auto_bs64 else 16

    bs = int(block_size)
    if bs == 64:
        return 64

    if (not use_v1) and flash_attn_pa:
        raise ValueError(
            f"Hygon ROCmFlashAttention (V0 with VLLM_USE_FLASH_ATTN_PA=1) requires "
            f"block_size=64, got block_size={bs}. Using block_size!=64 causes silent "
            f"decode KV corruption (gibberish output) and prefix-cache RuntimeError. "
            f"Set block_size=64 or omit block_size."
        )

    if use_v1 and strict_bs64 and not allow_triton_bs16:
        raise ValueError(
            f"Hygon vLLM V1 CK-Prefill optimization requires block_size=64, got "
            f"block_size={bs}. block_size=16 triggers slow Triton fallback (~438s at 32K). "
            f"Set block_size=64 or export HYGON_ALLOW_TRITON_BS16=1 to opt out."
        )

    return bs


def install_hygon_vllm_optimizations() -> bool:
    """Install Hygon CK Prefill routing and block_size=64 guard in-process (idempotent).

    Safe for vLLM V1 `spawn` multiprocessing when paired with `src/sitecustomize.py`
    and `HYGON_VLLM_EXT_ENABLE=1`.
    """
    global _INSTALLED
    if _INSTALLED:
        return True

    os.environ["HYGON_VLLM_EXT_ENABLE"] = "1"
    os.environ.setdefault("HYGON_AUTO_BLOCK_SIZE_64", "1")
    os.environ.setdefault("HYGON_STRICT_BLOCK_SIZE_64", "1")
    os.environ.setdefault("HYGON_CK_PREFILL_ENABLE", "1")
    if os.environ.get("HYGON_ALLOW_TRITON_BS16", "0") != "1":
        os.environ["VLLM_USE_FLASH_ATTN_PA"] = "1"

    import vllm.attention.selector as attn_selector
    import vllm.config as vllm_config_mod
    import vllm.envs as envs
    from vllm.logger import init_logger
    from vllm.platforms.interface import _Backend
    from vllm.platforms.rocm import RocmPlatform

    logger = init_logger(__name__)

    # 1. Wrap RocmPlatform.check_and_update_config
    orig_check_and_update = RocmPlatform.__dict__["check_and_update_config"].__func__

    @classmethod  # type: ignore[misc]
    def _hygon_check_and_update_config(cls: Any, vllm_config: Any) -> None:
        cache_config = getattr(vllm_config, "cache_config", None)
        if cache_config is not None:
            cache_config.block_size = validate_or_default_hygon_block_size(
                cache_config.block_size
            )
        orig_check_and_update(cls, vllm_config)
        if cache_config is not None:
            cache_config.block_size = validate_or_default_hygon_block_size(
                cache_config.block_size
            )

    RocmPlatform.check_and_update_config = _hygon_check_and_update_config  # type: ignore[method-assign]

    # 2. Wrap CacheConfig.__post_init__ & _verify_args so standalone CacheConfig checks enforce bs=64
    CacheConfig = vllm_config_mod.CacheConfig
    orig_cache_post_init = CacheConfig.__post_init__

    def _hygon_cache_post_init(self: Any) -> None:
        self.block_size = validate_or_default_hygon_block_size(self.block_size)
        orig_cache_post_init(self)

    CacheConfig.__post_init__ = _hygon_cache_post_init  # type: ignore[method-assign]

    orig_cache_init = CacheConfig.__init__

    def _hygon_cache_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if "block_size" in kwargs and kwargs["block_size"] is None:
            kwargs = dict(kwargs)
            kwargs["block_size"] = validate_or_default_hygon_block_size(None)
        elif args and args[0] is None:
            args = (validate_or_default_hygon_block_size(None), *args[1:])
        orig_cache_init(self, *args, **kwargs)
        self.block_size = validate_or_default_hygon_block_size(self.block_size)

    # Only wrap __init__ if pydantic dataclass allows direct assignment without breaking signature
    try:
        if not getattr(CacheConfig.__init__, "__hygon_wrapped__", False):
            _hygon_cache_init.__hygon_wrapped__ = True  # type: ignore[attr-defined]
            CacheConfig.__init__ = _hygon_cache_init  # type: ignore[method-assign]
    except Exception:
        pass

    # 3. Wrap RocmPlatform.get_attn_backend_cls to route bs=64 to HygonCKFlashAttentionBackend
    orig_get_attn_backend_cls = RocmPlatform.__dict__["get_attn_backend_cls"].__func__

    @classmethod  # type: ignore[misc]
    def _hygon_get_attn_backend_cls(
        cls: Any,
        selected_backend: Any,
        head_size: int,
        dtype: Any,
        kv_cache_dtype: Optional[str],
        block_size: int,
        use_v1: bool,
        use_mla: bool,
    ) -> str:
        ck_enabled = os.environ.get("HYGON_CK_PREFILL_ENABLE", "1") == "1"
        allowed_backends = (
            None,
            _Backend.FLASH_ATTN,
            _Backend.ROCM_FLASH,
            _Backend.FLASH_ATTN_VLLM_V1,
        )
        if (
            ck_enabled
            and not use_mla
            and block_size == 64
            and selected_backend in allowed_backends
        ):
            if use_v1:
                os.environ["VLLM_USE_FLASH_ATTN_PA"] = "1"
                logger.info_once(
                    "Using Hygon CK-Prefill + FlashAttn-Decode backend on V1 engine (block_size=64)."
                )
                return "tiered_kv.vllm_ext.hygon_ck_attn_backend.HygonCKFlashAttentionBackend"
            if envs.VLLM_USE_FLASH_ATTN_PA or os.environ.get("VLLM_USE_FLASH_ATTN_PA", "1") == "1":
                os.environ["VLLM_USE_FLASH_ATTN_PA"] = "1"
                logger.info_once(
                    "Using Hygon CK-Prefill + ROCmFlashAttn-Decode backend on V0 engine (block_size=64)."
                )
                return "tiered_kv.vllm_ext.hygon_ck_attn_backend.HygonV0CKFlashAttentionBackend"

        return orig_get_attn_backend_cls(
            cls,
            selected_backend,
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_v1,
            use_mla,
        )

    RocmPlatform.get_attn_backend_cls = _hygon_get_attn_backend_cls  # type: ignore[method-assign]
    attn_selector._cached_get_attn_backend.cache_clear()

    # 4. Register HygonTieredKVConnector (P2) & HygonUnifiedSparseKVConnector (P4) lazily
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    if "HygonTieredKVConnector" not in KVConnectorFactory._registry:
        KVConnectorFactory.register_connector(
            "HygonTieredKVConnector",
            "tiered_kv.vllm_ext.vllm_tiered_connector",
            "HygonTieredKVConnector",
        )
    if "HygonUnifiedSparseKVConnector" not in KVConnectorFactory._registry:
        KVConnectorFactory.register_connector(
            "HygonUnifiedSparseKVConnector",
            "tiered_kv.vllm_ext.p4_unified_sparse_connector",
            "HygonUnifiedSparseKVConnector",
        )

    # 5. Install dynamic Stage P3 / Stage P4 Hybrid-2 Asymmetric KV + Global Single-Layer LRU hooks
    # Activated at engine creation only when HYGON_P3_SPARSE_ENABLE=1 or HYGON_P4_UNIFIED_ENABLE=1.
    import vllm.v1.core.kv_cache_utils as kv_cache_utils
    import vllm.v1.engine.core as engine_core_mod
    import vllm.v1.worker.gpu_model_runner as gpu_runner_mod
    from vllm.model_executor.models.utils import extract_layer_index
    from vllm.utils import cdiv
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    orig_get_kv_cache_config = kv_cache_utils.get_kv_cache_config

    def _resolve_asymmetric_env_cfg() -> tuple[str, dict[str, Any]]:
        from tiered_kv.vllm_ext.global_lru_planner import parse_p3_env_config
        from tiered_kv.vllm_ext.p4_unified_sparse_connector import parse_p4_env_config

        cfg_p3 = parse_p3_env_config()
        if cfg_p3["enabled"]:
            return "p3", cfg_p3
        cfg_p4 = parse_p4_env_config()
        if cfg_p4["enabled"]:
            return "p4", cfg_p4
        return "none", cfg_p3

    def _hygon_p3_get_kv_cache_config(
        vllm_config: Any,
        kv_cache_spec: dict[str, Any],
        available_memory: int,
    ) -> KVCacheConfig:
        from tiered_kv.vllm_ext.subblock_summary import SubBlockSummaryIndex

        mode, cfg = _resolve_asymmetric_env_cfg()
        if mode == "none" or not kv_cache_utils.is_kv_cache_type_uniform(kv_cache_spec):
            return orig_get_kv_cache_config(vllm_config, kv_cache_spec, available_memory)

        kv_cache_utils.check_enough_kv_cache_memory(vllm_config, kv_cache_spec, available_memory)
        layer_names = sorted(
            kv_cache_spec.keys(),
            key=extract_layer_index,
        )
        n_layers = len(layer_names)
        dense_k = min(max(1, cfg["dense_first_k"]), n_layers)
        if n_layers <= dense_k:
            return orig_get_kv_cache_config(vllm_config, kv_cache_spec, available_memory)

        page_size = kv_cache_utils.get_uniform_page_size(kv_cache_spec)
        block_size = int(vllm_config.cache_config.block_size)
        min_v = cdiv(int(vllm_config.model_config.max_model_len), block_size) + 4
        v_blocks = max(min_v, int(cfg["max_virtual_blocks"]))

        first_spec = kv_cache_spec[layer_names[0]]
        n_sparse = n_layers - dense_k
        index_bytes = SubBlockSummaryIndex.bytes_for_blocks(
            v_blocks,
            num_sparse_layers=n_sparse,
            num_kv_heads=int(first_spec.num_kv_heads),
            head_dim=int(first_spec.head_size),
        )
        dense_bytes = dense_k * v_blocks * page_size
        overhead_bytes = int(cfg["headroom_gib"] * (1024 ** 3))

        if cfg["hot_pool_slots_override"] > 0:
            p_hot = int(cfg["hot_pool_slots_override"])
        else:
            rem_bytes = available_memory - dense_bytes - index_bytes - overhead_bytes
            if rem_bytes < page_size * 512:
                raise ValueError(
                    f"Insufficient GPU memory for Stage {mode.upper()} asymmetric layout: "
                    f"avail={available_memory / (1024**3):.2f} GiB, dense={dense_bytes / (1024**3):.2f} GiB, "
                    f"index={index_bytes / (1024**3):.2f} GiB"
                )
            p_hot = rem_bytes // page_size

        kv_cache_tensors = [
            KVCacheTensor(size=v_blocks * page_size, shared_by=[ln])
            for ln in layer_names[:dense_k]
        ]
        kv_cache_tensors.append(
            KVCacheTensor(size=p_hot * page_size, shared_by=layer_names[dense_k:])
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=v_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_utils.create_kv_cache_group_specs(
                kv_cache_spec, [layer_names]
            ),
        )
        max_conc = kv_cache_utils.get_max_concurrency_for_kv_cache_config(
            vllm_config, kv_cache_config
        )
        logger.info(
            "Stage %s Asymmetric KV: V=%d (%.2fx @ %d tok), P_hot=%d (%.2f GiB), "
            "dense_layers=%d, sparse_layers=%d, subblock_idx=%.2f GiB",
            mode.upper(),
            v_blocks,
            max_conc,
            int(vllm_config.model_config.max_model_len),
            p_hot,
            (p_hot * page_size) / (1024 ** 3),
            dense_k,
            n_sparse,
            index_bytes / (1024 ** 3),
        )
        logger.info(
            "Maximum concurrency for %s tokens per request: %.2fx",
            f"{int(vllm_config.model_config.max_model_len):,}",
            max_conc,
        )
        return kv_cache_config

    kv_cache_utils.get_kv_cache_config = _hygon_p3_get_kv_cache_config
    engine_core_mod.get_kv_cache_config = _hygon_p3_get_kv_cache_config

    GPUModelRunner = gpu_runner_mod.GPUModelRunner
    orig_init_kv_cache = GPUModelRunner.initialize_kv_cache
    orig_update_states = GPUModelRunner._update_states

    def _hygon_p3_init_kv_cache(self: Any, kv_cache_config: Any) -> None:
        orig_init_kv_cache(self, kv_cache_config)
        mode, cfg = _resolve_asymmetric_env_cfg()
        if mode == "none" or len(kv_cache_config.kv_cache_tensors) < 2:
            self._hygon_p3_planner = None
            return

        fwd_ctx = self.compilation_config.static_forward_context
        layer_names = sorted(
            kv_cache_config.kv_cache_groups[0].layer_names,
            key=extract_layer_index,
        )
        n_layers = len(layer_names)
        dense_k = min(max(1, cfg["dense_first_k"]), n_layers)
        if n_layers <= dense_k:
            self._hygon_p3_planner = None
            return

        v_blocks = int(kv_cache_config.num_blocks)
        sparse_head_cache = self.kv_caches[dense_k]
        p_hot = int(sparse_head_cache[0].shape[0])
        mc = self.model_config
        cc = self.cache_config
        pc = self.parallel_config

        if mode == "p4":
            os.environ.setdefault("HYGON_CK_PREFILL_MIN_QLEN", "1")
            from tiered_kv.vllm_ext.p4_unified_sparse_connector import (
                UnifiedPrefixSparsePlanner,
                get_or_create_unified_hub,
            )

            hub = get_or_create_unified_hub(self.vllm_config)
            planner: Any = UnifiedPrefixSparsePlanner(
                hub=hub,
                num_layers=n_layers,
                dense_first_k=dense_k,
                max_virtual_blocks=v_blocks,
                hot_pool_slots=p_hot,
                block_size=int(cc.block_size),
                num_kv_heads=int(mc.get_num_kv_heads(pc)),
                num_q_heads=int(mc.get_num_attention_heads(pc)),
                head_dim=int(mc.get_head_size()),
                dtype=mc.dtype,
                device=self.device,
                k_budget=cfg["k_budget"],
                sparse_prefix_prefill_k=cfg["sparse_prefix_prefill_k"],
                sink_blocks=cfg["sink_blocks"],
                recent_blocks=cfg["recent_blocks"],
                tail_warmup_tokens=cfg["tail_warmup_tokens"],
                decode_select_stride=cfg["decode_select_stride"],
                enable_lookahead_prefetch=cfg["enable_lookahead_prefetch"],
                max_num_reqs=int(self.scheduler_config.max_num_seqs),
                max_prefill_blocks=max(64, (int(mc.max_model_len) // int(cc.block_size)) + 8),
            )
            _ACTIVE_P4_PLANNERS.append(planner)
        else:
            from tiered_kv.vllm_ext.global_lru_planner import GlobalSingleLayerLRUPlanner

            planner = GlobalSingleLayerLRUPlanner(
                num_layers=n_layers,
                dense_first_k=dense_k,
                max_virtual_blocks=v_blocks,
                hot_pool_slots=p_hot,
                block_size=int(cc.block_size),
                num_kv_heads=int(mc.get_num_kv_heads(pc)),
                num_q_heads=int(mc.get_num_attention_heads(pc)),
                head_dim=int(mc.get_head_size()),
                dtype=mc.dtype,
                device=self.device,
                k_budget=cfg["k_budget"],
                sink_blocks=cfg["sink_blocks"],
                recent_blocks=cfg["recent_blocks"],
                tail_warmup_tokens=cfg["tail_warmup_tokens"],
                enable_lookahead_prefetch=cfg["enable_lookahead_prefetch"],
                ddr_max_slots=cfg["ddr_max_slots"],
                ssd_max_slots=cfg["ssd_max_slots"],
                ssd_cache_dir=cfg["ssd_cache_dir"],
                ssd_queue_depth=cfg["ssd_queue_depth"],
                ssd_io_mode=cfg["ssd_io_mode"],
                max_num_reqs=int(self.scheduler_config.max_num_seqs),
                max_prefill_blocks=max(64, (int(mc.max_model_len) // int(cc.block_size)) + 8),
                stats_out_path=cfg["stats_out_path"],
                cleanup_ssd_on_close=True,
                tag=f"vllm_{os.getpid()}",
            )
            _ACTIVE_P3_PLANNERS.append(planner)

        planner.bind_hot_kv_cache(sparse_head_cache)
        for l_idx, l_name in enumerate(layer_names):
            attn_mod = fwd_ctx.get(l_name)
            if attn_mod is None:
                continue
            attn_mod._hygon_layer_idx = l_idx
            if l_idx >= dense_k and hasattr(attn_mod, "impl"):
                attn_mod.impl._hygon_p3_planner = planner
        self._hygon_p3_planner = planner
        weakref.finalize(self, planner.close)

    def _hygon_p3_update_states(self: Any, scheduler_output: Any) -> None:
        planner = getattr(self, "_hygon_p3_planner", None)
        if planner is not None:
            for req_id in scheduler_output.finished_req_ids:
                req_st = self.requests.get(req_id)
                extra = req_st.block_ids[0] if (req_st is not None and req_st.block_ids) else None
                planner.release_request(req_id, extra_vblks=extra)
        orig_update_states(self, scheduler_output)
        if planner is not None:
            planner.update_peak_active_requests(len(self.requests))

    GPUModelRunner.initialize_kv_cache = _hygon_p3_init_kv_cache  # type: ignore[method-assign]
    GPUModelRunner._update_states = _hygon_p3_update_states  # type: ignore[method-assign]

    _INSTALLED = True
    return True


__all__ = [
    "clear_p3_planners",
    "clear_p4_planners",
    "install_hygon_vllm_optimizations",
    "validate_or_default_hygon_block_size",
]
