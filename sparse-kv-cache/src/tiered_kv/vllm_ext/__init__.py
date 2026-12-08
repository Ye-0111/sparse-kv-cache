"""Non-invasive runtime optimizations and safety guards for Hygon DCU vLLM 0.9.2."""

from __future__ import annotations

import os
from typing import Any, Optional

_INSTALLED: bool = False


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

    _INSTALLED = True
    return True


__all__ = [
    "install_hygon_vllm_optimizations",
    "validate_or_default_hygon_block_size",
]
