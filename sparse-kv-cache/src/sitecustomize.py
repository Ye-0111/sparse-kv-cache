"""Opt-in runtime hook for Hygon DCU vLLM extensions (active only when HYGON_VLLM_EXT_ENABLE=1)."""

from __future__ import annotations

import os

if os.environ.get("HYGON_VLLM_EXT_ENABLE", "0") == "1":
    from tiered_kv.vllm_ext import install_hygon_vllm_optimizations

    install_hygon_vllm_optimizations()
