# Modified in this fork to limit host changes and reject conflicting installs.
"""vLLM general plugin entry point. Leave disabled hosts untouched."""

import os


def maybe_apply_patches() -> None:
    if os.getenv("PIXELPRUNE_ENABLED", "").lower() not in ("true", "1", "yes"):
        return

    from vllm.config.multimodal import MultiModalConfig

    if hasattr(MultiModalConfig, "is_pixel_prune_enabled"):
        raise RuntimeError("Use either native PixelPrune or the plugin, not both.")
    from .qwen3_vl_vllm import apply_patches

    # Qwen3.5 inherits the patched methods in the supported vLLM release.
    apply_patches()
