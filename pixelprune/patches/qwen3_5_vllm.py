"""Qwen3.5 inherits the Qwen3-VL image and MRoPE hooks."""

from .qwen3_vl_vllm import apply_patches

__all__ = ["apply_patches"]
