# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Anchored Pred-2D on Qwen's packed image patches (arXiv:2604.00886)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def _byte_threshold(threshold: float) -> int:
    # Compare in the units of the public option, including at k / 255.
    limit = math.floor(threshold * 255)
    if limit / 255 > threshold:
        return limit - 1
    return limit + int((limit + 1) / 255 <= threshold)


def select_merged_indices(
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    spatial_merge_size: int,
    temporal_patch_size: int,
    threshold: float,
    image_std: Sequence[float] | None = None,
    image_mean: Sequence[float] | None = None,
) -> list[torch.Tensor]:
    """Return per-image indices in the original merged grid, in raster order."""
    if pixel_values.device.type != "cpu" or image_grid_thw.device.type != "cpu":
        raise ValueError("PixelPrune requires CPU processor outputs")
    if pixel_values.ndim != 2 or not 0 <= threshold <= 1:
        raise ValueError("Invalid PixelPrune input or threshold")
    if spatial_merge_size <= 0 or temporal_patch_size <= 0:
        raise ValueError("Invalid patch geometry")

    # [patch, RGB, time, pixels]. Select a view of the first identical
    # frame without flattening across the temporal stride.
    frame = pixel_values.unflatten(1, (3, temporal_patch_size, -1))[:, :, 0]
    if frame.dtype == torch.uint8:
        threshold = _byte_threshold(threshold)
    else:
        if threshold and image_std is not None:
            if all(s == image_std[0] for s in image_std):
                threshold /= float(image_std[0])
            else:
                # Preserve the processor's rounding for unequal channel scales.
                std = frame.new_tensor(image_std).view(1, 3, 1)
                mean = frame.new_tensor(image_mean).view(1, 3, 1)
                frame = (frame * std).add_(mean)
        if frame.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            frame = frame.float()
    if frame.stride(-1) != 1:
        frame = frame.contiguous()

    if not hasattr(torch.ops._C, "pixel_prune"):
        from vllm.platforms import current_platform

        current_platform.import_kernels()

    merge = spatial_merge_size
    result = []
    offset = 0
    for t, h, w in image_grid_thw.tolist():
        if t != 1 or min(h, w) <= 0 or h % merge or w % merge:
            raise ValueError("PixelPrune requires a valid still image grid")
        end = offset + h * w
        if end > frame.shape[0]:
            raise ValueError("Image grid exceeds packed patch count")
        blocks = frame[offset:end].unflatten(0, (-1, merge**2))
        result.append(torch.ops._C.pixel_prune(blocks, w // merge, threshold))
        offset = end
    if offset != frame.shape[0]:
        raise ValueError("Image grid does not cover all patches")
    return result
