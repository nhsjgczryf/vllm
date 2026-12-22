"""Optional CPU fast path for packed Qwen still images in the vLLM plugin."""

import os

import numpy as np
import torch

from ..methods.pred_2d import Pred2DSelector

try:
    from .. import _packed
except ImportError:
    _packed = None

try:
    from numba import njit
except ImportError:
    njit = None


def _matches(pixels, a, b, block, threshold):
    if a == b:
        return True
    half = np.float32(0.5)
    for patch in range(block):
        for channel in range(3):
            # The second 16x16 temporal plane duplicates the first.
            start = channel * 512
            left = pixels[a * block + patch]
            right = pixels[b * block + patch]
            if pixels.itemsize == 1:
                maximum = 0
                for i in range(start, start + 256):
                    maximum = max(maximum, abs(np.int32(left[i]) - np.int32(right[i])))
                if maximum > threshold:
                    return False
                continue
            for edge in (start, start + 255):
                if (
                    abs((left[edge] * half + half) - (right[edge] * half + half))
                    > threshold
                ):
                    return False
            bad = 0
            for i in range(start, start + 256):
                x = left[i] * half + half
                y = right[i] * half + half
                bad |= int(abs(x - y) > threshold)
            if bad:
                return False
    return True


def _scan(pixels, rows, cols, block, threshold):
    anchors = np.full(cols, -1, dtype=np.int64)
    keep = np.empty(rows * cols, dtype=np.int64)
    count = 0
    for y in range(rows):
        corner = -1
        for x in range(cols):
            current = y * cols + x
            top = anchors[x]
            pred = anchors[x - 1] if x else top
            if (
                corner >= 0
                and pred != top
                and corner != top
                and _matches(pixels, corner, pred, block, threshold)
                and not _matches(pixels, corner, top, block, threshold)
            ):
                pred = top
            if pred < 0 or not _matches(pixels, current, pred, block, threshold):
                keep[count] = current
                count += 1
                pred = current
            corner = top
            anchors[x] = pred
    return keep[:count]


if njit is not None:
    _matches = njit(inline="always")(_matches)
    _scan = njit(cache=True, nogil=True)(_scan)


def select_packed(pixel_values, image_grid_thw, merge):
    """Return merged indices or None to use the original selector."""
    if (
        pixel_values.device.type != "cpu"
        or image_grid_thw.device.type != "cpu"
        or pixel_values.dtype
        not in (torch.uint8, torch.float32, torch.bfloat16, torch.float16)
        or pixel_values.ndim != 2
        or pixel_values.shape[1] != 1536
        or merge != 2
    ):
        return None
    method = os.environ.get("PIXELPRUNE_METHOD", "pred_2d").lower()
    metric = os.environ.get("PIXELPRUNE_METRIC", "max")
    if method not in (Pred2DSelector.name, *Pred2DSelector.aliases) or metric not in (
        "exact",
        "max",
    ):
        return None
    tau = float(os.environ.get("PIXELPRUNE_THRESHOLD", "0") or "0")
    selector = Pred2DSelector(method=metric, threshold=tau)
    if metric == "exact":
        tau = 0.0
    if not 0 <= tau <= 1 or (tau and not selector.anchored):
        return None

    if pixel_values.dtype == torch.uint8:
        # Compare in byte space. Correct multiplication rounding at boundaries.
        limit = int(tau * 255)
        tau = limit - int(limit / 255 > tau)
    native = _packed is not None and pixel_values.stride(1) == 1
    if not native and pixel_values.dtype == torch.uint8 and njit is None:
        raw = pixel_values.unflatten(1, (3, 2, 256))[:, :, 0].reshape(-1, 768)
        return Pred2DSelector(method=metric, threshold=tau).select(
            raw.float(), image_grid_thw, merge
        )
    if not native and (
        njit is None or pixel_values.dtype not in (torch.uint8, torch.float32)
    ):
        return None
    pixels = pixel_values.detach()
    if not native:
        pixels = pixels.numpy()
    offset = 0
    result = []
    for t, h, w in image_grid_thw.tolist():
        end = offset + h * w
        if t != 1 or min(h, w) <= 0 or h % merge or w % merge or end > len(pixels):
            raise ValueError("Invalid packed image grid")
        if native:
            blocks = pixels[offset:end].unflatten(0, (-1, 4))
            result.append(
                torch.ops.pixelprune_plugin.pixel_prune(blocks, w // merge, tau)
            )
        else:
            ids = _scan(
                pixels[offset:end], h // merge, w // merge, merge**2, np.float32(tau)
            )
            result.append(torch.from_numpy(ids))
        offset = end
    if offset != len(pixels):
        raise ValueError("Image grid does not cover all patches")
    return result
