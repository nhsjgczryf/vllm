# Modified for merged indices, sparse ViT and EVS compatibility in this fork.
"""
vLLM Qwen3-VL monkey-patch：使用 PixelPrune 选择器计算 keep_indices，支持多种方法。

环境变量：PIXELPRUNE_ENABLED, PIXELPRUNE_METHOD, PIXELPRUNE_METRIC, PIXELPRUNE_THRESHOLD, PIXELPRUNE_VERBOSE
在创建 vLLM LLM 前调用 apply_patches()。
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from pixelprune.core import (
    compute_merged_keep_indices,
)

try:
    from vllm.model_executor.models import qwen3_vl
except ImportError:
    import importlib

    qwen3_vl = importlib.import_module("vllm.model_executor.models.qwen3_vl")

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = None

from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import PromptReplacement, PromptUpdate

# ---------------------------------------------------------------------------
# Pixel value normalization (aligned with qwen3_vl_hf.py)
# ---------------------------------------------------------------------------


def normalize_pixel_values_for_selector(pixel_values: torch.Tensor) -> torch.Tensor:
    """将 PixelValues 归一化到 [0,1] 以供 PatchSelector 使用。

    Qwen3-VL 的 pixel_values shape 为 (total_patches, C*T*H*W)，
    每个 patch 包含 T=2 帧，两帧内容相同（静态图像）。
    取第 0 帧并做逆标准化 x*0.5+0.5 还原到 [0,1]。
    """
    C, T, H, W = 3, 2, 16, 16
    pv_reshaped = pixel_values.view(-1, C, T, H, W)
    frame_0 = pv_reshaped[:, :, 0, :, :]
    if pixel_values.dtype == torch.uint8:
        return frame_0.reshape(len(pixel_values), -1).float() / 255
    normalized = (frame_0 * 0.5) + 0.5
    return normalized.reshape(pixel_values.shape[0], -1)


def _unwrap_data(x: Any) -> Any:
    return getattr(x, "data", x)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sparse_vision(visual, pixels, grid, keep):
    # Patch projection and input normalization are local to each patch.
    # Select complete merge groups first and let the host run its own
    # projection, residual fusion, attention and DeepStack.
    merge = visual.spatial_merge_size**2
    lengths = [len(idx) * merge for idx in keep]
    if len(keep) != len(grid) or any(n == 0 for n in lengths):
        raise ValueError("Expected nonempty indices for each image")
    if sum(lengths) == len(pixels):
        return visual(pixels, grid_thw=grid)
    sizes = grid.tolist()
    offset = 0
    batch = []
    for idx, (t, h, w) in zip(keep, sizes):
        if t != 1 or len(idx) > h * w // merge:
            raise ValueError("Invalid PixelPrune still image grid")
        batch.append(idx + offset)
        offset += h * w // merge
    indices = torch.cat(batch).to(visual.device, non_blocking=True)

    def gather(x):
        return x.unflatten(0, (-1, merge)).index_select(0, indices).flatten(0, 1)

    cos, sin = visual.rot_pos_emb(sizes)
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    attn = qwen3_vl.MMEncoderAttention
    backend = visual.attn_backend
    metadata = {
        "pos_embeds": gather(visual.fast_pos_embed_interpolate(sizes)),
        "rotary_pos_emb_cos": gather(cos),
        "rotary_pos_emb_sin": gather(sin),
        "sequence_lengths": attn.maybe_compute_seq_lens(backend, cu, visual.device),
        "max_seqlen": torch.tensor(
            attn.compute_max_seqlen(backend, cu), dtype=torch.int32, device="cpu"
        ),
        "cu_seqlens": attn.maybe_recompute_cu_seqlens(
            backend,
            cu,
            visual.hidden_size,
            visual.tp_size,
            visual.device,
            fp8_padded_hidden_size=visual.fp8_padded_hidden_size,
        ),
    }
    sparse = gather(pixels.to(visual.device, non_blocking=True))
    return visual(sparse, grid_thw=grid, encoder_metadata=metadata)


def _encoder_config(self):
    # The graph replay path bypasses _process_image_input and assumes dense grids.
    config = _orig(
        qwen3_vl.Qwen3VLForConditionalGeneration, "get_encoder_cudagraph_config"
    )(self)
    config.modalities = [mod for mod in config.modalities if mod != "image"]
    return config


def _parse_image_input(self: Any, **kwargs: object) -> Any:
    """Patched _parse_and_validate_image_input: 透传 keep_indices 字段。"""
    pixel_values = kwargs.pop("pixel_values", None)
    image_embeds = kwargs.pop("image_embeds", None)
    image_grid_thw = kwargs.pop("image_grid_thw", None)
    keep_indices = _unwrap_data(kwargs.pop("keep_indices", None))

    if pixel_values is None and image_embeds is None:
        return None

    if pixel_values is not None:
        result = {
            "type": "pixel_values",
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        if keep_indices is not None:
            result["keep_indices"] = keep_indices
        return result

    return {
        "type": "image_embeds",
        "image_embeds": image_embeds,
        "image_grid_thw": image_grid_thw,
    }


def _process_image_input(self: Any, image_input: Any) -> tuple:
    """Patched _process_image_input: 将 keep_indices 传给 VisionTransformer。"""
    keep = image_input.get("keep_indices")
    if keep is None:
        return _orig(qwen3_vl.Qwen3VLForConditionalGeneration, "_process_image_input")(
            self, image_input
        )
    if self.use_data_parallel:
        raise RuntimeError("PixelPrune requires tensor-parallel or single-device ViT")
    output = _sparse_vision(
        self.visual, image_input["pixel_values"], image_input["image_grid_thw"], keep
    )
    return output.split([len(idx) for idx in keep])


def _get_mrope_input_positions(
    self: Any,
    input_tokens: list,
    mm_features: list,
) -> tuple:
    """Patched get_mrope_input_positions: 支持 keep_indices 修正空间位置。

    - 使用 _iter_mm_grid_hw 静态方法 (4 参数, 返回 4 元组)
    - 当有 keep_indices 时，用实际空间坐标替代默认的 grid_indices
    """
    spatial_merge_size = self.config.vision_config.spatial_merge_size

    image_features = [f for f in mm_features if f.modality == "image"]
    mm_feature_map = {f.mm_position.offset: f for f in image_features}

    if not any("keep_indices" in f.data for f in image_features):
        return _orig(
            qwen3_vl.Qwen3VLForConditionalGeneration, "get_mrope_input_positions"
        )(self, input_tokens, mm_features)

    positions = []
    st = next_pos = 0
    for (
        offset,
        llm_grid_h,
        llm_grid_w,
        actual_num_tokens,
    ) in qwen3_vl.Qwen3VLForConditionalGeneration._iter_mm_grid_hw(
        input_tokens,
        mm_features,
        video_token_id=self.config.video_token_id,
        vision_start_token_id=self.config.vision_start_token_id,
        vision_end_token_id=self.config.vision_end_token_id,
        spatial_merge_size=spatial_merge_size,
    ):
        text_len = offset - st
        if text_len:
            positions.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + next_pos
            )
            next_pos += text_len
        extent = max(llm_grid_h, llm_grid_w)
        image = mm_feature_map.get(offset)
        keep = (
            _unwrap_data(image.data.get("keep_indices")) if image is not None else None
        )
        if keep is not None:
            idx = np.asarray(keep)
            actual_num_tokens = len(idx)
            positions.append(
                np.stack([np.zeros_like(idx), idx // llm_grid_w, idx % llm_grid_w])
                + next_pos
            )
        elif actual_num_tokens:
            # Match the host's lumped video placeholders, including empty frames.
            frame, cell = np.divmod(
                np.arange(actual_num_tokens), llm_grid_h * llm_grid_w
            )
            positions.append(
                np.stack([np.zeros_like(cell), cell // llm_grid_w, cell % llm_grid_w])
                + next_pos
                + frame * extent
            )
        next_pos += extent
        st = offset + actual_num_tokens
    tail = len(input_tokens) - st
    if tail:
        positions.append(np.broadcast_to(np.arange(tail), (3, tail)) + next_pos)
    result = np.concatenate(positions, axis=1)
    if result.shape[1] != len(input_tokens):
        raise ValueError("PixelPrune placeholder length mismatch")
    return torch.from_numpy(result), next_pos + tail - len(input_tokens)


def _dummy_images(self, **kwargs):
    # Solid profiling images collapse to a single token. Match the native
    # fork's merged-cell checkerboard to exercise the dense encoder budget.
    from PIL import Image

    images = _orig(qwen3_vl.Qwen3VLDummyInputsBuilder, "_get_dummy_images")(
        self, **kwargs
    )
    if not images:
        return images
    cfg = self.info.get_hf_config().vision_config
    size = cfg.patch_size * cfg.spatial_merge_size
    w, h = images[0].size
    rows = np.arange(h)[:, None] // size
    cols = np.arange(w)[None, :] // size
    plane = (((rows + cols) % 2) * 255).astype(np.uint8)
    return [Image.fromarray(plane).convert("RGB")] * len(images)


def _mmp_init(self: Any, *args: Any, **kwargs: Any) -> None:
    _orig(qwen3_vl.Qwen3VLMultiModalProcessor, "__init__")(self, *args, **kwargs)
    self._pixelprune_enabled = os.environ.get("PIXELPRUNE_ENABLED", "true").lower() in (
        "1",
        "true",
        "yes",
    )


def _mmp_call_hf(self, mm_data, hf_processor_mm_kwargs, processed_data):
    out = _orig(qwen3_vl.Qwen3VLMultiModalProcessor, "_postprocess_hf_mm_data")(
        self, mm_data, hf_processor_mm_kwargs, processed_data
    )
    if self._pixelprune_enabled:
        pixel_values = out.get("pixel_values")
        image_grid_thw = out.get("image_grid_thw")
        if pixel_values is not None and image_grid_thw is not None:
            if not pixel_values.is_cpu:
                raise ValueError("PixelPrune requires CPU processor output")
            spatial_merge_size = (
                self.info.get_hf_config().vision_config.spatial_merge_size
            )
            block_size = spatial_merge_size**2

            from .packed_pred2d import select_packed

            t0 = time.perf_counter()
            merged_keep_indices = select_packed(
                pixel_values, image_grid_thw, spatial_merge_size
            )
            if merged_keep_indices is None:
                merged_keep_indices = compute_merged_keep_indices(
                    normalize_pixel_values_for_selector(pixel_values),
                    image_grid_thw,
                    spatial_merge_size=spatial_merge_size,
                )
            selector_ms = (time.perf_counter() - t0) * 1000

            out["keep_indices"] = merged_keep_indices

            _verbose_log(image_grid_thw, merged_keep_indices, block_size, selector_ms)
    return out


def _verbose_log(
    image_grid_thw: torch.Tensor,
    merged_keep_indices: list[torch.Tensor],
    block_size: int,
    selector_ms: float,
) -> None:
    """PIXELPRUNE_VERBOSE=true 时打印每张图的 pruning 统计。"""
    VERBOSE = os.environ.get("PIXELPRUNE_VERBOSE", "false").lower() in (
        "true",
        "1",
        "yes",
    )
    if not VERBOSE:
        return

    grid_list = image_grid_thw.tolist()
    num_images = len(grid_list)
    total_org = 0
    total_new = 0

    for i, ((t, h, w), ki) in enumerate(zip(grid_list, merged_keep_indices)):
        t, h, w = int(t), int(h), int(w)
        org_patches = t * h * w
        len(ki) * block_size
        org_merged = org_patches // block_size
        new_merged = len(ki)
        ratio = new_merged / org_merged if org_merged > 0 else 1.0
        total_org += org_merged
        total_new += new_merged
        sys.stdout.write(
            f"[PixelPrune][img {i}/{num_images}] "
            f"grid=({t},{h},{w}) "
            f"merged: {org_merged} -> {new_merged} "
            f"(retain {ratio:.1%})\n"
        )

    overall_ratio = total_new / total_org if total_org > 0 else 1.0
    sys.stdout.write(
        f"[PixelPrune][total] images={num_images}, "
        f"merged: {total_org} -> {total_new} (retain {overall_ratio:.1%}), "
        f"method={os.environ.get('PIXELPRUNE_METHOD', 'pred_2d')}, "
        f"metric={os.environ.get('PIXELPRUNE_METRIC', 'max')}, "
        f"threshold={os.environ.get('PIXELPRUNE_THRESHOLD', '0.0')}, "
        f"selector={selector_ms:.1f}ms\n"
    )
    sys.stdout.flush()


def _mmp_fields(
    self: Any, hf_inputs: Any, hf_mm_kwargs: Mapping[str, object]
) -> Mapping[str, Any]:
    """Patched _get_mm_fields_config: 注册 keep_indices 字段。"""
    cfg = _orig(qwen3_vl.Qwen3VLMultiModalProcessor, "_get_mm_fields_config")(
        self, hf_inputs, hf_mm_kwargs
    )
    cfg = dict(cfg)
    if "keep_indices" in hf_inputs:
        cfg["keep_indices"] = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
    return cfg


def _mmp_prompt_updates(
    self: Any,
    mm_items: Any,
    hf_processor_mm_kwargs: Mapping[str, Any],
    out_mm_kwargs: Any,
) -> Sequence[PromptUpdate]:
    """Patched _get_prompt_updates: 根据 keep_indices 调整 image token 数量。"""
    ups = _orig(qwen3_vl.Qwen3VLMultiModalProcessor, "_get_prompt_updates")(
        self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs
    )
    if not self._pixelprune_enabled:
        return ups

    hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
    image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
    merge_length = image_processor.merge_size**2

    def get_image_replacement_prune(item_idx: int) -> list:
        out_item = out_mm_kwargs["image"][item_idx]
        ki = _unwrap_data(out_item.get("keep_indices"))
        if ki is not None:
            num_tokens = len(ki)
        else:
            grid_thw = _unwrap_data(out_item["image_grid_thw"])
            num_tokens = int(grid_thw.prod()) // merge_length
        return [hf_processor.image_token_id] * num_tokens

    new_ups = []
    for u in ups:
        if u.modality == "image":
            new_ups.append(
                PromptReplacement(
                    modality="image",
                    target=u.target,
                    replacement=get_image_replacement_prune,
                )
            )
        else:
            new_ups.append(u)
    return new_ups


# ======================= Monkey-patch infrastructure =======================


def _orig(cls: type, name: str) -> Any:
    return getattr(cls, f"__pixelprune_orig_{name}__", None)


def _save_orig_once(cls: type, name: str) -> None:
    key = f"__pixelprune_orig_{name}__"
    if not hasattr(cls, key):
        setattr(cls, key, getattr(cls, name))


def _patch(cls: type, name: str, fn: Any) -> None:
    _save_orig_once(cls, name)
    setattr(cls, name, fn)


_PATCHES = [
    (
        qwen3_vl.Qwen3VLForConditionalGeneration,
        "get_encoder_cudagraph_config",
        _encoder_config,
    ),
    (qwen3_vl.Qwen3VLDummyInputsBuilder, "_get_dummy_images", _dummy_images),
    (qwen3_vl.Qwen3VLMultiModalProcessor, "__init__", _mmp_init),
    (qwen3_vl.Qwen3VLMultiModalProcessor, "_postprocess_hf_mm_data", _mmp_call_hf),
    (qwen3_vl.Qwen3VLMultiModalProcessor, "_get_mm_fields_config", _mmp_fields),
    (qwen3_vl.Qwen3VLMultiModalProcessor, "_get_prompt_updates", _mmp_prompt_updates),
    (
        qwen3_vl.Qwen3VLForConditionalGeneration,
        "_parse_and_validate_image_input",
        _parse_image_input,
    ),
    (
        qwen3_vl.Qwen3VLForConditionalGeneration,
        "_process_image_input",
        _process_image_input,
    ),
    (
        qwen3_vl.Qwen3VLForConditionalGeneration,
        "get_mrope_input_positions",
        _get_mrope_input_positions,
    ),
]


def apply_patches() -> None:
    """对 vLLM Qwen3-VL 应用 PixelPrune monkey-patch。"""
    if getattr(qwen3_vl.Qwen3VLMultiModalProcessor, "__pixelprune_patched__", False):
        return
    from .evs import install_evs

    if not hasattr(qwen3_vl.Qwen3_VisionTransformer, "prepare_encoder_metadata") or any(
        not hasattr(cls, name) for cls, name, _ in _PATCHES
    ):
        raise RuntimeError(
            "Unsupported Qwen3-VL interfaces. Use the pinned vLLM development snapshot."
        )
    install_evs(qwen3_vl.Qwen3VLForConditionalGeneration, _patch)
    for cls, name, fn in _PATCHES:
        _patch(cls, name, fn)
    qwen3_vl.Qwen3VLMultiModalProcessor.__pixelprune_patched__ = True
    if logger:
        logger.info("Qwen3-VL PixelPrune (vLLM) patches applied successfully")
