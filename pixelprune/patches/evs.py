# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL hooks for the pinned vLLM snapshot. Do not replace shared EVS functions."""

import os
from functools import wraps

import torch


def _pack(pos, dtype):
    # Adapted from the fork's EVS codec. Each byte is exactly representable.
    if dtype in (torch.float16, torch.bfloat16):
        return pos.long().contiguous().view(torch.uint8).to(dtype)
    return pos.to(dtype)


def _split(mm, width):
    packed = mm.dtype in (torch.bfloat16, torch.float16)
    if mm.ndim != 2 or mm.shape[1] != width + (40 if packed else 5):
        raise ValueError("Incompatible PixelPrune encoder cache. Regenerate the entry.")
    pos = mm[:, width:]
    if packed:
        pos = pos.to(torch.uint8, memory_format=torch.contiguous_format).view(
            torch.long
        )
    return mm[:, :width], pos.long()


def _image(self, image_embeds_split, image_input):
    if not self.is_multimodal_pruning_enabled:
        return image_embeds_split
    merge = self.visual.spatial_merge_size
    keep = image_input.get("keep_indices")
    result = []
    for i, (_, h, w) in enumerate(image_input["image_grid_thw"].tolist()):
        emb = image_embeds_split[i]
        row = torch.arange(len(emb), device=emb.device)
        index = row if keep is None else keep[i].to(emb.device, non_blocking=True)
        cols = w // merge
        span = torch.full_like(row, max(h, w) // merge)
        pos = torch.stack(
            (torch.zeros_like(row), index // cols, index % cols, span, row), 1
        )
        result.append(torch.cat((emb, _pack(pos, emb.dtype)), 1))
    return tuple(result)


def _video_positions(original):
    @wraps(original)
    def expanded(self, *args, **kwargs):
        pos = original(self, *args, **kwargs)
        # Unlike the native fork, v0.18 does not pass physical offsets.
        # Carry the first marker's relative offset (negative tag for video)
        # and the row number so even a timestamp-only slice is unambiguous.
        prefix = pos[:, 3].argmax()
        pos[:, 3] = -prefix - 1
        pos[:, 4] = torch.arange(len(pos), device=pos.device)
        return _pack(pos, self.visual.dtype)

    return expanded


def _recompute(
    self, input_ids, multimodal_embeddings, mrope_positions, num_computed_tokens
):
    width = self.visual_dim + self.multiscale_dim
    features, metadata = [], []
    for mm in multimodal_embeddings:
        if getattr(mm, "modality", None) == "prompt_embeds":
            features.append(mm)
            continue
        if not len(mm):
            features.append(mm[:, :width])
            continue
        emb, pos = _split(mm, width)
        features.append(emb)
        metadata.append(pos)
    positions = mrope_positions.clone()
    cursor = num_computed_tokens
    next_pos = None
    if metadata and isinstance(input_ids, torch.Tensor):
        # MRv2 keeps both prompt IDs and positions on device. Avoid copying the
        # prompt or synchronizing on each header. The host expects a CPU delta.
        axis = torch.arange(len(input_ids), device=input_ids.device)
        for pos in metadata:
            tag, row = pos[0, 3], pos[0, 4]
            marker = torch.where(
                tag > 0, self.config.image_token_id, self.config.vision_start_token_id
            )
            match = (axis >= cursor) & (input_ids == marker)
            first = torch.where(match, axis, len(input_ids)).amin()
            origin = torch.where(row > 0, cursor - row, first + (tag + 1).clamp_max(0))
            dest = origin + pos[:, 4]
            prev = positions[-1].gather(0, (origin - 1).clamp_min(0).view(1))
            base = torch.where(origin > 0, prev + 1, 0)
            positions.index_copy_(1, dest, pos[:, :3].T + base)
            cursor = dest[-1] + 1
            next_pos = base + torch.where(tag > 0, tag, pos[:, :3].amax() + 1)
            positions = torch.where(axis >= cursor, next_pos + axis - cursor, positions)
        return tuple(features), positions, int((next_pos - cursor).item())
    if metadata:
        # vLLM keeps prompt positions on CPU. Transfer just the metadata once.
        if metadata[0].device != positions.device:
            sizes = [len(m) for m in metadata]
            metadata = torch.cat(metadata).to(positions.device).split(sizes)
        headers = torch.stack([m[0, 3:] for m in metadata]).tolist()
        for (tag, row), pos in zip(headers, metadata):
            if row:
                origin = cursor - row
            elif tag > 0:
                origin = input_ids.index(self.config.image_token_id, cursor)
            else:
                origin = (
                    input_ids.index(self.config.vision_start_token_id, cursor) + tag + 1
                )
            start = origin + row
            end = start + len(pos)
            if origin < 0 or start < cursor or end > len(input_ids):
                raise ValueError("Invalid PixelPrune cache slice")
            if next_pos is not None:
                positions[:, cursor:start] = next_pos + torch.arange(
                    start - cursor, device=positions.device
                )
            base = positions[-1, origin - 1] + 1 if origin else 0
            positions[:, start:end] = pos[:, :3].T + base
            next_pos = base + (tag if tag > 0 else pos[:, :3].max() + 1)
            cursor = end
        trailing = len(input_ids) - cursor
        positions[:, cursor:] = next_pos + torch.arange(
            trailing, device=positions.device
        )
        delta = int(next_pos) - cursor
    else:
        delta = int(positions.max()) + 1 - len(input_ids) if len(input_ids) else 0
    return tuple(features), positions, delta


def _identifier(original):
    from vllm.multimodal.hasher import MultiModalHasher

    @wraps(original)
    def key(self, mm_hash, *args, **kwargs):
        cfg = self.model_config
        kind = cfg.hf_config.model_type
        if kind in (
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
            "qwen4_moe",
            "qwen4",
        ):
            options = {
                k: os.getenv("PIXELPRUNE_" + k, "")
                for k in ("METHOD", "METRIC", "THRESHOLD", "ANCHORED")
            }
            mm_hash = MultiModalHasher.hash_kwargs(
                cfg.multimodal_config.mm_hasher_algorithm,
                plugin="pixelprune-main-v2",
                normalize=cfg.multimodal_config.mm_device_do_normalize,
                media=mm_hash,
                model=cfg.model,
                dtype=str(cfg.dtype),
                video_rate=cfg.multimodal_config.video_pruning_rate,
                video_method=cfg.multimodal_config.video_pruning_method,
                options=options,
            )
        return original(self, mm_hash, *args, **kwargs)

    return key


def install_evs(model, patch):
    from vllm.v1.engine.input_processor import InputProcessor

    if hasattr(model, "__pixelprune_orig_recompute_mrope_positions__"):
        return
    if hasattr(model, "_get_expanded_positions") and hasattr(
        InputProcessor, "_get_mm_identifier"
    ):
        patch(
            InputProcessor,
            "_get_mm_identifier",
            _identifier(InputProcessor._get_mm_identifier),
        )
        patch(model, "_postprocess_image_embeds_evs", _image)
        patch(
            model,
            "_get_expanded_positions",
            _video_positions(model._get_expanded_positions),
        )
        patch(model, "recompute_mrope_positions", _recompute)
    else:
        raise RuntimeError(
            "Unsupported vLLM plugin interfaces. Use the pinned vLLM snapshot."
        )
