# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import typing

import torch

if typing.TYPE_CHECKING:
    from vllm.config import ModelConfig


def compute_retained_tokens_count(
    tokens_per_frame: int, num_frames: int, q: float
) -> int:
    """
    Compute the number of retained tokens for a given video.
    Method ensures that we retain all the tokens from the first frame
    regardless of the pruning rate.

    Args:
        tokens_per_frame: The number of tokens per frame.
        num_frames: The total number of frames.
        q: The pruning rate.

    Returns:
        The number of retained tokens.
    """
    total_tokens = tokens_per_frame * num_frames
    evs_num_tokens = int(total_tokens * (1 - q))
    min_num_tokens = tokens_per_frame
    return max(min_num_tokens, evs_num_tokens)


def compute_retention_mask(
    video_embeds: torch.Tensor,
    video_size_thw: torch.LongTensor | tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
) -> torch.Tensor:
    """
    Computes the retention mask for input video embeddings.

    Args:
        video_embeds (`torch.Tensor`): The input video embeddings
            of shape `(T * H * W // spatial_merge_size ^ 2, hidden_size)`
        video_size_thw (`torch.LongTensor` of shape `(3)`):
            The temporal, height and width of video.
        spatial_merge_size: Size reduction for rows & cols dimensions.
        q: (`float`): Pruning rate factor [0,1)

    Returns:
        `torch.Tensor`: The retention mask for the video embeddings of
            `(T * H * W // spatial_merge_size ^ 2)` shape.
    """
    T, H, W = map(int, video_size_thw)

    # Use reshape instead of einops to avoid graph breaks
    video_embeds = video_embeds.reshape(
        T,
        H // spatial_merge_size,
        W // spatial_merge_size,
        video_embeds.size(-1),
    )
    tokens_per_frame = (H // spatial_merge_size) * (W // spatial_merge_size)
    # Core EVS
    similarity = torch.nn.functional.cosine_similarity(
        video_embeds[1:, ...], video_embeds[:-1, ...], dim=-1
    )
    dissimilarity = 1 - similarity

    # Always ensure we include all tokens from the first frame
    dissimilarity = torch.cat(
        [255 * torch.ones_like(video_embeds[:1, :, :, 0]), dissimilarity], dim=0
    )

    dissimilarity_flat = dissimilarity.view(-1)
    order = torch.argsort(dissimilarity_flat, dim=-1, descending=True, stable=True)
    retain_num_tokens = compute_retained_tokens_count(
        tokens_per_frame=tokens_per_frame, num_frames=T, q=q
    )
    topk_indices = order[:retain_num_tokens]

    retention_mask = torch.zeros_like(dissimilarity_flat, dtype=torch.bool)
    retention_mask.index_fill_(0, topk_indices, True)
    retention_mask = retention_mask.reshape(dissimilarity.size())

    mask = retention_mask.view(-1)  # "T H W -> (T H W)"
    return mask


def compute_mrope_for_media(
    video_size_thw: torch.LongTensor,
    spatial_merge_size: int,
    tokens_per_second: float = 1.0,
    video_second_per_grid: float = 1.0,
) -> torch.Tensor:
    """
    Computes the mrope for video embeddings based on the grid dimensions.
    Computed mrope positions match original qwen 2.5 implementation,
    but positions are built for media being the first element in sequence.

    Args:
        video_size_thw: Media size (num frames, rows, cols)
        spatial_merge_size: Size reduction for rows & cols dimensions.
        tokens_per_second: Number of tokens per second.
        video_second_per_grid: Number of seconds per video.

    Returns:
        Tensor of shape `(T * H * W, 4)` where last dimension
        represents mrope positions [0:3), while the last channel
        contains the dense MRoPE span repeated for all positions.
    """
    llm_grid_t = video_size_thw[0]
    llm_grid_h = video_size_thw[1] // spatial_merge_size
    llm_grid_w = video_size_thw[2] // spatial_merge_size

    # Match the dense NumPy path: scale before truncating to integer positions.
    t_index = (
        torch.arange(llm_grid_t, dtype=torch.float64)
        .mul(tokens_per_second * video_second_per_grid)
        .long()
        .repeat_interleave(llm_grid_h * llm_grid_w)
    )
    h_index = (
        torch.arange(llm_grid_h)
        .view(1, -1, 1)
        .expand(llm_grid_t, -1, llm_grid_w)
        .flatten()
    )
    w_index = (
        torch.arange(llm_grid_w)
        .view(1, 1, -1)
        .expand(llm_grid_t, llm_grid_h, -1)
        .flatten()
    )
    # Carry the full extent through both the retention mask and chunk slicing.
    span = torch.maximum(t_index[-1], torch.maximum(h_index[-1], w_index[-1])) + 1
    return torch.stack([t_index, h_index, w_index, span.expand_as(t_index)], dim=1)


def get_evs_cache_namespace(config: "ModelConfig") -> str:
    """Version encoder outputs separately from the processor's raw media hash."""
    mm = config.multimodal_config
    if mm is None or not mm.is_multimodal_pruning_enabled():
        return ""
    kind = config.hf_config.model_type
    if kind not in ("qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"):
        return ""
    # Bump when the position layout changes. User-provided UUIDs can bypass
    # processor hashing, so include the options that change retained rows.
    return (
        f"evs-v2-{kind}-{config.dtype}-"
        f"{mm.video_pruning_rate}-{mm.pixel_prune_threshold}"
    )


def pack_evs_positions(positions: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Keep integer metadata lossless in a row-sliceable encoder cache."""
    if dtype in (torch.bfloat16, torch.float16):
        # Every byte is exactly representable, including through numeric copies.
        # Reinterpreting the bits directly as floats could produce NaNs.
        return positions.long().contiguous().view(torch.uint8).to(dtype)
    return positions


def split_evs_embeddings(
    embeddings: torch.Tensor, channels: int, feature_width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the original features and channel-major integer positions."""
    packed = embeddings.dtype in (torch.bfloat16, torch.float16)
    width = channels * (8 if packed else 1)
    expected = feature_width + width
    if embeddings.ndim != 2 or embeddings.shape[1] != expected:
        raise ValueError(
            f"Incompatible EVS encoder cache: expected {feature_width} feature "
            f"and {width} position columns, got shape {tuple(embeddings.shape)}. "
            "Check encoder and decoder versions and regenerate the cache."
        )
    features, positions = embeddings[:, :-width], embeddings[:, -width:]
    if packed:
        positions = positions.to(
            torch.uint8, memory_format=torch.contiguous_format
        ).view(torch.int64)
    return features, positions.T.long()


def recompute_mrope_positions(
    input_ids: torch.LongTensor,
    multimodal_positions: list[torch.Tensor],
    mrope_positions: torch.LongTensor,
    num_computed_tokens: int,
    vision_start_token_id: int,
    image_token_id: int,
    video_token_id: int,
    media_offsets: list[int] | None = None,
) -> tuple[torch.LongTensor, int]:
    """
    Update part of input mrope positions.
    Original mrope_positions are computed incorrectly, so once we prune media
    tokens we should reflect this in the mrope positions for the LLM.

    This method supports chunked prefill approach where
    multimodal_embeddings are passed to LLM in chunks, so input
    multimodal_embeddings may contain zero, some or even some part of all
    multimodal_embeddings for a given prompt.

    Each multimodal_positions has 4 or 5 extra channels
    (first 3 channels correspond to the original 3 mrope positions;
    remaining channels vary by model — see below). Provided multimodal_positions
    do not reflect location of media position in sequence - they are computed
    like the media is in the 0-th position in the sequence.

    Method works as follows: it recomputes mrope_positions starting from the
    `num_computed_tokens` for `total_len_of_multimodal_embeddings` and then
    shifts all text tokens that goes after total_len_of_multimodal_embeddings.

    It also handles case when multimodal_embeddings is partial
    (e.g. one media is split into two prefill stages)

    Args:
        input_ids: (N,) All input tokens of the prompt (entire sequence).
        multimodal_positions: List of mrope positions for each media.
            If a given element is of shape (4, N), it is assumed to only describe
            positions for video / image embeddings. This is the case of e.g. Qwen2.5 VL,
            where each multimodal input is a contiguous chunk of embeddings.
            The expected channels are [t, h, w, dense_span].
            If it is of shape (5, N), it is assumed to possibly describe positions for
            both video / image embeddings, as well as text embeddings. This is the case
            of e.g. Qwen3 VL, where each video inputs are comprised of individual
            frames' embeddings, interleaved with embeddings for timestamp tokens,
            and vision start / end tokens. The expected channels are
            [t, h, w, is_vision_start, is_vision]. For still images,
            channel 3 carries the original grid extent and channel 4 is zero.
        mrope_positions: Existing mrope positions (3, N) for entire sequence.
        num_computed_tokens: A number of computed tokens so far.
        vision_start_token_id: Token indicating start of vision media.
        image_token_id: Image token id
        video_token_id: Video token id
        media_offsets: Physical starts of the full media placeholders.
            Required for arbitrarily sliced Qwen3 videos, which can include
            only timestamps or markers and no identifiable visual tokens.

    Returns:
        Tuple of (mrope_positions, mrope_position_delta).
    """

    # Tensors
    positions: torch.LongTensor = typing.cast(
        torch.LongTensor, mrope_positions.clone()
    )  # (3, N)
    N = input_ids.numel()

    image_mask = input_ids.eq(image_token_id)
    video_mask = input_ids.eq(video_token_id)
    media_mask = image_mask | video_mask
    text_mask = ~media_mask

    if media_offsets is not None and len(media_offsets) != len(multimodal_positions):
        raise ValueError("Expected one physical offset per media slice")

    # Offsets refer to the complete placeholder, even on continuation chunks.
    # Callers without offsets can locate image runs and whole videos by IDs.
    cursor = num_computed_tokens
    next_pos = None
    for i, mm_pos in enumerate(multimodal_positions):
        length = mm_pos.shape[1]
        if not length:
            continue

        if media_offsets is not None:
            origin = media_offsets[i]
            start = max(origin, cursor)
        elif mm_pos.shape[0] == 5 and mm_pos[4].any():
            # A full Qwen3 video includes timestamp text and vision markers.
            # The placeholder may have all video tokens in its first frame.
            markers = (mm_pos[3] == 1).nonzero(as_tuple=True)[0]
            prefix = int(markers[0]) if len(markers) else 0
            starts = (input_ids[cursor:] == vision_start_token_id).nonzero(
                as_tuple=True
            )[0]
            origin = start = cursor + int(starts[0]) - prefix
        else:
            # The next physical media token may be separated from the
            # previous slice by an arbitrary number of text and marker IDs.
            remaining = media_mask[cursor:].nonzero(as_tuple=True)[0]
            if not len(remaining):
                break
            start = cursor + int(remaining[0])
            starts = (input_ids[:start] == vision_start_token_id).nonzero(
                as_tuple=True
            )[0]
            origin = int(starts[-1]) + 1 if len(starts) else start

        end = start + length
        if origin < 0 or start < cursor or end > N:
            raise ValueError("Invalid multimodal slice in prompt")
        base = positions[-1, origin - 1] + 1 if origin else 0
        positions[:, start:end] = mm_pos[:3] + base

        # Channel 3 is the dense span for images and Qwen2.5 videos, a
        # 0/1 marker for Qwen3 videos, or just the width in legacy inputs.
        span = torch.maximum(mm_pos[:3].max() + 1, mm_pos[3, 0])
        next_pos = base + span
        cursor = end
        text_pos_sum = torch.cumsum(text_mask[cursor:].long(), dim=0)
        positions[:, cursor:] = text_pos_sum + next_pos - 1

    # A prompt can end inside the original grid with no trailing text.
    if cursor == N and next_pos is not None:
        return positions, int(next_pos.item()) - N
    return positions, int(positions.max().item()) + 1 - N if N else 0
