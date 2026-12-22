# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import random
from dataclasses import dataclass

import pytest
import torch

from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)


@pytest.fixture(autouse=True, scope="module")
def _force_cpu_default_device():
    # _get_mrope_input_positions returns CPU tensors (via torch.from_numpy).
    # Ensure the default device is CPU so the rest of the test tensors match.
    original = torch.get_default_device()
    torch.set_default_device("cpu")
    yield
    torch.set_default_device(original)


IMAGE_TOKEN_ID = 999
VIDEO_TOKEN_ID = 888
VISION_START_TOKEN_ID = 777
VISION_END_TOKEN_ID = 778


@dataclass
class DummyVisionConfig:
    spatial_merge_size: int = 1


@dataclass
class DummyConfig:
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID
    vision_config: DummyVisionConfig = dataclasses.field(
        default_factory=DummyVisionConfig
    )


def make_video_embedding(
    t, h, w, interleave_text_tokens: tuple[int, int], video_pruning_rate: float = 0.0
):
    """
    Helper function to make a video embedding for a given video size and pruning rate.

    Args:
        t: Number of frames.
        h: Number of rows.
        w: Number of columns.
        interleave_text_tokens: Tuple of minimum and maximum number of text tokens to
            interleave with the video.
        video_pruning_rate: Pruning rate for the video.

    Returns:
        Tuple of (unpruned_tokens_sequence, pruned_tokens_sequence, retention_mask)
    """
    unpruned_tokens_sequence = []
    population = list(range(1, 100))

    for _ in range(t):
        num_prefix_tokens = random.randint(
            interleave_text_tokens[0], interleave_text_tokens[1]
        )

        prefix_tokens = random.choices(population, k=num_prefix_tokens)
        vision_tokens = (
            [VISION_START_TOKEN_ID] + [VIDEO_TOKEN_ID] * h * w + [VISION_END_TOKEN_ID]
        )

        unpruned_tokens_sequence.extend(prefix_tokens)
        unpruned_tokens_sequence.extend(vision_tokens)

    unpruned_tokens_sequence = torch.tensor(unpruned_tokens_sequence, dtype=torch.long)
    video_token_mask = unpruned_tokens_sequence == VIDEO_TOKEN_ID

    pruning_mask = torch.bernoulli(video_token_mask.float() * video_pruning_rate).bool()  # type: ignore[attr-defined]
    # Sanity check that we don't prune what should not be pruned.
    assert not pruning_mask[~video_token_mask].any()

    retention_mask = ~pruning_mask
    pruned_tokens_sequence = unpruned_tokens_sequence[retention_mask]
    return unpruned_tokens_sequence, pruned_tokens_sequence, retention_mask


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize("grid_thw", [[3, 8, 7], [128, 10, 12]])
@pytest.mark.parametrize("num_prefix_tokens", [1, 11])
@pytest.mark.parametrize("num_suffix_tokens", [0, 7])
@pytest.mark.parametrize("video_pruning_rate", [0, 0.25, 0.75])
@pytest.mark.parametrize("interleave_text_tokens", [(0, 0), (1, 4)])
def test_match_qwen3vl_mrope_evs_on(
    spatial_merge_size: int,
    num_prefix_tokens: int,
    grid_thw: tuple[int, int, int],
    num_suffix_tokens: int,
    video_pruning_rate: float,
    interleave_text_tokens: tuple[int, int],
):
    hf_config = DummyConfig()
    hf_config.vision_config.spatial_merge_size = spatial_merge_size

    t, h, w = grid_thw
    population = list(range(1, 100))
    prefix_tokens = random.choices(population, k=num_prefix_tokens)
    suffix_tokens = random.choices(population, k=num_suffix_tokens)

    video_tokens, video_tokens_pruned, retention_mask = make_video_embedding(
        t,
        h // spatial_merge_size,
        w // spatial_merge_size,
        interleave_text_tokens=interleave_text_tokens,
        video_pruning_rate=video_pruning_rate,
    )
    assert len(video_tokens) == len(retention_mask)

    input_tokens = prefix_tokens + video_tokens.tolist() + suffix_tokens
    input_tokens_pruned = prefix_tokens + video_tokens_pruned.tolist() + suffix_tokens

    whole_sequence_retention_mask = torch.cat(
        [
            torch.ones(len(prefix_tokens), dtype=torch.bool),
            retention_mask,
            torch.ones(len(suffix_tokens), dtype=torch.bool),
        ],
        dim=0,
    )

    # Build the GT mrope for unpruned input.
    mm_feature = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "video_grid_thw": MultiModalFieldElem(
                    data=torch.tensor(grid_thw),
                    field=None,  # HACK.
                ),
            }
        ),
        modality="video",
        identifier="DUMMY",
        mm_position=PlaceholderRange(offset=0, length=len(input_tokens)),
    )
    expected_mrope, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        input_tokens=input_tokens,
        mm_features=[mm_feature],
        config=hf_config,
    )

    # Compute mrope for a video-only media (unpruned).
    mm_feature = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "video_grid_thw": MultiModalFieldElem(
                    data=torch.tensor(grid_thw),
                    field=None,  # HACK.
                ),
            }
        ),
        modality="video",
        identifier="DUMMY",
        mm_position=PlaceholderRange(offset=0, length=video_tokens.numel()),
    )
    video_mrope, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        input_tokens=video_tokens.tolist(),
        mm_features=[mm_feature],
        config=hf_config,
    )
    video_mrope = video_mrope.permute(1, 0)  # [N, 3]
    hidden_size = 16

    is_video_embed = torch.isin(
        video_tokens_pruned, torch.tensor([VIDEO_TOKEN_ID], dtype=torch.long)
    )

    expanded_positions = torch.full(
        (len(video_tokens_pruned), 5),
        fill_value=-100,
        device=video_mrope.device,
        dtype=torch.long,
    )
    expanded_positions[is_video_embed, :3] = video_mrope[retention_mask][is_video_embed]
    expanded_positions[~is_video_embed, :3] = video_mrope[retention_mask][
        ~is_video_embed
    ]

    is_vision_start = video_tokens_pruned == VISION_START_TOKEN_ID
    expanded_positions[..., 3] = is_vision_start
    expanded_positions[..., 4] = is_video_embed

    # Check that all positions were filled, since we initialized them as negative.
    assert (expanded_positions >= 0).all()

    video_embeddings = torch.empty(
        (len(video_tokens_pruned), hidden_size), device=video_mrope.device
    )

    video_embeddings = torch.cat(
        [
            video_embeddings,
            expanded_positions.float(),
        ],
        dim=1,
    )
    multimodal_embeddings = [video_embeddings]

    expected_mrope_masked = expected_mrope[:, whole_sequence_retention_mask]

    # Initialize computed_mrope with sequential positions for all prefix tokens
    computed_mrope = torch.empty((3, len(input_tokens_pruned)), dtype=torch.long)
    computed_mrope[:, 0 : len(prefix_tokens)] = expected_mrope[
        :, 0 : len(prefix_tokens)
    ]

    # Paranoia check that computed_mrope is wrong.
    assert not torch.equal(computed_mrope, expected_mrope_masked)

    _, actual_mrope, _ = Qwen3VLForConditionalGeneration._recompute_mrope_positions(
        feature_width=hidden_size,
        input_ids=input_tokens_pruned,
        multimodal_embeddings=multimodal_embeddings,
        mrope_positions=computed_mrope,
        num_computed_tokens=len(prefix_tokens),
        vision_start_token_id=hf_config.vision_start_token_id,
        image_token_id=hf_config.image_token_id,
        video_token_id=hf_config.video_token_id,
    )

    assert torch.equal(actual_mrope, expected_mrope_masked)


def _prefill(ids, spans, cuts, *, offsets=True, feature_width=0):
    positions = torch.arange(len(ids)).repeat(3, 1)
    start = 0
    for end in [*cuts, len(ids)]:
        chunks, origins = [], []
        for origin, rows in spans:
            lo, hi = max(start, origin), min(end, origin + len(rows))
            if lo < hi:
                chunks.append(rows[lo - origin : hi - origin])
                origins.append(origin)
        _, positions, delta = (
            Qwen3VLForConditionalGeneration._recompute_mrope_positions(
                feature_width=feature_width,
                input_ids=ids,
                multimodal_embeddings=chunks,
                mrope_positions=positions,
                num_computed_tokens=start,
                vision_start_token_id=4,
                image_token_id=9,
                video_token_id=3,
                media_offsets=origins if offsets else None,
            )
        )
        start = end
    return positions, delta


def _image_prompt(images, trailing=True):
    # Build the dense layout first, then delete only the dropped visual columns.
    ids, spans, dense, mask = [], [], [], []
    pos = 0
    for i, (prefix, h, w, keep) in enumerate(images):
        for token in [8] * prefix + [4]:
            ids.append(token)
            dense.append([pos] * 3)
            mask.append(True)
            pos += 1
        rows = []
        for k in range(h * w):
            y, x = divmod(k, w)
            dense.append([pos, pos + y, pos + x])
            mask.append(k in keep)
            if k in keep:
                rows.append([0, y, x, max(h, w), 0])
        spans.append((len(ids), torch.tensor(rows)))
        ids.extend([9] * len(rows))
        pos += max(h, w)
        if trailing or i + 1 < len(images):
            ids.append(5)
            dense.append([pos] * 3)
            mask.append(True)
            pos += 1
    if trailing:
        ids.append(8)
        dense.append([pos] * 3)
        mask.append(True)
        pos += 1
    return ids, spans, torch.tensor(dense)[mask].T, pos - len(ids)


@pytest.mark.parametrize("prefix", [0, 63])
def test_evs_two_image_cursor(prefix):
    if prefix:
        images = [(prefix, 8, 8, range(64)), (0, 8, 8, range(64))]
    else:
        images = [(0, 8, 8, [0]), (0, 6, 2, [0])]
    ids, spans, expected, delta = _image_prompt(images)
    assert delta == (-112 if prefix else 12)
    if not prefix:
        assert ids == [4, 9, 5, 4, 9, 5, 8]
        assert expected[0].tolist() == [0, 1, 9, 10, 11, 17, 18]
    for cut in range(len(ids)):
        for explicit in (False, True):
            pos, actual = _prefill(ids, spans, [cut], offsets=explicit)
            assert torch.equal(pos, expected)
            assert actual == delta


def test_evs_random_image_chunks():
    rng = random.Random(396)
    for case in range(1000):
        images = []
        for i in range(1 + case % 3):
            h, w = rng.randint(1, 9), rng.randint(1, 9)
            n = h * w
            keep = {0}
            if (case + i) % 3 == 1:
                keep.update(range(n))
            elif (case + i) % 3 == 2:
                keep.update(rng.sample(range(n), rng.randrange(n)))
            images.append((rng.randrange(8), h, w, keep))
        ids, spans, expected, delta = _image_prompt(images, trailing=case % 2)
        cuts = sorted(rng.sample(range(1, len(ids)), min(5, len(ids) - 1)))
        for explicit in (False, True):
            pos, actual = _prefill(ids, spans, cuts, offsets=explicit)
            assert torch.equal(pos, expected), case
            assert actual == delta, case


def test_evs_image_video_chunks():
    # The scheduler lumps two video tokens into the first frame. The encoder
    # actually kept both in the second frame. Each frame has a timestamp.
    video = [7, 4, 3, 3, 5, 7, 4, 5]
    ids = [4, 9, 5] + video + [4, 9, 5, 8]
    video_rows = [
        [0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [4, 4, 4, 0, 0],
        [5, 5, 5, 0, 0],
        [6, 6, 6, 1, 0],
        [7, 7, 8, 0, 1],
        [7, 8, 7, 0, 1],
        [9, 9, 9, 0, 0],
    ]
    spans = [
        (1, torch.tensor([[0, 0, 0, 8, 0]])),
        (3, torch.tensor(video_rows)),
        (12, torch.tensor([[0, 0, 0, 6, 0]])),
    ]
    expected = torch.tensor(
        [[0] * 3, [1] * 3, [9] * 3]
        + [[x + 10 for x in row[:3]] for row in video_rows]
        + [[20] * 3, [21] * 3, [27] * 3, [28] * 3]
    ).T
    for cuts in [[], list(range(1, len(ids))), *([i] for i in range(1, len(ids)))]:
        pos, delta = _prefill(ids, spans, cuts)
        assert torch.equal(pos, expected)
        assert delta == 29 - len(ids)


@pytest.mark.parametrize("counts", [(2, 0), (0, 2), (5, 0)])
def test_evs_video_placeholder_length(counts):
    # A partial or lumped frame must not change the physical prompt length.
    cfg = DummyConfig()
    ids = [8]
    for count in counts:
        ids.extend([7, VISION_START_TOKEN_ID] + [VIDEO_TOKEN_ID] * count)
        ids.append(VISION_END_TOKEN_ID)
    feature = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "video_grid_thw": MultiModalFieldElem(
                    data=torch.tensor([2, 2, 2]), field=None
                )
            }
        ),
        modality="video",
        identifier="video",
        mm_position=PlaceholderRange(offset=1, length=len(ids) - 1),
    )
    pos, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        ids, [feature], cfg
    )
    assert pos.shape == (3, len(ids))


@pytest.mark.parametrize(
    ("dtype", "boundary"), [(torch.bfloat16, 256), (torch.float16, 2048)]
)
def test_evs_cached_image_and_video_precision(dtype, boundary):
    from types import SimpleNamespace

    cls = Qwen3VLForConditionalGeneration
    cfg = DummyConfig()
    cfg.vision_config.spatial_merge_size = 2
    model = SimpleNamespace(
        is_multimodal_pruning_enabled=True,
        config=cfg,
        visual=cfg.vision_config,
        use_deepstack=False,
        _tokenizer=SimpleNamespace(encode=lambda *args, **kwargs: [7]),
        get_language_model=lambda: SimpleNamespace(
            embed_input_ids=lambda ids: torch.zeros(len(ids), 3, dtype=dtype)
        ),
        _get_expanded_positions=lambda **kw: cls._get_expanded_positions(model, **kw),
        get_mrope_input_positions=lambda **kw: cls._get_mrope_input_positions(
            config=cfg, **kw
        ),
    )
    # Keep original coordinates around the first inexact integer and
    # drop the final column so that the span is not inferable from them.
    indices = torch.tensor([0, 255, 256, 257, 259, 511, 513, 2048, 2049])
    width = 2051
    img = torch.arange(len(indices) * 3, dtype=dtype).view(-1, 3)
    (image,) = cls._postprocess_image_embeds_evs(
        model,
        (img,),
        {
            "image_grid_thw": torch.tensor([[1, 2, 2 * width]]),
            "keep_indices": [indices],
        },
    )
    # Each dense frame has one timestamp, start marker, cell and end marker.
    frames = boundary // 4 + 2
    mask = torch.arange(frames) % 2 == 0
    video = cls._create_final_video_embeddings(
        model,
        video_embeddings=torch.ones(int(mask.sum()), 3, dtype=dtype),
        num_tokens_per_frame=mask.long().tolist(),
        timestamps=list(range(frames)),
        video_grid_thw=[frames, 2, 2],
        retention_mask=mask,
    )
    assert image.dtype == video.dtype == dtype
    image = image.clone()
    video = video.clone()
    # The scheduler places all retained video tokens in the first frame.
    ids = [4] + [9] * len(indices) + [5]
    origin = len(ids)
    ids += [7, 4] + [3] * int(mask.sum()) + [5] + [7, 4, 5] * (frames - 1)
    ids += [8]
    grid = torch.zeros(3, width, dtype=torch.long)
    grid[2] = torch.arange(width)
    keep = torch.ones(frames * 4, dtype=torch.bool)
    keep[2::4] = mask
    expected = torch.cat(
        [
            torch.zeros(3, 1, dtype=torch.long),
            grid[:, indices] + 1,
            torch.full((3, 1), width + 1),
            (torch.arange(frames * 4)[keep] + width + 2).expand(3, -1),
            torch.full((3, 1), width + 2 + frames * 4),
        ],
        dim=1,
    )
    spans = [(1, image), (origin, video)]
    for cuts in [
        [],
        [1, 2, origin - 1, origin, origin + 1, origin + boundary, len(ids) - 1],
    ]:
        pos, delta = _prefill(ids, spans, cuts, feature_width=3)
        assert torch.equal(pos, expected)
        assert delta == expected.max().item() + 1 - len(ids)


def test_evs_deepstack_cache_width():
    from types import SimpleNamespace

    cls = Qwen3VLForConditionalGeneration
    model = SimpleNamespace(
        config=SimpleNamespace(
            vision_start_token_id=4, image_token_id=9, video_token_id=3
        ),
        visual_dim=16,
        multiscale_dim=48,
        _recompute_mrope_positions=cls._recompute_mrope_positions,
    )
    ids = [4, 9, 5]
    pos = torch.arange(3).repeat(3, 1)
    cached = torch.zeros(1, 64 + 40, dtype=torch.bfloat16)
    out, _, _ = cls.recompute_mrope_positions(model, ids, (cached,), pos, 0)
    assert out[0].shape == (1, 64)
    with pytest.raises(ValueError, match="64 feature and 40 position"):
        cls.recompute_mrope_positions(model, ids, (cached[:, :69],), pos, 0)
