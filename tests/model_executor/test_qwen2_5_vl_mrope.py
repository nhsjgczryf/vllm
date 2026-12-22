# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Qwen2.5-VL EVS with dense MRoPE after deleting dropped columns."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration as Model,
)
from vllm.multimodal.evs import recompute_mrope_positions


@pytest.mark.parametrize("suffix", [[], [5], [5, 8]])
def test_legacy_portrait_width(suffix):
    ids = torch.tensor([4] + [9] * 16 + suffix)
    i = torch.arange(16)
    # Legacy embeddings stored width only, even for portrait images.
    media = torch.stack([i * 0, i // 2, i % 2, i * 0 + 2])
    pos, delta = recompute_mrope_positions(
        ids, [media], torch.zeros(3, len(ids), dtype=torch.long), 0, 4, 9, 3
    )
    expected = [[0] * 3] + [[1, 1 + k // 2, 1 + k % 2] for k in range(16)]
    expected += [[9 + k] * 3 for k in range(len(suffix))]
    assert torch.equal(pos, torch.tensor(expected).T)
    assert delta == -8


@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("rate", [0.0, 0.5, 0.75])
def test_evs_media_chunks(rate, trailing):
    config = SimpleNamespace(
        vision_config=SimpleNamespace(
            spatial_merge_size=2, tokens_per_second=5, out_hidden_size=2
        ),
        vision_start_token_id=4,
        image_token_id=9,
        video_token_id=3,
    )
    model = SimpleNamespace(
        config=config,
        visual=config.vision_config,
        video_pruning_rate=rate,
        is_multimodal_pruning_enabled=rate > 0,
    )
    model.iter_mm_grid_thw = partial(Model.iter_mm_grid_thw, model)
    ids, features, spans, dense, mask = [], [], [], [], []
    base = 0
    # Adjacent images, a temporal-dominant video, and a portrait video.
    grids = [(1, 8, 2), (1, 2, 8), (1, 3, 3), (4, 2, 3), (4, 9, 2)]
    for index, (t, h, w) in enumerate(grids):
        for token in [8] * (3 if index == 3 else 0) + [4]:
            ids.append(token)
            dense.append([base] * 3)
            mask.append(True)
            base += 1
        kind = "image" if t == 1 else "video"
        grid = torch.tensor([[t, h * 2, w * 2]])
        inputs = {f"{kind}_grid_thw": grid}
        # Identical frames make stable EVS selection drop the final frames.
        emb = torch.ones(t * h * w, 2)
        if t == 1:
            (encoded,) = Model._postprocess_image_embeds_evs(model, (emb,), inputs)
        else:
            inputs["second_per_grid_ts"] = torch.tensor([0.5])
            (encoded,) = Model._postprocess_video_embeds_evs(model, (emb,), inputs)
        kept = max(h * w, int(t * h * w * (1 - rate)))
        assert len(encoded) == kept
        features.append(
            SimpleNamespace(
                modality=kind,
                mm_position=SimpleNamespace(offset=len(ids), length=kept),
                data={k: SimpleNamespace(data=v[0]) for k, v in inputs.items()},
            )
        )
        spans.append((len(ids), encoded))
        ids.extend([9 if t == 1 else 3] * kept)
        grid_positions = [
            [int(frame * 2.5), y, x]
            for frame in range(t)
            for y in range(h)
            for x in range(w)
        ]
        dense.extend([[base + v for v in col] for col in grid_positions])
        mask.extend([i < kept for i in range(len(grid_positions))])
        base += max(max(col) for col in grid_positions) + 1
        if trailing or index < len(grids) - 1:
            ids.append(5)
            dense.append([base] * 3)
            mask.append(True)
            base += 1

    expected = torch.tensor(dense)[mask].T
    initial, delta = Model.get_mrope_input_positions(model, ids, features)
    assert initial.shape == expected.shape
    assert delta == base - len(ids)
    if not rate:
        assert torch.equal(initial, expected)

    for cuts in [[], list(range(1, len(ids))), *([i] for i in range(1, len(ids)))]:
        pos = initial.clone()
        start = 0
        for end in [*cuts, len(ids)]:
            chunks = tuple(
                rows[max(start - origin, 0) : end - origin]
                for origin, rows in spans
                if start < origin + len(rows) and origin < end
            )
            _, pos, delta = Model.recompute_mrope_positions(
                model, ids, chunks, pos, start
            )
            assert torch.equal(pos[:, :end], expected[:, :end])
            start = end
        assert delta == base - len(ids)


@pytest.mark.parametrize(
    ("dtype", "frames", "rate"),
    [
        (torch.float32, 129, 0.75),
        (torch.bfloat16, 129, 0.75),
        (torch.bfloat16, 259, 0.25),
        (torch.float16, 129, 0.75),
        (torch.float16, 1025, 0.75),
    ],
)
def test_evs_long_video_precision(dtype, frames, rate):
    config = SimpleNamespace(
        vision_config=SimpleNamespace(
            spatial_merge_size=2, tokens_per_second=2, out_hidden_size=3
        ),
        vision_start_token_id=4,
        image_token_id=9,
        video_token_id=3,
    )
    model = SimpleNamespace(
        config=config,
        visual=config.vision_config,
        video_pruning_rate=rate,
    )
    # Identical frames retain a prefix, including the complete first frame.
    emb = torch.ones(frames * 64, 3, dtype=dtype)
    (cached,) = Model._postprocess_video_embeds_evs(
        model,
        (emb,),
        {
            "video_grid_thw": torch.tensor([[frames, 16, 16]]),
            "second_per_grid_ts": torch.tensor([1.0]),
        },
    )
    cached = cached.clone()
    assert cached.dtype == dtype
    kept = int(frames * 64 * (1 - rate))
    assert len(cached) == kept
    i = torch.arange(frames * 64)
    dense = torch.stack([2 * (i // 64), (i // 8) % 8, i % 8]) + 2
    next_pos = dense.max().item() + 1
    for suffix in ([], [5, 8]):
        ids = [1, 4] + [3] * kept + suffix
        expected = torch.cat(
            [
                torch.arange(2).expand(3, -1),
                dense[:, :kept],
                (next_pos + torch.arange(len(suffix))).expand(3, -1),
            ],
            dim=1,
        )
        pos = torch.arange(len(ids)).repeat(3, 1)
        start = 0
        for end in [2, 3, 257, kept + 1, len(ids)]:
            chunk = cached[max(0, start - 2) : end - 2]
            out, pos, delta = Model.recompute_mrope_positions(
                model, ids, (chunk,) if len(chunk) else (), pos, start
            )
            if len(chunk):
                assert out[0].dtype == dtype
                assert torch.equal(out[0], emb[: len(chunk)])
            assert torch.equal(pos[:, :end], expected[:, :end])
            start = end
        assert delta == next_pos - 2 - kept
