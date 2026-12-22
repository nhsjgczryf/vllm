# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for Qwen3-VL PixelPrune."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
from vllm.multimodal.pixelprune import _byte_threshold, select_merged_indices


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.uint8, torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize("strided", [False, True])
def test_packed_images(dtype, strided):
    # A 1x3 gradient followed by a 2x2 grid. Frame 1 is not selector input.
    pixels = torch.tensor([100, 104, 108, 0, 255, 0, 255], dtype=dtype)
    x = pixels[:, None].expand(-1, 4 * 3 * 2 * 256).contiguous()
    x.view(-1, 3, 2, 256)[:, :, 1].random_()
    x = x.view(-1, 1536)
    grid = torch.tensor([[1, 2, 6], [1, 4, 4]])
    if dtype != torch.uint8:
        # Use a power-of-two scale to make the boundary exactly representable.
        x = x / 256
        threshold = 4 / 256
    else:
        threshold = 4 / 255
    if strided:
        x = x.repeat_interleave(2, dim=1)[:, ::2]
    original = x.clone()
    for tau, expected in [(0, [0, 1, 2]), (threshold, [0, 2])]:
        first, second = select_merged_indices(x, grid, 2, 2, tau)
        assert first.tolist() == expected
        assert second.tolist() == [0, 1]
    assert torch.equal(x, original)


def test_byte_boundary():
    import math

    for k in range(1, 256):
        assert _byte_threshold(k / 255) == k
        assert _byte_threshold(math.nextafter(k / 255, 0.0)) == k - 1
    assert _byte_threshold(0.05) == 12
    assert _byte_threshold(0.1) == 25


def test_grid_validation():
    for grid in ([[2, 2, 2]], [[1, 1, 4]], [[1, 2, 4]], []):
        with pytest.raises(ValueError):
            select_merged_indices(torch.zeros(4, 1536), torch.tensor(grid), 2, 2, 0)


@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("kept", [[0], [0, 1, 2], [0, 7], [0, 56], [0, 63]])
def test_mrope_dense_columns(kept, trailing):
    config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        video_token_id=3,
        vision_start_token_id=4,
        vision_end_token_id=5,
    )

    def positions(prune):
        tokens, features, mask = [], [], []
        for h, w, indices in [(8, 8, kept), (6, 2, [0, 2])]:
            data = {
                "image_grid_thw": SimpleNamespace(data=torch.tensor([1, 2 * h, 2 * w]))
            }
            if prune:
                data["keep_indices"] = SimpleNamespace(data=torch.tensor(indices))
            features.append(
                SimpleNamespace(
                    modality="image",
                    data=data,
                    mm_position=SimpleNamespace(offset=len(tokens) + 1),
                )
            )
            tokens.extend([4] + [9] * (len(indices) if prune else h * w) + [5])
            mask.extend([True] + [i in indices for i in range(h * w)] + [True])
        if not trailing:
            tokens.pop()
            mask.pop()
        pos, delta = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
            tokens, features, config
        )
        return pos, delta + len(tokens), mask

    dense, dense_next, mask = positions(False)
    sparse, sparse_next, _ = positions(True)
    assert torch.equal(sparse, dense[:, mask])
    assert sparse_next == dense_next


def test_pruned_image_evs_positions():
    from vllm.multimodal.evs import recompute_mrope_positions

    # Only the first cell of an 8x8 grid survives. The next text ID is 9.
    positions, delta = recompute_mrope_positions(
        input_ids=torch.tensor([4, 9, 5, 8]),
        multimodal_positions=[torch.tensor([[0], [0], [0], [8], [0]])],
        mrope_positions=torch.zeros(3, 4, dtype=torch.long),
        num_computed_tokens=1,
        vision_start_token_id=4,
        image_token_id=9,
        video_token_id=3,
    )
    assert positions.tolist() == [[0, 1, 9, 10]] * 3
    assert delta == 7


def test_signed_zero_and_nonuniform_std():
    x = torch.zeros(8, 1536)
    x[4:, 1] = -0.0
    grid = torch.tensor([[1, 2, 4]])
    assert select_merged_indices(x, grid, 2, 2, 0)[0].tolist() == [0]
    x[4:, 512] = 0.25
    std, mean = (0.5, 0.25, 0.5), (0.5, 0.5, 0.5)
    assert select_merged_indices(x, grid, 2, 2, 0.0625, std, mean)[0].tolist() == [0]
    assert select_merged_indices(x, grid, 2, 2, 0.0624, std, mean)[0].tolist() == [0, 1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_distance(dtype):
    # Subtracting in the input dtype would round 0.5 + eps/8 down to 0.5.
    eps = torch.finfo(dtype).eps
    x = torch.zeros((8, 1536), dtype=dtype)
    grid = torch.tensor([[1, 2, 4]])
    x[4:, 11] = -0.0
    assert select_merged_indices(x, grid, 2, 2, 0)[0].tolist() == [0]
    for index in (0, 19, 255):
        x.zero_()
        x[0, index] = 0.5
        x[4, index] = -eps / 8
        for threshold in (0.5, 0.5 + eps / 8):
            got = select_merged_indices(x, grid, 2, 2, threshold)
            ref = select_merged_indices(x.float(), grid, 2, 2, threshold)
            assert torch.equal(got[0], ref[0])
