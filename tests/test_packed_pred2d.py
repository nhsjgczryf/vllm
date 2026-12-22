"""Compare the vLLM fast path to the existing normalized selector."""

import pytest
import torch

from pixelprune.core import compute_merged_keep_indices
from pixelprune.patches.packed_pred2d import select_packed


@pytest.mark.parametrize(
    "threshold", [0, 2 / 255, 4 / 255, 8 / 255, 16 / 255, 0.05, 0.1]
)
def test_two_images(monkeypatch, threshold):
    pytest.importorskip("numba")
    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", str(threshold))
    monkeypatch.setenv("PIXELPRUNE_METHOD", "pred_2d")
    monkeypatch.setenv("PIXELPRUNE_METRIC", "max")
    monkeypatch.setenv("PIXELPRUNE_ANCHORED", "true")
    grid = torch.tensor([[1, 2, 6], [1, 4, 4]])
    raw = torch.tensor([100, 104, 108, 255, 0, 255, 0])
    pixels = (
        (raw.float() / 127.5 - 1)[:, None].expand(-1, 6144).reshape(-1, 1536).clone()
    )
    frame = pixels.view(-1, 3, 2, 256)
    frame[:, :, 1].random_()
    original = (frame[:, :, 0] * 0.5 + 0.5).reshape(-1, 768)
    expected = compute_merged_keep_indices(original, grid)
    got = select_packed(pixels, grid, 2)
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert torch.equal(a, b)


def test_other_methods_use_the_existing_selector(monkeypatch):
    monkeypatch.setenv("PIXELPRUNE_METHOD", "raster")
    assert select_packed(torch.zeros(4, 1536), torch.tensor([[1, 2, 2]]), 2) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("threshold", [0, 1 / 255, 4 / 255, 0.05])
def test_strided_native(monkeypatch, dtype, threshold):
    from pixelprune.patches import packed_pred2d as packed

    if packed._packed is None:
        pytest.skip("native plugin extension not built")
    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", str(threshold))
    monkeypatch.setenv("PIXELPRUNE_METHOD", "pred_2d")
    monkeypatch.setenv("PIXELPRUNE_ANCHORED", "true")
    grid = torch.tensor([[1, 2, 6], [1, 6, 2], [1, 6, 6]])
    rng = torch.Generator().manual_seed(19)
    for i in range(10):
        raw = torch.randint(90, 111, (15,), generator=rng).float()
        raw[:3] = torch.tensor([100, 104, 108])
        pixels = torch.empty(61, 1540, dtype=dtype)[1:, :1536]
        pixels.copy_((raw / 127.5 - 1).repeat_interleave(4)[:, None])
        planes = pixels.view(-1, 3, 2, 256)
        planes[:, :, 1].random_(generator=rng)
        planes[-1, -1, 0, [0, 127, 255][i % 3]] = 1
        expected = compute_merged_keep_indices(
            (planes[:, :, 0] * 0.5 + 0.5).reshape(-1, 768), grid
        )
        actual = select_packed(pixels, grid, 2)
        assert all(torch.equal(a, b) for a, b in zip(expected, actual))


@pytest.mark.parametrize("level", [0, 1, 2, 4, 8, 16, 127, 254, 255])
def test_byte_boundary(monkeypatch, level):
    from pixelprune.patches import packed_pred2d as pp

    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", str(level / 255))
    values = torch.tensor(
        [0, level, min(255, level + 1), 255, 0, 255, 0], dtype=torch.uint8
    )
    pixels = torch.zeros(29, 1544, dtype=torch.uint8)[1:, :1536]
    planes = pixels.view(-1, 3, 2, 256)
    planes[:, :, 1].random_()
    planes[3::4, 2, 0, 255] = values
    grid = torch.tensor([[1, 2, 6], [1, 4, 4]])
    expected = compute_merged_keep_indices(
        planes[:, :, 0].float().reshape(-1, 768), grid, threshold=level
    )
    for backend in [pp._packed, None]:
        monkeypatch.setattr(pp, "_packed", backend)
        got = pp.select_packed(pixels, grid, 2)
        assert [idx.tolist() for idx in got] == [idx.tolist() for idx in expected]
