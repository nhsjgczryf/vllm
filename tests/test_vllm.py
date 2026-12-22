"""CPU integration tests with the pinned vLLM snapshot and synthetic visual features."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("vllm")
from vllm.model_executor.models import qwen3_vl
from vllm.v1.engine.input_processor import InputProcessor

from pixelprune.patches.evs import _split
from pixelprune.patches.vllm_bootstrap import maybe_apply_patches

Model = qwen3_vl.Qwen3VLForConditionalGeneration


@pytest.fixture(scope="module", autouse=True)
def patched():
    import os

    os.environ["PIXELPRUNE_ENABLED"] = "1"
    maybe_apply_patches()
    maybe_apply_patches()


def model(dtype):
    visual = NS(spatial_merge_size=2, dtype=dtype)
    cfg = NS(
        vision_start_token_id=4,
        vision_end_token_id=5,
        image_token_id=9,
        video_token_id=3,
        vision_config=visual,
    )
    m = NS(
        visual=visual,
        config=cfg,
        is_multimodal_pruning_enabled=True,
        visual_dim=3,
        multiscale_dim=0,
        use_deepstack=False,
        _tokenizer=NS(encode=lambda *args, **kwargs: [7]),
        get_language_model=lambda: NS(
            embed_input_ids=lambda ids: torch.zeros(len(ids), 3, dtype=dtype)
        ),
    )
    m._embed_marker_tokens = lambda ids: torch.zeros(len(ids), 3, dtype=dtype)
    m._get_mrope_input_positions = Model._get_mrope_input_positions
    m.get_mrope_input_positions = lambda **kw: Model.get_mrope_input_positions(m, **kw)
    m._get_expanded_positions = lambda **kw: Model._get_expanded_positions(m, **kw)
    return m


def prefill(m, ids, spans, cuts, expected, delta):
    pos = torch.arange(len(ids)).repeat(3, 1)
    prev = pos.clone()
    start = 0
    for end in [*cuts, len(ids)]:
        slices = tuple(
            rows[max(start - origin, 0) : end - origin]
            for origin, rows in spans
            if start < origin + len(rows) and origin < end
        )
        out, pos, d = Model.recompute_mrope_positions(
            m, torch.tensor(ids), slices, pos, start
        )
        _, ref, ref_delta = Model.recompute_mrope_positions(m, ids, slices, prev, start)
        assert torch.equal(ref, pos) and d == ref_delta
        prev = ref
        assert all(x.shape[1] == 3 for x in out)
        assert torch.equal(pos[:, :end], expected[:, :end])
        start = end
    assert d == delta


def test_two_images():
    m = model(torch.bfloat16)
    ids = [4, 9, 5, 4, 9, 5, 8]
    grid = torch.tensor([[1, 16, 16], [1, 12, 4]])
    keep = [torch.tensor([0])] * 2
    data = {"image_grid_thw": grid, "keep_indices": keep}
    images = Model._postprocess_image_embeds_evs(
        m, (torch.ones(1, 3, dtype=torch.bfloat16),) * 2, data
    )
    features = [
        NS(
            modality="image",
            mm_position=NS(offset=i),
            data={"image_grid_thw": NS(data=g), "keep_indices": k},
        )
        for i, g, k in zip([1, 4], grid, keep)
    ]
    expected = torch.tensor([0, 1, 9, 10, 11, 17, 18]).expand(3, -1)
    pos, delta = Model.get_mrope_input_positions(m, ids, features)
    assert torch.equal(pos, expected) and delta == 12
    for cuts in [[], list(range(1, len(ids))), *[[i] for i in range(1, len(ids))]]:
        prefill(m, ids, [(1, images[0]), (4, images[1])], cuts, expected, 12)
    with pytest.raises(ValueError, match="cache"):
        _split(torch.zeros(1, 8, dtype=torch.bfloat16), 3)


@pytest.mark.parametrize(
    "dtype,frames", [(torch.bfloat16, 66), (torch.float16, 514), (torch.float32, 6)]
)
def test_long_video(dtype, frames, monkeypatch):
    # CPU-only hosts do not have a pinned-memory allocator.
    monkeypatch.setattr(qwen3_vl, "async_tensor_h2d", lambda x, device: x.to(device))
    m = model(dtype)
    mask = torch.arange(frames) % 2 == 1
    video = Model._create_final_video_embeddings(
        m,
        torch.ones(int(mask.sum()), 3, dtype=dtype),
        mask.long().tolist(),
        list(range(frames)),
        [frames, 2, 2],
        mask,
    )
    assert video.dtype == dtype
    indices = torch.tensor([0, 255, 256, 257, 259, 511, 513, 2048, 2049])
    (image,) = Model._postprocess_image_embeds_evs(
        m,
        (torch.ones(len(indices), 3, dtype=dtype),),
        {"image_grid_thw": torch.tensor([[1, 2, 4102]]), "keep_indices": [indices]},
    )
    ids = [4] + [9] * len(indices) + [5]
    origin = len(ids)
    ids += [7, 4] + [3] * int(mask.sum()) + [5] + [7, 4, 5] * (frames - 1)
    keep = torch.ones(frames * 4, dtype=torch.bool)
    keep[2::4] = mask
    grid = torch.zeros(3, len(indices), dtype=torch.long)
    grid[2] = indices
    expected = torch.cat(
        [
            torch.zeros(3, 1, dtype=torch.long),
            grid + 1,
            torch.full((3, 1), 2052),
            (torch.arange(frames * 4)[keep] + 2053).expand(3, -1),
        ],
        1,
    )
    for cuts in [
        [],
        [1, 4, origin, origin + 1, origin + 2, origin + 3, len(ids) - 1],
        list(range(1, len(ids), 17)),
    ]:
        prefill(
            m,
            ids,
            [(1, image), (origin, video)],
            cuts,
            expected,
            int(expected.max()) + 1 - len(ids),
        )


def test_cache_namespace(monkeypatch):
    cfg = NS(
        hf_config=NS(model_type="qwen3_vl"),
        model="test",
        dtype=torch.bfloat16,
        multimodal_config=NS(
            video_pruning_rate=0.5,
            video_pruning_method="evs",
            mm_hasher_algorithm="blake3",
            mm_device_do_normalize=True,
        ),
    )
    proc = NS(model_config=cfg, lora_config=None)

    def key():
        return InputProcessor._get_mm_identifier(proc, "uuid", None)

    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", "0")
    a = key()
    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", "0.02")
    assert key() != a and key() != "uuid"
    cfg.hf_config.model_type = "qwen4_moe"
    assert key() != "uuid"
    cfg.hf_config.model_type = "qwen2_5_vl"
    assert key() == "uuid"


def test_sparse_vit(monkeypatch):
    from vllm.model_executor.layers.attention.mm_encoder_attention import (
        MMEncoderAttention as A,
    )

    for name in (
        "maybe_compute_seq_lens",
        "compute_max_seqlen",
        "maybe_recompute_cu_seqlens",
    ):
        monkeypatch.setattr(A, name, lambda *args, **kwargs: 8)
    x = torch.arange(20, dtype=torch.float32)[:, None]
    rows = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15])

    def block(features, **kw):
        if "residual" not in kw:
            assert torch.equal(features[:, 0], 2 * x[rows])
            assert torch.equal(kw["rotary_pos_emb_cos"], x[rows])
            assert torch.equal(kw["rotary_pos_emb_sin"], -x[rows])
            return features
        assert torch.equal(features[:, 0], x[rows])
        assert torch.equal(kw["residual"][:, 0], x[rows])
        assert torch.equal(kw["rotary_pos_emb_cos"], x[rows])
        assert torch.equal(kw["rotary_pos_emb_sin"], -x[rows])
        return features, kw["residual"]

    def merge(t):
        return t.reshape(-1, 4)

    class Vision:
        def __call__(self, pixels, grid_thw, **kw):
            if not kw:
                return pixels
            return qwen3_vl.Qwen3_VisionTransformer.forward(
                self, pixels, grid_thw, **kw
            )

    vt = Vision()
    vt.__dict__.update(
        device="cpu",
        dtype=x.dtype,
        patch_embed=lambda t: t,
        input_norm=lambda t, dtype: t.to(dtype),
        spatial_merge_size=2,
        rot_pos_emb=lambda g: (x, -x),
        fast_pos_embed_interpolate=lambda g: x,
        attn_backend=None,
        hidden_size=1,
        tp_size=1,
        fp8_padded_hidden_size=None,
        blocks=[block],
        deepstack_visual_indexes=[0],
        deepstack_merger_list=[merge],
        merger=merge,
    )
    grid = torch.tensor([[1, 2, 6], [1, 2, 4]])
    from pixelprune.patches.qwen3_vl_vllm import _sparse_vision

    sparse = _sparse_vision(vt, x, grid, [torch.tensor([1]), torch.tensor([0])])
    assert torch.equal(sparse, merge(2 * x[rows]).repeat(1, 2))
    assert _sparse_vision(vt, x, grid, [torch.arange(3), torch.arange(2)]) is x


def test_profile_and_byte_processor(monkeypatch):
    cfg = NS(vision_config=NS(patch_size=16, spatial_merge_size=2))
    m = NS(info=NS(get_hf_config=lambda: cfg))
    (image,) = qwen3_vl.Qwen3VLDummyInputsBuilder._get_dummy_images(
        m, width=64, height=64, num_images=1
    )
    assert image.getpixel((0, 0)) != image.getpixel((32, 0))
    assert image.getpixel((0, 0)) != image.getpixel((0, 32))
    m._pixelprune_enabled = True
    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", str(4 / 255))
    data = {
        "pixel_values": torch.tensor([100, 104, 108], dtype=torch.uint8)
        .repeat_interleave(4)[:, None]
        .expand(-1, 1536)
        .clone(),
        "image_grid_thw": torch.tensor([[1, 2, 6]]),
    }
    processor = qwen3_vl.Qwen3VLMultiModalProcessor
    out = processor._postprocess_hf_mm_data(m, {}, {}, data)
    assert out["keep_indices"][0].tolist() == [0, 2]


def test_qwen4_prompt_and_encoder_graph(monkeypatch):
    # Use the same processor configuration as Qwen4-35B-A3B.
    cfg = NS(
        vision_config=NS(patch_size=16, spatial_merge_size=2),
        image_token_id=9,
        video_token_id=3,
        vision_start_token_id=4,
        vision_end_token_id=5,
    )
    info = NS(
        get_hf_config=lambda: cfg,
        get_hf_processor=lambda: cfg,
        get_image_processor=lambda: NS(merge_size=2),
        get_tokenizer=lambda: None,
    )
    proc = NS(info=info, _pixelprune_enabled=True, _expands_only_video_token=True)
    item = {
        "image_grid_thw": NS(data=torch.tensor([1, 2, 6])),
        "keep_indices": NS(data=torch.tensor([0, 2])),
    }
    updates = qwen3_vl.Qwen3VLMultiModalProcessor._get_prompt_updates(
        proc, {}, {}, {"image": [item]}
    )
    image = next(x for x in updates if x.modality == "image")
    assert image.replacement(0) == [9, 9]
    monkeypatch.setattr(
        Model,
        "__pixelprune_orig_get_encoder_cudagraph_config__",
        lambda self: NS(modalities=["image", "video"]),
    )
    assert Model.get_encoder_cudagraph_config(NS()).modalities == ["video"]


def test_qwen4_moe_image_path(monkeypatch):
    """Use the NVIDIA model's own multimodal dispatch, without loading weights."""
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration

    class Tower:
        spatial_merge_size = 2
        device = torch.device("cpu")
        attn_backend = None
        hidden_size = 3
        tp_size = 1
        fp8_padded_hidden_size = None

        def fast_pos_embed_interpolate(self, grid):
            return torch.arange(12).view(-1, 1)

        def rot_pos_emb(self, grid):
            x = self.fast_pos_embed_interpolate(grid)
            return x, -x

        def __call__(self, pixels, *, grid_thw, encoder_metadata):
            assert pixels.dtype == torch.uint8
            assert pixels[:, 0].tolist() == [100] * 4 + [108] * 4
            assert encoder_metadata["pos_embeds"].flatten().tolist() == [
                0,
                1,
                2,
                3,
                8,
                9,
                10,
                11,
            ]
            return pixels[::4, :3].float()

    for fn in (
        "maybe_compute_seq_lens",
        "compute_max_seqlen",
        "maybe_recompute_cu_seqlens",
    ):
        monkeypatch.setattr(qwen3_vl.MMEncoderAttention, fn, lambda *a, **kw: 8)
    cls = Qwen4ExpForConditionalGeneration
    m = cls.__new__(cls)
    torch.nn.Module.__init__(m)
    m.config = model(torch.float32).config
    m.visual = Tower()
    m.use_data_parallel = False
    m.is_multimodal_pruning_enabled = False
    grid = torch.tensor([[1, 2, 6]])
    keep = torch.tensor([0, 2])
    pixels = (
        torch.tensor([100, 104, 108], dtype=torch.uint8)
        .repeat_interleave(4)[:, None]
        .expand(-1, 1536)
    )
    (x,) = m.embed_multimodal(
        pixel_values=pixels, image_grid_thw=grid, keep_indices=[keep]
    )
    assert x.shape == (2, 3)
    features = [
        NS(
            modality="image",
            mm_position=NS(offset=1),
            data={"image_grid_thw": NS(data=grid[0]), "keep_indices": keep},
        )
    ]
    pos, delta = m.get_mrope_input_positions([4, 9, 9, 5], features)
    assert pos.tolist() == [[0, 1, 1, 4], [0, 1, 1, 4], [0, 1, 3, 4]]
    assert delta == 1
