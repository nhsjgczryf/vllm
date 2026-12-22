"""CPU integration tests with vLLM 0.18.0 and synthetic visual features."""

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
    m.get_mrope_input_positions = lambda **kw: Model.get_mrope_input_positions(m, **kw)
    m._get_expanded_positions = lambda **kw: Model._get_expanded_positions(m, **kw)
    return m


def prefill(m, ids, spans, cuts, expected, delta):
    pos = torch.arange(len(ids)).repeat(3, 1)
    start = 0
    for end in [*cuts, len(ids)]:
        slices = tuple(
            rows[max(start - origin, 0) : end - origin]
            for origin, rows in spans
            if start < origin + len(rows) and origin < end
        )
        out, pos, d = Model.recompute_mrope_positions(m, ids, slices, pos, start)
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
def test_long_video(dtype, frames):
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
        multimodal_config=NS(video_pruning_rate=0.5),
    )
    proc = NS(model_config=cfg, lora_config=None)

    def key():
        return InputProcessor._get_mm_identifier(proc, "uuid", None)

    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", "0")
    a = key()
    monkeypatch.setenv("PIXELPRUNE_THRESHOLD", "0.02")
    assert key() != a and key() != "uuid"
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
        monkeypatch.setattr(A, name, lambda *args: 8)
    x = torch.arange(20, dtype=torch.float32)[:, None]
    rows = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15])

    def block(features, **kw):
        assert torch.equal(features[:, 0], 2 * x[rows])
        assert torch.equal(kw["rotary_pos_emb_cos"], x[rows])
        assert torch.equal(kw["rotary_pos_emb_sin"], -x[rows])
        return features

    def merge(t):
        return t.reshape(-1, 4)

    vt = NS(
        device="cpu",
        dtype=x.dtype,
        patch_embed=lambda t: t,
        spatial_merge_size=2,
        rot_pos_emb=lambda g: (x, -x),
        fast_pos_embed_interpolate=lambda g: x,
        attn_backend=None,
        hidden_size=1,
        tp_size=1,
        blocks=[block],
        deepstack_visual_indexes=[0],
        deepstack_merger_list=[merge],
        merger=merge,
    )
    grid = [[1, 2, 6], [1, 2, 4]]
    cls = qwen3_vl.Qwen3_VisionTransformer
    sparse = cls.forward(vt, x, grid, [torch.tensor([1]), torch.tensor([0])])
    assert torch.equal(sparse, merge(2 * x[rows]).repeat(1, 2))
    monkeypatch.setattr(cls, "__pixelprune_orig_forward__", lambda self, x, grid_thw: x)
    assert cls.forward(vt, x, grid, [torch.arange(3), torch.arange(2)]) is x


def test_profile_budget_and_uncached_string_prompt():
    cfg = NS(vision_config=NS(patch_size=16, spatial_merge_size=2))
    m = NS(info=NS(get_hf_config=lambda: cfg))
    (image,) = qwen3_vl.Qwen3VLDummyInputsBuilder._get_dummy_images(
        m, width=64, height=64, num_images=1
    )
    assert image.getpixel((0, 0)) != image.getpixel((32, 0))
    assert image.getpixel((0, 0)) != image.getpixel((0, 32))
    m._pixelprune_enabled = True
    m._apply_hf_processor_text_only = lambda *a: [4, 9, 5]
    m._apply_hf_processor_mm_only = lambda **kw: {"keep_indices": [torch.tensor([0])]}
    ids, data, updated = qwen3_vl.Qwen3VLMultiModalProcessor._apply_hf_processor_main(
        m, "image", {"image": [image]}, {}, {}, enable_hf_prompt_update=True
    )
    assert ids == [4, 9, 5] and not updated and len(data["keep_indices"]) == 1
