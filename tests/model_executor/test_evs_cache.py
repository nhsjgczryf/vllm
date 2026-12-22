# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.config.multimodal import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.multimodal.evs import (
    get_evs_cache_namespace,
    pack_evs_positions,
    split_evs_embeddings,
)
from vllm.v1.engine.input_processor import InputProcessor


def _key(
    kind="qwen3_vl",
    dtype=torch.bfloat16,
    rate=0.5,
    threshold=None,
    modality="image",
    lora=None,
):
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type=kind),
        dtype=dtype,
        multimodal_config=MultiModalConfig(
            video_pruning_rate=rate, pixel_prune_threshold=threshold
        ),
    )
    processor = SimpleNamespace(
        evs_cache_namespace=get_evs_cache_namespace(config),
        lora_config=SimpleNamespace(enable_tower_connector_lora=True),
    )
    return InputProcessor._get_mm_identifier(processor, "uuid", modality, lora)


def test_evs_encoder_identifier():
    assert _key(rate=None, threshold=0.0) == _key(rate=0) == "uuid"
    assert _key(kind="other") == _key(modality="audio") == "uuid"
    assert _key(lora=SimpleNamespace(lora_name="adapter")) == "adapter:" + _key()
    keys = {
        _key(),
        _key(kind="qwen2_5_vl"),
        _key(kind="qwen3_vl_moe"),
        _key(dtype=torch.float16),
        _key(rate=0.25),
        _key(threshold=0.0),
        _key(modality="video"),
    }
    assert len(keys) == 7
    assert "uuid" not in keys


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind,fields", [("qwen2_5_vl", 4), ("qwen3_vl", 5)])
def test_evs_encoder_cache_layout(tmp_path, monkeypatch, dtype, kind, fields):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_type", "cpu")
    transfer = SimpleNamespace(
        is_ec_producer=True,
        is_ec_consumer=True,
        get_from_extra_config=lambda key, default: str(tmp_path),
    )
    connector = ECExampleConnector(
        SimpleNamespace(ec_transfer_config=transfer), ECConnectorRole.WORKER
    )
    key = _key(kind, dtype)
    features = torch.ones(3, 64, dtype=dtype)
    positions = torch.full((3, fields), 2049, dtype=torch.long)
    legacy = torch.cat([features, positions], dim=1)
    connector.save_caches({"uuid": legacy}, "uuid")
    assert connector.has_cache_item("uuid")
    assert not connector.has_cache_item(key)
    cached = torch.cat([features, pack_evs_positions(positions, dtype)], dim=1)
    connector.save_caches({key: cached}, key)
    assert connector.has_cache_item(_key(kind, dtype))
    metadata = ECExampleConnectorMetadata()
    metadata.add_mm_data(MMMeta.make_meta(key, len(features)))
    connector.bind_connector_metadata(metadata)
    loaded = {}
    connector.start_load_caches(loaded)
    cached = loaded[key].cpu()
    for bad in (legacy, cached[:, :-1], cached[0], cached[:, None, :]):
        with pytest.raises(ValueError, match="Incompatible EVS encoder cache"):
            split_evs_embeddings(bad, fields, 64)
    x, pos = split_evs_embeddings(cached[1:], fields, 64)
    assert torch.equal(x, features[1:])
    assert torch.equal(pos.T, positions[1:])
