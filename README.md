# PixelPrune plugin for vLLM

Independent fork of [PixelPrune](https://github.com/OPPO-Mente-Lab/PixelPrune/tree/8d347eb1bdec92c5991057e75d424ecc1ecfe53e), distributed under Apache-2.0. See [NOTICE](NOTICE) for provenance. The target host is **stock vLLM 0.18.0**, Qwen3-VL, Transformers 4.57.6. No changes to the vLLM wheel are required. Do not install alongside the original pixelprune distribution or a vLLM build with native PixelPrune.

## Install

In an environment with the matching vLLM and PyTorch already installed, clone this branch and choose one build. Use the same wheel and settings in every worker.

```sh
git clone --single-branch -b pixelprune-plugin https://github.com/nhsjgczryf/vllm.git
cd vllm
# Portable plugin. Numba is optional for FP32 packed inputs.
python -m pip install .
```

For the native CPU selector use this installation command instead. It requires setuptools, wheel, PyTorch headers and a compiler compatible with your installed PyTorch headers. Rebuild after changing the PyTorch ABI. This builds a small private operator without compiling vLLM or CUDA kernels.

```sh
PIXELPRUNE_BUILD_NATIVE=1 python -m pip install --no-build-isolation --no-cache-dir .
```

## Run

With no environment variables set, the plugin entry point leaves vLLM untouched. Enable Exact before starting the server.

```sh
export PIXELPRUNE_ENABLED=1
export PIXELPRUNE_METHOD=pred_2d PIXELPRUNE_METRIC=max
export PIXELPRUNE_THRESHOLD=0
vllm serve Qwen/Qwen3-VL-2B-Instruct
```

For Near-Exact set `PIXELPRUNE_THRESHOLD=0.01568627450980392` (4/255) and restart the service. The threshold is measured after inverse normalization to [0, 1]. Rounding in the original floating dtype can change boundary decisions relative to raw RGB. Anchored prediction is on by default. Increasing the threshold can remove fine details, including text. Use `PIXELPRUNE_VERBOSE=1` to inspect per-image token counts.

## Implementation and limits

- Pred-2D selects complete 2×2 patch groups on static images. The optional C++ path reads CPU FP32, FP16 and BF16 packed rows, skips the repeated frame, and keeps a single row of anchor pointers. Numba covers FP32 when the extension is unavailable. Other layouts and methods retain the reference fallback.
- The processor emits merged indices. Sparse attention, rotary embeddings and DeepStack consume the same gathered rows. An all-kept batch calls the original vision forward. Data-parallel ViT with selected indices is unsupported.
- Image positions preserve the full grid span. Video selection remains vLLM EVS. With EVS enabled the plugin stores a row offset and an image span or signed video prefix in the last two metadata fields. BF16 and FP16 rows carry 40 byte-valued columns for five int64 fields. This also works for a chunk containing only timestamp tokens.
- The encoder identifier includes a plugin layout version and pruning options for Qwen3-VL and Qwen3.5 families. Use separate caches when changing plugins or model weights. Avoid mixed-version workers.
- Qwen3.5 inherits shared hooks but has not been independently validated. Qwen2.5-VL and shared vLLM EVS functions are left unchanged. The plugin depends on private vLLM interfaces. Treat newer host versions as unsupported until separately ported and tested.

## Verification

```sh
python -m pytest -q tests
python -m benchmarks.selector
```

The benchmark needs both the native extension and Numba. It checks matching indices and prints selector-only thread CPU and wall P50 and P95 in milliseconds for 1,024 tokens, six warmups and 51 shuffled pairs. CPU tests use synthetic tensors and the host model methods. These tests do not establish GPU throughput or model accuracy.
