# PixelPrune 1.2.0 for vLLM

Independent fork of [PixelPrune](https://github.com/OPPO-Mente-Lab/PixelPrune/tree/8d347eb1bdec92c5991057e75d424ecc1ecfe53e), distributed under Apache-2.0. See [NOTICE](NOTICE) for provenance. This build targets [vLLM 0.36.0](https://github.com/vllm-project/vllm/commit/770a0d5eab903ce8c34f7fd24334cb190dabae94). The plugin was tested on 0.36.0rc1 and the 15 host integration files were checked for byte identity before publishing. Use the host's matching PyTorch and Transformers versions. The [0.18.0 plugin](https://github.com/nhsjgczryf/vllm/tree/pixelprune-plugin) remains separate. No changes to the vLLM wheel are required. Do not install alongside the original pixelprune distribution or a vLLM build with native PixelPrune.

## Install

In an environment with the matching vLLM and PyTorch already installed, clone this branch and choose one build. Use the same wheel and settings in every worker.

```sh
git clone --single-branch -b pixelprune-plugin-v0.36.0 https://github.com/nhsjgczryf/vllm.git
cd vllm
# Portable plugin. Numba is optional for uint8 and FP32 inputs.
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

For Near-Exact set `PIXELPRUNE_THRESHOLD=0.01568627450980392` (4/255) and restart the service. With device normalization enabled, the processor supplies raw uint8. The selector compares the first temporal plane in byte space with the largest integer distance satisfying `distance/255 <= threshold`. Floating inputs retain the older inverse normalization and rounding semantics. Decisions at the boundary can differ across layouts. Anchored prediction is on by default. Increasing the threshold can remove fine details, including text. Use `PIXELPRUNE_VERBOSE=1` to inspect per-image token counts.

## Implementation and limits

- Pred-2D selects complete 2×2 patch groups on static images. The optional C++ path reads CPU uint8, FP32, FP16 and BF16 packed rows, skips the repeated frame, and keeps a single row of anchor pointers. Numba covers uint8 and FP32 when the extension is unavailable. Other layouts and methods retain the reference fallback.
- The processor emits merged indices. The plugin selects complete groups of packed patches before the independent patch projection, gathers absolute and rotary positions at the original coordinates and supplies shortened attention lengths to the host ViT. Image CUDA graph replay is excluded because it bypasses the selector. The host retains its normalization, residual and DeepStack implementation. An all-kept batch calls the original vision forward. Data-parallel ViT with selected indices is unsupported.
- Image positions preserve the full grid span. Video selection remains vLLM EVS. With EVS enabled the plugin stores a row offset and an image span or signed video prefix in the last two metadata fields. BF16 and FP16 rows carry 40 byte-valued columns for five int64 fields. This also works for a chunk containing only timestamp tokens.
- The encoder identifier includes a plugin layout version and pruning options for Qwen3-VL, Qwen3.5 and Qwen4 MoE families. Use separate caches when changing plugins or model weights. Avoid mixed-version workers.
- The NVIDIA Qwen4 MoE implementation uses the shared Qwen3-VL vision tower via Qwen3.5. Its image dispatch was tested with synthetic features, without model weights. The host CPU backend for Qwen4 is text-only. Qwen3.5 was not tested separately. Qwen2.5-VL and shared vLLM EVS functions are left unchanged. Use a CPU image processor. The plugin depends on private vLLM interfaces. Treat newer host versions as unsupported until separately ported and tested.

## Verification

```sh
python -m pytest -q tests
python -m benchmarks.selector
```

The benchmark uses the same synthetic byte images for raw and normalized FP32 inputs. It needs both the native extension and Numba. It checks matching indices and prints selector-only thread CPU and wall P50 and P95 in milliseconds for 1,024 tokens, six warmups and 51 shuffled pairs. CPU tests use synthetic tensors and the host model methods. These tests do not establish GPU throughput or model accuracy.
