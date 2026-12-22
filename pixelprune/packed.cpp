// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Adapted for the plugin's inverse normalization and private operator.
#include <Python.h>
#include <ATen/ops/empty.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

// [merged tokens, 4 patches, 3 channels x 2 frames x 256 pixels].
// Adjacent patch rows can have padding.
// Preserve the plugin's original torch arithmetic, including rounding
// after each operation in the input dtype. Only load the first frame.
template <typename T>
at::Tensor select_blocks(const at::Tensor& pixels, int64_t cols, double tau) {
  const int64_t n = pixels.size(0);
  auto indices = at::empty({n}, pixels.options().dtype(at::kLong));
  auto* out = indices.data_ptr<int64_t>();
  const auto* data = pixels.const_data_ptr<T>();
  const auto patch = pixels.stride(1);
  const auto last = 3 * patch + 2 * 512 + 255;
  const float limit = float(T(float(tau)));
  int64_t count = 0;
  auto normalize = [](T a) {
    return float(T(float(T(float(a) * 0.5f)) + 0.5f));
  };
  auto differs = [&](T a, T b) {
    return std::abs(float(T(normalize(a) - normalize(b)))) > limit;
  };
  auto similar = [&](const T* a, const T* b) {
    if (a == b) return true;
    if (differs(a[0], b[0]) || differs(a[last], b[last])) return false;
    for (int p = 0; p < 4; ++p) {
      for (int c = 0; c < 3; ++c) {
        const T* x = a + p * patch + c * 512;
        const T* y = b + p * patch + c * 512;
        if (differs(x[0], y[0]) || differs(x[255], y[255])) return false;
        if (std::memcmp(x, y, 256 * sizeof(T)) == 0) continue;
        if constexpr (std::is_same_v<T, float>) {
          int bad = 0;
          for (int i = 0; i < 256; ++i) bad |= differs(x[i], y[i]);
          if (bad) return false;
        } else {
          for (int i = 0; i < 256; ++i)
            if (differs(x[i], y[i])) return false;
        }
      }
    }
    return true;
  };

  // Reconstruct references, not pixel buffers. At threshold zero the same
  // prediction rule applies because every substitution is exact.
  std::vector<const T*> anchors(cols, nullptr);
  for (int64_t row = 0; row < n; row += cols) {
    const T* corner = nullptr;
    for (int64_t x = 0; x < cols; ++x) {
      auto* current = data + (row + x) * pixels.stride(0);
      auto* top = anchors[x];
      auto* pred = x ? anchors[x - 1] : top;
      if (corner && pred != top && corner != top && similar(corner, pred) &&
          !similar(corner, top))
        pred = top;
      if (!pred || !similar(current, pred)) {
        out[count++] = row + x;
        pred = current;
      }
      corner = top;
      anchors[x] = pred;
    }
  }
  return indices.narrow(0, 0, count);
}

at::Tensor pixel_prune(const at::Tensor& pixels, int64_t cols,
                       double threshold) {
  TORCH_CHECK(pixels.device().is_cpu() && pixels.dim() == 3 &&
              pixels.size(1) == 4 && pixels.size(2) == 1536 &&
              pixels.stride(2) == 1 && cols > 0 && pixels.size(0) > 0 &&
              pixels.size(0) % cols == 0 && threshold >= 0 && threshold <= 1,
              "Expected packed Qwen CPU image blocks and a valid grid");
  switch (pixels.scalar_type()) {
    case at::kFloat:
      return select_blocks<float>(pixels, cols, threshold);
    case at::kHalf:
      return select_blocks<at::Half>(pixels, cols, threshold);
    case at::kBFloat16:
      return select_blocks<at::BFloat16>(pixels, cols, threshold);
    default:
      TORCH_CHECK(false, "Expected float32, float16, or bfloat16");
  }
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pixelprune_plugin, ops) {
  ops.def("pixel_prune(Tensor pixels, int cols, float threshold) -> Tensor");
  ops.impl("pixel_prune", at::kCPU, &pixel_prune);
}

PyMODINIT_FUNC PyInit__packed() {
  static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_packed", nullptr, -1, nullptr};
  return PyModule_Create(&module);
}
