// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ops/empty.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

// [merged tokens, patches per token, channels, pixels per patch].
// The channel stride skips the duplicate temporal frames.
template <typename T, typename Limit>
at::Tensor select_blocks(const at::Tensor& pixels, int64_t cols,
                         Limit threshold) {
  const int64_t n = pixels.size(0);
  const int64_t length = pixels.size(3);
  const auto* data = pixels.const_data_ptr<T>();
  auto indices = at::empty({n}, pixels.options().dtype(at::kLong));
  auto* out = indices.data_ptr<int64_t>();
  int64_t count = 0;

  // Check the opposite corner before scanning flat runs at the top left.
  const auto last = (pixels.size(1) - 1) * pixels.stride(1) +
                    (pixels.size(2) - 1) * pixels.stride(2) + length - 1;
  auto similar = [&](const T* a, const T* b) {
    if (a == b) return true;
    if (std::abs(Limit(a[0]) - Limit(b[0])) > threshold ||
        std::abs(Limit(a[last]) - Limit(b[last])) > threshold)
      return false;
    for (int64_t p = 0; p < pixels.size(1); ++p) {
      for (int64_t c = 0; c < pixels.size(2); ++c) {
        auto offset = p * pixels.stride(1) + c * pixels.stride(2);
        const T* x = a + offset;
        const T* y = b + offset;
        // Promote half types to float before subtracting. Byte inputs
        // still use integer subtraction.
        if (std::abs(Limit(x[0]) - Limit(y[0])) > threshold ||
            std::abs(Limit(x[length - 1]) - Limit(y[length - 1])) > threshold)
          return false;
        if (threshold == 0 && std::memcmp(x, y, length * sizeof(T)) == 0)
          continue;
        if constexpr (!std::is_same_v<T, uint8_t>) {
          if (threshold == 0) {
            // A byte mismatch can be just the sign bit of zero.
            for (int64_t i = 0; i < length; ++i) {
              if (x[i] != y[i]) return false;
            }
            continue;
          }
        }
        if constexpr (std::is_same_v<T, at::Half>) {
          // Skip identical planes before converting FP16 values individually.
          if (std::memcmp(x, y, length * sizeof(T)) == 0) continue;
          for (int64_t i = 0; i < length; ++i) {
            if (std::abs(float(x[i]) - float(y[i])) > threshold) return false;
          }
        } else if constexpr (!std::is_same_v<T, uint8_t>) {
          int bad = 0;
          for (int64_t i = 0; i < length; ++i)
            bad |= std::abs(float(x[i]) - float(y[i])) > threshold;
          if (bad) return false;
        } else {
          T max_diff = 0;
          for (int64_t i = 0; i < length; ++i) {
            const T u = x[i], v = y[i];
            const T diff = std::max(u, v) - std::min(u, v);
            max_diff = std::max(max_diff, diff);
          }
          if (max_diff > threshold) return false;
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
  TORCH_CHECK(pixels.device().is_cpu() && pixels.dim() == 4 &&
                  pixels.numel() > 0 && pixels.stride(3) == 1 && cols > 0 &&
                  pixels.size(0) % cols == 0,
              "Expected packed CPU image blocks and a valid grid width");
  TORCH_CHECK(std::isfinite(threshold) && threshold >= 0,
              "Expected a finite nonnegative threshold");
  if (pixels.scalar_type() == at::kByte) {
    TORCH_CHECK(threshold <= 255, "Invalid byte threshold");
    return select_blocks<uint8_t>(pixels, cols,
                                  static_cast<uint8_t>(threshold));
  }
  // Match the reference comparison of a float32 distance to a double.
  float limit = static_cast<float>(threshold);
  if (limit > threshold) limit = std::nextafter(limit, 0.0f);
  switch (pixels.scalar_type()) {
    case at::kFloat:
      return select_blocks<float>(pixels, cols, limit);
    case at::kHalf:
      return select_blocks<at::Half>(pixels, cols, limit);
    case at::kBFloat16:
      return select_blocks<at::BFloat16>(pixels, cols, limit);
    default:
      TORCH_CHECK(false, "Expected float32, float16, bfloat16 or uint8");
  }
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("pixel_prune(Tensor pixels, int cols, float threshold) -> Tensor");
  ops.impl("pixel_prune", at::kCPU, &pixel_prune);
}
