#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_CUH_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

#include "common/generic_utils.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/runtime_utils.h"
#include "tensor.h"

namespace infini::ops::gelu_mul_detail {

struct Offsets {
  ptrdiff_t gate = 0;
  ptrdiff_t up = 0;
  ptrdiff_t out = 0;
};

struct Dense {
  __device__ Offsets operator()(size_t index) const {
    const auto i = static_cast<ptrdiff_t>(index);
    return {i, i, i};
  }
};

// Layout arguments travel with the launch. There is no separate descriptor
// allocation, synchronous host-to-device copy or metadata lifetime to manage.
struct Strided {
  static constexpr size_t kTileRank = 8;
  size_t rank = 0;
  size_t shape[kTileRank]{};
  ptrdiff_t gate[kTileRank]{}, up[kTileRank]{}, out[kTileRank]{};

  __device__ Offsets operator()(size_t index) const {
    Offsets result;
    for (size_t i = rank; i-- > 0;) {
      const auto coord = static_cast<ptrdiff_t>(index % shape[i]);
      index /= shape[i];
      result.gate += coord * gate[i];
      result.up += coord * up[i];
      result.out += coord * out[i];
    }
    return result;
  }
};

template <Device::Type kDev, typename T, typename Layout>
__global__ void GeluMul(T* out, const T* gate, const T* up, size_t n,
                        Layout layout) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto p = layout(i);
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  const Acc x = Caster<kDev>::template Cast<Acc>(gate[p.gate]);
  const Acc inner = static_cast<Acc>(0.7978845608028654) *
                    (x + static_cast<Acc>(0.044715) * x * x * x);
  const Acc activated = Acc{0.5} * x * (Acc{1} + tanh(inner));
  // Preserve the intermediate rounding of Gelu(tanh) followed by Mul.
  const T rounded = Caster<kDev>::template Cast<T>(activated);
  out[p.out] = Caster<kDev>::template Cast<T>(
      Caster<kDev>::template Cast<Acc>(rounded) *
      Caster<kDev>::template Cast<Acc>(up[p.up]));
}

template <typename Backend, typename DenseLayout>
void Launch(const Tensor& gate, const Tensor& up, Tensor& out,
            ptrdiff_t up_offset, DenseLayout dense,
            typename Backend::Stream stream) {
  if (!out.numel()) return;
  const auto threads =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  DispatchFunc<Backend::kDeviceType, AllFloatTypes>(
      out.dtype(),
      [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* gate_ptr = static_cast<const T*>(gate.data());
        const auto* up_ptr = static_cast<const T*>(up.data()) + up_offset;
        auto* out_ptr = static_cast<T*>(out.data());
        const auto submit = [&](auto layout, size_t n, Offsets start) {
          const dim3 blocks(utils::CeilDiv(n, static_cast<size_t>(threads)));
          GeluMul<Backend::kDeviceType, T><<<blocks, threads, 0, stream>>>(
              out_ptr + start.out, gate_ptr + start.gate, up_ptr + start.up, n,
              layout);
        };
        if (out.IsContiguous() && gate.IsContiguous() && up.IsContiguous()) {
          submit(dense, out.numel(), {});
          return;
        }
        Strided tile;
        tile.rank = std::min<size_t>(out.ndim(), Strided::kTileRank);
        const size_t outer = out.ndim() - tile.rank;
        size_t count = 1;
        for (size_t j = 0; j < tile.rank; ++j) {
          const size_t axis = outer + j;
          tile.shape[j] = out.size(axis);
          tile.gate[j] = gate.stride(axis);
          tile.up[j] = up.stride(axis);
          tile.out[j] = out.stride(axis);
          count *= tile.shape[j];
        }
        // Only views with more than kTileRank axes need multiple launches.
        for (size_t j = 0; j < out.numel() / count; ++j) {
          size_t remaining = j;
          Offsets start;
          for (size_t axis = outer; axis-- > 0;) {
            const auto coord =
                static_cast<ptrdiff_t>(remaining % out.size(axis));
            remaining /= out.size(axis);
            start.gate += coord * gate.stride(axis);
            start.up += coord * up.stride(axis);
            start.out += coord * out.stride(axis);
          }
          submit(tile, count, start);
        }
      },
      "CudaGeluTanhMul");
}

}  // namespace infini::ops::gelu_mul_detail

#endif
