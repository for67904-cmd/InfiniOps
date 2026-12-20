#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_transform {

using Convert = Caster<Device::Type::kMetax>;
using Types = List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;

struct Layout {
  int rank = 0;
  int64_t shape[16]{}, src[16]{}, dst[16]{};
};

template <typename In, typename Out, typename Fn>
__global__ void Transform(const In* input, Out* out, size_t n, Layout layout,
                          Fn fn) {
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += step) {
    int64_t src = i, dst = i;
    if (layout.rank) {
      size_t index = i;
      src = dst = 0;
      for (int j = layout.rank; j-- > 0;) {
        const int64_t coord = index % layout.shape[j];
        index /= layout.shape[j];
        src += coord * layout.src[j];
        dst += coord * layout.dst[j];
      }
    }
    out[dst] = Convert::Cast<Out>(fn(Convert::Cast<float>(input[src])));
  }
}

template <typename In, typename Out, typename Fn>
void Launch(const Tensor input, Tensor out, mcStream_t stream, Fn fn) {
  const size_t n = input.numel();
  if (!n) return;
  Layout layout;
  if (!input.IsContiguous() || !out.IsContiguous()) {
    layout.rank = static_cast<int>(input.ndim());
    for (int i = 0; i < layout.rank; ++i) {
      layout.shape[i] = input.shape()[i];
      layout.src[i] = input.strides()[i];
      layout.dst[i] = out.strides()[i];
    }
  }
  const auto blocks =
      static_cast<unsigned>(std::min<size_t>((n - 1) / 256 + 1, 65535));
  Transform<<<blocks, 256, 0, stream>>>(static_cast<const In*>(input.data()),
                                        static_cast<Out*>(out.data()), n,
                                        layout, fn);
}

inline bool Supported(const Tensor x) {
  return x.dtype() == DataType::kBFloat16 || x.dtype() == DataType::kFloat16 ||
         x.dtype() == DataType::kFloat32;
}

inline bool Compatible(const Tensor input, const Tensor out) {
  return input.device().type() == Device::Type::kMetax &&
         input.device() == out.device() && input.shape() == out.shape() &&
         input.ndim() <= 16 && Supported(input) && Supported(out);
}

template <typename Fn>
void Unary(const Tensor input, Tensor out, mcStream_t stream, Fn fn) {
  DispatchFunc<Types>(
      {static_cast<int64_t>(input.dtype())},
      [&](auto tag) {
        using T = TypeMapType<Device::Type::kMetax, ListGet<0>(tag)>;
        Launch<T, T>(input, out, stream, fn);
      },
      "MetaX floating-point transform");
}

}  // namespace infini::ops::metax_transform
