#ifndef INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_CUH_

#include <cmath>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace detail {

template <typename T>
__device__ __forceinline__ T GeluTanh(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return static_cast<T>(0.5f * x * (1.0f + tanhf(inner)));
}

}  // namespace detail

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void GeluTanhAndMulKernel(T* __restrict__ out,
                                     const T* __restrict__ input,
                                     const size_t* __restrict__ out_shape,
                                     const size_t* __restrict__ input_shape,
                                     const ptrdiff_t* __restrict__ out_strides,
                                     const ptrdiff_t* __restrict__ input_strides,
                                     size_t output_size, size_t ndim,
                                     size_t hidden_size, bool out_contiguous,
                                     bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < output_size) {
    size_t out_idx;

    if (out_contiguous) {
      out_idx = idx;
    } else {
      out_idx = IndexToOffset(idx, ndim, out_shape, out_strides);
    }

    const size_t row = idx / hidden_size;
    const size_t column = idx % hidden_size;
    const size_t gate_logical_idx = row * 2 * hidden_size + column;
    const size_t up_logical_idx = gate_logical_idx + hidden_size;
    const size_t gate_idx =
        input_contiguous
            ? gate_logical_idx
            : IndexToOffset(gate_logical_idx, ndim, input_shape, input_strides);
    const size_t up_idx =
        input_contiguous
            ? up_logical_idx
            : IndexToOffset(up_logical_idx, ndim, input_shape, input_strides);

    if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
      const float gatef = Caster<kDev>::template Cast<float>(input[gate_idx]);
      const float upf = Caster<kDev>::template Cast<float>(input[up_idx]);
      const float inner =
          0.7978845608028654f * (gatef + 0.044715f * gatef * gatef * gatef);
      const float gelu = 0.5f * gatef * (1.0f + tanhf(inner));
      // Match the former Gelu(Mul) composition: round activation to T first.
      const T gelu_stored = Caster<kDev>::template Cast<T>(gelu);
      out[out_idx] = Caster<kDev>::template Cast<T>(__fmul_rn(
          Caster<kDev>::template Cast<float>(gelu_stored), upf));
    } else if constexpr (std::is_same_v<T, float>) {
      const float gate = input[gate_idx];
      const float up = input[up_idx];
      const float gelu = detail::GeluTanh<float>(gate);
      out[out_idx] = __fmul_rn(gelu, up);
    } else {
      const T gelu = detail::GeluTanh<T>(input[gate_idx]);
      out[out_idx] = gelu * input[up_idx];
    }
  }
}

}  // namespace infini::ops

#endif
