#ifndef INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_CUH_

#include "native/cuda/ops/gelu_tanh_mul/kernel.cuh"

namespace infini::ops::gelu_mul_detail {

struct Packed {
  size_t hidden;

  __device__ Offsets operator()(size_t index) const {
    // The up pointer already starts at the second half of row zero.
    const auto pos = static_cast<ptrdiff_t>(index + (index / hidden) * hidden);
    return {pos, pos, static_cast<ptrdiff_t>(index)};
  }
};

}  // namespace infini::ops::gelu_mul_detail

#endif
