#ifndef INFINI_OPS_NVIDIA_GEMV_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_GEMV_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gemv_gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GemvGeluTanhMul, Device::Type::kNvidia>
    : public CudaGemvGeluTanhMul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGemvGeluTanhMul<
      Runtime<Device::Type::kNvidia>>::CudaGemvGeluTanhMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
