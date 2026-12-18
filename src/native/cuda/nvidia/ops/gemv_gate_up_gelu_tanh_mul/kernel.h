#ifndef INFINI_OPS_NVIDIA_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gemv_gate_up_gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GemvGateUpGeluTanhMul, Device::Type::kNvidia>
    : public CudaGemvGateUpGeluTanhMul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGemvGateUpGeluTanhMul<
      Runtime<Device::Type::kNvidia>>::CudaGemvGateUpGeluTanhMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
