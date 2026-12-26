#ifndef INFINI_OPS_MARS_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_MARS_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gemv_gate_up_gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GemvGateUpGeluTanhMul, Device::Type::kMars>
    : public fusion_support::ExplicitProjection<
          CudaGemvGateUpGeluTanhMul<Runtime<Device::Type::kMars>>> {
 public:
  using ExplicitProjection::ExplicitProjection;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
