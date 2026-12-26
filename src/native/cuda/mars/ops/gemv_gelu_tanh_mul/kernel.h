#ifndef INFINI_OPS_MARS_GEMV_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_MARS_GEMV_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gemv_gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GemvGeluTanhMul, Device::Type::kMars>
    : public fusion_support::ExplicitProjection<
          CudaGemvGeluTanhMul<Runtime<Device::Type::kMars>>> {
 public:
  using ExplicitProjection::ExplicitProjection;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
