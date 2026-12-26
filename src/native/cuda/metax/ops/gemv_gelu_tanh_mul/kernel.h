#ifndef INFINI_OPS_METAX_GEMV_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_METAX_GEMV_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gemv_gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GemvGeluTanhMul, Device::Type::kMetax>
    : public fusion_support::ExplicitProjection<
          CudaGemvGeluTanhMul<Runtime<Device::Type::kMetax>>> {
 public:
  using ExplicitProjection::ExplicitProjection;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
