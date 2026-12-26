#ifndef INFINI_OPS_METAX_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_METAX_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gemv_gate_up_gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GemvGateUpGeluTanhMul, Device::Type::kMetax>
    : public fusion_support::ExplicitProjection<
          CudaGemvGateUpGeluTanhMul<Runtime<Device::Type::kMetax>>> {
 public:
  using ExplicitProjection::ExplicitProjection;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
