#ifndef INFINI_OPS_NVIDIA_FUSED_ROUTER_EXPERT_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_ROUTER_EXPERT_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_router_expert_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRouterExpertNorm, Device::Type::kNvidia>
    : public CudaFusedRouterExpertNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaFusedRouterExpertNorm<
      Runtime<Device::Type::kNvidia>>::CudaFusedRouterExpertNorm;

  bool capture_safe() const override { return false; }
};

}  // namespace infini::ops

#endif
