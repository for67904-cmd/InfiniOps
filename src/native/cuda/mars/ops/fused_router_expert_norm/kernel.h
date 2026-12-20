#ifndef INFINI_OPS_MARS_FUSED_ROUTER_EXPERT_NORM_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_ROUTER_EXPERT_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_router_expert_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRouterExpertNorm, Device::Type::kMars>
    : public CudaFusedRouterExpertNorm<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedRouterExpertNorm<
      Runtime<Device::Type::kMars>>::CudaFusedRouterExpertNorm;

  bool capture_safe() const override { return false; }
};

}  // namespace infini::ops

#endif
