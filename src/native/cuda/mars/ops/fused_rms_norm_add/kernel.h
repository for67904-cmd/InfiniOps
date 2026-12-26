#ifndef INFINI_OPS_MARS_FUSED_RMS_NORM_ADD_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_RMS_NORM_ADD_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_rms_norm_add/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRmsNormAdd, Device::Type::kMars>
    : public CudaFusedRmsNormAdd<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedRmsNormAdd<Runtime<Device::Type::kMars>>::CudaFusedRmsNormAdd;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
