#ifndef INFINI_OPS_MARS_FUSED_ADD_RMS_NORM_SCALE_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_ADD_RMS_NORM_SCALE_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm_scale/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNormScale, Device::Type::kMars>
    : public CudaFusedAddRmsNormScale<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedAddRmsNormScale<
      Runtime<Device::Type::kMars>>::CudaFusedAddRmsNormScale;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
