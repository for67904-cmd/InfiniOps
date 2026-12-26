#ifndef INFINI_OPS_MARS_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_rms_norm_add_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRmsNormAddRmsNorm, Device::Type::kMars>
    : public CudaFusedRmsNormAddRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedRmsNormAddRmsNorm<
      Runtime<Device::Type::kMars>>::CudaFusedRmsNormAddRmsNorm;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
