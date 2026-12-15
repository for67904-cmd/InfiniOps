#ifndef INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_SCALE_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_SCALE_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm_scale/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNormScale, Device::Type::kNvidia>
    : public CudaFusedAddRmsNormScale<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaFusedAddRmsNormScale<
      Runtime<Device::Type::kNvidia>>::CudaFusedAddRmsNormScale;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
