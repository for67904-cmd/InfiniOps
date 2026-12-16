#ifndef INFINI_OPS_NVIDIA_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_rms_norm_add_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRmsNormAddRmsNorm, Device::Type::kNvidia>
    : public CudaFusedRmsNormAddRmsNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaFusedRmsNormAddRmsNorm<
      Runtime<Device::Type::kNvidia>>::CudaFusedRmsNormAddRmsNorm;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
