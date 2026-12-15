#ifndef INFINI_OPS_NVIDIA_FUSED_RMS_NORM_ADD_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_RMS_NORM_ADD_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_rms_norm_add/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRmsNormAdd, Device::Type::kNvidia>
    : public CudaFusedRmsNormAdd<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaFusedRmsNormAdd<
      Runtime<Device::Type::kNvidia>>::CudaFusedRmsNormAdd;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
