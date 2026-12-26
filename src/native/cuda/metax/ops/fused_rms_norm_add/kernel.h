#ifndef INFINI_OPS_METAX_FUSED_RMS_NORM_ADD_KERNEL_H_
#define INFINI_OPS_METAX_FUSED_RMS_NORM_ADD_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/fused_rms_norm_add/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedRmsNormAdd, Device::Type::kMetax>
    : public CudaFusedRmsNormAdd<Runtime<Device::Type::kMetax>> {
 public:
  using CudaFusedRmsNormAdd<Runtime<Device::Type::kMetax>>::CudaFusedRmsNormAdd;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
