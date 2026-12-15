#ifndef INFINI_OPS_NVIDIA_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_qkv_norm_rope_cache/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedQkvNormRopeCache, Device::Type::kNvidia>
    : public CudaFusedQkvNormRopeCache<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaFusedQkvNormRopeCache<
      Runtime<Device::Type::kNvidia>>::CudaFusedQkvNormRopeCache;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
