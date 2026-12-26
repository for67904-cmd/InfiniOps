#ifndef INFINI_OPS_MARS_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_qkv_norm_rope_cache/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedQkvNormRopeCache, Device::Type::kMars>
    : public CudaFusedQkvNormRopeCache<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedQkvNormRopeCache<
      Runtime<Device::Type::kMars>>::CudaFusedQkvNormRopeCache;

  bool capture_safe() const override { return writes_full_outputs_; }
};

}  // namespace infini::ops

#endif
