#ifndef INFINI_OPS_METAX_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_
#define INFINI_OPS_METAX_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/fused_qkv_norm_rope_cache/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedQkvNormRopeCache, Device::Type::kMetax>
    : public CudaFusedQkvNormRopeCache<Runtime<Device::Type::kMetax>> {
 public:
  using CudaFusedQkvNormRopeCache<
      Runtime<Device::Type::kMetax>>::CudaFusedQkvNormRopeCache;

  bool capture_safe() const override { return writes_full_outputs_; }
};

}  // namespace infini::ops

#endif
