#ifndef INFINI_OPS_MARS_FUSED_DECODE_ATTENTION_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_DECODE_ATTENTION_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_decode_attention/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedDecodeAttention, Device::Type::kMars>
    : public CudaFusedDecodeAttention<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedDecodeAttention<
      Runtime<Device::Type::kMars>>::CudaFusedDecodeAttention;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
