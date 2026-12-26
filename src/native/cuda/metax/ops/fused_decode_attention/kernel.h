#ifndef INFINI_OPS_METAX_FUSED_DECODE_ATTENTION_KERNEL_H_
#define INFINI_OPS_METAX_FUSED_DECODE_ATTENTION_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/fused_decode_attention/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedDecodeAttention, Device::Type::kMetax>
    : public CudaFusedDecodeAttention<Runtime<Device::Type::kMetax>> {
 public:
  using CudaFusedDecodeAttention<
      Runtime<Device::Type::kMetax>>::CudaFusedDecodeAttention;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
