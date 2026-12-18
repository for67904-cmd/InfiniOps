#ifndef INFINI_OPS_NVIDIA_FUSED_DECODE_ATTENTION_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_DECODE_ATTENTION_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_decode_attention/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedDecodeAttention, Device::Type::kNvidia>
    : public CudaFusedDecodeAttention<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaFusedDecodeAttention<
      Runtime<Device::Type::kNvidia>>::CudaFusedDecodeAttention;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
