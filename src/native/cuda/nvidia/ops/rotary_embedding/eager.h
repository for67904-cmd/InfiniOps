#ifndef INFINI_OPS_NVIDIA_ROTARY_EMBEDDING_EAGER_H_
#define INFINI_OPS_NVIDIA_ROTARY_EMBEDDING_EAGER_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kNvidia, 1>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kNvidia>, true> {
 public:
  using CudaRotaryEmbedding<Runtime<Device::Type::kNvidia>,
                            true>::CudaRotaryEmbedding;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_ROTARY_EMBEDDING_EAGER_H_
