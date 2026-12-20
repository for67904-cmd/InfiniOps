#ifndef INFINI_OPS_MARS_ROTARY_EMBEDDING_EAGER_H_
#define INFINI_OPS_MARS_ROTARY_EMBEDDING_EAGER_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kMars, 1>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kMars>, true> {
 public:
  using CudaRotaryEmbedding<Runtime<Device::Type::kMars>,
                            true>::CudaRotaryEmbedding;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_ROTARY_EMBEDDING_EAGER_H_
