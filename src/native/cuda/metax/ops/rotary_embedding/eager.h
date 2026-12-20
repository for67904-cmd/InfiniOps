#ifndef INFINI_OPS_METAX_ROTARY_EMBEDDING_EAGER_H_
#define INFINI_OPS_METAX_ROTARY_EMBEDDING_EAGER_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kMetax, 1>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kMetax>, true> {
 public:
  using CudaRotaryEmbedding<Runtime<Device::Type::kMetax>,
                            true>::CudaRotaryEmbedding;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_ROTARY_EMBEDDING_EAGER_H_
