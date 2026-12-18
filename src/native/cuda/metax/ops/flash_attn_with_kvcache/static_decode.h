#pragma once
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/flash_attn_with_kvcache/static_decode.cuh"

namespace infini::ops {
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMetax, 1>
    : public static_decode::Decode<Runtime<Device::Type::kMetax>> {
 public:
  using static_decode::Decode<Runtime<Device::Type::kMetax>>::Decode;
};
}  // namespace infini::ops
