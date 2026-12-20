#pragma once

#if defined(WITH_METAX) && defined(INFINIOPS_METAX_MC_FLASH)
#include "native/cuda/ops/flash_attn_with_kvcache/static_decode.hpp"

namespace infini::ops {
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMetax, 1>
    : public StaticFlashDecode {
 public:
  using StaticFlashDecode::StaticFlashDecode;
};
}  // namespace infini::ops
#endif
