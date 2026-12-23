#pragma once

#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
#include "native/cuda/ops/flash_attn_with_kvcache/static_decode.hpp"

namespace infini::ops {
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMars, 2>
    : public StaticFlashPrefill {
 public:
  using StaticFlashPrefill::StaticFlashPrefill;
};
}  // namespace infini::ops
#endif
