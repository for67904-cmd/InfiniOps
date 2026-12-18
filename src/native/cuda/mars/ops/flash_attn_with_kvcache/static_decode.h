#pragma once
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/flash_attn_with_kvcache/static_decode.cuh"

#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
#include "hc_flash.hpp"
#include "split_policy.hpp"
#endif

namespace infini::ops {
#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
struct MarsFlash {
  static int DefaultSplits(int device, int heads, int kv, int dim, int capacity,
                           int left) {
    char name[256] = {};
    if (hcDeviceGetName(name, sizeof(name), device) != hcSuccess) return 1;
    return mars_flash::SelectSplits(name, heads, kv, dim, capacity, left);
  }
  static constexpr auto Workspace = mars_flash::Workspace;
  static constexpr auto Run = mars_flash::Run;
};
using MarsStaticDecode =
    static_decode::Decode<Runtime<Device::Type::kMars>, MarsFlash>;
#else
using MarsStaticDecode = static_decode::Decode<Runtime<Device::Type::kMars> >;
#endif
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMars, 1>
    : public MarsStaticDecode {
 public:
  using MarsStaticDecode::MarsStaticDecode;
};
}  // namespace infini::ops
