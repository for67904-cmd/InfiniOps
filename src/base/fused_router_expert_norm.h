#ifndef INFINI_OPS_BASE_FUSED_ROUTER_EXPERT_NORM_H_
#define INFINI_OPS_BASE_FUSED_ROUTER_EXPERT_NORM_H_

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Two BF16 outputs for the router and expert branches of Gemma 4 share
/// the FP32 inverse RMS of a single input row, denoted by r. The outputs must
/// occupy separate storage. `router` = bf16(bf16(bf16(input * r) * scale) *
/// multiplier) `expert` = bf16(input * weight * r)
class FusedRouterExpertNorm : public Operator<FusedRouterExpertNorm> {
 public:
  static bool supports(const Tensor input, const Tensor scale,
                       const Tensor weight, float epsilon, float multiplier,
                       Tensor router, Tensor expert) {
    if (input.ndim() != 2 || input.dtype() != DataType::kBFloat16 ||
        input.size(0) == 0 || input.size(1) == 0 ||
        input.size(0) > std::numeric_limits<int>::max() ||
        !std::isfinite(epsilon) || epsilon <= 0 || !std::isfinite(multiplier))
      return false;
    auto same = [&](const Tensor x) {
      return x.device() == input.device() && x.dtype() == input.dtype();
    };
    auto matrix = [&](const Tensor x) {
      return same(x) && x.shape() == input.shape() && x.stride(1) == 1 &&
             x.stride(0) >= static_cast<int64_t>(input.size(1));
    };
    auto vector = [&](const Tensor x) {
      return same(x) && x.ndim() == 1 && x.size(0) == input.size(1) &&
             x.stride(0) == 1;
    };
    return matrix(input) && matrix(router) && matrix(expert) && vector(scale) &&
           vector(weight) && router.data() != expert.data() &&
           router.data() != input.data() && expert.data() != input.data() &&
           router.data() != scale.data() && router.data() != weight.data() &&
           expert.data() != scale.data() && expert.data() != weight.data();
  }

  FusedRouterExpertNorm(const Tensor input, const Tensor scale,
                        const Tensor weight, float epsilon, float multiplier,
                        Tensor router, Tensor expert) {
    assert(
        supports(input, scale, weight, epsilon, multiplier, router, expert) &&
        "Invalid `FusedRouterExpertNorm` operands");
  }

  virtual void operator()(const Tensor input, const Tensor scale,
                          const Tensor weight, float epsilon, float multiplier,
                          Tensor router, Tensor expert) const = 0;
};

}  // namespace infini::ops

#endif
