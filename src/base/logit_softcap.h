#ifndef INFINI_OPS_BASE_LOGIT_SOFTCAP_H_
#define INFINI_OPS_BASE_LOGIT_SOFTCAP_H_

#include <cassert>
#include <cmath>
#include <limits>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Apply the Gemma logit cap to a contiguous BF16 buffer in place.
/// Keep the BF16 rounding after division, tanh, and multiplication.
class LogitSoftcap : public Operator<LogitSoftcap> {
 public:
  static bool supports(const Tensor input, float cap, Tensor out) {
    if (!(std::isfinite(cap) && cap > 0) || input.numel() == 0 ||
        input.numel() > std::numeric_limits<int>::max() ||
        input.device() != out.device() ||
        input.dtype() != DataType::kBFloat16 || input.dtype() != out.dtype() ||
        input.shape() != out.shape() || input.strides() != out.strides() ||
        input.data() != out.data())
      return false;
    size_t stride = 1;
    for (size_t i = input.ndim(); i > 0; --i) {
      if (input.size(i - 1) > 1 &&
          input.stride(i - 1) != static_cast<int64_t>(stride))
        return false;
      stride *= input.size(i - 1);
    }
    return true;
  }

  LogitSoftcap(const Tensor input, float cap, Tensor out) {
    assert(supports(input, cap, out) && "Invalid LogitSoftcap operands");
  }

  virtual void operator()(const Tensor input, float cap, Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
