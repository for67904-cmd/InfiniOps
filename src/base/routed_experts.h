#pragma once

#include <cassert>
#include <string>

#include "operator.h"

namespace infini::ops {

// Mirrors the input contract of vLLM fused_experts for an unsharded expert
// bank. Routing IDs must be in [0, num_experts).
class RoutedExperts : public Operator<RoutedExperts> {
 public:
  RoutedExperts(const Tensor hidden, const Tensor gate_up, const Tensor down,
                const Tensor scores, const Tensor ids,
                const std::string activation, Tensor out)
      : tokens_(hidden.size(0)),
        experts_(gate_up.size(0)),
        top_k_(ids.size(1)),
        hidden_(hidden.size(1)),
        intermediate_(down.size(2)) {
    assert(hidden.ndim() == 2 && gate_up.ndim() == 3 && down.ndim() == 3);
    assert(scores.ndim() == 2 && ids.ndim() == 2);
    assert(ids.shape() == scores.shape() && ids.size(0) == tokens_);
    assert(tokens_ > 0 && experts_ > 0 && top_k_ > 0 && top_k_ <= experts_);
    assert(gate_up.size(1) == 2 * intermediate_ && gate_up.size(2) == hidden_);
    assert(down.size(0) == experts_ && down.size(1) == hidden_);
    assert(hidden.shape() == out.shape() && hidden.dtype() == out.dtype());
    assert(hidden.dtype() == gate_up.dtype() && hidden.dtype() == down.dtype());
    assert(scores.dtype() == DataType::kFloat32 &&
           ids.dtype() == DataType::kInt32);
    assert(activation == "gelu_tanh");
    assert(hidden.device() == gate_up.device() &&
           hidden.device() == down.device());
    assert(hidden.device() == scores.device() &&
           hidden.device() == ids.device());
    assert(hidden.device() == out.device());
    assert(hidden.IsContiguous() && gate_up.IsContiguous() &&
           down.IsContiguous());
    assert(ids.IsContiguous() && scores.IsContiguous() && out.IsContiguous());
  }

  virtual void operator()(const Tensor hidden, const Tensor gate_up,
                          const Tensor down, const Tensor scores,
                          const Tensor ids, const std::string activation,
                          Tensor out) const = 0;

 protected:
  Tensor::Size tokens_;
  Tensor::Size experts_;
  Tensor::Size top_k_;
  Tensor::Size hidden_;
  Tensor::Size intermediate_;
};

}  // namespace infini::ops
