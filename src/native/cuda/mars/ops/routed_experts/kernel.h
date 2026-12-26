#pragma once

#include "base/moe_compute_common.h"
#include "base/routed_experts.h"
#include "native/cuda/mars/ops/routed_experts/kernel.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

template <>
class Operator<RoutedExperts, Device::Type::kMars, 0> : public RoutedExperts {
 public:
  using RoutedExperts::RoutedExperts;

  static bool supports(const Tensor x, const Tensor gu, const Tensor down,
                       const Tensor scores, const Tensor ids,
                       const std::optional<Tensor> expert_map,
                       const std::string activation, Tensor out) {
    if (x.ndim() != 2 || gu.ndim() != 3 || down.ndim() != 3 ||
        ids.ndim() != 2 || ids.shape() != scores.shape() ||
        out.shape() != x.shape() || activation != "gelu_tanh" ||
        x.device().type() != Device::Type::kMars)
      return false;
    if (expert_map &&
        (expert_map->ndim() != 1 || expert_map->size(0) < gu.size(0) ||
         expert_map->size(0) > std::numeric_limits<int>::max() ||
         expert_map->dtype() != DataType::kInt32 ||
         expert_map->device() != x.device() || !expert_map->IsContiguous()))
      return false;
    for (const auto& t : {x, gu, down, scores, ids, out}) {
      if (t.device() != x.device() || !t.IsContiguous()) return false;
      for (const auto size : t.shape())
        if (size == 0 || size > std::numeric_limits<int>::max() / 2)
          return false;
    }
    return x.dtype() == DataType::kBFloat16 && gu.dtype() == x.dtype() &&
           down.dtype() == x.dtype() &&
           (out.dtype() == x.dtype() || out.dtype() == DataType::kFloat32) &&
           scores.dtype() == DataType::kFloat32 &&
           ids.dtype() == DataType::kInt32 && ids.size(0) == x.size(0) &&
           ids.size(1) <= gu.size(0) && gu.size(0) == down.size(0) &&
           gu.size(1) == 2 * down.size(2) && gu.size(2) == x.size(1) &&
           down.size(1) == x.size(1) &&
           x.size(0) <= std::numeric_limits<int>::max() /
                            mars_routed_experts::kTile / ids.size(1);
  }

  size_t workspace_size_in_bytes() const override {
    return mars_routed_experts::Workspace(nullptr, shape()).bytes;
  }

  // Direct dispatch has a fixed batched GEMM launch for each projection.
  // SetPointers reads the live route IDs on the device at each replay.
  // As for GEMM, warm up on the owning thread before stream capture. The
  // recorder reserves the entire workspace for the graph's lifetime.
  bool capture_safe() const override {
    const auto dims = shape();
    return dims.Valid() && dims.Direct();
  }

  void operator()(const Tensor hidden, const Tensor gate_up, const Tensor down,
                  const Tensor scores, const Tensor ids,
                  const std::optional<Tensor> expert_map,
                  const std::string activation, Tensor out) const override {
    moe_detail::Require(supports(hidden, gate_up, down, scores, ids, expert_map,
                                 activation, out));
    moe_detail::Views({out, hidden, gate_up, down, scores, ids}, 1);
    if (expert_map) moe_detail::Views({out, *expert_map}, 1);
    const auto dims = shape();
    moe_detail::Require(hidden.size(0) == tokens_ &&
                        hidden.size(1) == hidden_ &&
                        gate_up.size(0) == experts_ &&
                        down.size(2) == intermediate_ && ids.size(1) == top_k_);
    const auto stream = static_cast<hcStream_t>(stream_);
    const auto required = workspace_size_in_bytes();
    auto* scratch = workspace_;
    const auto handle = Handle().value;
    using Backend = Runtime<Device::Type::kMars>;
    // Direct Python calls have no runtime workspace allocator.
    if (scratch || workspace_size_in_bytes_) {
      moe_detail::Require(scratch && workspace_size_in_bytes_ >= required);
    } else {
      moe_detail::Require(Backend::MallocAsync(&scratch, required, stream) ==
                          hcSuccess);
    }
    const auto result = mars_routed_experts::Forward(
        handle, stream, static_cast<const uint16_t*>(hidden.data()),
        static_cast<const uint16_t*>(gate_up.data()),
        static_cast<const uint16_t*>(down.data()),
        static_cast<const int*>(ids.data()),
        expert_map ? static_cast<const int*>(expert_map->data()) : nullptr,
        expert_map ? static_cast<int>(expert_map->size(0)) : 0,
        static_cast<const float*>(scores.data()), dims.tokens, dims.experts,
        dims.top_k, dims.hidden, dims.intermediate, static_cast<char*>(scratch),
        required, out.dtype() == DataType::kFloat32, out.data());
    if (!workspace_) {
      moe_detail::Require(Backend::FreeAsync(scratch, stream) == hcSuccess);
    }
    moe_detail::Require(result == HCBLAS_STATUS_SUCCESS);
  }

 private:
  struct BlasHandle {
    hcblasHandle_t value{};

    BlasHandle() {
      moe_detail::Require(hcblasCreate(&value) == HCBLAS_STATUS_SUCCESS);
    }

    ~BlasHandle() { hcblasDestroy(value); }
  };

  static BlasHandle& Handle() {
    thread_local BlasHandle handle;
    return handle;
  }

  mars_routed_experts::Shape shape() const {
    return {static_cast<int>(tokens_), static_cast<int>(experts_),
            static_cast<int>(top_k_), static_cast<int>(hidden_),
            static_cast<int>(intermediate_)};
  }
};

}  // namespace infini::ops
