#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out),
        input_cache_(input),
        weight_cache_(weight),
        out_cache_(out) {
    const auto shape = input.shape();
    normalized_shape_values_.push_back(static_cast<int64_t>(shape.back()));
    normalized_shape_ =
        aclCreateIntArray(normalized_shape_values_.data(), 1);
    if (bias.has_value()) {
      bias_cache_.emplace(*bias);
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    input_cache_.release();
    weight_cache_.release();
    if (bias_cache_) bias_cache_->release();
    out_cache_.release();
    if (normalized_shape_) aclDestroyIntArray(normalized_shape_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = input_cache_.get(const_cast<void*>(input.data()));
    auto t_weight = weight_cache_.get(const_cast<void*>(weight.data()));
    aclTensor* t_bias = nullptr;
    if (bias.has_value() && bias_cache_) {
      t_bias = bias_cache_->get(const_cast<void*>(bias->data()));
    }
    auto t_out = out_cache_.get(out.data());

    if (!executor_) {
      ascend::CheckAcl(
          aclnnLayerNormGetWorkspaceSize(
              t_in, normalized_shape_, t_weight, t_bias, static_cast<double>(eps),
              t_out, nullptr, nullptr, &ws_size_, &executor_),
          "LayerNorm workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "LayerNorm repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, t_in,
                                             const_cast<void*>(input.data())),
                       "LayerNorm input address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 1, t_weight,
                                             const_cast<void*>(weight.data())),
                       "LayerNorm weight address");
      if (t_bias) {
        ascend::CheckAcl(aclSetInputTensorAddr(executor_, 2, t_bias,
                                               const_cast<void*>(bias->data())),
                         "LayerNorm bias address");
      }
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
          "LayerNorm output address");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    ascend::CheckAcl(aclnnLayerNorm(arena.buf, ws_size_, executor_, stream),
                     "LayerNorm execution");
  }

 private:
  std::vector<int64_t> normalized_shape_values_;
  aclIntArray* normalized_shape_ = nullptr;
  mutable ascend::AclTensorCache input_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable std::optional<ascend::AclTensorCache> bias_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable aclOpExecutor* executor_ = nullptr;
  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif
