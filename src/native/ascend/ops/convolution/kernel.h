#ifndef INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_

#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_convolution.h"
#include "base/convolution.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kAscend> : public Convolution {
 public:
  Operator(const Tensor input, const Tensor weight,
           std::optional<Tensor> bias, const std::vector<int64_t> stride,
           const std::vector<int64_t> padding,
           const std::vector<int64_t> dilation, const bool transposed,
           const std::vector<int64_t> output_padding, const int64_t groups,
           Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out),
        input_cache_(input),
        weight_cache_(weight),
        out_cache_(out) {
    stride_ = aclCreateIntArray(stride.data(), stride.size());
    padding_ = aclCreateIntArray(padding.data(), padding.size());
    dilation_ = aclCreateIntArray(dilation.data(), dilation.size());
    output_padding_ =
        aclCreateIntArray(output_padding.data(), output_padding.size());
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
    if (stride_) aclDestroyIntArray(stride_);
    if (padding_) aclDestroyIntArray(padding_);
    if (dilation_) aclDestroyIntArray(dilation_);
    if (output_padding_) aclDestroyIntArray(output_padding_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias,
                  const std::vector<int64_t> /*stride*/,
                  const std::vector<int64_t> /*padding*/,
                  const std::vector<int64_t> /*dilation*/,
                  const bool /*transposed*/,
                  const std::vector<int64_t> /*output_padding*/,
                  const int64_t groups, Tensor out) const override {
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
          aclnnConvolutionGetWorkspaceSize(
              t_in, t_weight, t_bias, stride_, padding_, dilation_, false,
              output_padding_, groups, t_out, 0, &ws_size_, &executor_),
          "Convolution workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "Convolution repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, t_in,
                                             const_cast<void*>(input.data())),
                       "Convolution input address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 1, t_weight,
                                             const_cast<void*>(weight.data())),
                       "Convolution weight address");
      if (t_bias) {
        ascend::CheckAcl(aclSetInputTensorAddr(executor_, 2, t_bias,
                                               const_cast<void*>(bias->data())),
                         "Convolution bias address");
      }
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
          "Convolution output address");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    ascend::CheckAcl(
        aclnnConvolution(arena.buf, ws_size_, executor_, stream),
        "Convolution execution");
  }

 private:
  aclIntArray* stride_ = nullptr;
  aclIntArray* padding_ = nullptr;
  aclIntArray* dilation_ = nullptr;
  aclIntArray* output_padding_ = nullptr;
  mutable ascend::AclTensorCache input_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable std::optional<ascend::AclTensorCache> bias_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable aclOpExecutor* executor_ = nullptr;
  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif
