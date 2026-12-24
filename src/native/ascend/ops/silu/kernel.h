#ifndef INFINI_OPS_ASCEND_SILU_KERNEL_H_
#define INFINI_OPS_ASCEND_SILU_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_silu.h"
#include "base/silu.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Silu, Device::Type::kAscend> : public Silu {
 public:
  Operator(const Tensor input, Tensor out)
      : Silu(input, out), in_cache_(input), out_cache_(out) {}

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());

    if (!executor_) {
      ascend::CheckAcl(aclnnSiluGetWorkspaceSize(t_in, t_out, &ws_size_,
                                                 &executor_),
                       "Silu workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "Silu repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, t_in,
                                             const_cast<void*>(input.data())),
                       "Silu input address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
                       "Silu output address");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    ascend::CheckAcl(aclnnSilu(arena.buf, ws_size_, executor_, stream),
                     "Silu execution");
  }

 private:
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable aclOpExecutor* executor_ = nullptr;
  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif
