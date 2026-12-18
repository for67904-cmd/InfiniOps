#pragma once
#include <flash_attn/flash_attn.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::mars_flash {
// All supported head dimensions are multiples of 32. Align each FP32 region.
inline size_t Aligned(size_t n) { return (n + 255) / 256 * 256; }
inline size_t Workspace(int heads, int dim, int splits) {
  size_t base = Aligned(size_t(heads) * sizeof(float));
  if (splits == 1) return base;
  size_t rows = size_t(heads) * splits;
  return base + Aligned(rows * sizeof(float)) + rows * dim * sizeof(float);
}
inline void Run(const void* q, const void* k, const void* v,
                const void* lengths, void* out, void* workspace, int heads,
                int kv, int dim, int capacity, int left, void* stream,
                int splits) {
  using Desc = std::unique_ptr<::Tensor, decltype(&release_tensor)>;
  auto wrap = [](Tensor_t p) {
    if (!p) throw std::runtime_error("hcFlashAttn tensor creation failed");
    return Desc(p, &release_tensor);
  };
  constexpr auto bf = HCFLASHATTN_DATATYPE_BF16;
  auto cache = [&](const void* p) {
    return wrap(make_tensor4d(const_cast<void*>(p), bf, 1, capacity, kv, dim,
                              capacity * kv * dim, dim, capacity * dim, 1));
  };
  auto query = wrap(
      make_contiguous_tensor4d(const_cast<void*>(q), bf, 1, 1, heads, dim));
  auto key = cache(k), value = cache(v);
  auto end = wrap(make_contiguous_tensor1d(const_cast<void*>(lengths),
                                           HCFLASHATTN_DATATYPE_INT32, 1));
  auto lse = wrap(make_contiguous_tensor3d(workspace, HCFLASHATTN_DATATYPE_FP32,
                                           1, heads, 1));
  auto result = wrap(make_contiguous_tensor4d(out, bf, 1, 1, heads, dim));
  Desc partial_lse(nullptr, &release_tensor),
      partial_out(nullptr, &release_tensor);
  if (splits > 1) {
    auto base = static_cast<unsigned char*>(workspace) +
                Aligned(size_t(heads) * sizeof(float));
    partial_lse = wrap(make_contiguous_tensor4d(base, HCFLASHATTN_DATATYPE_FP32,
                                                splits, 1, heads, 1));
    partial_out = wrap(make_contiguous_tensor5d(
        base + Aligned(size_t(heads) * splits * sizeof(float)),
        HCFLASHATTN_DATATYPE_FP32, splits, 1, heads, 1, dim));
  }
  auto status = mha_fwd_kvcache(
      query.get(), key.get(), value.get(), nullptr, nullptr, end.get(), nullptr,
      nullptr, nullptr, nullptr, nullptr, lse.get(), result.get(), 1.f, true,
      left, -1, true, static_cast<hcStream_t>(stream), splits,
      partial_lse.get(), partial_out.get());
  if (status != HCFLASHATTN_STATUS_SUCCESS)
    throw std::runtime_error("hcFlashAttn failed: " +
                             std::to_string(int(status)));
}
}  // namespace infini::ops::mars_flash
