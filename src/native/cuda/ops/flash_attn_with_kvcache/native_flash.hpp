#pragma once
#include <flash_attn/flash_attn.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::native_flash {
#if defined(WITH_METAX)
using Stream = mcStream_t;
constexpr auto kBF16 = MCFLASHATTN_DATATYPE_BF16;
constexpr auto kInt32 = MCFLASHATTN_DATATYPE_INT32;
constexpr auto kFP32 = MCFLASHATTN_DATATYPE_FP32;
constexpr auto kSuccess = MCFLASHATTN_STATUS_SUCCESS;
inline bool DeviceName(char* name, int len, int device) {
  return mcDeviceGetName(name, len, device) == mcSuccess;
}
#else
using Stream = hcStream_t;
constexpr auto kBF16 = HCFLASHATTN_DATATYPE_BF16;
constexpr auto kInt32 = HCFLASHATTN_DATATYPE_INT32;
constexpr auto kFP32 = HCFLASHATTN_DATATYPE_FP32;
constexpr auto kSuccess = HCFLASHATTN_STATUS_SUCCESS;
inline bool DeviceName(char* name, int len, int device) {
  return hcDeviceGetName(name, len, device) == hcSuccess;
}
#endif

// All supported head dimensions are multiples of 32. Align each FP32 region.
inline size_t Aligned(size_t n) { return (n + 255) / 256 * 256; }
inline size_t Workspace(int heads, int dim, int splits) {
  size_t base = Aligned(size_t(heads) * sizeof(float));
  if (splits == 1) return base;
  size_t rows = size_t(heads) * splits;
  return base + Aligned(rows * sizeof(float)) + rows * dim * sizeof(float);
}
using Desc = std::unique_ptr<::Tensor, decltype(&release_tensor)>;
inline Desc wrap(Tensor_t p) {
  if (!p) throw std::runtime_error("FlashAttention tensor creation failed");
  return Desc(p, &release_tensor);
}

// Use the physical head stride even when the active prefix is shorter than
// the allocated cache. No transpose or repeated GQA heads are needed.
inline void Prefill(const void* q, const void* k, const void* v, void* out,
                    void* workspace, int n, int heads, int kv, int dim,
                    int head_stride, int left, void* stream) {
  auto cache = [&](const void* p) {
    return wrap(make_tensor4d(const_cast<void*>(p), kBF16, 1, n, kv, dim,
                              kv * head_stride, dim, head_stride, 1));
  };
  auto query = wrap(
      make_contiguous_tensor4d(const_cast<void*>(q), kBF16, 1, n, heads, dim));
  auto key = cache(k), value = cache(v);
  auto result = wrap(make_contiguous_tensor4d(out, kBF16, 1, n, heads, dim));
  auto lse = wrap(make_contiguous_tensor3d(workspace, kFP32, 1, heads, n));
  auto status = mha_fwd(1, n, heads, n, kv, dim, query.get(), key.get(),
                        value.get(), result.get(), nullptr, nullptr, lse.get(),
                        nullptr, nullptr, 0.f, 1.f, true, left, -1,
                        static_cast<Stream>(stream));
  if (status != kSuccess)
    throw std::runtime_error("FlashAttention prefill failed: " +
                             std::to_string(int(status)));
}

inline void Run(const void* q, const void* k, const void* v,
                const void* lengths, void* out, void* workspace, int heads,
                int kv, int dim, int capacity, int left, void* stream,
                int splits) {
  constexpr auto bf = kBF16;
  auto cache = [&](const void* p) {
    return wrap(make_tensor4d(const_cast<void*>(p), bf, 1, capacity, kv, dim,
                              capacity * kv * dim, dim, capacity * dim, 1));
  };
  auto query = wrap(
      make_contiguous_tensor4d(const_cast<void*>(q), bf, 1, 1, heads, dim));
  auto key = cache(k), value = cache(v);
  auto end =
      wrap(make_contiguous_tensor1d(const_cast<void*>(lengths), kInt32, 1));
  auto lse = wrap(make_contiguous_tensor3d(workspace, kFP32, 1, heads, 1));
  auto result = wrap(make_contiguous_tensor4d(out, bf, 1, 1, heads, dim));
  Desc partial_lse(nullptr, &release_tensor),
      partial_out(nullptr, &release_tensor);
  if (splits > 1) {
    auto base = static_cast<unsigned char*>(workspace) +
                Aligned(size_t(heads) * sizeof(float));
    partial_lse =
        wrap(make_contiguous_tensor4d(base, kFP32, splits, 1, heads, 1));
    partial_out = wrap(make_contiguous_tensor5d(
        base + Aligned(size_t(heads) * splits * sizeof(float)), kFP32, splits,
        1, heads, 1, dim));
  }
  auto status = mha_fwd_kvcache(
      query.get(), key.get(), value.get(), nullptr, nullptr, end.get(), nullptr,
      nullptr, nullptr, nullptr, nullptr, lse.get(), result.get(), 1.f, true,
      left, -1, true, static_cast<Stream>(stream), splits, partial_lse.get(),
      partial_out.get());
  if (status != kSuccess)
    throw std::runtime_error("FlashAttention failed: " +
                             std::to_string(int(status)));
}
}  // namespace infini::ops::native_flash
