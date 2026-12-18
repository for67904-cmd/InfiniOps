// Mars diagnostic. Each comparison uses identical inputs on both paths.
#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/device_guard.h>

#include <cstring>
#include <iostream>
#include <random>

#include "base/softmax.h"
#include "native/cuda/mars/ops/flash_attn_with_kvcache/static_decode.h"
#include "native/cuda/mars/ops/gemm/hcblas.h"
#include "native/cuda/mars/ops/softmax/kernel.h"
namespace rt = infini::rt::runtime;
namespace ops = infini::ops;
using ops::DataType;
using ops::Device;
using ops::Gemm;
using ops::Handle;
using ops::Runtime;
using ops::Softmax;
using ops::TypeMapType;
namespace sd = infini::ops::static_decode;
#define OK(x) \
  if ((x) != rt::kSuccess) throw std::runtime_error(#x)
constexpr auto dev = Device::Type::kMars;
using T = TypeMapType<dev, DataType::kBFloat16>;
float value(uint16_t u) {
  uint32_t bits = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
int main() {
  infini::rt::DeviceGuard guard{dev, 0};
  Device device{dev, 0};
  rt::Stream stream = nullptr;
  OK(rt::StreamCreate(&stream));
  Handle handle;
  handle.set_stream(stream);
  auto st = static_cast<Runtime<dev>::Stream>(stream);
  constexpr int heads = 8, kv = 2, capacity = 2048, group = heads / kv;
  constexpr auto bf = DataType::kBFloat16;
  std::mt19937 rng(42);
  size_t count =
      2 * kv * capacity * 512 + 2 * heads * 512 + 3 * heads * capacity;
  void *buf, *length;
  OK(rt::Malloc(&buf, count * 2));
  OK(rt::Malloc(&length, 4));
  auto len = static_cast<int32_t*>(length);
  std::vector<uint16_t> data(count);
  for (auto& u : data) u = (rng() % 2 ? 0x8000 : 0) + 0x3d00 + rng() % 512;
  for (int dim : {256, 512}) {
    size_t d = dim;
    T *k = static_cast<T*>(buf), *v = k + kv * capacity * d,
      *q = v + kv * capacity * d, *a = q + heads * d, *b = a + heads * capacity,
      *y = b + heads * capacity;
    OK(rt::Memcpy(buf, data.data(), count * 2, rt::kMemcpyHostToDevice));
    for (int total : {16, 17, 506, 512, 513, 1025}) {
      int n = std::min(total, dim == 256 ? 512 : capacity);
      size_t start = (total - n) * d;
      OK(rt::Memcpy(length, &total, 4, rt::kMemcpyHostToDevice));
      sd::Layout layout{heads, group, dim, capacity, n};
      ops::Tensor Q(q, {kv, group, d}, bf, device),
          K(k + start, {kv, d, size_t(n)}, bf, device,
            {long(capacity * d), 1, long(d)}),
          V(v + start, {kv, size_t(n), d}, bf, device,
            {long(capacity * d), long(d), 1});
      ops::Tensor A(a, {kv, group, size_t(n)}, bf, device),
          S(a, {heads, 1, size_t(n)}, bf, device),
          Y(y, {kv, group, d}, bf, device);
      T* pad = y + heads * d;
      ops::Tensor PK(k, {kv, d, capacity}, bf, device,
                     {long(capacity * d), 1, long(d)}),
          PV(v, {kv, capacity, d}, bf, device),
          PA(pad, {kv, group, capacity}, bf, device),
          PY(b, {kv, group, d}, bf, device);
      auto run = [&](auto tag, auto... args) {
        using Op = std::remove_pointer_t<decltype(tag)>;
        auto op = Op::Make(Op::DefaultConfig(dev), args...);
        void* workspace = nullptr;
        auto bytes = op->workspace_size_in_bytes();
        if (bytes) {
          OK(rt::Malloc(&workspace, bytes));
        }
        handle.set_workspace(workspace);
        handle.set_workspace_size_in_bytes(bytes);
        (*op)(handle, args...);
        OK(rt::StreamSynchronize(stream));
        if (bytes) {
          OK(rt::Free(workspace));
        }
      };
      auto gemm = [&](ops::Tensor lhs, ops::Tensor rhs, ops::Tensor out) {
        run((Gemm*)nullptr, lhs, rhs, std::optional<ops::Tensor>{},
            std::optional<float>{1}, std::optional<float>{0},
            std::optional<int>{}, std::optional<int>{}, out);
      };
      auto compare = [&](const char* name, T* ref, size_t size) {
        OK(rt::StreamSynchronize(stream));
        std::vector<uint16_t> l(size), r(size);
        OK(rt::Memcpy(l.data(), ref, size * 2, rt::kMemcpyDeviceToHost));
        OK(rt::Memcpy(r.data(), b, size * 2, rt::kMemcpyDeviceToHost));
        size_t diff = 0;
        float maxerr = 0;
        for (size_t i = 0; i < size; i++) {
          diff += l[i] != r[i];
          float e = std::abs(value(l[i]) - value(r[i]));
          if (!std::isfinite(e)) throw std::runtime_error("nonfinite");
          maxerr = std::max(maxerr, e);
        }
        std::cout << dim << " " << total << " " << name << " " << diff << "/"
                  << size << " max_abs=" << maxerr << std::endl;
      };
      gemm(Q, K, A);
      sd::Scores<dev, T><<<dim3(n, heads), 128, 0, st>>>(layout, len, q, k, b);
      compare("QK", a, heads * n);
      gemm(Q, PK, PA);
      for (int h = 0; h < heads; h++) {
        OK(rt::Memcpy(b + h * n, pad + h * capacity + total - n, n * 2,
                      rt::kMemcpyDeviceToDevice));
      }
      compare("fixed_QK", a, heads * n);
      OK(rt::Memcpy(b, a, 2 * heads * n, rt::kMemcpyDeviceToDevice));
      run((Softmax*)nullptr, S, int64_t{-1}, std::optional<DataType>{}, S);
      sd::Normalize<dev, T><<<heads, 1024, 0, st>>>(layout, len, b);
      compare("Softmax", a, heads * n);
      gemm(A, V, Y);
      sd::Values<dev, T>
          <<<dim3(d / 64, heads), 64, 0, st>>>(layout, len, a, v, b);
      compare("AV", y, heads * d);
      OK(rt::Memset(pad, 0, heads * capacity * 2));
      for (int h = 0; h < heads; h++) {
        OK(rt::Memcpy(pad + h * capacity + total - n, a + h * n, n * 2,
                      rt::kMemcpyDeviceToDevice));
      }
      gemm(PA, PV, PY);
      compare("fixed_AV", y, heads * d);
    }
  }
  OK(rt::Free(buf));
  OK(rt::Free(length));
  OK(rt::StreamDestroy(stream));
}
