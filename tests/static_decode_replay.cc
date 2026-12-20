#include <base/flash_attn_with_kvcache.h>
#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/device_guard.h>

#include <iostream>
#include <string>
#include <vector>
namespace rt = infini::rt::runtime;
using namespace infini::ops;
#define OK(expr) \
  if ((expr) != rt::kSuccess) throw std::runtime_error(#expr)
int main(int argc, char** argv) {
  if (argc > 2) return 1;
  const int64_t splits = argc == 2 ? std::stoi(argv[1]) : 0;
#if defined(WITH_METAX)
  auto type = Device::Type::kMetax;
#else
  auto type = Device::Type::kMars;
#endif
  infini::rt::DeviceGuard guard{type, 0};
  Device dev{type, 0};
  rt::Stream stream = nullptr;
  OK(rt::StreamCreate(&stream));
  Handle handle;
  handle.set_stream(stream);
  for (size_t d : {256, 512})
    for (int left : {-1, 511, 1023}) {
      using U = uint16_t;
      size_t n = 1280, a = 4 * d, b = 2 * n * d;
      void *x, *p, *t, *work;
      OK(rt::Malloc(&x, 4 * a));
      OK(rt::Malloc(&p, 4 * b));
      OK(rt::Malloc(&t, 4));
      Tensor q(x, {1, 1, 4, d}, DataType::kBFloat16, dev),
          out((U*)x + a, {1, 1, 4, d}, DataType::kBFloat16, dev);
      Tensor::Strides stride{long(b), long(d), long(n * d), 1};
      Tensor kc(p, {1, n, 2, d}, DataType::kBFloat16, dev, stride),
          vc((U*)p + b, {1, n, 2, d}, DataType::kBFloat16, dev, stride);
      std::optional<Tensor> len = Tensor(t, {1}, DataType::kInt32, dev), none;
      Config cfg;
      cfg.set_implementation_index(1);
      std::vector<int64_t> window{left, -1};
#define ARGS                                                                   \
  q, kc, vc, none, none, none, none, len, none, none, none, none,              \
      std::optional<double>{1.0}, true, window, 0.0, true, splits, false, out, \
      none
      auto op = FlashAttnWithKvcache::Make(cfg, ARGS);
      if (!op->capture_safe()) return 2;
      auto bytes = op->workspace_size_in_bytes();
      OK(rt::Malloc(&work, bytes));
      handle.set_workspace(work);
      handle.set_workspace_size_in_bytes(bytes);
      auto launch = [&] { (*op)(handle, ARGS); };
#undef ARGS
      // Scores of 32, 20 and 14 select the earliest visible marked row.
      std::vector<U> query(a), kv(2 * b), dst(a);
      for (int h = 0; h < 4; h++) query[h * d + h % 2] = 0x3f80;
      for (int h = 0; h < 2; h++)
        for (int i = 0; i < 1280; i++) {
          for (int r = 0; r < 2; r++) {
            int pos = i - r;
            kv[(h * n + i) * d + r] = pos == 0      ? 0x4200
                                      : pos == 512  ? 0x41a0
                                      : pos == 1024 ? 0x4160
                                                    : 0;
          }
          for (size_t j = 0; j < d; j++)
            kv[b + (h * n + i) * d + j] =
                0x3f00 + h * 1000 + (i % 7) * 64 + (j % 32);
        }
      OK(rt::Memcpy(x, query.data(), 2 * a, rt::kMemcpyHostToDevice));
      OK(rt::Memcpy(p, kv.data(), 4 * b, rt::kMemcpyHostToDevice));
      int first = 1;
      OK(rt::Memcpy(t, &first, 4, rt::kMemcpyHostToDevice));
      launch();
      OK(rt::StreamSynchronize(stream));

      rt::Graph g = nullptr;
      rt::GraphExec exec = nullptr;
      OK(rt::StreamBeginCapture(
          stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed));
      launch();
      OK(rt::StreamEndCapture(stream, &g));
      OK(rt::GraphInstantiate(&exec, g));

      for (int total : {1, 2, 511, 512, 513, 514, 1023, 1024, 1025, 1026, 1279,
                        1280, 1, 2}) {
        OK(rt::Memcpy(t, &total, 4, rt::kMemcpyHostToDevice));
        OK(rt::GraphLaunch(exec, stream));
        OK(rt::StreamSynchronize(stream));
        OK(rt::Memcpy(dst.data(), out.data(), 2 * a, rt::kMemcpyDeviceToHost));
        for (int h = 0; h < 4; h++) {
          int pos = total == 1 ? 0 : h % 2;
          while (left >= 0 && pos < total - left - 1) pos += 512;
          for (size_t j = 0; j < d; j++)
            if (dst[h * d + j] != kv[b + ((h / 2) * n + pos) * d + j]) {
              std::cerr << d << " " << left << " " << total << " " << h << " "
                        << j << " " << dst[h * d + j] << " vs "
                        << kv[b + ((h / 2) * n + pos) * d + j] << std::endl;
              return 3;
            }
        }
      }
      OK(rt::GraphExecDestroy(exec));
      OK(rt::GraphDestroy(g));
      OK(rt::Free(work));
      OK(rt::Free(x));
      OK(rt::Free(p));
      OK(rt::Free(t));
      std::cout << d << " left=" << left << " passed" << std::endl;
    }
  OK(rt::StreamDestroy(stream));
}