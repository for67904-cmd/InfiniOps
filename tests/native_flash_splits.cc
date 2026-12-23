// Build with g++ -std=c++17 -O2 -Isrc -I/opt/hpcc/include -L/opt/hpcc/lib
// tests/native_flash_splits.cc -lhcFlashAttn -lhcruntime
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "native/cuda/ops/flash_attn_with_kvcache/native_flash.hpp"
using namespace infini::ops::native_flash;
// Both SDKs expose the same stream, graph and event API with distinct prefixes.
#if defined(WITH_METAX)
#define RT(name) mc##name
#else
#define RT(name) hc##name
#endif
#define OK(x) \
  if ((x) != RT(Success)) throw std::runtime_error(#x)
float decode(uint16_t x) {
  uint32_t u = uint32_t(x) << 16;
  float y;
  std::memcpy(&y, &u, 4);
  return y;
}
int measure(int d, int s, const std::string& model) {
  if ((d != 256 && d != 512) || s < 1 || s > 32) return 1;
  const bool big = model == "31B" || model == "31B-TP2";
  const int tp = model == "31B-TP2" ? 2 : 1;
  const int h = big ? 32 / tp : 8, n = big ? 2048 : 4096;
  const int kv = big ? (d == 256 ? 16 : 4) / tp : (model == "E4B" ? 2 : 1);
  const int window = big ? 1024 : 512;
  int a = h * d, b = kv * n * d;
  size_t bytes = Workspace(h, d, s);
  void *p, *work, *length;
  OK(RT(Malloc)(&p, 2 * (2 * a + 2 * b)));
  OK(RT(Malloc)(&work, bytes + 4096));
  OK(RT(Malloc)(&length, 4));
  OK(RT(Memset)(work, 0, bytes + 4096));
  uint16_t *q = static_cast<uint16_t*>(p), *k = q + a, *v = k + b, *out = v + b;
  std::vector<uint16_t> data(a + 2 * b), ref(a), got(a);
  std::mt19937 rng(42);
  for (int i = 0; i < a + 2 * b; ++i)
    data[i] =
        (rng() % 2 ? 0x8000 : 0) + (i < a + b ? 0x3c00 : 0x3e00) + rng() % 384;
  OK(RT(Memcpy)(q, data.data(), 2 * data.size(), RT(MemcpyHostToDevice)));
  RT(Stream_t) stream;
  OK(RT(StreamCreate)(&stream));
  auto call = [&](int splits) {
    Run(q, k, v, length, out, work, h, kv, d, n, d == 256 ? window - 1 : -1,
        stream, splits);
  };
  int initial = 17;
  OK(RT(Memcpy)(length, &initial, 4, RT(MemcpyHostToDevice)));
  call(s);
  OK(RT(StreamSynchronize)(stream));
  RT(Graph_t) graph;
  RT(GraphExec_t) exec;
  OK(RT(StreamBeginCapture)(stream, RT(StreamCaptureModeRelaxed)));
  call(s);
  OK(RT(StreamEndCapture)(stream, &graph));
  OK(RT(GraphInstantiate)(&exec, graph, nullptr, nullptr, 0));
  RT(Event_t) start, stop;
  OK(RT(EventCreate)(&start));
  OK(RT(EventCreate)(&stop));
  for (int pos : {1, 17, 341, 414, 512, 513, 1024, 1025, 1935, 2112, n, 17}) {
    if (pos > n) continue;
    OK(RT(Memcpy)(length, &pos, 4, RT(MemcpyHostToDevice)));
    call(1);
    OK(RT(StreamSynchronize)(stream));
    OK(RT(Memcpy)(ref.data(), out, 2 * a, RT(MemcpyDeviceToHost)));
    OK(RT(Memset)(out, 255, 2 * a));
    OK(RT(GraphLaunch)(exec, stream));
    OK(RT(StreamSynchronize)(stream));
    OK(RT(Memcpy)(got.data(), out, 2 * a, RT(MemcpyDeviceToHost)));
    float err = 0;
    for (int i = 0; i < a; i++) {
      float e = std::abs(decode(ref[i]) - decode(got[i]));
      if (!std::isfinite(e)) {
        std::cerr << model << " d=" << d << " splits=" << s << " length=" << pos
                  << " element=" << i << " ref=" << decode(ref[i])
                  << " actual=" << decode(got[i]) << std::endl;
        return 3;
      }
      err = std::max(err, e);
    }
    std::vector<unsigned char> guard(4096);
    OK(RT(Memcpy)(guard.data(), static_cast<char*>(work) + bytes, 4096,
                  RT(MemcpyDeviceToHost)));
    if (std::any_of(guard.begin(), guard.end(), [](auto x) { return x != 0; }))
      return 4;
    std::vector<float> samples;
    for (int r = 0; r < 5; r++) {
      OK(RT(EventRecord)(start, stream));
      for (int j = 0; j < 100; j++) {
        OK(RT(GraphLaunch)(exec, stream));
      }
      OK(RT(EventRecord)(stop, stream));
      OK(RT(EventSynchronize)(stop));
      float ms;
      OK(RT(EventElapsedTime)(&ms, start, stop));
      samples.push_back(ms * 10);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << d << "," << s << "," << pos << "," << bytes << "," << err
              << "," << samples[2] << std::endl;
  }
  OK(RT(GraphExecDestroy)(exec));
  OK(RT(GraphDestroy)(graph));
  OK(RT(EventDestroy)(start));
  OK(RT(EventDestroy)(stop));
  OK(RT(StreamDestroy)(stream));
  OK(RT(Free)(length));
  OK(RT(Free)(work));
  OK(RT(Free)(p));
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 1;
  std::string model = argc == 4 ? argv[3] : "E2B";
  if (model != "E2B" && model != "E4B" && model != "31B" &&
      model != "31B-TP2")
    return 1;
  int d = std::stoi(argv[1]);
  if (std::string(argv[2]) == "scan") {
    for (int s : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}) {
      int status = measure(d, s, model);
      if (status) return status;
    }
    return 0;
  }
  return measure(d, std::stoi(argv[2]), model);
}
