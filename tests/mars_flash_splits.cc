// Build with g++ -std=c++17 -O2 -Isrc -I/opt/hpcc/include -L/opt/hpcc/lib
// tests/mars_flash_splits.cc -lhcFlashAttn -lhcruntime
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "native/cuda/mars/ops/flash_attn_with_kvcache/hc_flash.hpp"
using namespace infini::ops::mars_flash;
#define OK(x) \
  if ((x) != hcSuccess) throw std::runtime_error(#x)
float decode(uint16_t x) {
  uint32_t u = uint32_t(x) << 16;
  float y;
  std::memcpy(&y, &u, 4);
  return y;
}
int measure(int d, int s, const std::string& model) {
  if ((d != 256 && d != 512) || s < 1 || s > 32) return 1;
  const bool big = model == "31B";
  const int h = big ? 32 : 8, n = big ? 2048 : 4096;
  const int kv = big ? (d == 256 ? 16 : 4) : (model == "E4B" ? 2 : 1);
  const int window = big ? 1024 : 512;
  int a = h * d, b = kv * n * d;
  size_t bytes = Workspace(h, d, s);
  void *p, *work, *length;
  OK(hcMalloc(&p, 2 * (2 * a + 2 * b)));
  OK(hcMalloc(&work, bytes + 4096));
  OK(hcMalloc(&length, 4));
  OK(hcMemset(work, 0, bytes + 4096));
  uint16_t *q = static_cast<uint16_t*>(p), *k = q + a, *v = k + b, *out = v + b;
  std::vector<uint16_t> data(a + 2 * b), ref(a), got(a);
  std::mt19937 rng(42);
  for (int i = 0; i < a + 2 * b; ++i)
    data[i] =
        (rng() % 2 ? 0x8000 : 0) + (i < a + b ? 0x3c00 : 0x3e00) + rng() % 384;
  OK(hcMemcpy(q, data.data(), 2 * data.size(), hcMemcpyHostToDevice));
  hcStream_t stream;
  OK(hcStreamCreate(&stream));
  auto call = [&](int splits) {
    Run(q, k, v, length, out, work, h, kv, d, n, d == 256 ? window - 1 : -1,
        stream, splits);
  };
  int initial = 17;
  OK(hcMemcpy(length, &initial, 4, hcMemcpyHostToDevice));
  call(s);
  OK(hcStreamSynchronize(stream));
  hcGraph_t graph;
  hcGraphExec_t exec;
  OK(hcStreamBeginCapture(stream, hcStreamCaptureModeRelaxed));
  call(s);
  OK(hcStreamEndCapture(stream, &graph));
  OK(hcGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  hcEvent_t start, stop;
  OK(hcEventCreate(&start));
  OK(hcEventCreate(&stop));
  for (int pos : {1, 17, 341, 414, 512, 513, 1024, 1025, 1935, 2112, n, 17}) {
    if (pos > n) continue;
    OK(hcMemcpy(length, &pos, 4, hcMemcpyHostToDevice));
    call(1);
    OK(hcStreamSynchronize(stream));
    OK(hcMemcpy(ref.data(), out, 2 * a, hcMemcpyDeviceToHost));
    OK(hcMemset(out, 255, 2 * a));
    OK(hcGraphLaunch(exec, stream));
    OK(hcStreamSynchronize(stream));
    OK(hcMemcpy(got.data(), out, 2 * a, hcMemcpyDeviceToHost));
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
    OK(hcMemcpy(guard.data(), static_cast<char*>(work) + bytes, 4096,
                hcMemcpyDeviceToHost));
    if (std::any_of(guard.begin(), guard.end(), [](auto x) { return x != 0; }))
      return 4;
    std::vector<float> samples;
    for (int r = 0; r < 5; r++) {
      OK(hcEventRecord(start, stream));
      for (int j = 0; j < 100; j++) {
        OK(hcGraphLaunch(exec, stream));
      }
      OK(hcEventRecord(stop, stream));
      OK(hcEventSynchronize(stop));
      float ms;
      OK(hcEventElapsedTime(&ms, start, stop));
      samples.push_back(ms * 10);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << d << "," << s << "," << pos << "," << bytes << "," << err
              << "," << samples[2] << std::endl;
  }
  OK(hcGraphExecDestroy(exec));
  OK(hcGraphDestroy(graph));
  OK(hcEventDestroy(start));
  OK(hcEventDestroy(stop));
  OK(hcStreamDestroy(stream));
  OK(hcFree(length));
  OK(hcFree(work));
  OK(hcFree(p));
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 1;
  std::string model = argc == 4 ? argv[3] : "E2B";
  if (model != "E2B" && model != "E4B" && model != "31B") return 1;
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
