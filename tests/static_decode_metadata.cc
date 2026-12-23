// Check the shared metadata contract without allocating accelerator memory.
// Build with the installed InfiniRT headers and this checkout's src directory.
#include <cstddef>
#include <iostream>

#include "base/flash_attn_with_kvcache.h"

namespace {

using namespace infini::ops;

bool Supports(Device::Type type, DataType dtype, size_t batch, size_t tokens,
              size_t dim, size_t length = 2048) {
  const Device device{type, 0};
  const Tensor q(nullptr, {batch, tokens, 8, dim}, dtype, device);
  const Tensor cache(nullptr, {batch, length, 2, dim}, dtype, device);
  return FlashAttnWithKvcache::supports(q, cache, cache, q);
}

}  // namespace

int main() {
  constexpr auto bf16 = DataType::kBFloat16;
  for (auto type : {Device::Type::kMars, Device::Type::kMetax}) {
    if (!Supports(type, bf16, 1, 1, 512) || !Supports(type, bf16, 1, 1, 256)) {
      std::cerr << "Expected BF16 decode on Mars and MetaX.\n";
      return 1;
    }
    if (!Supports(type, bf16, 1, 1875, 512, 1875) ||
        Supports(type, bf16, 1, 1875, 512, 2048) ||
        Supports(type, bf16, 2, 1875, 512, 1875)) {
      std::cerr << "Unexpected static prefill layout acceptance.\n";
      return 1;
    }
    if (Supports(type, DataType::kFloat16, 1, 1, 512) ||
        Supports(type, bf16, 2, 1, 512) || Supports(type, bf16, 1, 2, 512) ||
        Supports(type, bf16, 1, 1, 384)) {
      std::cerr << "Wide decode accepted an unsupported layout.\n";
      return 1;
    }
  }
  for (auto type : {Device::Type::kCpu, Device::Type::kNvidia}) {
    if (!Supports(type, bf16, 1, 1, 256) || Supports(type, bf16, 1, 1, 512)) {
      std::cerr << "Unexpected change to the default head size limit.\n";
      return 1;
    }
  }
  return 0;
}
