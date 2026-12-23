#include "native/cuda/ops/flash_attn_with_kvcache/split_policy.hpp"
using infini::ops::native_flash::SelectSplits;
constexpr auto x = "Mars X203";
#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
static_assert(SelectSplits(x, 8, 1, 256, 4096, 511) == 32);
static_assert(SelectSplits(x, 8, 2, 256, 4096, 511) == 32);
static_assert(SelectSplits(x, 8, 1, 512, 4096, -1) == 12);
static_assert(SelectSplits(x, 8, 2, 512, 4096, -1) == 12);
static_assert(SelectSplits(x, 16, 8, 256, 2048, 1023) == 32);
static_assert(SelectSplits(x, 16, 2, 512, 2048, -1) == 6);
static_assert(SelectSplits(x, 16, 8, 256, 4096, 1023) == 1);
static_assert(SelectSplits(x, 16, 4, 512, 2048, -1) == 1);
static_assert(SelectSplits(x, 32, 16, 256, 2048, 1023) == 16);
static_assert(SelectSplits(x, 32, 4, 512, 2048, -1) == 3);
static_assert(SelectSplits("unknown", 8, 2, 256, 4096, 511) == 1);
static_assert(SelectSplits(x, 8, 4, 256, 4096, 511) == 1);
static_assert(SelectSplits(x, 8, 2, 256, 4096, -1) == 1);
static_assert(SelectSplits(x, 8, 2, 256, 1024, 511) == 1);
#elif defined(WITH_METAX) && defined(INFINIOPS_METAX_MC_FLASH)
constexpr auto c = "MetaX C550";
static_assert(SelectSplits(c, 8, 1, 256, 4096, 511) == 24);
static_assert(SelectSplits(c, 8, 2, 256, 4096, 511) == 24);
static_assert(SelectSplits(c, 8, 1, 512, 4096, -1) == 8);
static_assert(SelectSplits(c, 8, 2, 512, 4096, -1) == 8);
static_assert(SelectSplits(c, 32, 16, 256, 2048, 1023) == 12);
static_assert(SelectSplits(c, 32, 4, 512, 2048, -1) == 3);
static_assert(SelectSplits(x, 8, 1, 256, 4096, 511) == 1);
static_assert(SelectSplits(c, 8, 1, 256, 4096, 1023) == 1);
static_assert(SelectSplits(c, 8, 1, 256, 2048, 511) == 1);
#else
static_assert(SelectSplits(x, 8, 2, 256, 4096, 511) == 0);
static_assert(SelectSplits(x, 32, 4, 512, 2048, -1) == 0);
#endif
int main() {}
