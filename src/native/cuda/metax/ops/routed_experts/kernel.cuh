#pragma once

#include <mcblas/mcblas.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace infini::ops::metax_routed_experts {
constexpr int kThreads = 256;
constexpr int kTile = 16;

struct Shape {
  int tokens, experts, top_k, hidden, intermediate;

  bool Valid() const {
    return tokens > 0 && experts > 0 && top_k > 0 && top_k <= experts &&
           hidden > 0 && intermediate > 0 &&
           static_cast<int64_t>(tokens) * top_k <=
               std::numeric_limits<int>::max() / kTile;
  }
  int Routes() const { return tokens * top_k; }

  // With at most one route per expert on average, avoid packing sparse tiles.
  bool Direct() const { return Routes() <= experts; }

  int Tile() const { return Direct() ? 1 : kTile; }

  int Blocks() const {
    if (Direct()) return Routes();
    // The first block costs one route per active expert. Every additional
    // block needs at least another full tile of routes.
    return experts + (Routes() - experts) / kTile;
  }
};

template <class T>
T* Reserve(char* base, size_t& bytes, size_t count) {
  const size_t start = bytes;
  bytes += (count * sizeof(T) + 255) & ~size_t(255);
  return base == nullptr ? nullptr : reinterpret_cast<T*>(base + start);
}

struct Workspace {
  int *local_ids, *counts, *offsets, *block_experts, *packed_routes,
      *route_to_slot;
  uint16_t *packed_input, *gate_up, *activated, *down;
  const void **a, **b;
  void** c;
  size_t bytes = 0;

  Workspace(char* base, Shape shape) {
    const size_t blocks = shape.Blocks();
    const size_t slots = blocks * shape.Tile();
    local_ids = Reserve<int>(base, bytes, shape.Routes());
    counts = offsets = block_experts = packed_routes = route_to_slot = nullptr;
    packed_input = nullptr;
    if (!shape.Direct()) {
      counts = Reserve<int>(base, bytes, shape.experts);
      offsets = Reserve<int>(base, bytes, shape.experts);
      block_experts = Reserve<int>(base, bytes, blocks);
      packed_routes = Reserve<int>(base, bytes, slots);
      route_to_slot = Reserve<int>(base, bytes, shape.Routes());
      packed_input = Reserve<uint16_t>(base, bytes, slots * shape.hidden);
    }
    gate_up = Reserve<uint16_t>(base, bytes, slots * shape.intermediate * 2);
    activated = Reserve<uint16_t>(base, bytes, slots * shape.intermediate);
    down = Reserve<uint16_t>(base, bytes, slots * shape.hidden);
    // Direct routes can prepare both GEMM pointer lists in a single launch.
    const size_t pointers = shape.Direct() ? 2 * blocks : blocks;
    a = Reserve<const void*>(base, bytes, pointers);
    b = Reserve<const void*>(base, bytes, pointers);
    c = Reserve<void*>(base, bytes, pointers);
  }
};

int Forward(mcblasHandle_t blas, mcStream_t stream, const uint16_t* input,
            const uint16_t* gate_up, const uint16_t* down, const int* ids,
            const int* expert_map, int global_experts, const float* scores,
            int tokens, int experts, int top_k, int hidden, int intermediate,
            char* workspace, size_t bytes, bool fp32_partial, void* output);

}  // namespace infini::ops::metax_routed_experts
