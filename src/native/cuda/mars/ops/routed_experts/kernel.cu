#include "native/cuda/mars/ops/routed_experts/kernel.cuh"

namespace infini::ops::mars_routed_experts {

__device__ inline float Unpack(uint16_t value) {
  return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ inline uint16_t Pack(float value) {
  const auto bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<uint16_t>((bits >> 16) | 0x40);
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// Each route reserves a unique row within its expert. The order within an
// expert is immaterial because Combine reads the original top-k order.
// Distinguish an invalid global ID from a valid non-local expert.
static __global__ void MapRoutes(const int* ids, const int* expert_map,
                                 int routes, int global_experts,
                                 int* local_ids) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int id = ids[i];
  local_ids[i] = (id >= 0 && id < global_experts) ? expert_map[id] : -2;
}

static __global__ void CountRoutes(const int* ids, int routes, int experts,
                                   int* counts, int* route_to_slot) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int expert = ids[route];
  if (expert < 0 || expert >= experts) return;
  route_to_slot[route] = atomicAdd(counts + expert, 1);
}

static __global__ void BuildOffsets(const int* counts, int experts,
                                    int* offsets) {
  int next = 0;
  for (int expert = 0; expert < experts; ++expert) {
    offsets[expert] = next;
    next += (counts[expert] + kTile - 1) / kTile;
  }
}

static __global__ void AssignSlots(const int* ids, const int* offsets,
                                   int routes, int experts, int* block_experts,
                                   int* packed_routes, int* route_to_slot) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int expert = ids[route];
  if (expert < 0 || expert >= experts) return;
  const int slot = offsets[expert] * kTile + route_to_slot[route];
  if (slot % kTile == 0) block_experts[slot / kTile] = expert;
  packed_routes[slot] = route;
  route_to_slot[route] = slot;
}

static __global__ void PackInput(const uint16_t* input,
                                 const int* packed_routes, int hidden,
                                 int top_k, uint16_t* packed_input) {
  const int slot = blockIdx.x;
  const int route = packed_routes[slot];
  for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
    packed_input[static_cast<size_t>(slot) * hidden + column] =
        route < 0 ? 0
                  : input[static_cast<size_t>(route / top_k) * hidden + column];
  }
}

static __global__ void SetPointers(const int* block_experts, int blocks,
                                   int tile, int experts, int routes_per_input,
                                   int in, int out, const uint16_t* weights,
                                   const uint16_t* input, uint16_t* output,
                                   const void** a, const void** b, void** c) {
  const int block = blockIdx.x * blockDim.x + threadIdx.x;
  if (block >= blocks) return;
  const int id = block_experts[block];
  const int expert = (id < 0 || id >= experts) ? 0 : id;
  a[block] = weights + static_cast<size_t>(expert) * in * out;
  b[block] =
      input + (static_cast<size_t>(routes_per_input ? block / routes_per_input
                                                    : block * tile) *
               in);
  c[block] = output + static_cast<size_t>(block) * tile * out;
}

static __global__ void Activate(const uint16_t* gate_up, int intermediate,
                                uint16_t* activated) {
  const int slot = blockIdx.x;
  const auto* input = gate_up + static_cast<size_t>(slot) * 2 * intermediate;
  for (int index = threadIdx.x; index < intermediate; index += blockDim.x) {
    const float gate = Unpack(input[index]);
    const float activated_gate =
        0.5f * gate *
        (1.0f +
         tanhf(0.7978845608028654f * (gate + 0.044715f * gate * gate * gate)));
    const float rounded = Unpack(Pack(activated_gate));
    activated[static_cast<size_t>(slot) * intermediate + index] =
        Pack(rounded * Unpack(input[index + intermediate]));
  }
}

static __global__ void Combine(const uint16_t* down, const int* route_to_slot,
                               const int* ids, int experts, const float* scores,
                               int top_k, int hidden, bool mapped,
                               bool fp32_partial, void* output) {
  const int token = blockIdx.x;
  for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
    float total = 0;
    for (int k = 0; k < top_k; ++k) {
      const int route = token * top_k + k;
      if (mapped && ids[route] == -1) continue;
      if (ids[route] < 0 || ids[route] >= experts) {
        total = NAN;
        break;
      }
      const int slot = route_to_slot == nullptr ? route : route_to_slot[route];
      // Round the FP32 weighted value before adding it, as in the
      // reference's separate multiply and sum. FMA changes cancellation.
      const float value =
          Unpack(down[static_cast<size_t>(slot) * hidden + column]);
      total += __fmul_rn(scores[route], value);
    }
    // Keep local partials in FP32 until the caller has reduced the ranks.
    const size_t index = static_cast<size_t>(token) * hidden + column;
    if (fp32_partial)
      static_cast<float*>(output)[index] = total;
    else
      static_cast<uint16_t*>(output)[index] = Pack(total);
  }
}

inline hcblasStatus_t Project(hcblasHandle_t blas, hcStream_t stream,
                              int blocks, int tile, int experts,
                              const int* block_experts, int routes_per_input,
                              int in, int out, const uint16_t* weights,
                              const uint16_t* input, uint16_t* output,
                              const Workspace& ws) {
  SetPointers<<<(blocks + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      block_experts, blocks, tile, experts, routes_per_input, in, out, weights,
      input, output, ws.a, ws.b, ws.c);
  if (hcGetLastError() != hcSuccess) return HCBLAS_STATUS_EXECUTION_FAILED;
  const float alpha = 1.0f, beta = 0.0f;
  return hcblasGemmBatchedEx(blas, HCBLAS_OP_T, HCBLAS_OP_N, out, tile, in,
                             &alpha, ws.a, HPCC_R_16BF, in, ws.b, HPCC_R_16BF,
                             in, &beta, ws.c, HPCC_R_16BF, out, blocks,
                             HCBLAS_COMPUTE_32F, HCBLAS_GEMM_DEFAULT);
}

int Forward(hcblasHandle_t blas, hcStream_t stream, const uint16_t* input,
            const uint16_t* gate_up, const uint16_t* down, const int* ids,
            const int* expert_map, int global_experts, const float* scores,
            int tokens, int experts, int top_k, int hidden, int intermediate,
            char* workspace, size_t bytes, bool fp32_partial, void* output) {
  const Shape shape{tokens, experts, top_k, hidden, intermediate};
  if (!shape.Valid() || !workspace || !output)
    return HCBLAS_STATUS_INVALID_VALUE;
  const Workspace ws(workspace, shape);
  if (bytes < ws.bytes) return HCBLAS_STATUS_INVALID_VALUE;
  auto status = hcblasSetStream(blas, stream);
  if (status != HCBLAS_STATUS_SUCCESS) return status;
  const int blocks = shape.Blocks();
  const int slots = blocks * shape.Tile();
  if (expert_map) {
    MapRoutes<<<(shape.Routes() + kThreads - 1) / kThreads, kThreads, 0,
                stream>>>(ids, expert_map, shape.Routes(), global_experts,
                          ws.local_ids);
    if (hcGetLastError() != hcSuccess) return HCBLAS_STATUS_EXECUTION_FAILED;
    ids = ws.local_ids;
  }
  const int* block_experts = ids;
  const uint16_t* packed_input = input;
  if (!shape.Direct()) {
    if (hcMemsetAsync(ws.counts, 0, experts * sizeof(int), stream) !=
            hcSuccess ||
        hcMemsetAsync(ws.block_experts, 0xff, blocks * sizeof(int), stream) !=
            hcSuccess ||
        hcMemsetAsync(ws.packed_routes, 0xff, slots * sizeof(int), stream) !=
            hcSuccess) {
      return HCBLAS_STATUS_EXECUTION_FAILED;
    }
    const int route_grid = (shape.Routes() + kThreads - 1) / kThreads;
    CountRoutes<<<route_grid, kThreads, 0, stream>>>(
        ids, shape.Routes(), experts, ws.counts, ws.route_to_slot);
    BuildOffsets<<<1, 1, 0, stream>>>(ws.counts, experts, ws.offsets);
    AssignSlots<<<route_grid, kThreads, 0, stream>>>(
        ids, ws.offsets, shape.Routes(), experts, ws.block_experts,
        ws.packed_routes, ws.route_to_slot);
    PackInput<<<slots, kThreads, 0, stream>>>(input, ws.packed_routes, hidden,
                                              top_k, ws.packed_input);
    if (hcGetLastError() != hcSuccess) return HCBLAS_STATUS_EXECUTION_FAILED;
    block_experts = ws.block_experts;
    packed_input = ws.packed_input;
  }
  status = Project(blas, stream, blocks, shape.Tile(), experts, block_experts,
                   shape.Direct() ? top_k : 0, hidden, 2 * intermediate,
                   gate_up, packed_input, ws.gate_up, ws);
  if (status != HCBLAS_STATUS_SUCCESS) return status;
  Activate<<<slots, kThreads, 0, stream>>>(ws.gate_up, intermediate,
                                           ws.activated);
  if (hcGetLastError() != hcSuccess) return HCBLAS_STATUS_EXECUTION_FAILED;
  status = Project(blas, stream, blocks, shape.Tile(), experts, block_experts,
                   0, intermediate, hidden, down, ws.activated, ws.down, ws);
  if (status != HCBLAS_STATUS_SUCCESS) return status;
  Combine<<<tokens, kThreads, 0, stream>>>(
      ws.down, ws.route_to_slot, ids, experts, scores, top_k, hidden,
      expert_map != nullptr, fp32_partial, output);
  return hcGetLastError() == hcSuccess ? HCBLAS_STATUS_SUCCESS
                                       : HCBLAS_STATUS_EXECUTION_FAILED;
}

}  // namespace infini::ops::mars_routed_experts
