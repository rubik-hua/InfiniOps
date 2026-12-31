#ifndef INFINI_OPS_METAX_DEEPSEEK_MOE_QUANT_KERNEL_CUH_
#define INFINI_OPS_METAX_DEEPSEEK_MOE_QUANT_KERNEL_CUH_

// MetaX W8A8 (int8 weight, per-channel scale, per-token activation quant)
// Deepseek MoE provider backed by mctlassEx FusedMoeGemm.
//
// The provider prepares per-token int8 activations, builds expert routing
// metadata on device, runs gate/up and down grouped GEMMs through mctlassEx,
// fuses SiLU(gate)*up with per-row int8 quantization between them, and sums
// the top-k routed contributions back into the token output.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "native/cuda/metax/runtime_.h"

namespace infini::ops {
namespace metax_deepseek_moe_quant_detail {

constexpr int kThreads = 256;
// Upper bound on the fused-MoE blocksize_m used to size routing buffers.
// mctlassEx returns the actual tile boundary at run time; workspace capacity
// only needs to be an upper bound.
constexpr size_t kMaxBlockM = 512;

struct WorkspaceLayout {
  size_t counts, positions, padded_start, ntpp;
  size_t token_ids1, expert_ids1, token_ids2, expert_ids2;
  size_t a1_q, a1_scale;
  size_t gateup, q2, s2;
  size_t out_routes;
  size_t total;
  size_t max_em;
  size_t routes;
};

inline size_t AlignUp(size_t value, size_t alignment = 256) {
  return (value + alignment - 1) / alignment * alignment;
}

inline WorkspaceLayout Layout(size_t ntokens, size_t hidden_size, size_t topk,
                              size_t intermediate_size, size_t num_experts,
                              size_t element_size) {
  WorkspaceLayout l{};
  const size_t routes = ntokens * topk;
  l.routes = routes;
  l.max_em = routes + num_experts * kMaxBlockM;
  size_t off = 0;
  l.counts = off;
  off = AlignUp(off + (num_experts + 1) * sizeof(int));
  l.positions = off;
  off = AlignUp(off + (num_experts + 1) * sizeof(int));
  l.padded_start = off;
  off = AlignUp(off + (num_experts + 1) * sizeof(int));
  l.ntpp = off;
  off = AlignUp(off + sizeof(int));
  l.token_ids1 = off;
  off = AlignUp(off + l.max_em * sizeof(int));
  l.expert_ids1 = off;
  off = AlignUp(off + (routes + num_experts + 16) * sizeof(int));
  l.token_ids2 = off;
  off = AlignUp(off + l.max_em * sizeof(int));
  l.expert_ids2 = off;
  off = AlignUp(off + (routes + num_experts + 16) * sizeof(int));
  l.a1_q = off;
  off = AlignUp(off + ntokens * hidden_size * sizeof(int8_t));
  l.a1_scale = off;
  off = AlignUp(off + ntokens * sizeof(float));
  l.gateup = off;
  off = AlignUp(off + routes * 2 * intermediate_size * element_size);
  l.q2 = off;
  off = AlignUp(off + routes * intermediate_size * sizeof(int8_t));
  l.s2 = off;
  off = AlignUp(off + routes * sizeof(float));
  l.out_routes = off;
  off = AlignUp(off + routes * hidden_size * element_size);
  l.total = off;
  return l;
}

inline size_t WorkspaceBytes(size_t ntokens, size_t hidden_size, size_t topk,
                             size_t intermediate_size, size_t num_experts,
                             size_t element_size) {
  return Layout(ntokens, hidden_size, topk, intermediate_size, num_experts,
                element_size)
      .total;
}

class WorkspaceLease {
 public:
  WorkspaceLease(void* external, std::size_t available,
                 std::size_t required,
                 Runtime<Device::Type::kMetax>::Stream stream);
  WorkspaceLease(const WorkspaceLease&) = delete;
  WorkspaceLease& operator=(const WorkspaceLease&) = delete;
  ~WorkspaceLease();
  void* data() const { return data_; }

 private:
  void* data_{nullptr};
  Runtime<Device::Type::kMetax>::Stream stream_;
  bool owned_{false};
};

// Execute one W8A8 MoE layer on the supplied stream. All parameters are
// device pointers (the weights/ids/weights tensors are already on device).
void RunDeepseekMoeQuant(std::uint8_t* base, const WorkspaceLayout& layout,
                         size_t ntokens, size_t hidden_size, size_t topk,
                         size_t intermediate_size, size_t num_experts,
                         void* output, const void* hidden, const void* ids,
                         const void* weights, const void* w13,
                         const void* w13_scale, const void* w2,
                         const void* w2_scale,
                         Runtime<Device::Type::kMetax>::Stream stream);

}  // namespace metax_deepseek_moe_quant_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_DEEPSEEK_MOE_QUANT_KERNEL_CUH_
