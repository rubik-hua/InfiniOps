#ifndef INFINI_OPS_BASE_MOE_REMAP_ROUTES_H_
#define INFINI_OPS_BASE_MOE_REMAP_ROUTES_H_

#include "moe_compute_common.h"

namespace infini::ops {

// Wide expert-parallelism route remap, fused into the operator library so
// no per-layer D2H round trip is needed at decode time. Given global expert
// routing (ids in [0, num_experts), weights of the same shape), remap every
// entry into the caller's materialized local slice
// [expert_offset, expert_offset + num_local_experts):
//
//   id    -> id - expert_offset   when the expert is owned by this rank,
//   id    -> -1 and weight -> 0   otherwise (kernels skip negative ids).
//
// ids may arrive as int32 or int64 (routing paths differ); output ids are
// always int32 to match the DeepseekMoe routing contract. weights and
// remapped_weights share the dtype (fp16/bf16/fp32), so the copy is a plain
// elementwise select and no per-element host conversion is involved.
class MoeRemapRoutes : public Operator<MoeRemapRoutes> {
 public:
  static std::vector<Tensor> Collect(Tensor out_ids, Tensor out_weights,
                                     const Tensor& ids,
                                     const Tensor& weights) {
    return {out_ids, out_weights, ids, weights};
  }

  MoeRemapRoutes(Tensor out_ids, Tensor out_weights, const Tensor ids,
                 const Tensor weights, size_t expert_offset,
                 size_t num_local_experts)
      : metadata_{Collect(out_ids, out_weights, ids, weights)},
        expert_offset_(expert_offset),
        num_local_experts_(num_local_experts) {
    Validate(out_ids, out_weights, ids, weights, expert_offset,
             num_local_experts);
  }

  static bool supports(Tensor out_ids, Tensor out_weights, const Tensor ids,
                       const Tensor weights, size_t expert_offset,
                       size_t num_local_experts) {
    try {
      Validate(out_ids, out_weights, ids, weights, expert_offset,
               num_local_experts);
      return true;
    } catch (const std::invalid_argument&) {
      return false;
    }
  }

  virtual void operator()(Tensor out_ids, Tensor out_weights,
                          const Tensor ids, const Tensor weights,
                          size_t expert_offset,
                          size_t num_local_experts) const = 0;

 protected:
  void Invocation(Tensor out_ids, Tensor out_weights, const Tensor ids,
                  const Tensor weights, size_t expert_offset,
                  size_t num_local_experts) const {
    moe_detail::Require(expert_offset == expert_offset_ &&
                        num_local_experts == num_local_experts_);
    moe_detail::Same(metadata_, Collect(out_ids, out_weights, ids, weights));
    Validate(out_ids, out_weights, ids, weights, expert_offset,
             num_local_experts);
  }

  static void Validate(Tensor out_ids, Tensor out_weights, const Tensor ids,
                       const Tensor weights, size_t expert_offset,
                       size_t num_local_experts) {
    using namespace moe_detail;
    Require(ids.ndim() == 2 && weights.ndim() == 2 && out_ids.ndim() == 2 &&
            out_weights.ndim() == 2);
    Require(ids.dtype() == DataType::kInt32 ||
            ids.dtype() == DataType::kInt64);
    Require(out_ids.dtype() == DataType::kInt32);
    Require(Reduced(weights.dtype()) || weights.dtype() == DataType::kFloat32);
    Require(out_weights.dtype() == weights.dtype());
    Require(ids.shape() == weights.shape() &&
            out_ids.shape() == ids.shape() &&
            out_weights.shape() == weights.shape());
    Require(ids.size(1) > 0);
    Bound(ids.size(0));
    Bound(ids.size(1));
    Require(num_local_experts > 0);
    Bound(expert_offset);
    Bound(num_local_experts);
    Require(expert_offset + num_local_experts > expert_offset);
    Views(Collect(out_ids, out_weights, ids, weights), 2);
    Require(!Overlap(out_ids, ids));
    Require(!Overlap(out_weights, weights));
  }

  std::vector<Tensor> metadata_;
  size_t expert_offset_, num_local_experts_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MOE_REMAP_ROUTES_H_
