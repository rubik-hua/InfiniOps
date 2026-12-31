#pragma once
#include <vector>

#include "moe_compute_common.h"
#include "operator.h"

namespace infini::ops {
class DeepseekMoeQuant : public Operator<DeepseekMoeQuant> {
 public:
  static std::vector<Tensor> Collect(Tensor output, const Tensor hidden,
                                     const Tensor ids, const Tensor weights,
                                     const Tensor w13, const Tensor w13_scale,
                                     const Tensor w2, const Tensor w2_scale) {
    return {output, hidden, ids, weights, w13, w13_scale, w2, w2_scale};
  }

  DeepseekMoeQuant(Tensor output, const Tensor hidden, const Tensor ids,
                   const Tensor weights, const Tensor w13,
                   const Tensor w13_scale, const Tensor w2,
                   const Tensor w2_scale, size_t intermediate,
                   size_t num_experts)
      : metadata_{Collect(output, hidden, ids, weights, w13, w13_scale, w2,
                          w2_scale)},
        intermediate_(intermediate),
        num_experts_(num_experts) {
    Validate(output, hidden, ids, weights, w13, w13_scale, w2, w2_scale,
             intermediate, num_experts);
  }

  static bool supports(Tensor output, const Tensor hidden, const Tensor ids,
                       const Tensor weights, const Tensor w13,
                       const Tensor w13_scale, const Tensor w2,
                       const Tensor w2_scale, size_t intermediate,
                       size_t num_experts) {
    try {
      Validate(output, hidden, ids, weights, w13, w13_scale, w2, w2_scale,
               intermediate, num_experts);
      return true;
    } catch (const std::invalid_argument&) {
      return false;
    }
  }

  virtual void operator()(Tensor output, const Tensor hidden, const Tensor ids,
                          const Tensor weights, const Tensor w13,
                          const Tensor w13_scale, const Tensor w2,
                          const Tensor w2_scale, size_t intermediate,
                          size_t num_experts) const = 0;

 protected:
  void Invocation(Tensor output, const Tensor hidden, const Tensor ids,
                  const Tensor weights, const Tensor w13,
                  const Tensor w13_scale, const Tensor w2,
                  const Tensor w2_scale, size_t intermediate,
                  size_t num_experts) const {
    moe_detail::Require(intermediate == intermediate_ &&
                        num_experts == num_experts_);
    moe_detail::Same(metadata_, Collect(output, hidden, ids, weights, w13,
                                        w13_scale, w2, w2_scale));
    Validate(output, hidden, ids, weights, w13, w13_scale, w2, w2_scale,
             intermediate, num_experts);
  }

  static void Validate(Tensor output, const Tensor hidden, const Tensor ids,
                       const Tensor weights, const Tensor w13,
                       const Tensor w13_scale, const Tensor w2,
                       const Tensor w2_scale, size_t intermediate,
                       size_t num_experts) {
    using namespace moe_detail;
    Require(hidden.ndim() == 2 && output.ndim() == 2 && ids.ndim() == 2 &&
            weights.ndim() == 2);
    Require(Reduced(hidden.dtype()) && output.dtype() == hidden.dtype() &&
            ids.dtype() == DataType::kInt32 &&
            weights.dtype() == DataType::kFloat32);
    Require(w13.dtype() == DataType::kInt8 &&
            w2.dtype() == DataType::kInt8 &&
            w13_scale.dtype() == DataType::kFloat32 &&
            w2_scale.dtype() == DataType::kFloat32);
    Require(intermediate && num_experts && num_experts <= 1024 &&
            ids.size(1) && ids.size(1) <= num_experts && hidden.size(1) &&
            output.shape() == hidden.shape() &&
            weights.shape() == ids.shape() && ids.size(0) == hidden.size(0));
    Bound(hidden.size(0));
    Bound(hidden.size(1));
    Bound(ids.size(1));
    Bound(intermediate);
    Bound(num_experts);
    const auto ntokens = hidden.size(0);
    const auto hidden_size = hidden.size(1);
    Require(w13.shape() == Tensor::Shape{num_experts, 2 * intermediate,
                                         hidden_size} &&
            w13_scale.shape() == Tensor::Shape{num_experts, 2 * intermediate} &&
            w2.shape() ==
                Tensor::Shape{num_experts, hidden_size, intermediate} &&
            w2_scale.shape() == Tensor::Shape{num_experts, hidden_size});
    Views(Collect(output, hidden, ids, weights, w13, w13_scale, w2, w2_scale),
          1, true);
    Bound(Product(Product(ntokens, ids.size(1)), hidden_size));
  }

  std::vector<Tensor> metadata_;
  size_t intermediate_, num_experts_;
};
}  // namespace infini::ops
