#ifndef INFINI_OPS_METAX_DEEPSEEK_MOE_QUANT_KERNEL_H_
#define INFINI_OPS_METAX_DEEPSEEK_MOE_QUANT_KERNEL_H_

#include <cstddef>
#include <stdexcept>

#include "base/deepseek_moe_quant.h"
#include "native/cuda/metax/ops/deepseek_moe_quant/kernel.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops {

template <>
class Operator<DeepseekMoeQuant, Device::Type::kMetax, 0>
    : public DeepseekMoeQuant {
 public:
  using DeepseekMoeQuant::DeepseekMoeQuant;

  bool capture_safe() const override { return false; }

  size_t workspace_size_in_bytes() const override {
    const auto& hidden = metadata_[1];
    const auto& ids = metadata_[2];
    return metax_deepseek_moe_quant_detail::WorkspaceBytes(
        hidden.size(0), hidden.size(1), ids.size(1), intermediate_,
        num_experts_, hidden.element_size());
  }

  void operator()(Tensor output, const Tensor hidden, const Tensor ids,
                  const Tensor weights, const Tensor w13, const Tensor w13_scale,
                  const Tensor w2, const Tensor w2_scale, size_t intermediate,
                  size_t num_experts) const override {
    namespace detail = metax_deepseek_moe_quant_detail;
    using MetaxRuntime = Runtime<Device::Type::kMetax>;

    Invocation(output, hidden, ids, weights, w13, w13_scale, w2, w2_scale,
               intermediate, num_experts);
    const size_t ntokens = hidden.size(0);
    const size_t hidden_size = hidden.size(1);
    const size_t topk = ids.size(1);
    const size_t esz = hidden.element_size();
    const auto layout =
        detail::Layout(ntokens, hidden_size, topk, intermediate, num_experts,
                       esz);
    const auto stream =
        static_cast<MetaxRuntime::Stream>(stream_ ? stream_ : nullptr);
    detail::WorkspaceLease lease(workspace_, workspace_size_in_bytes_,
                                 layout.total, stream);
    detail::RunDeepseekMoeQuant(
        static_cast<std::uint8_t*>(lease.data()), layout, ntokens, hidden_size,
        topk, intermediate, num_experts, output.data(), hidden.data(),
        ids.data(), weights.data(), w13.data(), w13_scale.data(), w2.data(),
        w2_scale.data(), stream);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_DEEPSEEK_MOE_QUANT_KERNEL_H_
