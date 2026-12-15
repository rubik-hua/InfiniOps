#ifndef INFINI_OPS_METAX_MOE_REMAP_ROUTES_KERNEL_H_
#define INFINI_OPS_METAX_MOE_REMAP_ROUTES_KERNEL_H_

// Registration entry of the native MetaX MoeRemapRoutes provider: one
// elementwise pass over the [ntokens, topk] routing tables that rebases
// owned experts into the local id space and drops everything else. The
// device kernel and its launch live in kernel.maca so launches and
// definitions share one TU per the repository convention.

#include "base/moe_remap_routes.h"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops {
namespace metax_remap_detail {

// Defined in kernel.maca: dtype-dispatched launch of the remap kernel.
void LaunchRemapRoutes(void* ids_out, void* weights_out, const void* ids_in,
                       const void* weights_in, int routes, long long offset,
                       long long local_end, rt::DataType ids_dtype,
                       rt::DataType weights_dtype,
                       Runtime<Device::Type::kMetax>::Stream stream);

}  // namespace metax_remap_detail

template <>
class Operator<MoeRemapRoutes, Device::Type::kMetax, 0>
    : public MoeRemapRoutes {
 public:
  using MoeRemapRoutes::MoeRemapRoutes;

  // Pure device-side elementwise work: no host reads, no workspace, no
  // host-owned resources, so a captured graph may replay it directly.
  bool capture_safe() const override { return true; }

  size_t workspace_size_in_bytes() const override { return 0; }

  void operator()(Tensor out_ids, Tensor out_weights, const Tensor ids,
                  const Tensor weights, size_t expert_offset,
                  size_t num_local_experts) const override {
    Invocation(out_ids, out_weights, ids, weights, expert_offset,
               num_local_experts);
    const size_t count = ids.numel();
    if (count == 0) {
      return;
    }
    moe_detail::Bound(count);

    using MetaxRuntime = Runtime<Device::Type::kMetax>;
    const auto stream =
        static_cast<MetaxRuntime::Stream>(stream_ ? stream_ : nullptr);
    const int routes = static_cast<int>(count);
    const long long offset = static_cast<long long>(expert_offset);
    const long long local_end =
        static_cast<long long>(expert_offset + num_local_experts);

    metax_remap_detail::LaunchRemapRoutes(
        out_ids.data(), out_weights.data(), ids.data(), weights.data(),
        routes, offset, local_end, ids.dtype(), weights.dtype(), stream);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_MOE_REMAP_ROUTES_KERNEL_H_
