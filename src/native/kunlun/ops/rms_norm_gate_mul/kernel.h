#ifndef INFINI_OPS_KUNLUN_RMS_NORM_GATE_MUL_KERNEL_H_
#define INFINI_OPS_KUNLUN_RMS_NORM_GATE_MUL_KERNEL_H_

#include <cstdint>

#include "base/rms_norm_gate_mul.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/vendor_infer.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchRmsNormGateMul(int tag, void* out, const void* in, const void* w,
                          const void* gate, unsigned int rows, int dim,
                          int heads, long long w_stride,
                          long long gate_group_stride,
                          long long gate_head_stride, float eps,
                          bool sigmoid_gate, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Fused rms_norm(x, w) * act(gate): one cluster per row. The gate is a
// [groups, heads, dim] view whose head/group strides may be arbitrary
// (typically a slice of the packed GDN projection); input/out are contiguous
// [rows, dim]. Replaces the separate RMSNorm + activation + multiply chain.
template <>
class Operator<RmsNormGateMul, Device::Type::kKunlun> : public RmsNormGateMul {
 public:
  using RmsNormGateMul::RmsNormGateMul;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor gate, float eps, bool sigmoid_gate,
                       Tensor out) {
    (void)eps;
    (void)sigmoid_gate;
    switch (out.dtype()) {
      case DataType::kFloat32:
      case DataType::kFloat16:
      case DataType::kBFloat16:
        break;
      default:
        return false;
    }
    if (input.ndim() != 2 || gate.ndim() != 3 || out.ndim() != 2 ||
        !input.IsContiguous() || !out.IsContiguous() || gate.stride(2) != 1 ||
        input.shape() != out.shape() || input.dtype() != out.dtype() ||
        input.dtype() != gate.dtype() || weight.dtype() != input.dtype() ||
        weight.ndim() != 1 || gate.size(1) == 0 || input.size(1) == 0 ||
        input.size(0) != gate.size(0) * gate.size(1) ||
        gate.size(2) != input.size(1) || weight.size(0) != input.size(1)) {
      return false;
    }
    return true;
  }

  void operator()(const Tensor input, const Tensor weight, const Tensor gate,
                  float eps, bool sigmoid_gate, Tensor out) const override {
    if (input.numel() == 0) {
      return;
    }
    const int dim = static_cast<int>(input.size(1));
    const unsigned int rows = static_cast<unsigned int>(input.size(0));
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    const int tag = detail::KunlunDtypeTag(out.dtype());
    // Vendor rms_norm_gated matches this op when the silu gate is laid out as
    // a contiguous [rows, dim] buffer (the decode case).
    const bool gate_contig =
        (gate.size(1) == 1 || gate_head_stride_ == static_cast<int64_t>(dim)) &&
        (gate.size(0) == 1 ||
         gate_group_stride_ ==
             static_cast<int64_t>(gate.size(1)) * static_cast<int64_t>(dim));
    if (!sigmoid_gate && weight.stride(0) == 1 && gate_contig &&
        (tag == kunlun_vendor::kTagBF16 || tag == kunlun_vendor::kTagF16)) {
      auto* ctx = kunlun_vendor::BindStream(stream);
      if (ctx != nullptr) {
        const int rc =
            tag == kunlun_vendor::kTagBF16
                ? vendor_rms_norm_gated_bf16(
                      ctx, input.data(), out.data(), gate.data(),
                      static_cast<int64_t>(rows), static_cast<int64_t>(dim),
                      eps, weight.data(), nullptr, static_cast<int64_t>(dim),
                      /*norm_before_gate=*/true,
                      /*is_rms_norm=*/true,
                      /*force_sdnn=*/false,
                      /*is_act_sigmoid=*/false)
                : vendor_rms_norm_gated_f16(
                      ctx, input.data(), out.data(), gate.data(),
                      static_cast<int64_t>(rows), static_cast<int64_t>(dim),
                      eps, weight.data(), nullptr, static_cast<int64_t>(dim),
                      /*norm_before_gate=*/true,
                      /*is_rms_norm=*/true,
                      /*force_sdnn=*/false,
                      /*is_act_sigmoid=*/false);
        if (rc == 0) {
          return;
        }
      }
    }
    kunlun_launch::LaunchRmsNormGateMul(
        tag, out.data(), input.data(), weight.data(), gate.data(), rows, dim,
        static_cast<int>(gate.size(1)),
        static_cast<long long>(weight.stride(0)),
        static_cast<long long>(gate_group_stride_),
        static_cast<long long>(gate_head_stride_), eps, sigmoid_gate, stream);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_RMS_NORM_GATE_MUL_KERNEL_H_
