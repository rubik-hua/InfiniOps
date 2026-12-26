#ifndef INFINI_OPS_KUNLUN_CAUSAL_CONV1D_DECODE_TILED_KERNEL_H_
#define INFINI_OPS_KUNLUN_CAUSAL_CONV1D_DECODE_TILED_KERNEL_H_

#include <algorithm>
#include <stdexcept>
#include <string>

#include "base/causal_conv1d_decode_tiled.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/vendor_infer.h"

namespace infini::ops {

// Kunlun tiled causal-conv decode uses the vendor linked
// baidu::xpu::custom_op::causal_conv1d_update_decode_tiled kernel from the
// provider's sgl_kernel klx_ops extension (the same op sglang uses for its
// tiled single-token decode path). Inputs are tap-major weight [width, dim],
// time-major state [pool, width-1, dim] and [rows, dim] x rows.
template <>
class Operator<CausalConv1dDecodeTiled, Device::Type::kKunlun>
    : public CausalConv1dDecodeTiled {
 public:
  using CausalConv1dDecodeTiled::CausalConv1dDecodeTiled;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, const Tensor weight, Tensor state,
                       const std::optional<Tensor> bias,
                       const Tensor state_indices, bool apply_silu,
                       Tensor out) {
    (void)state;
    (void)bias;
    (void)state_indices;
    (void)apply_silu;
    (void)out;
    if (x.dtype() != DataType::kBFloat16 &&
        x.dtype() != DataType::kFloat16 &&
        x.dtype() != DataType::kFloat32) {
      return false;
    }
    return weight.ndim() == 2 && weight.shape()[0] >= 2 &&
           weight.shape()[0] <= 4;
  }

  void operator()(const Tensor x, const Tensor weight, Tensor state,
                  const std::optional<Tensor> bias,
                  const Tensor state_indices, bool apply_silu,
                  Tensor out) const override {
    auto& tiled = kunlun_vendor::TiledConv();
    if (!tiled.valid()) {
      throw std::runtime_error(
          "kunlun tiled conv decode: vendor provider unavailable");
    }
    auto* ctx = kunlun_vendor::BindStream(stream_ ? stream_ : nullptr);
    if (ctx == nullptr) {
      throw std::runtime_error(
          "kunlun tiled conv decode: vendor context unavailable");
    }
    const int tag = detail::KunlunDtypeTag(x.dtype());
    kunlun_vendor::TiledConvFn fn = nullptr;
    if (tag == kunlun_vendor::kTagBF16) {
      fn = tiled.bf16;
    } else if (tag == kunlun_vendor::kTagF16) {
      fn = tiled.f16;
    } else if (tag == kunlun_vendor::kTagF32) {
      fn = tiled.f32;
    }
    if (fn == nullptr) {
      throw std::invalid_argument(
          "kunlun tiled conv decode: unsupported dtype");
    }
    const long rows = static_cast<long>(rows_);
    const long dim = static_cast<long>(dim_);
    const long row_stride =
        std::max<long>(static_cast<long>(x.stride(0)), dim);
    const int rc = fn(
        ctx, x.data(), out.data(), state.data(), weight.data(),
        bias ? bias->data() : nullptr,
        static_cast<const int*>(state_indices.data()), rows, dim, row_stride,
        static_cast<long>(width_), static_cast<long>(pool_), apply_silu, -1);
    if (rc != 0) {
      throw std::runtime_error(
          "kunlun tiled conv decode: vendor kernel failed rc=" +
          std::to_string(rc));
    }
  }
};

}  // namespace infini::ops

#endif
