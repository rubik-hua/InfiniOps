#ifndef INFINI_OPS_KUNLUN_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_KUNLUN_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <stdexcept>

#include "base/fused_add_rms_norm.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/vendor_infer.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchFusedAddRmsNorm(int tag, void* in_out, void* residual, const void* w,
                           unsigned int rows, int dim, float eps,
                           long long in_row_stride,
                           long long residual_row_stride, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun FusedAddRmsNorm: one XTDK kernel per call — `residual` becomes
// input + residual in place and `input` becomes norm(residual) * weight.
// Both tensors may be strided views (fused-QKV splits), so per-row strides
// come from the base constructor and the last dimension must be unit.
template <>
class Operator<FusedAddRmsNorm, Device::Type::kKunlun>
    : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor residual,
                       const std::optional<Tensor> weight, float epsilon) {
    if (input.dtype() != DataType::kFloat32 &&
        input.dtype() != DataType::kFloat16 &&
        input.dtype() != DataType::kBFloat16) {
      return false;
    }
    if (input.stride(-1) != 1 || residual.stride(-1) != 1) {
      return false;
    }
    // Uniform-row contract (see softmax/rms_norm): the per-row kernel walks
    // rows at r * stride(-2); rank >= 3 views must tile outer dims relative
    // to stride(-2) (already asserted by the base constructor, rechecked
    // here for supports() callers).
    const auto uniform_rows = [](const Tensor& t) {
      const std::size_t ndim = t.ndim();
      if (ndim < 3) return true;
      const Tensor::Stride row_stride = t.stride(ndim - 2);
      unsigned long long rows_below =
          static_cast<unsigned long long>(t.size(ndim - 2));
      for (std::size_t i = ndim - 2; i-- > 0;) {
        if (t.size(i) > 1 &&
            t.stride(i) !=
                static_cast<Tensor::Stride>(rows_below) * row_stride) {
          return false;
        }
        rows_below *= static_cast<unsigned long long>(t.size(i));
      }
      return true;
    };
    return uniform_rows(input) && uniform_rows(residual);
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    if (num_tokens_ == 0 || dim_ == 0) {
      return;
    }
    const Tensor::Stride in_row_stride =
        input_strides_.size() >= 2 ? input_strides_[input_strides_.size() - 2]
                                   : 0;
    const Tensor::Stride res_row_stride =
        residual_strides_.size() >= 2
            ? residual_strides_[residual_strides_.size() - 2]
            : 0;

    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    const int tag = detail::KunlunDtypeTag(input.dtype());
    unsigned int rows;
    if (input.shape().size() >= 3) {
      rows = 1;
      for (std::size_t i = 0; i + 1 < input.shape().size(); ++i) {
        rows *= input.shape()[i];
      }
    } else {
      rows = input.shape().size() == 2
                 ? static_cast<unsigned int>(input.shape()[0])
                 : 1;
    }

    // Vendor fused kernel is vectorized and much faster than the in-tree
    // scalar kernel. The three trailing flags match the vendor wrapper call
    // (normalize enabled); with all-zero flags bf16 norm output is wrong.
    if ((tag == kunlun_vendor::kTagF16 || tag == kunlun_vendor::kTagBF16) &&
        rows > 0 && dim_ > 0 && weight.has_value() &&
        weight->dtype() == input.dtype() && weight->ndim() == 1 &&
        weight->stride(0) == 1 &&
        (rows == 1 || (in_row_stride == static_cast<long long>(dim_) &&
                       res_row_stride == static_cast<long long>(dim_)))) {
      auto* ctx = kunlun_vendor::BindStream(stream);
      if (ctx != nullptr) {
        const int rc =
            tag == kunlun_vendor::kTagF16
                ? vendor_add_rms_layer_norm_f16(
                      ctx, input.data(), residual.data(), input.data(),
                      static_cast<int64_t>(rows), static_cast<int64_t>(dim_),
                      epsilon, weight->data(), nullptr, nullptr,
                      residual.data(), nullptr, false, false, true)
                : vendor_add_rms_layer_norm_bf16(
                      ctx, input.data(), residual.data(), input.data(),
                      static_cast<int64_t>(rows), static_cast<int64_t>(dim_),
                      epsilon, weight->data(), nullptr, nullptr,
                      residual.data(), nullptr, false, false, true);
        if (rc == 0) {
          return;
        }
      }
    }

    kunlun_launch::LaunchFusedAddRmsNorm(
        tag, input.data(), residual.data(),
        weight.has_value() ? weight->data() : nullptr, rows, (int)dim_, epsilon,
        (long long)in_row_stride, (long long)res_row_stride, stream);
  }
};

}  // namespace infini::ops

#endif