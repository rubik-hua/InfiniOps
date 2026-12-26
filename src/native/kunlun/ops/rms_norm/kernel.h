#ifndef INFINI_OPS_KUNLUN_RMS_NORM_KERNEL_H_
#define INFINI_OPS_KUNLUN_RMS_NORM_KERNEL_H_

#include <cassert>
#include <limits>
#include <stdexcept>

#include "base/rms_norm.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/vendor_infer.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchRmsNorm(int tag, void* out, const void* in, const void* w,
                   unsigned int rows, int dim, float eps,
                   long long in_inner_stride, long long in_outer_stride,
                   int inner_rows, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun RMSNorm. The generic operator() contract: rows of length
// input.size(-1); any leading dims; input rows at element stride
// input_strides_[-2]-based layout — flattened here as row_stride =
// input_strides_[input_strides_.size()-2] when ndim >= 2 else stride = 0
// (single row). Weight must be contiguous (stride 1), which InfiniLM's
// parameter storage guarantees.
template <>
class Operator<RmsNorm, Device::Type::kKunlun> : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;

  bool capture_safe() const override { return true; }

  struct RowLayout {
    long long inner_stride{0};
    long long outer_stride{0};
    unsigned int inner_rows{1};
    bool ok{true};
  };

  static RowLayout row_layout(const Tensor& t) {
    RowLayout layout;
    const std::size_t ndim = t.ndim();
    if (ndim <= 1) {
      return layout;
    }
    if (ndim == 2) {
      layout.outer_stride = t.stride(0);
      layout.inner_rows = 1;
      return layout;
    }
    if (ndim == 3) {
      const auto inner = t.size(1);
      if (inner > static_cast<Tensor::Size>(std::numeric_limits<int>::max())) {
        layout.ok = false;
        return layout;
      }
      layout.outer_stride = t.stride(0);
      layout.inner_stride = t.stride(1);
      layout.inner_rows = static_cast<unsigned int>(inner);
      return layout;
    }
    // Higher-rank inputs are supported when their leading dims collapse to
    // uniform rows relative to stride(-2).
    const Tensor::Stride row_stride = t.stride(ndim - 2);
    unsigned long long rows_below =
        static_cast<unsigned long long>(t.size(ndim - 2));
    for (std::size_t i = ndim - 2; i-- > 0;) {
      if (t.size(i) > 1 &&
          t.stride(i) != static_cast<Tensor::Stride>(rows_below) * row_stride) {
        layout.ok = false;
        return layout;
      }
      rows_below *= static_cast<unsigned long long>(t.size(i));
    }
    if (rows_below >
        static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
      layout.ok = false;
      return layout;
    }
    layout.inner_stride = row_stride;
    layout.outer_stride = 0;
    layout.inner_rows = static_cast<unsigned int>(rows_below);
    return layout;
  }

  static bool supports(const Tensor input, const Tensor weight, float eps,
                       Tensor out) {
    (void)weight;
    (void)eps;
    switch (out.dtype()) {
      case DataType::kFloat32:
      case DataType::kFloat16:
      case DataType::kBFloat16:
        break;
      default:
        return false;
    }
    if (input.ndim() == 0 || input.strides().back() != 1 ||
        !out.IsContiguous() || weight.stride(0) != 1) {
      return false;
    }
    return row_layout(input).ok && row_layout(out).ok;
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (batch_size_ == 0 || dim_ == 0) {
      return;
    }
    RowLayout layout;
    if (input_shape_.size() <= 1) {
      layout = RowLayout{};
    } else if (input_shape_.size() == 2) {
      layout.outer_stride = input_strides_[0];
    } else if (input_shape_.size() == 3) {
      layout.outer_stride = input_strides_[0];
      layout.inner_stride = input_strides_[1];
      layout.inner_rows = static_cast<unsigned int>(input_shape_[1]);
    } else {
      const Tensor::Stride row_stride = input_strides_[input_shape_.size() - 2];
      unsigned long long rows_below = static_cast<unsigned long long>(
          input_shape_[input_shape_.size() - 2]);
      for (std::size_t i = input_shape_.size() - 2; i-- > 0;) {
        assert((input_shape_[i] <= 1 ||
                input_strides_[i] ==
                    static_cast<Tensor::Stride>(rows_below) * row_stride) &&
               "kunlun rms_norm: outer dims must fold to uniform rows");
        rows_below *= static_cast<unsigned long long>(input_shape_[i]);
      }
      layout.inner_stride = row_stride;
      layout.inner_rows = static_cast<unsigned int>(rows_below);
    }
    const long long row_stride = layout.inner_stride;

    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    const int tag = detail::KunlunDtypeTag(out.dtype());

    // Rows = product of all leading dims = batch_size_ * nhead_ (per the
    // base-ctor convention for rank>=3) or batch_size_ for rank 2.
    unsigned long long rows;
    if (out_shape_.size() >= 3) {
      rows = 1;
      for (std::size_t i = 0; i + 1 < out_shape_.size(); ++i) {
        rows *= out_shape_[i];
      }
    } else {
      rows = out_shape_.size() == 2 ? out_shape_[0] : 1;
    }

    if ((tag == kunlun_vendor::kTagF16 || tag == kunlun_vendor::kTagBF16) &&
        rows > 0 && dim_ > 0 && input.dtype() == out.dtype() &&
        weight.dtype() == out.dtype() && weight.ndim() == 1 &&
        weight.stride(0) == 1 && input.IsContiguous() && out.IsContiguous()) {
      auto* ctx = kunlun_vendor::BindStream(stream);
      if (ctx != nullptr) {
        const int rc =
            tag == kunlun_vendor::kTagF16
                ? vendor_rms_layer_norm_f16(
                      ctx, input.data(), out.data(), static_cast<int64_t>(rows),
                      static_cast<int64_t>(dim_), eps, weight.data(), nullptr,
                      nullptr, false, false, false)
                : vendor_rms_layer_norm_bf16(
                      ctx, input.data(), out.data(), static_cast<int64_t>(rows),
                      static_cast<int64_t>(dim_), eps, weight.data(), nullptr,
                      nullptr, false, false, false);
        if (rc == 0) {
          return;
        }
      }
    }

    kunlun_launch::LaunchRmsNorm(tag, out.data(), input.data(), weight.data(),
                                 (unsigned int)rows, (int)dim_, eps,
                                 layout.inner_stride, layout.outer_stride,
                                 static_cast<int>(layout.inner_rows), stream);
  }
};

}  // namespace infini::ops

#endif
