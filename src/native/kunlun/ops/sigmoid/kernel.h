#ifndef INFINI_OPS_KUNLUN_SIGMOID_KERNEL_H_
#define INFINI_OPS_KUNLUN_SIGMOID_KERNEL_H_

#include <cassert>
#include <stdexcept>
#include <vector>

#include "base/sigmoid.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/ops/relu/kernel.h"  // detail::KunlunUploadUnaryMeta
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchSigmoid(int tag, void* out, const void* in, unsigned long long total,
                   void* stream);

void LaunchSigmoidRows(int tag, void* out, const void* in,
                       unsigned long long rows, unsigned long long cols,
                       long long in_row_stride, long long out_row_stride,
                       void* stream);

void LaunchSigmoidStrided(
    int tag, void* out, const void* in, const unsigned long long* out_shape,
    const unsigned long long* in_shape, const long long* out_strides,
    const long long* in_strides, unsigned long long output_size,
    unsigned long long ndim, bool out_c, bool in_c, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun sigmoid: flat, contiguous, f32/f16/bf16.
template <>
class Operator<Sigmoid, Device::Type::kKunlun> : public Sigmoid {
 public:
  using Sigmoid::Sigmoid;
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, Tensor out) {
    (void)input;
    // The metadata kernel caps rank at 8.
    if (out.ndim() > 8) {
      return false;
    }
    switch (out.dtype()) {
      case DataType::kFloat32:
      case DataType::kFloat16:
      case DataType::kBFloat16:
        return true;
      default:
        return false;
    }
  }

  Operator(const Tensor input, Tensor out) : Sigmoid{input, out} {
    if (!(is_input_contiguous_ && is_out_contiguous_)) {
      // Kernels dereference these pointers on-device: host stack arrays are
      // not readable from the cluster, so the metadata must live in device
      // memory (same scheme as the relu/gelu/silu wrappers).
      d_metadata_ = detail::KunlunUploadUnaryMeta(
          input_shape_, out_shape_, input_strides_, out_strides_,
          d_input_shape_, d_out_shape_, d_input_strides_, d_out_strides_);
    }
  }

  ~Operator() {
    if (d_metadata_ != nullptr) {
      Runtime<Device::Type::kKunlun>::Free(d_metadata_);
    }
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    const int tag = detail::KunlunDtypeTag(out_type_);
    if (is_input_contiguous_ && is_out_contiguous_) {
      kunlun_launch::LaunchSigmoid(tag, out.data(), input.data(),
                                   (unsigned long long)output_size_, stream);
      return;
    }
    if ((tag == detail::KunlunDtypeTag(DataType::kFloat16) ||
         tag == detail::KunlunDtypeTag(DataType::kBFloat16)) &&
        input.ndim() >= 2 && input.ndim() <= 8 && out.ndim() == input.ndim()) {
      bool outer_one = true;
      for (std::size_t i = 0; i + 2 < input.ndim(); ++i) {
        if (input.size(i) != 1 || out.size(i) != 1) {
          outer_one = false;
          break;
        }
      }
      const std::size_t nd = input.ndim();
      const long long cols = static_cast<long long>(input.size(nd - 1));
      const long long rows = static_cast<long long>(input.size(nd - 2));
      const long long in_rs = static_cast<long long>(input.stride(nd - 2));
      const long long out_rs = static_cast<long long>(out.stride(nd - 2));
      if (outer_one && cols % 4 == 0 && input.stride(nd - 1) == 1 &&
          out.stride(nd - 1) == 1 && in_rs % 4 == 0 && out_rs % 4 == 0) {
        kunlun_launch::LaunchSigmoidRows(tag, out.data(), input.data(),
                                         static_cast<unsigned long long>(rows),
                                         static_cast<unsigned long long>(cols),
                                         in_rs, out_rs, stream);
        return;
      }
    }
    if (ndim_ > 8) {
      assert(false && "kunlun sigmoid: rank exceeds 8");
    }
    kunlun_launch::LaunchSigmoidStrided(
        tag, out.data(), input.data(),
        reinterpret_cast<const unsigned long long*>(d_out_shape_),
        reinterpret_cast<const unsigned long long*>(d_input_shape_),
        reinterpret_cast<const long long*>(d_out_strides_),
        reinterpret_cast<const long long*>(d_input_strides_),
        (unsigned long long)output_size_, ndim_, is_out_contiguous_,
        is_input_contiguous_, stream);
  }

 private:
  std::byte* d_metadata_{nullptr};
  Tensor::Size* d_input_shape_{nullptr};
  Tensor::Size* d_out_shape_{nullptr};
  Tensor::Stride* d_input_strides_{nullptr};
  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
