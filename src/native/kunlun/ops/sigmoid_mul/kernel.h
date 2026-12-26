#ifndef INFINI_OPS_KUNLUN_SIGMOID_MUL_KERNEL_H_
#define INFINI_OPS_KUNLUN_SIGMOID_MUL_KERNEL_H_

#include <stdexcept>

#include "base/sigmoid_mul.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchSigmoidMul(int tag, void* out, const void* input, const void* gate,
                      unsigned long long rows, unsigned long long heads,
                      unsigned long long dim, long long gate_group_stride,
                      long long gate_head_stride, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Fuses attention's sigmoid(gate) * output tail. The gate is a strided slice
// of the fused QKV projection (head stride 2*dim), input/out are contiguous.
template <>
class Operator<SigmoidMul, Device::Type::kKunlun> : public SigmoidMul {
 public:
  using SigmoidMul::SigmoidMul;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor gate, Tensor out) {
    (void)out;
    if (input.dtype() != DataType::kFloat32 &&
        input.dtype() != DataType::kFloat16 &&
        input.dtype() != DataType::kBFloat16) {
      return false;
    }
    return input.stride(-1) == 1 && gate.stride(-1) == 1;
  }

  void operator()(const Tensor input, const Tensor gate,
                  Tensor out) const override {
    if (rows_ == 0 || heads_ == 0 || dim_ == 0) {
      return;
    }
    const int tag = detail::KunlunDtypeTag(input.dtype());
    kunlun_launch::LaunchSigmoidMul(
        tag, out.data(), input.data(), gate.data(),
        static_cast<unsigned long long>(rows_),
        static_cast<unsigned long long>(heads_),
        static_cast<unsigned long long>(dim_), gate_group_stride_,
        gate_head_stride_, stream_ ? stream_ : nullptr);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_SIGMOID_MUL_KERNEL_H_
