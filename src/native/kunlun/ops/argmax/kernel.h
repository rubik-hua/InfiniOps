#ifndef INFINI_OPS_KUNLUN_ARGMAX_KERNEL_H_
#define INFINI_OPS_KUNLUN_ARGMAX_KERNEL_H_

#include <cassert>
#include <stdexcept>

#include "base/argmax.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/scratch_cache.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchArgmaxTwoStage(int tag, void* out, const void* in, int dim,
                          void* partial_val, void* partial_idx,
                          unsigned int splits, void* stream);

void LaunchArgmax(int tag, void* out, const void* in, unsigned int rows,
                  int dim, long long row_stride, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun argmax: full-row reduction (dim = nullopt) or last-dim reduction on
// rank-2 inputs; output int64; ties resolve to the smallest index.
template <>
class Operator<Argmax, Device::Type::kKunlun> : public Argmax {
 public:
  using Argmax::Argmax;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const std::optional<int64_t> dim,
                       const bool keepdim, const Tensor out) {
    if (!input.IsContiguous() || !out.IsContiguous() || keepdim) return false;
    if (out.dtype() != DataType::kInt64) return false;
    if (input.dtype() != DataType::kFloat32 &&
        input.dtype() != DataType::kFloat16 &&
        input.dtype() != DataType::kBFloat16)
      return false;
    if (input.ndim() == 1) {
      return !dim.has_value() && out.ndim() == 0;
    }
    if (input.ndim() == 2) {
      return (!dim.has_value() || dim == 1) && out.ndim() == 1 &&
             out.shape()[0] == input.shape()[0];
    }
    return false;
  }

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  const bool keepdim, Tensor out) const override {
    assert(supports(input, dim, keepdim, out) &&
           "kunlun argmax: unsupported shape/dtype (1D-2D contiguous only)");
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    const int tag = detail::KunlunDtypeTag(input_type_);
    const unsigned long long rows =
        input.ndim() == 2 ? (unsigned long long)input.shape()[0] : 1ULL;
    const int width = (int)input.shape().back();
    // Large single-row reductions (LM-head vocab) spread across clusters
    // with a two-stage reduction; the single-cluster kernel is ~50x slower
    // at vocab=248320.
    if (rows == 1 && width >= 8192) {
      unsigned int splits = 12u;
      if (splits > 255u) splits = 255u;
      if (splits > (unsigned int)width) splits = (unsigned int)width;
      if (splits < 1u) splits = 1u;
      void* pv = kunlun_scratch::Acquire(stream, splits * sizeof(unsigned int),
                                         "argmax_pv");
      int* pi = static_cast<int*>(
          kunlun_scratch::Acquire(stream, splits * sizeof(int), "argmax_pi"));
      if (pv != nullptr && pi != nullptr) {
        kunlun_launch::LaunchArgmaxTwoStage(tag, out.data(), input.data(),
                                            width, pv, pi, splits, stream);
        return;
      }
    }
    kunlun_launch::LaunchArgmax(tag, out.data(), input.data(),
                                (unsigned int)rows, width, (long long)width,
                                stream);
  }
};

}  // namespace infini::ops

#endif
