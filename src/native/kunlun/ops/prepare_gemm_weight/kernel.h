#ifndef INFINI_OPS_KUNLUN_PREPARE_GEMM_WEIGHT_KERNEL_H_
#define INFINI_OPS_KUNLUN_PREPARE_GEMM_WEIGHT_KERNEL_H_

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "base/prepare_gemm_weight.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/vendor_infer.h"
#include "native/kunlun/xbf16_unit_scale.h"
#include "native/kunlun/xbf16_weight_cache.h"

namespace infini::ops {

// Rewrite a contiguous bf16 weight buffer in place into xbfloat16 storage and
// register its per-tensor scale for the xbf16 GEMM path. Runs once during
// weight post-loading on a plain stream (not graph capture safe).
template <>
class Operator<PrepareGemmWeight, Device::Type::kKunlun>
    : public PrepareGemmWeight {
 public:
  using PrepareGemmWeight::PrepareGemmWeight;

  bool capture_safe() const override { return false; }

  static bool supports(const Tensor weight) {
    if (weight.dtype() != DataType::kBFloat16 || weight.ndim() != 2 ||
        !weight.IsContiguous() || weight.numel() == 0) {
      return false;
    }
    // findmax/init_te carry a 32-bit element count in their device launch.
    return weight.numel() <= static_cast<std::size_t>(INT32_MAX);
  }

  void operator()(const Tensor weight) const override {
    if (!weight.data() || weight.numel() == 0) {
      return;
    }
    (void)kunlun_xbf16::EnsureUnitScale(weight.device());
    if (kunlun_xbf16::LookupScale(weight.data(), weight.device(),
                                  weight.numel()) != nullptr) {
      return;  // already packed; packing is not idempotent
    }
    using Backend = Runtime<Device::Type::kKunlun>;
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    auto* ctx = kunlun_vendor::BindStream(stream);
    void* scale = nullptr;
    void* max_tmp = nullptr;
    if (Backend::Malloc(&scale, sizeof(float)) != Backend::kSuccess) {
      throw std::runtime_error(
          "kunlun prepare gemm weight: scale allocation failed");
    }
    if (Backend::Malloc(&max_tmp, sizeof(float)) != Backend::kSuccess) {
      Backend::Free(scale);
      throw std::runtime_error(
          "kunlun prepare gemm weight: max allocation failed");
    }
    const auto len = static_cast<int64_t>(weight.numel());
    int rc = vendor_xblas_findmax_bf16(ctx, weight.data(),
                                       static_cast<float*>(max_tmp), len);
    if (rc == 0) {
      rc = vendor_xblas_init_te_bf16(
          ctx, weight.data(), static_cast<const float*>(max_tmp),
          const_cast<void*>(weight.data()), static_cast<float*>(scale), len);
    }
    // Drain before releasing the temporary and before the caller's model can
    // issue a GEMM against the repacked buffer.
    xpu_wait(stream);
    Backend::Free(max_tmp);
    if (rc != 0) {
      Backend::Free(scale);
      throw std::runtime_error(
          "kunlun prepare gemm weight: vendor init failed rc=" +
          std::to_string(rc));
    }
    kunlun_xbf16::RegisterWeight(weight.data(), weight.device(), weight.numel(),
                                 scale);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_PREPARE_GEMM_WEIGHT_KERNEL_H_
