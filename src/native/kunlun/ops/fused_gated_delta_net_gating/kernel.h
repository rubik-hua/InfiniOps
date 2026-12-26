#ifndef INFINI_OPS_KUNLUN_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_
#define INFINI_OPS_KUNLUN_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_

#include <array>
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "base/fused_gated_delta_net_gating.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchGating(int tag, void* g, void* betao, const void* A_log,
                  const void* a, const void* b, const void* dt_bias, int a_b,
                  int a_s, int a_h, int total, int hidden, int seq, float beta,
                  float threshold, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun fused gating: element-wise softplus/sigmoid family (see kernel.xpu).
// a/b/A_log/dt_bias share the data dtype; g and beta_output are f32.
template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kKunlun>
    : public FusedGatedDeltaNetGating {
 public:
  using FusedGatedDeltaNetGating::FusedGatedDeltaNetGating;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor A_log, const Tensor a, const Tensor b,
                       const Tensor dt_bias, float beta, float threshold,
                       Tensor g, Tensor beta_output) {
    (void)beta;
    (void)threshold;
    (void)beta_output;
    if (a.dtype() != DataType::kBFloat16 && a.dtype() != DataType::kFloat16 &&
        a.dtype() != DataType::kFloat32) {
      return false;
    }
    if (g.dtype() != DataType::kFloat32 ||
        beta_output.dtype() != DataType::kFloat32) {
      return false;
    }
    // int32 element offsets cover every extent the wrapper admits.
    return true;
  }

  Operator(const Tensor A_log, const Tensor a, const Tensor b,
           const Tensor dt_bias, float beta, float threshold, Tensor g,
           Tensor beta_output)
      : FusedGatedDeltaNetGating(A_log, a, b, dt_bias, beta, threshold, g,
                                 beta_output) {
    if (total_ >= (size_t)std::numeric_limits<int32_t>::max())
      throw std::invalid_argument("gating element extent exceeds int32");
    for (const auto i : {size_t{1}, size_t{2}, size_t{4}, size_t{5}}) {
      if (metadata_[i].numel() && metadata_[i].strides().size() < 3)
        throw std::invalid_argument("gating requires 3-D a/b/g/beta_output");
    }
    // Strides of a (slot 1); b/g/beta_output are contiguous f32 outputs or
    // same-shape tensors — validated contiguous above via broadcast checks.
    p_.a_b = static_cast<int>(a.strides()[0]);
    p_.a_s = static_cast<int>(a.strides()[1]);
    p_.a_h = static_cast<int>(a.strides()[2]);
    p_.total = static_cast<int>(total_);
    p_.hidden = static_cast<int>(hidden_);
    p_.seq = static_cast<int>(seq_);
    p_.beta = beta_;
    p_.threshold = threshold_;
  }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    const std::array<Tensor, 6> tensors{A_log, a, b, dt_bias, g, beta_output};
    for (size_t i = 0; i < tensors.size(); ++i) {
      assert(std::equal_to<Tensor>{}(tensors[i], metadata_[i]) &&
             "gating metadata changed after Make");
    }
    assert((!std::memcmp(&beta, &beta_, sizeof(float)) &&
            !std::memcmp(&threshold, &threshold_, sizeof(float))) &&
           "gating attributes changed after Make");
    const int tag = detail::KunlunDtypeTag(a.dtype());
    kunlun_launch::LaunchGating(
        tag, g.data(), beta_output.data(), A_log.data(), a.data(), b.data(),
        dt_bias.data(), p_.a_b, p_.a_s, p_.a_h, p_.total, p_.hidden, p_.seq,
        p_.beta, p_.threshold, stream_ ? stream_ : nullptr);
  }

 private:
  struct {
    int a_b, a_s, a_h;
    int total, hidden, seq;
    float beta, threshold;
  } p_{};
};

}  // namespace infini::ops

#endif
