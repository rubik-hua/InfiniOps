#ifndef INFINI_OPS_KUNLUN_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_KUNLUN_RECURRENT_GATED_DELTA_RULE_KERNEL_H_

#include <limits>
#include <stdexcept>

#include "base/recurrent_gated_delta_rule.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"

namespace infini::ops {

// Kunlun single-token (decode) gated delta rule: the shared CUDA decode
// kernel re-expressed for the cluster/core model (see kernel.xpu). The
// gate tensors share the data dtype on this backend.
template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kKunlun>
    : public RecurrentGatedDeltaRule {
 public:
  using RecurrentGatedDeltaRule::RecurrentGatedDeltaRule;

  bool capture_safe() const override { return false; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state,
                       bool use_qk_l2norm) {
    (void)k;
    (void)v;
    (void)beta;
    (void)initial_state;
    (void)final_state_indices;
    (void)final_state;
    (void)use_qk_l2norm;
    if (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat16 &&
        q.dtype() != DataType::kFloat32) {
      return false;
    }
    // Gates may share the data dtype or be f32 (the fused-gating output).
    if (g.dtype() != q.dtype() && g.dtype() != DataType::kFloat32) {
      return false;
    }
    // q/k share geometry; the kernel needs the innermost axis contiguous
    // (checked at construction) and Dk within the shared q/k staging.
    return q.shape()[3] == 64 || q.shape()[3] == 128;
  }

  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state,
                                initial_state_indices, final_state_indices,
                                out, final_state, use_qk_l2norm) {
    if (q.shape()[1] != 1) {
      throw std::invalid_argument(
          "kunlun recurrent delta requires single-token decode (T=1)");
    }
    if (D_ != 64 && D_ != 128) {
      throw std::invalid_argument(
          "kunlun recurrent delta requires Dk=Dv of 64 or 128");
    }
    if (v.shape()[3] != D_) {
      throw std::invalid_argument("kunlun recurrent delta requires Dv == Dk");
    }
    if (g.dtype() != q.dtype() && g.dtype() != DataType::kFloat32) {
      throw std::invalid_argument(
          "kunlun recurrent delta requires gate dtype == data dtype or f32");
    }
    if (B_ >= 65536) {
      throw std::invalid_argument(
          "kunlun recurrent delta batch extent unsupported");
    }
    // Innermost contiguous (the kernel indexes the last axis implicitly).
    for (const auto i : {size_t{0}, size_t{1}, size_t{2}, size_t{5}, size_t{8}}) {
      if (metadata_[i] && metadata_[i]->numel() &&
          metadata_[i]->strides()[3] != 1) {
        throw std::invalid_argument(
            "kunlun recurrent delta innermost data dimension must be contiguous");
      }
    }
    p_.pool = static_cast<int>(pool_);
    p_.Hk = static_cast<int>(Hk_);
    p_.ratio = static_cast<int>(Hv_ / Hk_);
    p_.Dk = static_cast<int>(D_);
    p_.Dv = static_cast<int>(v.shape()[3]);
    p_.Hv_rows = static_cast<int>(B_ * Hv_);
    p_.norm = norm_;
    p_.indexed =
        metadata_[6].has_value() || metadata_[7].has_value();
    p_.initial_i64 = metadata_[6] && metadata_[6]->dtype() == DataType::kInt64;
    p_.final_i64 = metadata_[7] && metadata_[7]->dtype() == DataType::kInt64;
    p_.initial_k_stride = static_cast<long long>(initial_state.strides()[3]);
    p_.final_k_stride =
        final_state ? static_cast<long long>(final_state->strides()[3])
                    : p_.initial_k_stride;
    // Pack the first-3 strides of the eight indexable tensors into the
    // by-value layout (tensors 6/7 are the index vectors, not addressed by
    // stride). Element offsets stay far below int32 range for the shapes
    // the wrapper admits; a device pointer member in the layout would
    // fault inside the kernel (measured reason[4] on the P800).
    for (size_t i = 0; i < metadata_.size(); ++i) {
      for (size_t j = 0; j < 3; ++j) {
        p_.strides[i * 3 + j] =
            metadata_[i] && j < metadata_[i]->strides().size()
                ? static_cast<int>(metadata_[i]->strides()[j])
                : 0;
      }
    }
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state,
                  bool use_qk_l2norm) const override {
    (void)use_qk_l2norm;
    const int tag = detail::KunlunDtypeTag(q.dtype());
    const int gate_tag = detail::KunlunDtypeTag(g.dtype());
    kunlun_launch::LaunchRecurrentGdn(
        tag, gate_tag, out.data(), initial_state.data(),
        final_state ? final_state->data() : initial_state.data(), q.data(),
        k.data(), v.data(), g.data(), beta.data(),
        initial_state_indices ? initial_state_indices->data() : nullptr,
        final_state_indices ? final_state_indices->data() : nullptr,
        p_.strides,
        p_.initial_k_stride, p_.final_k_stride, p_.initial_i64, p_.final_i64,
        p_.norm, p_.indexed, p_.pool, p_.Hk, p_.ratio, p_.Dk, p_.Dv,
        p_.Hv_rows, stream_ ? stream_ : nullptr);
  }

 private:
  struct {
    // First-3 strides of all ten metadata slots, by value (int32; slots
    // 6/7 are the index vectors and stay zero): the XTDK kernel faults
    // when dereferencing a device pointer stored in a by-value kernel
    // argument (measured reason[4]), and int32 offsets cover every pool
    // extent the wrapper admits.
    int strides[30];
    long long initial_k_stride, final_k_stride;
    bool initial_i64, final_i64, norm, indexed;
    int pool, Hk, ratio, Dk, Dv, Hv_rows;
  } p_{};
};

}  // namespace infini::ops

#endif
