#ifndef INFINI_OPS_BASE_FUSED_RECURRENT_GATED_DELTA_RULE_PACKED_DECODE_H_
#define INFINI_OPS_BASE_FUSED_RECURRENT_GATED_DELTA_RULE_PACKED_DECODE_H_

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "operator.h"

namespace infini::ops {

// Single-token packed Gated DeltaNet decode:
//   mixed_qkv: [B, T, 2*H*K + HV*V] with q, k, v packed contiguously
//   a, b:      [B, T, HV] raw pre-activation gate inputs
//   A_log, dt_bias: [HV], A_log in f32 and dt_bias in the a/b dtype
//   state:     [pool, HV, V, K] (is_h0_transposed) or [pool, HV, K, V]
//   state_indices: [B] int32 slot ids, updated in place
//   out:       [B, T, HV, V]
// The kernel applies q/k L2 normalization (when use_qk_l2norm), softplus
// gating (softplus_beta, softplus_threshold), sigmoid beta, and the delta
// recurrence on the indexed state slot in one step. The initial and final
// state slot are the same, as in decode KV-cache indexing.
class FusedRecurrentGatedDeltaRulePackedDecode
    : public Operator<FusedRecurrentGatedDeltaRulePackedDecode> {
 public:
  FusedRecurrentGatedDeltaRulePackedDecode(
      Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias,
      Tensor state, Tensor state_indices, float softplus_beta,
      float softplus_threshold, float scale, bool use_qk_l2norm,
      bool is_h0_transposed, Tensor out)
      : softplus_beta_(softplus_beta),
        softplus_threshold_(softplus_threshold),
        scale_(scale),
        use_qk_l2norm_(use_qk_l2norm),
        is_h0_transposed_(is_h0_transposed),
        metadata_{mixed_qkv, a, b, A_log, dt_bias, state, state_indices, out} {
    Validate(metadata_, is_h0_transposed_);
    device_ = mixed_qkv.device();
    B_ = mixed_qkv.shape()[0];
    T_ = mixed_qkv.shape()[1];
    Hv_ = state.shape()[1];
    K_ = is_h0_transposed_ ? state.shape()[3] : state.shape()[2];
    V_ = is_h0_transposed_ ? state.shape()[2] : state.shape()[3];
    const size_t qkv_dim = mixed_qkv.shape()[2];
    const size_t qk_dim = 2 * K_;
    assert(qkv_dim >= Hv_ * V_ && (qkv_dim - Hv_ * V_) % qk_dim == 0 &&
           "packed decode qkv width mismatch");
    H_ = (qkv_dim - Hv_ * V_) / qk_dim;
    pool_ = state.shape()[0];
  }

  virtual void operator()(Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log,
                          Tensor dt_bias, Tensor state, Tensor state_indices,
                          float softplus_beta, float softplus_threshold,
                          float scale, bool use_qk_l2norm,
                          bool is_h0_transposed, Tensor out) const = 0;

 protected:
  using Views = std::array<Tensor, 8>;

  static bool floating(DataType dtype) {
    return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
           dtype == DataType::kFloat32;
  }

  static void Validate(const Views& t, bool is_h0_transposed) {
    const auto& mixed_qkv = t[0];
    const auto& a = t[1];
    const auto& b = t[2];
    const auto& A_log = t[3];
    const auto& dt_bias = t[4];
    const auto& state = t[5];
    const auto& indices = t[6];
    const auto& out = t[7];
    for (size_t i = 0; i < t.size(); ++i) {
      assert(t[i].device() == mixed_qkv.device() &&
             "packed decode device mismatch");
    }
    assert(floating(mixed_qkv.dtype()) && floating(a.dtype()) &&
           floating(state.dtype()) && A_log.dtype() == DataType::kFloat32 &&
           "packed decode dtype mismatch");
    assert(b.dtype() == a.dtype() && dt_bias.dtype() == a.dtype() &&
           out.dtype() == mixed_qkv.dtype() &&
           "packed decode gate/output dtype mismatch");
    assert(indices.dtype() == DataType::kInt32 &&
           "packed decode indices must be int32");
    assert(mixed_qkv.ndim() == 3 && a.ndim() == 3 && b.ndim() == 3 &&
           A_log.ndim() == 1 && dt_bias.ndim() == 1 && state.ndim() == 4 &&
           indices.ndim() == 1 && out.ndim() == 4 &&
           "packed decode rank mismatch");
    const auto B = mixed_qkv.shape()[0];
    const auto T = mixed_qkv.shape()[1];
    const auto qkv_dim = mixed_qkv.shape()[2];
    const auto Hv = state.shape()[1];
    const auto K = is_h0_transposed ? state.shape()[3] : state.shape()[2];
    const auto V = is_h0_transposed ? state.shape()[2] : state.shape()[3];
    assert(B > 0 && T > 0 && Hv > 0 && K > 0 && V > 0 && state.shape()[0] > 0 &&
           "packed decode zero extent");
    assert((a.shape() == Tensor::Shape{B, T, Hv} &&
            b.shape() == a.shape() &&
            out.shape() == Tensor::Shape{B, T, Hv, V} &&
            A_log.shape() == Tensor::Shape{Hv} &&
            dt_bias.shape() == Tensor::Shape{Hv} &&
            indices.shape() == Tensor::Shape{B} && indices.numel() == B) &&
           "packed decode shape mismatch");
    assert(qkv_dim > Hv * V && (qkv_dim - Hv * V) % (2 * K) == 0 &&
           "packed decode packed-qkv width mismatch");
    assert(state.IsContiguous() && A_log.IsContiguous() &&
           dt_bias.IsContiguous() && indices.IsContiguous() &&
           "packed decode requires contiguous weights/state/indices");
    const auto row_contig = [](const Tensor& x, size_t last_dim) {
      if (x.stride(x.ndim() - 1) != 1) {
        return false;
      }
      if (x.numel() == last_dim) {
        return true;
      }
      size_t expected = last_dim;
      for (size_t ax = x.ndim() - 1; ax-- > 0;) {
        if (x.shape()[ax] > 1 && x.stride(ax) != expected) {
          return false;
        }
        expected *= x.shape()[ax];
      }
      return true;
    };
    assert(row_contig(mixed_qkv, qkv_dim) && row_contig(a, Hv) &&
           row_contig(b, Hv) && out.IsContiguous() &&
           "packed decode requires contiguous data rows and output");
  }

  Device device_;

  float softplus_beta_{1.0f};
  float softplus_threshold_{20.0f};
  float scale_{0.0f};
  bool use_qk_l2norm_{true};
  bool is_h0_transposed_{true};
  size_t B_{0}, T_{0}, H_{0}, Hv_{0}, K_{0}, V_{0}, pool_{0};

  const Views metadata_;
};

}  // namespace infini::ops

#endif
