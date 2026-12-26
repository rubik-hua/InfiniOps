#ifndef INFINI_OPS_KUNLUN_FUSED_RECURRENT_GATED_DELTA_RULE_PACKED_DECODE_KERNEL_H_
#define INFINI_OPS_KUNLUN_FUSED_RECURRENT_GATED_DELTA_RULE_PACKED_DECODE_KERNEL_H_

#include <stdexcept>
#include <string>

#include "base/fused_recurrent_gated_delta_rule_packed_decode.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/vendor_infer.h"

namespace infini::ops {

// Kunlun packed GDN decode calls the vendor
// infer_ops::fused_recurrent_gated_delta_rule_packed_decode kernels from
// libapiinfer (the same entry point sglang's default decode path uses):
// packed q/k/v split, qk L2 norm, softplus gating, sigmoid beta and the
// indexed-state recurrence execute in one kernel, with bf16/f16
// activations and an f32 (or f16) state pool.
template <>
class Operator<FusedRecurrentGatedDeltaRulePackedDecode,
               Device::Type::kKunlun>
    : public FusedRecurrentGatedDeltaRulePackedDecode {
 public:
  using FusedRecurrentGatedDeltaRulePackedDecode::
      FusedRecurrentGatedDeltaRulePackedDecode;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor mixed_qkv, const Tensor a, const Tensor b,
                       const Tensor A_log, const Tensor dt_bias,
                       const Tensor state, const Tensor state_indices,
                       float softplus_beta, float softplus_threshold,
                       float scale, bool use_qk_l2norm,
                       bool is_h0_transposed, Tensor out) {
    (void)b;
    (void)dt_bias;
    (void)state_indices;
    (void)softplus_beta;
    (void)softplus_threshold;
    (void)scale;
    (void)use_qk_l2norm;
    (void)is_h0_transposed;
    (void)out;
    if (mixed_qkv.dtype() != DataType::kBFloat16 &&
        mixed_qkv.dtype() != DataType::kFloat16) {
      return false;
    }
    if (a.dtype() != mixed_qkv.dtype() &&
        a.dtype() != DataType::kFloat32) {
      return false;
    }
    if (A_log.dtype() != DataType::kFloat32) {
      return false;
    }
    return state.dtype() == DataType::kFloat32 ||
           state.dtype() == DataType::kFloat16;
  }

  void operator()(Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log,
                  Tensor dt_bias, Tensor state, Tensor state_indices,
                  float softplus_beta, float softplus_threshold, float scale,
                  bool use_qk_l2norm, bool is_h0_transposed,
                  Tensor out) const override {
    auto* ctx = kunlun_vendor::BindStream(stream_ ? stream_ : nullptr);
    if (ctx == nullptr) {
      throw std::runtime_error(
          "kunlun packed decode: vendor context unavailable");
    }
    const int q_tag = detail::KunlunDtypeTag(mixed_qkv.dtype());
    const int g_tag = detail::KunlunDtypeTag(a.dtype());
    const int h_tag = detail::KunlunDtypeTag(state.dtype());
    const auto Q_f16 = kunlun_vendor::kTagF16;
    const auto Q_bf16 = kunlun_vendor::kTagBF16;
    const auto G_f16 = kunlun_vendor::kTagF16;
    const auto G_f32 = kunlun_vendor::kTagF32;
    const auto G_bf16 = kunlun_vendor::kTagBF16;
    const auto H_f16 = kunlun_vendor::kTagF16;
    const auto H_f32 = kunlun_vendor::kTagF32;
    void* fn = nullptr;
    if (q_tag == Q_f16 && g_tag == G_f16 && h_tag == H_f32) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_f16_f16_f32);
    } else if (q_tag == Q_f16 && g_tag == G_f32 && h_tag == H_f32) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_f16_f32_f32);
    } else if (q_tag == Q_f16 && g_tag == G_f16 && h_tag == H_f16) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_f16_f16_f16);
    } else if (q_tag == Q_f16 && g_tag == G_f32 && h_tag == H_f16) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_f16_f32_f16);
    } else if (q_tag == Q_bf16 && g_tag == G_bf16 && h_tag == H_f32) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_bf16_bf16_f32);
    } else if (q_tag == Q_bf16 && g_tag == G_f32 && h_tag == H_f32) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_bf16_f32_f32);
    } else if (q_tag == Q_bf16 && g_tag == G_bf16 && h_tag == H_f16) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_bf16_bf16_f16);
    } else if (q_tag == Q_bf16 && g_tag == G_f32 && h_tag == H_f16) {
      fn = reinterpret_cast<void*>(&vendor_packed_decode_bf16_f32_f16);
    }
    if (fn == nullptr) {
      throw std::invalid_argument(
          "kunlun packed decode: unsupported dtype combination");
    }
    using PackedDecodeFn = int (*)(
        kunlun_vendor::Context*, const void*, const void*, const void*,
        const void*, const void*, void*, void*, const int*, const int*, float,
        float, float, long, long, long, long, long, long, long, long, bool,
        bool, bool, bool, long, bool, void*, void*, void*, void*, long, long,
        long, long, long);
    const auto decode_fn = reinterpret_cast<PackedDecodeFn>(fn);
    const int rc = decode_fn(
        ctx, A_log.data(), a.data(), dt_bias.data(), mixed_qkv.data(),
        b.data(), out.data(), state.data(),
        static_cast<const int*>(state_indices.data()), nullptr, softplus_beta,
        softplus_threshold, scale, static_cast<long>(B_), static_cast<long>(T_),
        static_cast<long>(B_), static_cast<long>(H_), static_cast<long>(Hv_),
        static_cast<long>(K_), static_cast<long>(V_),
        static_cast<long>(state.shape()[0]), true, use_qk_l2norm, false,
        is_h0_transposed, static_cast<long>(state.stride(0)), false, nullptr,
        nullptr, nullptr, nullptr, 0, 0, 0, 0, 0);
    if (rc != 0) {
      throw std::runtime_error(
          "kunlun packed decode: vendor kernel failed rc=" +
          std::to_string(rc));
    }
  }
};

}  // namespace infini::ops

#endif
