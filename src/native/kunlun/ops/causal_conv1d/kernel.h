#ifndef INFINI_OPS_KUNLUN_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_KUNLUN_CAUSAL_CONV1D_KERNEL_H_

#include <limits>
#include <stdexcept>

#include "base/causal_conv1d.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"

namespace infini::ops {

// Kunlun causal conv1d: K4 taps with a 3-slot history per (request,
// channel) lane (see kernel.xpu). Supports cu_seqlens packing and slot
// indices into the conv-state pool.
template <>
class Operator<CausalConv1d, Device::Type::kKunlun> : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;

  bool capture_safe() const override { return false; }

  static bool supports(const Tensor qkv, const Tensor weight,
                       Tensor conv_state, const std::optional<Tensor> bias,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_conv_state) {
    (void)bias; (void)cu_seqlens; (void)initial_state_indices;
    (void)final_state_indices; (void)out; (void)final_conv_state;
    if (qkv.dtype() != DataType::kBFloat16 &&
        qkv.dtype() != DataType::kFloat16 &&
        qkv.dtype() != DataType::kFloat32) {
      return false;
    }
    return weight.shape()[2] == 4 && conv_state.shape()[2] == 3;
  }

  Operator(const Tensor qkv, const Tensor weight, Tensor conv_state,
           const std::optional<Tensor> bias,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_conv_state)
      : CausalConv1d(qkv, weight, conv_state, bias, cu_seqlens,
                     initial_state_indices, final_state_indices, out,
                     final_conv_state) {
    if (weight.shape()[2] != 4 || conv_state.shape()[2] != 3)
      throw std::invalid_argument(
          "kunlun causal conv requires K4 and state_len3");
    if (requests_ >= (size_t)std::numeric_limits<int32_t>::max() / 65536)
      throw std::invalid_argument("causal conv lane extent exceeds int32");
    const auto st = [&](size_t i, size_t ax) {
      return static_cast<int>(metadata_[i]->strides()[ax]);
    };
    int s[15]{};
    s[0] = st(0, 0); s[1] = st(0, 1); s[2] = st(0, 2);   // qkv
    s[3] = st(1, 0); s[5] = st(1, 2);                    // weight
    s[6] = st(2, 0); s[7] = st(2, 1); s[8] = st(2, 2);   // conv_state
    if (bias) s[9] = st(3, 0);
    if (final_conv_state) {
      s[12] = st(8, 0); s[13] = st(8, 1); s[14] = st(8, 2);
    } else {
      s[12] = s[6]; s[13] = s[7]; s[14] = s[8];
    }
    for (int i = 0; i < 15; ++i) p_.strides[i] = s[i];
    p_.cu_i64 = cu_seqlens && cu_seqlens->dtype() == DataType::kInt64;
    p_.init_i64 = initial_state_indices &&
                  initial_state_indices->dtype() == DataType::kInt64;
    p_.fin_i64 = final_state_indices &&
                 final_state_indices->dtype() == DataType::kInt64;
    p_.packed = cu_seqlens.has_value();
  }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    const int tag = detail::KunlunDtypeTag(qkv.dtype());
    kunlun_launch::LaunchCausalConvK4(
        tag, out.data(), final_conv_state ? final_conv_state->data()
                                          : conv_state.data(),
        conv_state.data(), qkv.data(), weight.data(),
        bias ? bias->data() : nullptr,
        cu_seqlens ? cu_seqlens->data() : nullptr,
        initial_state_indices ? initial_state_indices->data() : nullptr,
        final_state_indices ? final_state_indices->data() : nullptr,
        p_.strides,
        0, 0, p_.cu_i64, p_.init_i64, p_.fin_i64, p_.packed,
        static_cast<int>(channels_), static_cast<int>(tokens_),
        static_cast<int>(requests_), static_cast<int>(pool_),
        stream_ ? stream_ : nullptr);
  }

 private:
  struct {
    int strides[15];
    bool cu_i64, init_i64, fin_i64, packed;
  } p_{};
};

}  // namespace infini::ops

#endif
