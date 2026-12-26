#ifndef INFINI_OPS_KUNLUN_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_KUNLUN_CAUSAL_CONV1D_KERNEL_H_

#include <limits>
#include <stdexcept>

#include "base/causal_conv1d.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchCausalConvK4(int tag, void* out, void* final_state, void* state,
                        const void* qkv, const void* weight, const void* bias,
                        const void* cu_seqlens, const void* init_indices,
                        const void* final_indices, const int* strides,
                        long long init_k_stride, long long final_k_stride,
                        bool cu_i64, bool init_i64, bool fin_i64, bool packed,
                        int channels, int tokens, int requests, int pool,
                        bool act_silu = false, void* stream = nullptr);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun causal conv1d: K4 taps with a 3-slot history per (request,
// channel) lane (see kernel.xpu). Supports cu_seqlens packing and slot
// indices into the conv-state pool.
template <>
class Operator<CausalConv1d, Device::Type::kKunlun> : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor qkv, const Tensor weight, Tensor conv_state,
                       const std::optional<Tensor> bias,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       bool apply_silu, Tensor out,
                       std::optional<Tensor> final_conv_state) {
    (void)bias;
    (void)cu_seqlens;
    (void)initial_state_indices;
    (void)final_state_indices;
    (void)apply_silu;
    (void)out;
    (void)final_conv_state;
    if (qkv.dtype() != DataType::kBFloat16 &&
        qkv.dtype() != DataType::kFloat16 &&
        qkv.dtype() != DataType::kFloat32) {
      return false;
    }
    if (weight.shape()[2] != 4 || conv_state.ndim() != 3 ||
        qkv.ndim() != 3) {
      return false;
    }
    const size_t channels = qkv.shape()[2];
    const bool channel_major = conv_state.shape()[1] == channels &&
                               conv_state.shape()[2] == 3;
    const bool time_major = conv_state.shape()[1] == 3 &&
                            conv_state.shape()[2] == channels;
    return channel_major || time_major;
  }

  Operator(const Tensor qkv, const Tensor weight, Tensor conv_state,
           const std::optional<Tensor> bias,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, bool apply_silu,
           Tensor out, std::optional<Tensor> final_conv_state)
      : CausalConv1d(qkv, weight, conv_state, bias, cu_seqlens,
                     initial_state_indices, final_state_indices, apply_silu,
                     out, final_conv_state),
        apply_silu_(apply_silu) {
    if (weight.shape()[2] != 4 || conv_state.ndim() != 3)
      throw std::invalid_argument(
          "kunlun causal conv requires K4 and state_len3");
    const auto state_channel_major =
        conv_state.shape()[1] == channels_ && conv_state.shape()[2] == 3;
    const auto state_time_major =
        conv_state.shape()[1] == 3 && conv_state.shape()[2] == channels_;
    if (!state_channel_major && !state_time_major) {
      throw std::invalid_argument(
          "kunlun causal conv state must be [pool, C, 3] or [pool, 3, C]");
    }
    const bool state_is_time_major = !state_channel_major && state_time_major;
    if (requests_ >= (size_t)std::numeric_limits<int32_t>::max() / 65536)
      throw std::invalid_argument("causal conv lane extent exceeds int32");
    const auto st = [&](size_t i, size_t ax) {
      return static_cast<int>(metadata_[i]->strides()[ax]);
    };
    int s[18]{};
    s[0] = st(0, 0);
    s[1] = st(0, 1);
    s[2] = st(0, 2);  // qkv
    s[3] = st(1, 0);
    s[5] = st(1, 2);  // weight
    s[6] = st(2, 0);  // pool stride
    s[7] = state_is_time_major ? st(2, 2) : st(2, 1);  // channel stride
    s[8] = state_is_time_major ? st(2, 1) : st(2, 2);  // time stride
    if (bias) s[9] = st(3, 0);
    if (final_conv_state) {
      const auto& fs = *final_conv_state;
      const bool fs_channel_major =
          fs.shape()[1] == channels_ && fs.shape()[2] == 3;
      const bool fs_time_major =
          !fs_channel_major && fs.shape()[1] == 3 && fs.shape()[2] == channels_;
      s[12] = st(8, 0);
      s[13] = fs_time_major ? st(8, 2) : st(8, 1);
      s[14] = fs_time_major ? st(8, 1) : st(8, 2);
    } else {
      s[12] = s[6];
      s[13] = s[7];
      s[14] = s[8];
    }
    // Output layout is independent of the input view (packed projections pass
    // a non-contiguous qkv slice while out is a freshly allocated contiguous
    // tensor).
    s[15] = st(7, 0);
    s[16] = st(7, 1);
    s[17] = st(7, 2);
    for (int i = 0; i < 18; ++i) p_.strides[i] = s[i];
    p_.cu_i64 = cu_seqlens && cu_seqlens->dtype() == DataType::kInt64;
    p_.init_i64 = initial_state_indices &&
                  initial_state_indices->dtype() == DataType::kInt64;
    p_.fin_i64 =
        final_state_indices && final_state_indices->dtype() == DataType::kInt64;
    p_.packed = cu_seqlens.has_value();
  }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices,
                  bool apply_silu, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    const Views views{qkv,
                      weight,
                      conv_state,
                      bias,
                      cu_seqlens,
                      initial_state_indices,
                      final_state_indices,
                      out,
                      final_conv_state};
    for (size_t i = 0; i < views.size(); ++i) {
      const auto& t = views[i];
      if (t.has_value() != metadata_[i].has_value() ||
          (t && (!std::equal_to<Tensor>{}(*t, *metadata_[i]) ||
                 (t->numel() && !t->data())))) {
        INFINI_OPS_INVALID(
            "causal conv metadata changed or nonempty storage is null");
      }
    }
    const int tag = detail::KunlunDtypeTag(qkv.dtype());
    kunlun_launch::LaunchCausalConvK4(
        tag, out.data(),
        final_conv_state ? final_conv_state->data() : conv_state.data(),
        conv_state.data(), qkv.data(), weight.data(),
        bias ? bias->data() : nullptr,
        cu_seqlens ? cu_seqlens->data() : nullptr,
        initial_state_indices ? initial_state_indices->data() : nullptr,
        final_state_indices ? final_state_indices->data() : nullptr, p_.strides,
        0, 0, p_.cu_i64, p_.init_i64, p_.fin_i64, p_.packed,
        static_cast<int>(channels_), static_cast<int>(tokens_),
        static_cast<int>(requests_), static_cast<int>(pool_), apply_silu_,
        stream_ ? stream_ : nullptr);
  }

 private:
  bool apply_silu_{false};
  struct {
    int strides[18];
    bool cu_i64, init_i64, fin_i64, packed;
  } p_{};
};

}  // namespace infini::ops

#endif
