#ifndef INFINI_OPS_KUNLUN_CHUNK_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_KUNLUN_CHUNK_GATED_DELTA_RULE_KERNEL_H_

#include <limits>
#include <stdexcept>

#include "base/chunk_gated_delta_rule.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"
#include "native/kunlun/scratch_cache.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchChunkGdr(int tag, int state_tag, void* out, void* final_state,
                    void* state, const void* q, const void* k, const void* v,
                    const void* g, const void* beta, const void* cu_seqlens,
                    const void* init_indices, const void* fin_indices,
                    const int* strides, bool cu_i64, bool init_i64,
                    bool fin_i64, bool norm, bool packed, bool indexed, int T,
                    int pool, int Hk, int ratio, int Dk, int Dv, int requests,
                    void* stream);

void LaunchCast(int tag_in, int tag_out, void* out, const void* in,
                unsigned long long total, void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun chunked-prefill gated delta rule: per-token recurrence with an
// f32 state workspace (see kernel.xpu). Supports cu_seqlens packing and
// slot-indexed state pools.
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kKunlun>
    : public ChunkGatedDeltaRule {
 public:
  using ChunkGatedDeltaRule::ChunkGatedDeltaRule;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state,
                       bool use_qk_l2norm, size_t chunk_size) {
    (void)g;
    (void)beta;
    (void)initial_state;
    (void)cu_seqlens;
    (void)initial_state_indices;
    (void)final_state_indices;
    (void)final_state;
    (void)use_qk_l2norm;
    (void)chunk_size;
    if (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat16 &&
        q.dtype() != DataType::kFloat32) {
      return false;
    }
    return v.shape()[3] == q.shape()[3] &&
           (q.shape()[3] == 64 || q.shape()[3] == 128);
  }

  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm,
           size_t chunk_size)
      : ChunkGatedDeltaRule(q, k, v, g, beta, initial_state, cu_seqlens,
                            initial_state_indices, final_state_indices, out,
                            final_state, use_qk_l2norm, chunk_size) {
    if (v.shape()[3] != D_ || (D_ != 64 && D_ != 128))
      throw std::invalid_argument("kunlun chunk delta requires Dk=Dv 64/128");
    if (T_ >= (size_t)std::numeric_limits<int32_t>::max())
      throw std::invalid_argument(
          "kunlun chunk delta token extent exceeds int32");
    if (B_ >= 65536)
      throw std::invalid_argument(
          "kunlun chunk delta request extent unsupported");
    for (const auto i : {size_t{0}, size_t{1}, size_t{2}, size_t{9}}) {
      if (metadata_[i] && metadata_[i]->numel() &&
          metadata_[i]->strides()[3] != 1)
        throw std::invalid_argument(
            "kunlun chunk delta innermost data dimension must be contiguous");
    }
    const auto st = [&](size_t i, size_t ax) {
      return static_cast<int>(metadata_[i]->strides()[ax]);
    };
    p_.strides[0] = st(0, 0);
    p_.strides[1] = st(0, 1);
    p_.strides[2] = st(0, 2);
    p_.strides[3] = st(1, 0);
    p_.strides[4] = st(1, 1);
    p_.strides[5] = st(1, 2);
    p_.strides[6] = st(2, 0);
    p_.strides[7] = st(2, 1);
    p_.strides[8] = st(2, 2);
    p_.strides[9] = st(9, 0);
    p_.strides[10] = st(9, 1);
    p_.strides[11] = st(9, 2);
    p_.strides[12] = st(5, 0);
    p_.strides[13] = st(5, 1);
    p_.strides[14] = st(5, 2);
    p_.strides[15] = st(5, 3);
    p_.strides[16] = st(3, 0);
    p_.strides[17] = st(3, 1);
    p_.strides[18] = st(3, 2);
    p_.strides[19] = st(4, 0);
    p_.strides[20] = st(4, 1);
    p_.strides[21] = st(4, 2);
    p_.cu_i64 = cu_seqlens && cu_seqlens->dtype() == DataType::kInt64;
    p_.init_i64 = initial_state_indices &&
                  initial_state_indices->dtype() == DataType::kInt64;
    p_.fin_i64 =
        final_state_indices && final_state_indices->dtype() == DataType::kInt64;
    p_.norm = norm_;
    p_.packed = cu_seqlens.has_value();
    p_.indexed =
        initial_state_indices.has_value() || final_state_indices.has_value();
    p_.T = static_cast<int>(T_);
    p_.pool = static_cast<int>(pool_);
    p_.Hk = static_cast<int>(Hk_);
    p_.ratio = static_cast<int>(Hv_ / Hk_);
    p_.Dk = static_cast<int>(D_);
    p_.Dv = static_cast<int>(v.shape()[3]);
    p_.requests = static_cast<int>(B_);
    // final_state defaults to the pool layout when absent (in-place)
    if (!final_state) {
      // strides[12..15] already point at the state pool — in-place path
      // addresses it via fin_indices or batch index.
    }
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override {
    (void)chunk_size;
    // The kernel reads g/beta as const float* (mamba_ssm_dtype=float32
    // contract). f16/bf16 gate inputs are up-cast here so every caller gets
    // the correct path (the single-precision recursion requires fp32 gates;
    // f16 gates measurably diverge, see test_chunk_gated_delta_rule).
    const Tensor g32 = EnsureF32(g, "g");
    const Tensor beta32 = EnsureF32(beta, "beta");
    const int tag = detail::KunlunDtypeTag(q.dtype());
    // HF mamba_ssm_dtype=float32: state pool dtype independent of activations.
    const int state_tag = detail::KunlunDtypeTag(initial_state.dtype());
    kunlun_launch::LaunchChunkGdr(
        tag, state_tag, out.data(),
        final_state ? final_state->data() : initial_state.data(),
        initial_state.data(), q.data(), k.data(), v.data(), g32.data(),
        beta32.data(), cu_seqlens ? cu_seqlens->data() : nullptr,
        initial_state_indices ? initial_state_indices->data() : nullptr,
        final_state_indices ? final_state_indices->data() : nullptr, p_.strides,
        p_.cu_i64, p_.init_i64, p_.fin_i64, p_.norm, p_.packed, p_.indexed,
        p_.T, p_.pool, p_.Hk, p_.ratio, p_.Dk, p_.Dv, p_.requests,
        stream_ ? stream_ : nullptr);
  }

 private:
  // Up-cast a f16/bf16 gate tensor to f32 using the per-stream scratch
  // arena; f32 input passes through. The scratch lives until the arena
  // evicts (stream-drained), matching how the gemm workspace reuses it.
  Tensor EnsureF32(const Tensor& t, const char* name) const {
    if (t.dtype() == DataType::kFloat32) {
      return t;
    }
    void* buf = kunlun_scratch::Acquire(
        stream_ ? stream_ : nullptr, (size_t)t.numel() * sizeof(float), name);
    if (buf == nullptr) {
      throw std::runtime_error(std::string("kunlun chunk delta: ") + name +
                               " f32 up-cast alloc failed");
    }
    const int tag_in = detail::KunlunDtypeTag(t.dtype());
    kunlun_launch::LaunchCast(tag_in, /*f32*/ 0, buf, t.data(),
                              (unsigned long long)t.numel(),
                              stream_ ? stream_ : nullptr);
    return Tensor{buf, t.shape(), DataType::kFloat32};
  }

  struct {
    int strides[22];
    bool cu_i64, init_i64, fin_i64, norm, packed, indexed;
    int T, pool, Hk, ratio, Dk, Dv, requests;
  } p_{};
};

}  // namespace infini::ops

#endif
