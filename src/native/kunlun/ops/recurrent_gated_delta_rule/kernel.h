#ifndef INFINI_OPS_KUNLUN_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_KUNLUN_RECURRENT_GATED_DELTA_RULE_KERNEL_H_

#include <cmath>
#include <limits>
#include <stdexcept>

#include "base/recurrent_gated_delta_rule.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"
#include "native/kunlun/scratch_cache.h"
#include "native/kunlun/vendor_infer.h"

namespace infini::ops {
namespace kunlun_launch {

void LaunchRecurrentGdn(int tag, int gate_tag, int state_tag, void* out,
                        void* initial_state, void* final_state, const void* q,
                        const void* k, const void* v, const void* g,
                        const void* beta, const void* initial_indices,
                        const void* final_indices, const int* strides,
                        long long initial_k_stride, long long final_k_stride,
                        bool initial_i64, bool final_i64, bool norm,
                        bool indexed, int pool, int Hk, int ratio, int Dk,
                        int Dv, int Hv_rows, void* stream);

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

void LaunchGdnDecodePrep(int q_tag, int gate_tag, bool copy_v, const void* q,
                         const void* k, const void* v, const void* g,
                         const void* beta, void* q16, void* k16, void* v16,
                         void* g16, void* b16, int Hk, int Hv, int D,
                         void* stream);

void LaunchGdnCastF16ToBf16(void* out, const void* in, int total,
                            void* stream);

}  // namespace kunlun_launch
}  // namespace infini::ops

namespace infini::ops {

// Kunlun single-token (decode) gated delta rule: the shared CUDA decode
// kernel re-expressed for the cluster/core model (see kernel.xpu). The
// gate tensors share the data dtype on this backend.
template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kKunlun>
    : public RecurrentGatedDeltaRule {
 public:
  using RecurrentGatedDeltaRule::RecurrentGatedDeltaRule;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       bool use_qk_l2norm, Tensor out,
                       std::optional<Tensor> final_state) {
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
           const std::optional<Tensor> final_state_indices, bool use_qk_l2norm,
           Tensor out, std::optional<Tensor> final_state)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state,
                                initial_state_indices, final_state_indices,
                                use_qk_l2norm, out, final_state) {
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
    for (const auto i :
         {size_t{0}, size_t{1}, size_t{2}, size_t{5}, size_t{8}}) {
      if (metadata_[i] && metadata_[i]->numel() &&
          metadata_[i]->strides()[3] != 1) {
        throw std::invalid_argument(
            "kunlun recurrent delta innermost data dimension must be "
            "contiguous");
      }
    }
    p_.pool = static_cast<int>(pool_);
    p_.Hk = static_cast<int>(Hk_);
    p_.ratio = static_cast<int>(Hv_ / Hk_);
    p_.Dk = static_cast<int>(D_);
    p_.Dv = static_cast<int>(v.shape()[3]);
    p_.Hv_rows = static_cast<int>(B_ * Hv_);
    p_.norm = norm_;
    p_.indexed = metadata_[6].has_value() || metadata_[7].has_value();
    p_.initial_i64 = metadata_[6] && metadata_[6]->dtype() == DataType::kInt64;
    p_.final_i64 = metadata_[7] && metadata_[7]->dtype() == DataType::kInt64;
    p_.initial_k_stride = static_cast<long long>(initial_state.strides()[3]);
    p_.final_k_stride = final_state
                            ? static_cast<long long>(final_state->strides()[3])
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

  // Packed multi-token form: the existing chunked GDR kernel runs the same
  // per-token recurrence over the F32 state pool with cu_seqlens and slots.
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state, const Tensor cu_seqlens,
           const Tensor initial_slots, const Tensor final_slots,
           bool use_qk_l2norm, Tensor out)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state, cu_seqlens,
                                initial_slots, final_slots, use_qk_l2norm,
                                out) {
    if (D_ != 128) {
      throw std::invalid_argument(
          "packed recurrent delta requires a head dim of 128");
    }
    if (tokens_ >= static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        requests_ >= 65536) {
      throw std::invalid_argument(
          "kunlun packed recurrent delta extent unsupported");
    }
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices,
                  bool use_qk_l2norm, Tensor out,
                  std::optional<Tensor> final_state) const override {
    const Views views{q,
                      k,
                      v,
                      g,
                      beta,
                      initial_state,
                      initial_state_indices,
                      final_state_indices,
                      out,
                      final_state};
    CheckInvocation(views, use_qk_l2norm);
    // Gates are consumed as float by the single-precision recursion; the
    // fused bf16-gate template measurably diverges with l2norm enabled
    // (test_recurrent_gated_delta_rule). Up-cast non-f32 gates here.
    const Tensor g32 = EnsureF32(g, "g");
    const Tensor beta32 = EnsureF32(beta, "beta");
    const int gate_tag = /*f32*/ 0;
    const int tag = detail::KunlunDtypeTag(q.dtype());
    // HF mamba_ssm_dtype=float32: the state pool dtype is independent of
    // the activation dtype (fp16 activations + f32 state — fp16 state
    // overflows in the decay recursion).
    const int state_tag = detail::KunlunDtypeTag(initial_state.dtype());
    if (TryVendorFwdV2(q, k, v, g32, beta32, initial_state,
                       initial_state_indices, final_state_indices, out,
                       final_state, state_tag, use_qk_l2norm)) {
      return;
    }
    if (TryVendorXfa(q, k, v, g, beta, initial_state,
                     initial_state_indices, final_state_indices, out,
                     final_state, use_qk_l2norm)) {
      return;
    }
    kunlun_launch::LaunchRecurrentGdn(
        tag, gate_tag, state_tag, out.data(), initial_state.data(),
        final_state ? final_state->data() : initial_state.data(), q.data(),
        k.data(), v.data(), g32.data(), beta32.data(),
        initial_state_indices ? initial_state_indices->data() : nullptr,
        final_state_indices ? final_state_indices->data() : nullptr, p_.strides,
        p_.initial_k_stride, p_.final_k_stride, p_.initial_i64, p_.final_i64,
        p_.norm, p_.indexed, p_.pool, p_.Hk, p_.ratio, p_.Dk, p_.Dv, p_.Hv_rows,
        stream_ ? stream_ : nullptr);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const Tensor cu_seqlens, const Tensor initial_slots,
                  const Tensor final_slots, bool use_qk_l2norm,
                  Tensor out) const override {
    const Views views{
        q,           k,  v, g, beta, initial_state, cu_seqlens, initial_slots,
        final_slots, out};
    CheckInvocation(views, use_qk_l2norm);
    const Tensor g32 = EnsureF32(g, "g");
    const Tensor beta32 = EnsureF32(beta, "beta");
    const int tag = detail::KunlunDtypeTag(q.dtype());
    const int state_tag = detail::KunlunDtypeTag(initial_state.dtype());
    const auto st = [&](size_t i, size_t ax) {
      return static_cast<int>(metadata_[i]->strides()[ax]);
    };
    int strides[22];
    for (size_t ax = 0; ax < 3; ++ax) {
      strides[ax] = st(0, ax);
      strides[3 + ax] = st(1, ax);
      strides[6 + ax] = st(2, ax);
      strides[9 + ax] = st(9, ax);
      strides[16 + ax] = st(3, ax);
      strides[19 + ax] = st(4, ax);
    }
    for (size_t ax = 0; ax < 4; ++ax) strides[12 + ax] = st(5, ax);
    void* out_ptr = const_cast<void*>(out.data());
    void* state_ptr = const_cast<void*>(initial_state.data());
    kunlun_launch::LaunchChunkGdr(
        tag, state_tag, out_ptr, state_ptr, state_ptr, q.data(), k.data(),
        v.data(), g32.data(), beta32.data(), cu_seqlens.data(),
        initial_slots.data(), final_slots.data(), strides,
        metadata_[6]->dtype() == DataType::kInt64,
        metadata_[7]->dtype() == DataType::kInt64,
        metadata_[8]->dtype() == DataType::kInt64, use_qk_l2norm, true, true,
        static_cast<int>(tokens_), static_cast<int>(pool_),
        static_cast<int>(Hk_), static_cast<int>(Hv_ / Hk_),
        static_cast<int>(D_), static_cast<int>(v.shape()[3]),
        static_cast<int>(requests_), stream_ ? stream_ : nullptr);
  }

 private:
  // Vendor xfa gated_delta_net_decoder path: supports arbitrary local
  // Hk/Hv head counts (sglang linked provider), f16 activations with f16 or
  // f32 indexed state pool. Prepares normalized f16 q/k, f16 v/gates via a
  // single in-tree kernel, then calls the linked decoder; bf16 output is
  // cast back from an f16 scratch buffer.
  bool TryVendorXfa(const Tensor& q, const Tensor& k, const Tensor& v,
                    const Tensor& g, const Tensor& beta,
                    const Tensor& initial_state,
                    const std::optional<Tensor>& initial_state_indices,
                    const std::optional<Tensor>& final_state_indices,
                    const Tensor& out, const std::optional<Tensor>& final_state,
                    bool use_qk_l2norm) const {
    if (!use_qk_l2norm || !norm_) {
      return false;
    }
    if (q.dtype() != DataType::kFloat16 &&
        q.dtype() != DataType::kBFloat16) {
      return false;
    }
    if (k.dtype() != q.dtype() || v.dtype() != q.dtype() ||
        out.dtype() != q.dtype()) {
      return false;
    }
    if (g.dtype() != beta.dtype() ||
        (g.dtype() != DataType::kFloat32 &&
         g.dtype() != DataType::kFloat16 &&
         g.dtype() != DataType::kBFloat16)) {
      return false;
    }
    if (v.shape()[3] != D_ || D_ != 128 || Hk_ <= 0 || Hv_ <= 0 ||
        Hv_ % Hk_ != 0) {
      return false;
    }
    const auto shape4 = [](const Tensor& t, unsigned long long h,
                           unsigned long long d) {
      return t.ndim() == 4 && t.shape()[0] == 1 && t.shape()[1] == 1 &&
             t.shape()[2] == h && t.shape()[3] == d && t.stride(3) == 1 &&
             t.stride(2) == static_cast<Tensor::Stride>(d);
    };
    if (!shape4(q, Hk_, D_) || !shape4(k, Hk_, D_) || !shape4(v, Hv_, D_) ||
        !shape4(out, Hv_, D_)) {
      return false;
    }
    const auto gate_ok = [&](const Tensor& t) {
      return t.ndim() == 3 && t.shape()[0] == 1 && t.shape()[1] == 1 &&
             t.shape()[2] == Hv_ && t.stride(2) == 1;
    };
    if (!gate_ok(g) || !gate_ok(beta)) {
      return false;
    }
    if (final_state.has_value()) {
      return false;
    }
    if (initial_state.ndim() != 4 || initial_state.shape()[0] == 0 ||
        initial_state.shape()[1] != Hv_ ||
        initial_state.shape()[2] != D_ || initial_state.shape()[3] != D_ ||
        !initial_state.IsContiguous()) {
      return false;
    }
    const int state_tag = detail::KunlunDtypeTag(initial_state.dtype());
    if (state_tag != kunlun_vendor::kTagF16 &&
        state_tag != kunlun_vendor::kTagF32) {
      return false;
    }
    if (!initial_state_indices.has_value() ||
        !final_state_indices.has_value()) {
      return false;
    }
    const auto idx_ok = [](const Tensor& t) {
      return t.numel() == 1 && t.dtype() == DataType::kInt32;
    };
    if (!idx_ok(*initial_state_indices) || !idx_ok(*final_state_indices)) {
      return false;
    }
    auto& xfa = kunlun_vendor::XfaDecoder();
    if (!xfa.valid()) {
      return false;
    }
    void* xfa_ctx = xfa.get_context();
    if (xfa_ctx == nullptr) {
      return false;
    }
    const int tag = detail::KunlunDtypeTag(q.dtype());
    const int gate_tag = detail::KunlunDtypeTag(g.dtype());
    const bool q_f16 = q.dtype() == DataType::kFloat16;
    const bool need_v16 = !q_f16;
    const bool need_out16 = !q_f16;
    const auto align8 = [](std::size_t n) { return (n + 7) & ~std::size_t{7}; };
    const std::size_t qk_bytes =
        static_cast<std::size_t>(Hk_) * D_ * sizeof(unsigned short);
    const std::size_t v_bytes =
        static_cast<std::size_t>(Hv_) * D_ * sizeof(unsigned short);
    const std::size_t gate_bytes =
        static_cast<std::size_t>(Hv_) * sizeof(unsigned short);
    std::size_t off = 0;
    const std::size_t off_q16 = off;
    off += align8(qk_bytes);
    const std::size_t off_k16 = off;
    off += align8(qk_bytes);
    const std::size_t off_g16 = off;
    off += align8(gate_bytes);
    const std::size_t off_b16 = off;
    off += align8(gate_bytes);
    std::size_t off_v16 = 0;
    if (need_v16) {
      off_v16 = off;
      off += align8(v_bytes);
    }
    std::size_t off_out16 = 0;
    if (need_out16) {
      off_out16 = off;
      off += align8(v_bytes);
    }
    void* stream = stream_ ? stream_ : nullptr;
    static const char kArenaTag[] = "gdn-xfa";
    char* scratch =
        static_cast<char*>(kunlun_scratch::Acquire(stream, off, kArenaTag));
    if (scratch == nullptr) {
      return false;
    }
    void* q16 = scratch + off_q16;
    void* k16 = scratch + off_k16;
    void* g16 = scratch + off_g16;
    void* b16 = scratch + off_b16;
    void* v16 = need_v16 ? static_cast<void*>(scratch + off_v16)
                         : const_cast<void*>(v.data());
    void* out16 = need_out16 ? static_cast<void*>(scratch + off_out16)
                             : const_cast<void*>(out.data());
    kunlun_vendor::BindXfaStream(xfa_ctx, stream);
    kunlun_launch::LaunchGdnDecodePrep(
        tag, gate_tag, need_v16, q.data(), k.data(), v.data(), g.data(),
        beta.data(), q16, k16, v16, g16, b16, static_cast<int>(Hk_),
        static_cast<int>(Hv_), static_cast<int>(D_), stream);
    const kunlun_vendor::XfaVectorParamInt vp{nullptr, 0, nullptr};
    const float scale = 1.0f / std::sqrt(static_cast<float>(D_));
    const int* init_idx =
        static_cast<const int*>(initial_state_indices->data());
    const int* fin_idx = static_cast<const int*>(final_state_indices->data());
    kunlun_vendor::XfaDecoderFn fn =
        state_tag == kunlun_vendor::kTagF32 ? xfa.state_f32 : xfa.state_f16;
    const int rc = fn(
        xfa_ctx, q16, k16, v16, g16, b16, out16, initial_state.data(),
        const_cast<void*>(initial_state.data()), vp, init_idx, fin_idx, scale,
        1, 1, 1, static_cast<long>(Hk_), static_cast<long>(Hv_),
        static_cast<long>(D_), static_cast<long>(D_), false, false);
    if (rc != 0) {
      return false;
    }
    if (need_out16) {
      kunlun_launch::LaunchGdnCastF16ToBf16(
          const_cast<void*>(out.data()), out16,
          static_cast<int>(Hv_ * D_), stream);
    }
    return true;
  }

  // Vendor fwdv2 fast path (qwen3.8 decode geometry: B=T=1, Hk=16, Hv=48,
  // Dk=Dv=128, f16 activations, l2norm on, pool-indexed final state). The
  // vendor kernel only accepts f32 state, so the active bf16/f16/f32 pool
  // slot is bridged through a 2-slot f32 scratch state with prep/writeback
  // kernels. Falls back to the in-tree kernel when unsupported.
  bool TryVendorFwdV2(const Tensor& q, const Tensor& k, const Tensor& v,
                      const Tensor& g32, const Tensor& beta32,
                      const Tensor& initial_state,
                      const std::optional<Tensor>& initial_state_indices,
                      const std::optional<Tensor>& final_state_indices,
                      const Tensor& out,
                      const std::optional<Tensor>& final_state, int state_tag,
                      bool use_qk_l2norm) const {
    (void)use_qk_l2norm;
    const bool is_f16 = state_tag == kunlun_vendor::kTagF16;
    const bool is_bf16 = state_tag == kunlun_vendor::kTagBF16;
    if (!is_f16 && !is_bf16) {
      return false;
    }
    const DataType act_dt = is_f16 ? DataType::kFloat16 : DataType::kBFloat16;
    if (q.dtype() != act_dt || k.dtype() != act_dt || v.dtype() != act_dt ||
        out.dtype() != act_dt) {
      return false;
    }
    if (B_ != 1 || Hk_ != 16 || Hv_ != 48 || D_ != 128 || v.shape()[3] != 128 ||
        !norm_) {
      return false;
    }
    if (!initial_state_indices.has_value() ||
        !final_state_indices.has_value() || final_state.has_value()) {
      return false;
    }
    if (g32.dtype() != DataType::kFloat32 ||
        beta32.dtype() != DataType::kFloat32 ||
        initial_state.dtype() != act_dt) {
      return false;
    }
    const auto s = [](const Tensor& t, std::size_t i) -> long long {
      return static_cast<long long>(t.stride(i));
    };
    if (q.stride(3) != 1 || q.stride(2) != 128 || k.stride(3) != 1 ||
        k.stride(2) != 128 || v.stride(3) != 1 || v.stride(2) != 128 ||
        out.stride(3) != 1 || out.stride(2) != 128) {
      return false;
    }
    if (g32.stride(2) != 1 || beta32.stride(2) != 1) {
      return false;
    }
    if (initial_state.stride(3) != 1 || initial_state.stride(2) != 128 ||
        initial_state.stride(1) != 128 * 128) {
      return false;
    }
    const auto idx_ok = [](const Tensor& t) {
      return t.numel() == 1 && t.dtype() == DataType::kInt32;
    };
    if (!idx_ok(*initial_state_indices) || !idx_ok(*final_state_indices)) {
      return false;
    }
    void* stream = stream_ ? stream_ : nullptr;
    auto* ctx = kunlun_vendor::BindStream(stream);
    if (ctx == nullptr) {
      return false;
    }
    // Vendor fwdv2 takes beta in the activation dtype (the f32 gate g is
    // consumed directly); cast only the tiny [Hv] beta vector per call.
    const size_t beta_bytes =
        (static_cast<size_t>(Hv_) * 2 + 7) & ~static_cast<size_t>(7);
    void* beta_small =
        kunlun_scratch::Acquire(stream, beta_bytes, "gdn-vendor-beta");
    if (beta_small == nullptr) {
      return false;
    }
    kunlun_launch::LaunchCast(
        kunlun_vendor::kTagF32,
        is_f16 ? kunlun_vendor::kTagF16 : kunlun_vendor::kTagBF16, beta_small,
        beta32.data(), static_cast<unsigned long long>(Hv_), stream);
    const long long slot_stride = s(initial_state, 0);
    const long long num_states =
        static_cast<long long>(initial_state.shape()[0]);
    const int64_t kTotal = static_cast<int64_t>(Hv_) * D_ * D_;
    int rc = -1;
    if (is_f16) {
      rc = vendor_fwdv2_f16state(
          ctx, q.data(), k.data(), v.data(), g32.data(), beta_small,
          initial_state.data(), initial_state_indices->data(),
          const_cast<void*>(out.data()),
          const_cast<void*>(initial_state.data()), nullptr, nullptr, -1.0f, 1,
          1, 1, Hk_, Hv_, D_, 128, num_states, kTotal, kTotal, 1, 1, true, true,
          false, true, false, true, false, true);
    } else {
      rc = vendor_fwdv2_bf16state(
          ctx, q.data(), k.data(), v.data(), g32.data(), beta_small,
          initial_state.data(), initial_state_indices->data(),
          const_cast<void*>(out.data()),
          const_cast<void*>(initial_state.data()), nullptr, nullptr, -1.0f, 1,
          1, 1, Hk_, Hv_, D_, 128, num_states, kTotal, kTotal, 1, 1, true, true,
          false, true, false, true, false, true);
    }
    return rc == 0;
  }

  // Up-cast a f16/bf16 gate tensor to f32 (scratch arena, per-stream).
  Tensor EnsureF32(const Tensor& t, const char* name) const {
    if (t.dtype() == DataType::kFloat32) {
      return t;
    }
    const size_t bytes = static_cast<size_t>(t.numel()) * sizeof(float);
    void* stream = stream_ ? stream_ : nullptr;
    // Reuse a warmup allocation before allocating so stream capture does not
    // call xpu_malloc on the fresh capture stream.
    void* buf = kunlun_scratch::Lookup(stream, bytes, name);
    if (buf == nullptr) {
      buf = kunlun_scratch::Lookup(nullptr, bytes, name);
    }
    if (buf == nullptr) {
      buf = kunlun_scratch::Acquire(stream, bytes, name);
    }
    if (buf == nullptr) {
      buf = kunlun_scratch::Acquire(nullptr, bytes, name);
    }
    if (buf == nullptr) {
      throw std::runtime_error(std::string("kunlun recurrent gdn: ") + name +
                               " f32 up-cast alloc failed");
    }
    const int tag_in = detail::KunlunDtypeTag(t.dtype());
    kunlun_launch::LaunchCast(tag_in, /*f32*/ 0, buf, t.data(),
                              (unsigned long long)t.numel(),
                              stream_ ? stream_ : nullptr);
    return Tensor{buf, t.shape(), DataType::kFloat32};
  }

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
