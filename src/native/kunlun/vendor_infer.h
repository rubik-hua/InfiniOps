#ifndef INFINI_OPS_KUNLUN_VENDOR_INFER_H_
#define INFINI_OPS_KUNLUN_VENDOR_INFER_H_

// Direct host entry points of the vendor `libapiinfer.so` inference kernels
// (same library the sglang / vLLM-XPU stack links). The vendor header
// (`infer_ops.h`) is not installed, so each entry point is declared with its
// exact mangled name and resolved at link time from libapiinfer (already
// linked by InfiniOps for reshape_and_cache / vendor attention).
//
// The vendor functions take the old refactor `baidu::xpu::api::Context`
// (`xpu/refactor/context/newcontext.h`); its stream must be bound to the
// caller's InfiniRT stream before each launch so vendor kernels order
// against InfiniOps submissions on that stream.

#include <xpu/refactor/context/newcontext.h>

#include <cstdint>
#include <dirent.h>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace infini::ops {
namespace kunlun_vendor {

// Dtype tags matching detail::KunlunDtypeTag / kernel_commons.h.
constexpr int kTagF32 = 0;
constexpr int kTagF16 = 1;
constexpr int kTagBF16 = 2;

using baidu::xpu::api::Context;

inline Context* BindStream(void* stream) {
  thread_local Context* ctx = nullptr;
  if (ctx == nullptr) {
    ctx = baidu::xpu::api::create_context();
  }
  if (ctx != nullptr) {
    ctx->set_stream(static_cast<XPUStream>(stream));
  }
  return ctx;
}

}  // namespace kunlun_vendor
}  // namespace infini::ops

extern "C" {

// rms_norm_gated<T, T>: out = rmsnorm(x, w) * silu(z) (contiguous [M, N]).
#define INFINI_OPS_DECLARE_RMS_NORM_GATED(NAME, MANGLED)                       \
  int NAME(infini::ops::kunlun_vendor::Context* ctx, const void* x, void* out, \
           const void* z, int64_t m, int64_t n, float eps, const void* weight, \
           const void* bias, int64_t group_size, bool norm_before_gate,        \
           bool is_rms_norm, bool force_sdnn,                                  \
           bool is_act_sigmoid) asm(MANGLED)

INFINI_OPS_DECLARE_RMS_NORM_GATED(
    vendor_rms_norm_gated_f16,
    "_ZN9infer_ops14rms_norm_gatedI7float16S1_EEiPN5baidu3xpu3api7ContextEPKT_"
    "PS7_S9_llfPKT0_SD_lbbbb");
INFINI_OPS_DECLARE_RMS_NORM_GATED(
    vendor_rms_norm_gated_bf16,
    "_ZN9infer_ops14rms_norm_gatedI8bfloat16S1_EEiPN5baidu3xpu3api7ContextEPKT_"
    "PS7_S9_llfPKT0_SD_lbbbb");
#undef INFINI_OPS_DECLARE_RMS_NORM_GATED

// rms_layer_norm<T, T>: out = rmsnorm(x, w) (contiguous [M, N]).
#define INFINI_OPS_DECLARE_RMS_LAYER_NORM(NAME, MANGLED)                       \
  int NAME(infini::ops::kunlun_vendor::Context* ctx, const void* x, void* out, \
           int64_t m, int64_t n, float eps, const void* weight,                \
           const void* bias, void* out_max, bool b0, bool b1,                  \
           bool b2) asm(MANGLED)

INFINI_OPS_DECLARE_RMS_LAYER_NORM(
    vendor_rms_layer_norm_f16,
    "_ZN9infer_ops14rms_layer_normI7float16S1_EEiPN5baidu3xpu3api7ContextEPKT_"
    "PS7_llfPKT0_SD_Pfbbb");
INFINI_OPS_DECLARE_RMS_LAYER_NORM(
    vendor_rms_layer_norm_bf16,
    "_ZN9infer_ops14rms_layer_normI8bfloat16S1_EEiPN5baidu3xpu3api7ContextEPKT_"
    "PS7_llfPKT0_SD_Pfbbb");
#undef INFINI_OPS_DECLARE_RMS_LAYER_NORM

// add_rms_layer_norm<T, T>: residual_out = x + y; out = rmsnorm(x + y, w).
#define INFINI_OPS_DECLARE_ADD_RMS_LAYER_NORM(NAME, MANGLED)                   \
  int NAME(infini::ops::kunlun_vendor::Context* ctx, const void* x,            \
           const void* y, void* out, int64_t m, int64_t n, float eps,          \
           const void* weight, const void* bias, void* p1, void* residual_out, \
           void* p2, bool b0, bool b1, bool b2) asm(MANGLED)

INFINI_OPS_DECLARE_ADD_RMS_LAYER_NORM(
    vendor_add_rms_layer_norm_f16,
    "_ZN9infer_ops18add_rms_layer_normI7float16S1_"
    "EEiPN5baidu3xpu3api7ContextEPKT_S9_PS7_llfPKT0_SD_PfSA_SE_bbb");
INFINI_OPS_DECLARE_ADD_RMS_LAYER_NORM(
    vendor_add_rms_layer_norm_bf16,
    "_ZN9infer_ops18add_rms_layer_normI8bfloat16S1_"
    "EEiPN5baidu3xpu3api7ContextEPKT_S9_PS7_llfPKT0_SD_PfSA_SE_bbb");
#undef INFINI_OPS_DECLARE_ADD_RMS_LAYER_NORM

// fused_recurrent_gated_delta_rule_fwdv2<T_act, T_state, T_gate> with the
// state pool stored natively in the activation dtype (h0_source / ht_output
// are T_act, gate g stays f32, beta is T_act). This lets the vendor kernel
// read/update the model's state pool slot in place with h0_indices.
#define INFINI_OPS_DECLARE_FWDV2_STATE(NAME, MANGLED)                         \
  int NAME(infini::ops::kunlun_vendor::Context* ctx, const void* q,           \
           const void* k, const void* v, const void* g, const void* beta,     \
           const void* h0_source, const void* h0_indices, void* o,            \
           void* ht_output, const void* cu_seqlens, const void* num_accepted, \
           float scale, int64_t l1, int64_t l2, int64_t l3, int64_t l4,       \
           int64_t l5, int64_t l6, int64_t l7, int64_t l8, int64_t l9,        \
           int64_t l10, int64_t l11, int64_t l12, bool b1, bool b2, bool b3,  \
           bool b4, bool b5, bool b6, bool b7, bool b8) asm(MANGLED)

INFINI_OPS_DECLARE_FWDV2_STATE(
    vendor_fwdv2_f16state,
    "_ZN9infer_ops38fused_recurrent_gated_delta_rule_fwdv2I7float16S1_"
    "fEEiPN5baidu3xpu3api7ContextEPKT_S9_S9_PKT1_S9_PKT0_PKiPS7_PSD_SH_SH_"
    "fllllllllllllbbbbbbbb");
INFINI_OPS_DECLARE_FWDV2_STATE(
    vendor_fwdv2_bf16state,
    "_ZN9infer_ops38fused_recurrent_gated_delta_rule_fwdv2I8bfloat16S1_"
    "fEEiPN5baidu3xpu3api7ContextEPKT_S9_S9_PKT1_S9_PKT0_PKiPS7_PSD_SH_SH_"
    "fllllllllllllbbbbbbbb");
#undef INFINI_OPS_DECLARE_FWDV2_STATE


// swiglu<T>: SiluAndMul over a contiguous [M, 2N] input in one kernel.
#define INFINI_OPS_DECLARE_SWIGLU(NAME, MANGLED)                         \
  int NAME(infini::ops::kunlun_vendor::Context* ctx, const void* x,      \
           const void* extra, void* out, const std::vector<long>& shape, \
           long axis, bool turn, float limit, int limit_mode) asm(MANGLED)
INFINI_OPS_DECLARE_SWIGLU(
    vendor_swiglu_bf16,
    "_ZN9infer_ops6swigluI8bfloat16EEiPN5baidu3xpu3api7ContextEPKT_S9_PS7_"
    "RKSt6vectorIlSaIlEElbfi");
INFINI_OPS_DECLARE_SWIGLU(
    vendor_swiglu_f16,
    "_ZN9infer_ops6swigluI7float16EEiPN5baidu3xpu3api7ContextEPKT_S9_PS7_"
    "RKSt6vectorIlSaIlEElbfi");
#undef INFINI_OPS_DECLARE_SWIGLU

// ---- xbf16 fast-BF16 tensor-engine path (libxpu_blas + libapiinfer) ----
// findmax<T>/init_te pack a plain bf16 weight buffer in place into xbfloat16
// storage (scaled fp16, one per-tensor power-of-two scale) and report the
// scale; init_te_per_token encodes a [rows, cols] bf16 activation with one
// scale per token; fc_fusion runs the xbf16 GEMM taking a per-row activation
// scale vector (scale_x_mode=1) and a scalar weight scale (scale_w_mode=0).
extern "C" int
vendor_xblas_findmax_bf16(infini::ops::kunlun_vendor::Context* ctx, const void* x, float* maxptr, int64_t len) asm(
    "_ZN9infer_ops7findmaxI8bfloat16EEiPN5baidu3xpu3api7ContextEPKT_Pfl");
extern "C" int
vendor_xblas_init_te_bf16(infini::ops::kunlun_vendor::Context* ctx, const void* x, const float* abs_max_x, void* y, float* scale, int64_t len) asm(
    "_ZN9infer_ops7init_teI9xbfloat16EEiPN5baidu3xpu3api7ContextEPK8bfloat16"
    "PKfPT_Pfl");
extern "C" int vendor_xblas_fc_fusion_xbf16(infini::ops::kunlun_vendor::Context* ctx, const void* x, const void* w, void* y, int64_t m, int64_t n, int64_t k, bool x_trans, bool w_trans, const float* x_maxptr, const float* w_maxptr, float* y_maxptr, int64_t ldx, int64_t ldw, int64_t ldy, float alpha, float beta, const float* bias, const baidu::xpu::api::Activation_t& act, const float* scale_x, const float* scale_w, int scale_x_mode, int scale_w_mode) asm(
    "_ZN5baidu3xpu5xblas9fc_fusionI9xbfloat16S3_8bfloat16S3_ffEEiPNS0_"
    "3api7ContextEPKT_PKT0_PT1_lllbbPKfSH_PflllffPKT3_RKNS5_12Activation_tESH_"
    "SH_ii");
extern "C" int
vendor_infer_init_te_per_token(infini::ops::kunlun_vendor::Context* ctx, const void* x, void* y, float* scale, float* y_max, int64_t rows, int64_t cols, bool force_sdnn) asm(
    "_ZN9infer_ops17init_te_per_tokenEPN5baidu3xpu3api7ContextEPK8bfloat16"
    "P9xbfloat16PfSA_llb");
// Scale-free bf16 -> xbfloat16 (float16 storage) cast; values within fp16
// range convert exactly and are consumed by the xbf16 GEMM with scale 1.
extern "C" int
vendor_infer_init_te_cast_bf16(infini::ops::kunlun_vendor::Context* ctx, const void* x, void* y, int64_t len) asm(
    "_ZN9infer_ops7init_teI8bfloat169xbfloat16EEiPN5baidu3xpu3api7"
    "ContextEPKT_PT0_l");

}  // extern "C"

extern "C" {
// fused_recurrent_gated_delta_rule_packed_decode<T_QKV, T_ALOG=f32, T_G, T_H>:
// fills or updates an indexed state pool slot and writes the per-token output
// from packed q/k/v and raw gate inputs (softplus gating and qk l2norm fused).
#define INFINI_OPS_DECLARE_PACKED_DECODE(NAME, MANGLED)                       \
  int NAME(infini::ops::kunlun_vendor::Context* ctx, const void* A_log,      \
           const void* a, const void* dt_bias, const void* mixed_qkv,         \
           const void* b, void* out, void* h0, const int* h0_indices,         \
           const int* cu_seqlens, float softplus_beta,                        \
           float softplus_threshold, float scale, long l1, long l2, long l3,  \
           long l4, long l5, long l6, long l7, long l8, bool b1, bool b2,     \
           bool b3, bool b4, long l9, bool b5, void* p1, void* p2, void* p3,  \
           void* p4, long q1, long q2, long q3, long q4, long q5) asm(MANGLED)

INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_f16_f16_f32,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI7float16fS1_"
    "fEEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SC_PKT_SC_PSD_PT2_PKiSK_"
    "fffllllllllbbbblbSG_SG_PSA_SL_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_f16_f32_f32,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI7float16fff"
    "EEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SC_PKT_SC_PSD_PT2_PKiSK_"
    "fffllllllllbbbblbSG_SG_PSA_SL_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_f16_f16_f16,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI7float16fS1_"
    "S1_EEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SC_PKT_SC_PSD_PT2_PKiSK_"
    "fffllllllllbbbblbSG_SG_PSA_SL_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_f16_f32_f16,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI7float16ffS1"
    "_EEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SC_PKT_SC_PSD_PT2_PKiSK_"
    "fffllllllllbbbblbSG_SG_PSA_SL_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_bf16_bf16_f32,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI8bfloat16fS1"
    "_fEEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SC_PKT_SC_PSD_PT2_PKiSK_"
    "fffllllllllbbbblbSG_SG_PSA_SL_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_bf16_f32_f32,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI8bfloat16ff"
    "fEEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SC_PKT_SC_PSD_PT2_PKiSK_"
    "fffllllllllbbbblbSG_SG_PSA_SL_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_bf16_bf16_f16,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI8bfloat16fS1"
    "_7float16EEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SD_PKT_SD_PSE_PT2_PKiSL_"
    "fffllllllllbbbblbSH_SH_PSB_SM_lllll");
INFINI_OPS_DECLARE_PACKED_DECODE(
    vendor_packed_decode_bf16_f32_f16,
    "_ZN9infer_ops46fused_recurrent_gated_delta_rule_packed_decodeI8bfloat16ff"
    "7float16EEiPN5baidu3xpu3api7ContextEPKT0_PKT1_SD_PKT_SD_PSE_PT2_PKiSL_"
    "fffllllllllbbbblbSH_SH_PSB_SM_lllll");
#undef INFINI_OPS_DECLARE_PACKED_DECODE
}  // extern "C"


// ---- vendor tiled causal-conv decode (sgl_kernel linked provider) ----
// sglang's tiled single-token causal-conv kernel is exported from the
// provider's sgl_kernel/klx_ops extension as
// baidu::xpu::custom_op::causal_conv1d_update_decode_tiled<Dtype>. Resolve it
// dynamically from the provider directory next to libapiinfer so InfiniOps
// keeps its in-tree fallback when the linked extension is absent.
namespace infini::ops {
namespace kunlun_vendor {

using TiledConvFn = int (*)(void* ctx, const void* x_in, void* x_out,
                            void* conv_state, const void* weight,
                            const void* bias, const int* conv_state_indices,
                            long rows, long dim, long x_in_row_stride,
                            long width, long num_cache_lines, bool silu,
                            long pad_slot_id);

struct TiledConvApi {
  TiledConvFn bf16 = nullptr;
  TiledConvFn f16 = nullptr;
  TiledConvFn f32 = nullptr;

  bool valid() const { return bf16 != nullptr && f16 != nullptr; }
};

inline void* LoadKlxOps() {
  static void* handle = []() -> void* {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&vendor_rms_layer_norm_f16), &info) ==
            0 ||
        info.dli_fname == nullptr) {
      return nullptr;
    }
    const std::string lib_path(info.dli_fname);
    const std::size_t slash_lib = lib_path.rfind('/');
    if (slash_lib == std::string::npos || slash_lib == 0) {
      return nullptr;
    }
    const std::size_t slash_dir = lib_path.rfind('/', slash_lib - 1);
    if (slash_dir == std::string::npos) {
      return nullptr;
    }
    const std::string provider_root = lib_path.substr(0, slash_dir);
    const std::string dir_path = provider_root + "/sgl_kernel";
    DIR* dir = opendir(dir_path.c_str());
    if (dir == nullptr) {
      return nullptr;
    }
    void* result = nullptr;
    while (dirent* ent = readdir(dir)) {
      const std::string name(ent->d_name);
      if (name.rfind("klx_ops", 0) == 0 &&
          name.size() > 3 && name.substr(name.size() - 3) == ".so") {
        const std::string candidate = dir_path + "/" + name;
        result = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (result != nullptr) {
          break;
        }
      }
    }
    closedir(dir);
    return result;
  }();
  return handle;
}

inline TiledConvApi& TiledConv() {
  static TiledConvApi api = []() {
    TiledConvApi result{};
    void* handle = LoadKlxOps();
    if (handle == nullptr) {
      return result;
    }
    result.bf16 = reinterpret_cast<TiledConvFn>(dlsym(
        handle,
        "_ZN5baidu3xpu9custom_op33causal_conv1d_update_decode_tiledILNS1_5Dtype"
        "E0EEEiPvPKvS4_S4_S6_S6_PKilllllbl"));
    result.f16 = reinterpret_cast<TiledConvFn>(dlsym(
        handle,
        "_ZN5baidu3xpu9custom_op33causal_conv1d_update_decode_tiledILNS1_5Dtype"
        "E1EEEiPvPKvS4_S4_S6_S6_PKilllllbl"));
    result.f32 = reinterpret_cast<TiledConvFn>(dlsym(
        handle,
        "_ZN5baidu3xpu9custom_op33causal_conv1d_update_decode_tiledILNS1_5Dtype"
        "E3EEEiPvPKvS4_S4_S6_S6_PKilllllbl"));
    return result;
  }();
  return api;
}

}  // namespace kunlun_vendor
}  // namespace infini::ops

// ---- xfa linked gated-delta decoder (sglang linked provider stack) ----
// sglang's klx_ops exposes the vendor xfa_infer gated_delta_net_decoder
// (flexible head geometry, indexed state pool, optional f32 pool) through
// libsgl_klx_ctx.so. Resolve it dynamically from the same provider install
// as libapiinfer so InfiniOps keeps its existing fallback when the sglang
// linked registry is absent.
namespace infini::ops {
namespace kunlun_vendor {

struct XfaVectorParamInt {
  const int* host_data;
  long size;
  int* device_data;
};

using XfaDecoderFn = int (*)(void* ctx, const void* q, const void* k,
                             const void* v, const void* g, const void* beta,
                             void* out, const void* h0, void* hout,
                             const XfaVectorParamInt& cu_seqlens,
                             const int* initial_indices,
                             const int* final_indices, float scale, long l1,
                             long l2, long l3, long l4, long l5, long l6,
                             long l7, bool b1, bool b2);

struct XfaDecoderApi {
  void* (*get_context)() = nullptr;
  XfaDecoderFn state_f16 = nullptr;
  XfaDecoderFn state_f32 = nullptr;

  bool valid() const {
    return get_context != nullptr && state_f16 != nullptr &&
           state_f32 != nullptr;
  }
};

inline void* LoadSglKlxCtx() {
  void* handle = dlopen("libsgl_klx_ctx.so", RTLD_NOW | RTLD_NOLOAD);
  if (handle != nullptr) {
    return handle;
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&vendor_rms_layer_norm_f16), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string path(info.dli_fname);
    const std::size_t slash_lib = path.rfind('/');
    if (slash_lib != std::string::npos && slash_lib > 0) {
      const std::size_t slash_dir = path.rfind('/', slash_lib - 1);
      if (slash_dir != std::string::npos) {
        const std::string provider_root = path.substr(0, slash_dir);
        const std::string candidate =
            provider_root + "/sgl_kernel/libsgl_klx_ctx.so";
        handle = dlopen(candidate.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (handle != nullptr) {
          return handle;
        }
      }
    }
  }
  return dlopen("libsgl_klx_ctx.so", RTLD_NOW | RTLD_GLOBAL);
}

inline XfaDecoderApi& XfaDecoder() {
  static XfaDecoderApi api = []() {
    XfaDecoderApi result{};
    void* handle = LoadSglKlxCtx();
    if (handle == nullptr) {
      return result;
    }
    using ContextFn = void* (*)();
    auto context_fn =
        reinterpret_cast<ContextFn>(dlsym(handle, "_ZN7sgl_klx11xfa_contextEv"));
    const char* state_f16_symbol =
        "_ZN5baidu3xpu9xfa_infer23gated_delta_net_decoderI7float16S3_S3_S3_ffi"
        "EEiPNS1_7ContextEPKT_S8_S8_PKT1_PKT2_PS6_PKT0_PSG_RKNS1_11VectorParam"
        "IT5_EEPKSL_SQ_flllllllbb";
    const char* state_f32_symbol =
        "_ZN5baidu3xpu9xfa_infer23gated_delta_net_decoderI7float16fS3_S3_ffiE"
        "EiPNS1_7ContextEPKT_S8_S8_PKT1_PKT2_PS6_PKT0_PSG_RKNS1_11VectorParamI"
        "T5_EEPKSL_SQ_flllllllbb";
    if (context_fn != nullptr) {
      result.get_context = context_fn;
      result.state_f16 =
          reinterpret_cast<XfaDecoderFn>(dlsym(handle, state_f16_symbol));
      result.state_f32 =
          reinterpret_cast<XfaDecoderFn>(dlsym(handle, state_f32_symbol));
    }
    return result;
  }();
  return api;
}

// Bind the xfa Context to the caller's stream (the provider context caches
// its stream in the same slots sglang's klx wrapper updates).
inline void BindXfaStream(void* ctx, void* stream) {
  if (ctx == nullptr) {
    return;
  }
  void** stream_slot =
      reinterpret_cast<void**>(reinterpret_cast<char*>(ctx) + 0x3b0);
  *stream_slot = stream;
  *reinterpret_cast<unsigned char*>(reinterpret_cast<char*>(ctx) + 0x388) = 0;
}

}  // namespace kunlun_vendor
}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_VENDOR_INFER_H_
