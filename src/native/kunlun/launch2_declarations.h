#ifndef INFINI_OPS_KUNLUN_LAUNCH2_DECLARATIONS_H_
#define INFINI_OPS_KUNLUN_LAUNCH2_DECLARATIONS_H_

// Cache layout contract: the kunlun vendor paged-attention kernels address
// the pool with fixed head-major offsets ([blocks, heads, page, dim]) and
// never read declared strides, so every host wrapper and device kernel in
// this backend assumes head-major unconditionally — a token-major build
// would silently contradict the head-major layout query
// (include/infini/ops/paged_cache_layout.h) and the supports() stride
// gates.

// Host-side declarations for the batch-2 Kunlun kernels implemented in
// the per-op `ops/<op>/kernel.xpu` sources and `ops/flash_common.xpu` (compiled
// by the XTDK). Included by the per-op wrappers.

namespace infini::ops {
namespace kunlun_launch {

// tag: 0=f32, 1=f16, 2=bf16 (see elementwise_common.h KunlunDtypeTag).
void LaunchSigmoid(int tag, void* out, const void* in, unsigned long long total,
                   void* stream);
void LaunchSigmoidStrided(
    int tag, void* out, const void* in, const unsigned long long* out_shape,
    const unsigned long long* in_shape, const long long* out_strides,
    const long long* in_strides, unsigned long long output_size,
    unsigned long long ndim, bool out_c, bool in_c, void* stream);
void LaunchRmsNorm(int tag, void* out, const void* in, const void* w,
                   unsigned int rows, int dim, float eps,
                   long long in_row_stride, void* stream);
void LaunchFusedAddRmsNorm(int tag, void* in_out, void* residual, const void* w,
                           unsigned int rows, int dim, float eps,
                           long long in_row_stride,
                           long long residual_row_stride, void* stream);
void LaunchSoftmax(int tag, void* out, const void* in, unsigned int rows,
                   int dim, long long in_row_stride, long long out_row_stride,
                   void* stream);
void LaunchEmbedding(int tag, int index_is_64, void* out, const void* indices,
                     const void* w, unsigned long long total, int emb_dim,
                     unsigned long long vocab, void* stream);
void LaunchCopy(int element_size, void* out, const void* in, int ndim,
                const long long* shape, const long long* in_strides,
                const long long* out_strides, unsigned long long total,
                void* stream);
void LaunchNarrowI64ToI32(void* out, const void* in, unsigned long long total,
                          void* stream);
void LaunchCast(int tag_in, int tag_out, void* out, const void* in,
                unsigned long long total, void* stream);
void LaunchFill(int element_size, int tag, void* out, int ndim,
                const long long* shape, const long long* out_strides,
                unsigned long long total, float value, void* stream);
void LaunchTriangular(bool upper, int element_size, void* out, const void* in,
                      int ndim, const long long* shape,
                      const long long* in_strides, const long long* out_strides,
                      int rows, unsigned long long total, int diagonal,
                      void* stream);
void LaunchArgmax(int tag, void* out, const void* in, unsigned int rows,
                  int dim, long long row_stride, void* stream);
void LaunchRope(int tag, bool interleaved, void* out, const void* in,
                const void* positions, const void* sin_table,
                const void* cos_table, int half, long long x_stride_seq,
                long long x_stride_head, long long y_stride_seq,
                long long y_stride_head, unsigned long long seq,
                unsigned long long heads, unsigned long long batch,
                long long x_stride_batch, long long y_stride_batch,
                bool batched_pos, void* stream);

void LaunchScaleF32(void* y, unsigned long long total, float alpha,
                    void* stream);

void LaunchGatherKv(int tag, void* out, const void* cache, const void* kvlod,
                    const void* block_tables, int kv_heads, int dim,
                    int page_size, int bt_stride, int batch, int kv_tokens,
                    int num_blocks, void* stream);

// Packed decode-attention family (ops/flash_common.xpu).
void LaunchGqaBroadcast(void* out, const void* in, int tokens, int kv_heads,
                        int q_heads, int dim, void* stream);
void LaunchGatherPage(void* out, const void* cache, const void* block_table,
                      int bt_stride, int page_size, int kv_heads, int dim,
                      int clen, int num_blocks, int tag, void* stream);
void LaunchQK(void* scores, const void* q, const void* k, float scale, int clen,
              int heads, int dim, int tag, void* stream);
void LaunchPv(void* out, const void* scores, const void* v, int clen, int heads,
              int dim, int tag, void* stream);


void LaunchRecurrentGdn(int tag, int gate_tag, void* out, void* initial_state,
                        void* final_state, const void* q, const void* k,
                        const void* v, const void* g, const void* beta,
                        const void* initial_indices, const void* final_indices,
                        const int* strides, long long initial_k_stride,
                        long long final_k_stride, bool initial_i64,
                        bool final_i64, bool norm, bool indexed, int pool,
                        int Hk, int ratio, int Dk, int Dv, int Hv_rows,
                        void* stream);


void LaunchGating(int tag, void* g, void* betao, const void* A_log,
                  const void* a, const void* b, const void* dt_bias, int a_b,
                  int a_s, int a_h, int total, int hidden, int seq, float beta,
                  float threshold, void* stream);

void LaunchCausalConvK4(int tag, void* out, void* final_state, void* state,
                        const void* qkv, const void* weight, const void* bias,
                        const void* cu_seqlens, const void* init_indices,
                        const void* final_indices, const int* strides,
                        long long init_k_stride, long long final_k_stride,
                        bool cu_i64, bool init_i64, bool fin_i64, bool packed,
                        int channels, int tokens, int requests, int pool,
                        void* stream);

void LaunchChunkGdr(int tag, void* out, void* final_state, void* state,
                    const void* q, const void* k, const void* v,
                    const void* g, const void* beta, const void* cu_seqlens,
                    const void* init_indices, const void* fin_indices,
                    const int* strides, bool cu_i64, bool init_i64,
                    bool fin_i64, bool norm, bool packed, bool indexed,
                    int T, int pool, int Hk, int ratio, int Dk, int Dv,
                    int requests, void* stream);

void LaunchMrope(int tag, void* qo, void* ko, const void* q, const void* k,
                 const void* cos, const void* sin, const void* p,
                 long long q_os, long long k_os, long long q_is, long long k_is,
                 long long cos_s, long long sin_s, long long p_pa,
                 unsigned long long tokens, unsigned long long qheads,
                 unsigned long long kheads, unsigned long long table_len,
                 unsigned int head, unsigned int rot, unsigned int st,
                 unsigned int sh, unsigned int sw, bool axes, bool interleaved,
                 bool p_i64, void* stream);
}  // namespace kunlun_launch
}  // namespace infini::ops

#endif
