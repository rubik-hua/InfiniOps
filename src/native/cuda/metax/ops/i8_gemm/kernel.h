#ifndef INFINI_OPS_METAX_I8_GEMM_KERNEL_H_
#define INFINI_OPS_METAX_I8_GEMM_KERNEL_H_

#include <cstdint>
#include <string>
#include <stdexcept>
#include <unordered_map>

#include "base/i8_gemm.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

#include <mctlassEx/mctlassEx.h>

namespace infini::ops {
namespace metax_i8_gemm_detail {

struct Layouts {
  mctlassExMatrixLayout_t a = nullptr;
  mctlassExMatrixLayout_t b = nullptr;
  mctlassExMatrixLayout_t c = nullptr;
  ~Layouts() {
    if (a) mctlassExMatrixLayoutDestroy(a);
    if (b) mctlassExMatrixLayoutDestroy(b);
    if (c) mctlassExMatrixLayoutDestroy(c);
  }
};

struct Desc {
  mctlassExDesc_t p = nullptr;
  ~Desc() {
    if (p) mctlassExDestroyDesc(p);
  }
};

inline void Check(mctlassExStatus status, const char* what) {
  if (status != MCTLASS_EX_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("MetaX I8Gemm ") + what +
                             " failed with status " +
                             std::to_string(static_cast<int>(status)));
  }
}

inline mctlassExHandle_t GetHandle() {
  thread_local mctlassExHandle_t handle = []() {
    mctlassExHandle_t h = nullptr;
    Check(mctlassExHandleCreate(&h), "handle creation");
    return h;
  }();
  return handle;
}

// Per-token / per-channel W8A8 GEMM backed by mctlassEx:
//   c[m,n] = (a_scale[m] * a[m,k]) @ (b_scale[n] * b[n,k]^T) + bias[n]
// a: I8 [m,k] row-major (stride(1)==1); b: I8 [k,n] view of weight [n,k]
// row-major (stride(0)==1, stride(1)>=k); c: BF16 [m,n] row-major.
inline bool Supports(Tensor c, const Tensor a, const Tensor as,
                     const Tensor b, const Tensor bs,
                     const std::optional<Tensor> bias) {
  if (c.device().type() != Device::Type::kMetax ||
      c.device() != a.device() || c.device() != b.device() ||
      c.device() != as.device() || c.device() != bs.device() ||
      c.ndim() != 2 || a.ndim() != 2 || b.ndim() != 2) {
    return false;
  }
  const auto m = c.shape()[0];
  const auto n = c.shape()[1];
  const auto k = a.shape()[1];
  if (!m || !n || !k || a.shape()[0] != m || b.shape()[0] != k ||
      b.shape()[1] != n || a.dtype() != DataType::kInt8 ||
      b.dtype() != DataType::kInt8 || as.dtype() != DataType::kFloat32 ||
      bs.dtype() != DataType::kFloat32 || c.dtype() != DataType::kBFloat16 ||
      as.shape() != Tensor::Shape{m, 1} ||
      bs.shape() != Tensor::Shape{n, 1} || !as.IsContiguous() ||
      !bs.IsContiguous() || a.strides().size() != 2 ||
      b.strides().size() != 2 || c.strides().size() != 2 ||
      a.stride(1) != 1 || a.stride(0) < static_cast<std::int64_t>(k) ||
      b.stride(0) != 1 || b.stride(1) < static_cast<std::int64_t>(k) ||
      c.stride(1) != 1 || c.stride(0) < static_cast<std::int64_t>(n)) {
    return false;
  }
  if (bias) {
    if (bias->device() != c.device() || bias->dtype() != c.dtype()) {
      return false;
    }
    const bool vector_contiguous =
        bias->IsContiguous() && bias->numel() == n;
    const bool broadcast_rows =
        bias->ndim() == 2 && bias->shape() == Tensor::Shape{m, n} &&
        bias->stride(0) == 0 && bias->stride(1) == 1;
    if (!vector_contiguous && !broadcast_rows) {
      return false;
    }
  }
  return true;
}

struct LayoutKey {
  std::int64_t m;
  std::int64_t k;
  std::int64_t n;
  std::int64_t lda;
  std::int64_t ldb;
  std::int64_t ldc;

  bool operator==(const LayoutKey& o) const {
    return m == o.m && k == o.k && n == o.n && lda == o.lda &&
           ldb == o.ldb && ldc == o.ldc;
  }
};

struct LayoutKeyHash {
  std::size_t operator()(const LayoutKey& key) const {
    std::size_t h = static_cast<std::size_t>(key.m) * 1315423911u;
    h ^= static_cast<std::size_t>(key.k) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= static_cast<std::size_t>(key.n) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= static_cast<std::size_t>(key.lda) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= static_cast<std::size_t>(key.ldb) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= static_cast<std::size_t>(key.ldc) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    return h;
  }
};

// mctlassEx layout/descriptor creation is host-side metadata setup that costs
// tens of microseconds per call.  Caching them per thread removes that
// overhead from every W8A8 linear invocation; only data/scale pointers change
// and those are refreshed on the cached descriptor in place.
Layouts& GetLayouts(const LayoutKey& key) {
  thread_local std::unordered_map<LayoutKey, Layouts, LayoutKeyHash> cache;
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  Layouts layouts;
  Check(mctlassExMatrixLayoutCreate(
            &layouts.a, MCTLASS_EX_DATATYPE_INT8,
            static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.k),
            key.lda),
        "A layout");
  Check(mctlassExMatrixLayoutCreate(
            &layouts.b, MCTLASS_EX_DATATYPE_INT8,
            static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.n),
            key.ldb),
        "B layout");
  Check(mctlassExMatrixLayoutCreate(
            &layouts.c, MCTLASS_EX_DATATYPE_BF16,
            static_cast<uint64_t>(key.m), static_cast<uint64_t>(key.n),
            key.ldc),
        "C layout");

  const int row_major = MCTLASS_EX_ORDER_ROW_MAJOR;
  const int col_major = MCTLASS_EX_ORDER_COLUMN_MAJOR;
  const std::int64_t batch = 1;
  Check(mctlassExMatrixLayoutSetAttribute(
            layouts.a, MCTLASS_EX_MATRIX_LAYOUT_ORDER, &row_major,
            sizeof(row_major)),
        "A order");
  Check(mctlassExMatrixLayoutSetAttribute(
            layouts.a, MCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch,
            sizeof(batch)),
        "A batch");
  Check(mctlassExMatrixLayoutSetAttribute(
            layouts.b, MCTLASS_EX_MATRIX_LAYOUT_ORDER, &col_major,
            sizeof(col_major)),
        "B order");
  Check(mctlassExMatrixLayoutSetAttribute(
            layouts.b, MCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch,
            sizeof(batch)),
        "B batch");
  Check(mctlassExMatrixLayoutSetAttribute(
            layouts.c, MCTLASS_EX_MATRIX_LAYOUT_ORDER, &row_major,
            sizeof(row_major)),
        "C order");
  Check(mctlassExMatrixLayoutSetAttribute(
            layouts.c, MCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch,
            sizeof(batch)),
        "C batch");
  auto [pos, inserted] = cache.emplace(key, layouts);
  if (inserted) {
    // Ownership moved into the cache; prevent the local from destroying the
    // handles we just stored.
    layouts.a = nullptr;
    layouts.b = nullptr;
    layouts.c = nullptr;
  }
  return pos->second;
}

struct CachedDesc {
  mctlassExDesc_t p = nullptr;
  const void* as_ptr = nullptr;
  const void* bs_ptr = nullptr;
  const void* bias_ptr = nullptr;
};

CachedDesc& GetDesc(bool has_bias) {
  thread_local CachedDesc descs[2];
  CachedDesc& desc = descs[has_bias ? 1 : 0];
  if (desc.p) {
    return desc;
  }
  Check(mctlassExCreateDesc(&desc.p), "descriptor creation");
  // Attribute values mirror the mctlassEx W8A8 python wrapper:
  // compute type 3 (FP32 scale/accumulate path), FP32 scales, and
  // AvBv epilogue (per-token A scale x per-channel B scale).
  const int compute_type = static_cast<int>(MCTLASS_EX_DATATYPE_FP32);
  const int scale_type = static_cast<int>(MCTLASS_EX_DATATYPE_FP32);
  const int epilogue_type =
      has_bias ? MCTLASS_EX_EPILOGUE_TYPE_AvBv_BIAS
               : MCTLASS_EX_EPILOGUE_TYPE_AvBv;
  Check(mctlassExDescSetAttribute(
            desc.p, MCTLASS_EX_DESC_COMPUTE_TYPE, &compute_type,
            sizeof(compute_type)),
        "compute type");
  Check(mctlassExDescSetAttribute(
            desc.p, MCTLASS_EX_DESC_A_SCALE_TYPE, &scale_type,
            sizeof(scale_type)),
        "A scale type");
  Check(mctlassExDescSetAttribute(
            desc.p, MCTLASS_EX_DESC_B_SCALE_TYPE, &scale_type,
            sizeof(scale_type)),
        "B scale type");
  Check(mctlassExDescSetAttribute(
            desc.p, MCTLASS_EX_DESC_EPILOGUE_TYPE, &epilogue_type,
            sizeof(epilogue_type)),
        "epilogue type");
  return desc;
}

inline void Run(Tensor c, const Tensor a, const Tensor as, const Tensor b,
                const Tensor bs, const std::optional<Tensor> bias,
                mctlassExHandle_t handle,
                Runtime<Device::Type::kMetax>::Stream stream) {
  const auto m = c.shape()[0];
  const auto n = c.shape()[1];
  const auto k = a.shape()[1];

  const LayoutKey key{
      static_cast<std::int64_t>(m), static_cast<std::int64_t>(k),
      static_cast<std::int64_t>(n), static_cast<std::int64_t>(a.stride(0)),
      static_cast<std::int64_t>(b.stride(1)),
      static_cast<std::int64_t>(c.stride(0))};
  Layouts& layouts = GetLayouts(key);
  CachedDesc& desc = GetDesc(bias.has_value());

  const void* as_ptr = as.data();
  const void* bs_ptr = bs.data();
  if (desc.as_ptr != as_ptr) {
    Check(mctlassExDescSetAttribute(
              desc.p, MCTLASS_EX_DESC_A_SCALE_POINTER, &as_ptr,
              sizeof(as_ptr)),
          "A scale pointer");
    desc.as_ptr = as_ptr;
  }
  if (desc.bs_ptr != bs_ptr) {
    Check(mctlassExDescSetAttribute(
              desc.p, MCTLASS_EX_DESC_B_SCALE_POINTER, &bs_ptr,
              sizeof(bs_ptr)),
          "B scale pointer");
    desc.bs_ptr = bs_ptr;
  }
  if (bias) {
    const void* bias_ptr = bias->data();
    if (desc.bias_ptr != bias_ptr) {
      Check(mctlassExDescSetAttribute(
                desc.p, MCTLASS_EX_DESC_BIAS_POINTER, &bias_ptr,
                sizeof(bias_ptr)),
            "bias pointer");
      desc.bias_ptr = bias_ptr;
    }
  }

  mctlassExUniversalGemmAlgo_t algo = MCTLASS_EX_UNIVERSAL_ALGO_DEFAULT;
  Check(mctlassExUniversalGemmBasic(
            handle, desc.p, a.data(), layouts.a, b.data(), layouts.b,
            c.data(), layouts.c, &algo, nullptr, 0,
            static_cast<mcStream_t>(stream)),
        "universal gemm");
}

}  // namespace metax_i8_gemm_detail

template <>
class Operator<I8Gemm, Device::Type::kMetax, 0> : public I8Gemm {
 public:
  static bool supports(Tensor c, const Tensor a, const Tensor as,
                       const Tensor b, const Tensor bs,
                       const std::optional<Tensor> bias) {
    return metax_i8_gemm_detail::Supports(c, a, as, b, bs, bias);
  }
  Operator(Tensor c, const Tensor a, const Tensor as, const Tensor b,
           const Tensor bs, const std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias) {
    if (!supports(c, a, as, b, bs, bias)) {
      throw std::invalid_argument("unsupported I8Gemm operands");
    }
  }
  bool capture_safe() const override { return false; }
  void operator()(Tensor c, const Tensor a, const Tensor as, const Tensor b,
                  const Tensor bs,
                  const std::optional<Tensor> bias) const override {
    if (!supports(c, a, as, b, bs, bias)) {
      throw std::invalid_argument("unsupported I8Gemm operands");
    }
    auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
        stream_ ? stream_ : nullptr);
    metax_i8_gemm_detail::Run(
        c, a, as, b, bs, bias, metax_i8_gemm_detail::GetHandle(), stream);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_I8_GEMM_KERNEL_H_
