#ifndef INFINI_OPS_KUNLUN_MROPE_KERNEL_H_
#define INFINI_OPS_KUNLUN_MROPE_KERNEL_H_

#include <limits>
#include <stdexcept>

#include "base/mrope.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/runtime_.h"
#include "native/kunlun/runtime_utils.h"

namespace infini::ops {
namespace kunlun_launch {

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

namespace infini::ops {

// Kunlun Mrope: per-pair axis section rotary embedding (see kernel.xpu).
// Accepts 1-row (plain rope) or 3-row positions, i32/i64, interleaved or
// split-half pairs, full dtype coverage.
template <>
class Operator<Mrope, Device::Type::kKunlun> : public Mrope {
 public:
  using Mrope::Mrope;

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor k, const Tensor cos,
                       const Tensor sin, const Tensor p, int head, int rot,
                       int st, int sh, int sw, bool interleaved, Tensor qo,
                       Tensor ko) {
    (void)head;
    (void)rot;
    (void)st;
    (void)sh;
    (void)sw;
    (void)interleaved;
    if (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat16 &&
        q.dtype() != DataType::kFloat32) {
      return false;
    }
    // Token extents must fit the by-value arg block (unsigned long long
    // counters — no practical limit) and rows fit int64 math.
    (void)qo;
    (void)ko;
    return true;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor cos,
                  const Tensor sin, const Tensor p, int head, int rot, int st,
                  int sh, int sw, bool interleaved, Tensor qo,
                  Tensor ko) const override {
    const int tag = detail::KunlunDtypeTag(q.dtype());
    kunlun_launch::LaunchMrope(
        tag, qo.data(), ko.data(), q.data(), k.data(), cos.data(), sin.data(),
        p.data(), qo.stride(0), ko.stride(0), q.stride(0), k.stride(0),
        cos.stride(0), sin.stride(0), p.ndim() == 2 ? p.stride(0) : 0,
        q.size(0), q.size(1) / head, k.size(1) / head, cos.size(0),
        static_cast<unsigned>(head), static_cast<unsigned>(rot),
        static_cast<unsigned>(st), static_cast<unsigned>(sh),
        static_cast<unsigned>(sw), p.ndim() == 2, interleaved,
        p.dtype() == DataType::kInt64, stream_ ? stream_ : nullptr);
  }
};

}  // namespace infini::ops

#endif
