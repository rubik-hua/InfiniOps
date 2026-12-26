#ifndef INFINI_OPS_BASE_PREPARE_GEMM_WEIGHT_H_
#define INFINI_OPS_BASE_PREPARE_GEMM_WEIGHT_H_

#include "operator.h"

namespace infini::ops {

// Optional dense-GEMM weight preparation hook. Implementations may rewrite a
// weight buffer in place into a backend-preferred encoding (e.g. Kunlun
// xbf16) and register the companion scale used by Gemm; backends without an
// active implementation make the hook a no-op for callers that query
// `active_implementation_indices`.
class PrepareGemmWeight : public Operator<PrepareGemmWeight> {
 public:
  PrepareGemmWeight(const Tensor weight) {
    (void)weight;
  }

  virtual void operator()(const Tensor weight) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_PREPARE_GEMM_WEIGHT_H_
