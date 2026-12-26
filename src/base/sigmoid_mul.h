#ifndef INFINI_OPS_BASE_SIGMOID_MUL_H_
#define INFINI_OPS_BASE_SIGMOID_MUL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "operator.h"

namespace infini::ops {

// out = input * sigmoid(gate). `input` and `out` are contiguous
// [rows, heads, dim] tensors; `gate` has the same logical shape but its
// group and head strides may be arbitrary (attention q/gate projections
// interleave the two along the head dimension) while dim is contiguous.
class SigmoidMul : public Operator<SigmoidMul> {
 public:
  SigmoidMul(const Tensor input, const Tensor gate, Tensor out)
      : gate_group_stride_{gate.stride(0)},
        gate_head_stride_{gate.stride(1)},
        rows_{gate.size(0)},
        heads_{gate.size(1)},
        dim_{gate.size(2)} {
    assert(input.ndim() == 3 && gate.ndim() == 3 && out.ndim() == 3);
    assert(input.shape() == gate.shape() && input.shape() == out.shape());
    assert(input.IsContiguous() && out.IsContiguous());
    assert(gate.stride(2) == 1);
    assert(input.dtype() == gate.dtype() && input.dtype() == out.dtype());
    for (const auto& tensor : {input, gate, out}) {
      assert(tensor.device() == input.device());
    }
  }

  virtual void operator()(const Tensor input, const Tensor gate,
                          Tensor out) const = 0;

 protected:
  int64_t gate_group_stride_{0};
  int64_t gate_head_stride_{0};
  size_t rows_{0};
  size_t heads_{0};
  size_t dim_{0};
};

}  // namespace infini::ops
#endif
