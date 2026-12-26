#ifndef INFINI_OPS_BASE_CAUSAL_CONV1D_DECODE_TILED_H_
#define INFINI_OPS_BASE_CAUSAL_CONV1D_DECODE_TILED_H_

#include <array>
#include <cassert>
#include <cstddef>
#include <optional>

#include "operator.h"

namespace infini::ops {

// Single-token causal conv1d decode with tap-major weight [width, dim] and
// time-major state pool [pool, width-1, dim]. `x` and `out` are [rows, dim]
// rows (one token per sequence); `state_indices` holds one int32 slot per row
// and the updated history is written back in place. `apply_silu` fuses the
// activation on the output.
class CausalConv1dDecodeTiled : public Operator<CausalConv1dDecodeTiled> {
 public:
  CausalConv1dDecodeTiled(const Tensor x, const Tensor weight, Tensor state,
                          const std::optional<Tensor> bias,
                          const Tensor state_indices, bool apply_silu,
                          Tensor out)
      : apply_silu_(apply_silu),
        metadata_{x, weight, state, bias, state_indices, out} {
    Validate(metadata_);
    device_ = x.device();
    rows_ = x.shape()[0];
    dim_ = x.shape()[1];
    width_ = weight.shape()[0];
    pool_ = state.shape()[0];
  }

  virtual void operator()(const Tensor x, const Tensor weight, Tensor state,
                          const std::optional<Tensor> bias,
                          const Tensor state_indices, bool apply_silu,
                          Tensor out) const = 0;

 protected:
  using Views = std::array<std::optional<Tensor>, 6>;

  static bool floating(DataType dtype) {
    return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
           dtype == DataType::kFloat32;
  }

  static void Validate(const Views& v) {
    const auto& x = *v[0];
    const auto& weight = *v[1];
    const auto& state = *v[2];
    const auto& indices = *v[4];
    const auto& out = *v[5];
    for (const auto& t : v) {
      if (t) {
        assert(t->device() == x.device() &&
               "tiled conv decode device mismatch");
      }
    }
    assert(floating(x.dtype()) && floating(state.dtype()) &&
           "tiled conv decode dtype mismatch");
    assert(weight.dtype() == x.dtype() && out.dtype() == x.dtype() &&
           (!v[3] || v[3]->dtype() == x.dtype()) &&
           "tiled conv decode tensor dtype mismatch");
    assert(indices.dtype() == DataType::kInt32 &&
           "tiled conv decode indices must be int32");
    assert(x.ndim() == 2 && weight.ndim() == 2 && state.ndim() == 3 &&
           out.ndim() == 2 && indices.ndim() == 1 &&
           "tiled conv decode rank mismatch");
    const auto rows = x.shape()[0];
    const auto dim = x.shape()[1];
    const auto width = weight.shape()[0];
    const auto pool = state.shape()[0];
    assert(rows > 0 && dim > 0 && width >= 2 && width <= 4 && pool > 0 &&
           "tiled conv decode extent mismatch");
    assert(out.shape() == x.shape() && out.IsContiguous() &&
           "tiled conv decode output layout mismatch");
    assert((weight.shape() == Tensor::Shape{width, dim} &&
            weight.IsContiguous()) &&
           "tiled conv decode requires tap-major contiguous weight [width,dim]");
    assert((state.shape() == Tensor::Shape{pool, width - 1, dim} &&
            state.IsContiguous()) &&
           "tiled conv decode requires contiguous [pool,width-1,dim] state");
    assert((!v[3] || (v[3]->shape() == Tensor::Shape{dim} &&
                      v[3]->IsContiguous())) &&
           "tiled conv decode bias shape mismatch");
    assert((indices.shape() == Tensor::Shape{rows} &&
            indices.numel() == rows && indices.IsContiguous()) &&
           "tiled conv decode indices shape mismatch");
    assert(x.stride(1) == 1 &&
           (rows == 1 || x.stride(0) >= static_cast<Tensor::Stride>(dim)) &&
           "tiled conv decode requires contiguous rows");
  }

  Device device_;
  bool apply_silu_{false};
  size_t rows_{0}, dim_{0}, width_{0}, pool_{0};
  const Views metadata_;
};

}  // namespace infini::ops

#endif
