#ifndef INFINI_OPS_METAX_PER_CHANNEL_QUANT_I8_KERNEL_H_
#define INFINI_OPS_METAX_PER_CHANNEL_QUANT_I8_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "base/per_channel_quant_i8.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops {
namespace metax_per_channel_i8_detail {

// Row-wise symmetric INT8 quantization: one scale per row (dynamic
// per-token activation quantization). Matches the NVIDIA W8A8 provider:
// scale = max(max|x| / 127, 1e-8), round half away from zero, clamp [-127,127].
template <typename T>
__global__ void Kernel(const T* x, std::int8_t* packed, float* scale,
                       std::size_t rows, std::size_t k) {
  __shared__ float maximum[256];
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float m = 0.0f;
    for (std::size_t c = threadIdx.x; c < k; c += blockDim.x) {
      m = fmaxf(m, fabsf(float(x[row * k + c])));
    }
    maximum[threadIdx.x] = m;
    __syncthreads();
    for (unsigned step = 128; step; step /= 2) {
      if (threadIdx.x < step) {
        maximum[threadIdx.x] =
            fmaxf(maximum[threadIdx.x], maximum[threadIdx.x + step]);
      }
      __syncthreads();
    }
    const float s = fmaxf(maximum[0] / 127.0f, 1e-8f);
    if (threadIdx.x == 0) {
      scale[row] = s;
    }
    const float inverse = 1.0f / s;
    for (std::size_t c = threadIdx.x; c < k; c += blockDim.x) {
      float v = float(x[row * k + c]) * inverse;
      int q = v >= 0 ? int(floorf(fabsf(v) + 0.5f))
                     : -int(floorf(fabsf(v) + 0.5f));
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      packed[row * k + c] = std::int8_t(q);
    }
    __syncthreads();
  }
}

template <typename T>
void Launch(const void* x, std::int8_t* packed, float* scale,
            std::size_t rows, std::size_t k,
            Runtime<Device::Type::kMetax>::Stream stream) {
  if (!rows) {
    return;
  }
  const unsigned blocks = unsigned(std::min<std::size_t>(rows, 65535));
  Kernel<T><<<blocks, 256, 0, stream>>>(
      static_cast<const T*>(x), packed, scale, rows, k);
}

inline bool Supports(Tensor x, Tensor packed, Tensor scale) {
  if (x.device().type() != Device::Type::kMetax ||
      x.device() != packed.device() || x.device() != scale.device() ||
      x.ndim() != 2 || x.shape() != packed.shape() || x.shape()[1] == 0 ||
      !x.IsContiguous() || !packed.IsContiguous() || !scale.IsContiguous() ||
      packed.dtype() != DataType::kInt8 ||
      scale.dtype() != DataType::kFloat32 ||
      scale.shape() != Tensor::Shape{x.shape()[0], 1} ||
      (x.dtype() != DataType::kFloat16 &&
       x.dtype() != DataType::kBFloat16 &&
       x.dtype() != DataType::kFloat32)) {
    return false;
  }
  return true;
}

}  // namespace metax_per_channel_i8_detail

template <>
class Operator<PerChannelQuantI8, Device::Type::kMetax, 0>
    : public PerChannelQuantI8 {
 public:
  static bool supports(Tensor x, Tensor packed, Tensor scale) {
    return metax_per_channel_i8_detail::Supports(x, packed, scale);
  }
  Operator(const Tensor x, Tensor packed, Tensor scale)
      : PerChannelQuantI8(x, packed, scale),
        rows_(x.shape()[0]), k_(x.shape()[1]), dtype_(x.dtype()) {
    if (!supports(x, packed, scale)) {
      throw std::invalid_argument("unsupported per-channel INT8 operands");
    }
  }
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    if (!supports(x, packed, scale) || x.shape()[0] != rows_ ||
        x.shape()[1] != k_ || x.dtype() != dtype_) {
      throw std::invalid_argument("unsupported per-channel INT8 operands");
    }
    auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
        stream_ ? stream_ : nullptr);
    DispatchFunc<
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
        {static_cast<int64_t>(dtype_)},
        [&](auto type_tag) {
          using T = TypeMapType<Device::Type::kMetax, ListGet<0>(type_tag)>;
          metax_per_channel_i8_detail::template Launch<T>(
              x.data(), static_cast<std::int8_t*>(packed.data()),
              static_cast<float*>(scale.data()), rows_, k_, stream);
        },
        "MetaxPerChannelQuantI8");
  }

 private:
  std::size_t rows_;
  std::size_t k_;
  DataType dtype_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_PER_CHANNEL_QUANT_I8_KERNEL_H_
