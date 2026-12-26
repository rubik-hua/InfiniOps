#ifndef INFINI_OPS_KUNLUN_XBF16_UNIT_SCALE_H_
#define INFINI_OPS_KUNLUN_XBF16_UNIT_SCALE_H_

#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "native/kunlun/runtime_.h"

namespace infini::ops {
namespace kunlun_xbf16 {

// Device-resident float32 1.0 used as the scalar scale_x when a Gemm input is
// already stored in xbf16 (float16 storage) form. Allocated during weight
// post-loading so no allocation happens inside graph capture.
inline const float* EnsureUnitScale(const infini::rt::Device& device) {
  static std::mutex mutex;
  static std::unordered_map<int, const float*> scales;
  std::lock_guard<std::mutex> lock(mutex);
  const int index = device.index();
  auto it = scales.find(index);
  if (it != scales.end()) {
    return it->second;
  }
  using Backend = Runtime<Device::Type::kKunlun>;
  void* ptr = nullptr;
  if (Backend::Malloc(&ptr, sizeof(float)) != Backend::kSuccess) {
    throw std::runtime_error("kunlun xbf16: unit scale allocation failed");
  }
  const float one = 1.0f;
  if (Backend::Memcpy(ptr, &one, sizeof(float),
                      Backend::kMemcpyHostToDevice) != Backend::kSuccess) {
    Backend::Free(ptr);
    throw std::runtime_error("kunlun xbf16: unit scale copy failed");
  }
  const float* scale = static_cast<const float*>(ptr);
  scales.emplace(index, scale);
  return scale;
}

}  // namespace kunlun_xbf16
}  // namespace infini::ops

#endif
