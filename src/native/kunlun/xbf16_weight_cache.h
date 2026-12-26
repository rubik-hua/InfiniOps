#ifndef INFINI_OPS_KUNLUN_XBF16_WEIGHT_CACHE_H_
#define INFINI_OPS_KUNLUN_XBF16_WEIGHT_CACHE_H_

#include <cstddef>
#include <mutex>
#include <unordered_map>

#include "device.h"

namespace infini::ops {
namespace kunlun_xbf16 {

// Host-side registry of repacked bf16 weights. A dense linear weight is
// rewritten in place into xbfloat16 storage once during post-load; the entry
// records the owning device scale (one f32 per weight) together with the
// storage identity (device, data pointer, element count). Gemm consults this
// registry and takes the xbf16 fast path only for prepared buffers; every
// other bf16 Gemm keeps the plain xbLAS path. The entry is rewritten on every
// prepare, so reloading/rebuilding a model at the same address refreshes it.
struct WeightKey {
  const void* data;
  std::size_t numel;
  int device_index;

  bool operator==(const WeightKey& other) const {
    return data == other.data && numel == other.numel &&
           device_index == other.device_index;
  }
};

struct WeightKeyHash {
  std::size_t operator()(const WeightKey& key) const {
    std::size_t h = std::hash<const void*>{}(key.data);
    h ^= std::hash<std::size_t>{}(key.numel) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(key.device_index) + 0x9e3779b97f4a7c15ULL + (h << 6) +
         (h >> 2);
    return h;
  }
};

inline std::mutex& RegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

inline std::unordered_map<WeightKey, const void*, WeightKeyHash>& Registry() {
  static std::unordered_map<WeightKey, const void*, WeightKeyHash> registry;
  return registry;
}

inline WeightKey MakeKey(const void* data, const infini::rt::Device& device,
                         std::size_t numel) {
  return WeightKey{data, numel, device.index()};
}

inline void RegisterWeight(const void* data, const infini::rt::Device& device,
                           std::size_t numel, const void* scale) {
  std::lock_guard<std::mutex> lock(RegistryMutex());
  Registry()[MakeKey(data, device, numel)] = scale;
}

inline const void* LookupScale(const void* data,
                               const infini::rt::Device& device,
                               std::size_t numel) {
  std::lock_guard<std::mutex> lock(RegistryMutex());
  auto& registry = Registry();
  const auto it = registry.find(MakeKey(data, device, numel));
  return it == registry.end() ? nullptr : it->second;
}

}  // namespace kunlun_xbf16
}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_XBF16_WEIGHT_CACHE_H_
