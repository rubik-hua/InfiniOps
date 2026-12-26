#ifndef INFINI_OPS_KUNLUN_SCRATCH_CACHE_LITE_H_
#define INFINI_OPS_KUNLUN_SCRATCH_CACHE_LITE_H_

// Host-side scratch arena for `.xpu` launcher functions (which compile in
// both host and device passes — the full scratch_cache.h drags in the
// runtime_ headers that the device pass cannot digest). Semantics match
// kunlun_scratch::Acquire: per (thread, stream, tag) arena, buffer stays
// valid until the slot grows or the thread exits; growth drains with
// xpu_wait before xpu_free.

#include <xpu/runtime.h>

#include <cstddef>
#include <map>
#include <utility>

namespace infini::ops {
namespace kunlun_scratch_lite {

struct Arena {
  void* ptr = nullptr;
  std::size_t cap = 0;
};

inline std::map<std::pair<void*, const char*>, Arena>& Arenas() {
  static thread_local std::map<std::pair<void*, const char*>, Arena> arenas;
  return arenas;
}

// Returns an already allocated buffer for (stream, tag) without allocating.
inline void* Lookup(void* stream, std::size_t bytes, const char* tag) {
  auto& arenas = Arenas();
  const auto it = arenas.find({stream, tag});
  if (it == arenas.end() || it->second.ptr == nullptr ||
      it->second.cap < bytes) {
    return nullptr;
  }
  return it->second.ptr;
}

inline void* Acquire(void* stream, std::size_t bytes, const char* tag) {
  auto& arenas = Arenas();
  Arena& arena = arenas[{stream, tag}];
  if (arena.cap >= bytes && arena.ptr != nullptr) {
    return arena.ptr;
  }
  auto* xpu_stream = static_cast<XPUStream>(stream);
  if (arena.ptr != nullptr) {
    xpu_wait(xpu_stream);
    xpu_free(arena.ptr);
    arena.ptr = nullptr;
    arena.cap = 0;
  }
  void* raw = nullptr;
  if (xpu_malloc(&raw, bytes) != 0) {
    return nullptr;
  }
  arena.ptr = raw;
  arena.cap = bytes;
  return raw;
}

}  // namespace kunlun_scratch_lite
}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_SCRATCH_CACHE_LITE_H_
