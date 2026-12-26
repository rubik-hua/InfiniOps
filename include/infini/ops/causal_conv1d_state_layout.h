#ifndef INFINI_OPS_CAUSAL_CONV1D_STATE_LAYOUT_H_
#define INFINI_OPS_CAUSAL_CONV1D_STATE_LAYOUT_H_

#include "device.h"

namespace infini::ops {

// Layout of the causal-conv state pool expected by the active device
// implementation. kChannelMajor is [pool, channels, kernel-1] (the generic
// contract); kTimeMajor is [pool, kernel-1, channels], which matches the
// vendor tiled decode kernels and is also handled by the in-tree Kunlun
// convolution kernel through its stride metadata.
enum class CausalConv1dStateLayout {
  kChannelMajor,
  kTimeMajor,
};

CausalConv1dStateLayout CausalConv1dStateLayoutOf(Device::Type device_type);

// Whether the tiled single-token decode provider (tap-major weight
// [width, channels] + time-major state) is usable on this device. Calling
// this may preload the linked provider library; callers use it during
// weight post-loading rather than inside graph capture.
bool CausalConv1dDecodeTiledAvailableOf(Device::Type device_type);

}  // namespace infini::ops

#endif
