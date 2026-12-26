#include "infini/ops/causal_conv1d_state_layout.h"

#include "native/kunlun/vendor_infer.h"

namespace infini::ops {

CausalConv1dStateLayout CausalConv1dStateLayoutOf(Device::Type device_type) {
  switch (device_type) {
    case Device::Type::kKunlun:
      return CausalConv1dStateLayout::kTimeMajor;
    default:
      return CausalConv1dStateLayout::kChannelMajor;
  }
}

bool CausalConv1dDecodeTiledAvailableOf(Device::Type device_type) {
  switch (device_type) {
    case Device::Type::kKunlun:
      return kunlun_vendor::TiledConv().valid();
    default:
      return false;
  }
}

}  // namespace infini::ops
