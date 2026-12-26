#include "infini/ops/recurrent_state_dtype.h"

namespace infini::ops {

bool RecurrentStateDtypeIndependentOfActivationOf(Device::Type device_type) {
  switch (device_type) {
    case Device::Type::kKunlun:
      return RecurrentStateDtypeIndependentOfActivation<
                 Device::Type::kKunlun>::value;
    default:
      return false;
  }
}

}  // namespace infini::ops
