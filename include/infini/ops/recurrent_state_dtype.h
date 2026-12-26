#ifndef INFINI_OPS_RECURRENT_STATE_DTYPE_H_
#define INFINI_OPS_RECURRENT_STATE_DTYPE_H_

#include <type_traits>

#include "device.h"

namespace infini::ops {

// Whether the device's recurrent GDN operators accept a state-pool dtype
// that is independent of the activation dtype (HF `mamba_ssm_dtype`, e.g.
// bf16 activations with a float32 state pool). Callers consult this
// capability query instead of hard-coding device names.
template <Device::Type device_type>
struct RecurrentStateDtypeIndependentOfActivation : std::false_type {};

template <>
struct RecurrentStateDtypeIndependentOfActivation<Device::Type::kKunlun>
    : std::true_type {};

bool RecurrentStateDtypeIndependentOfActivationOf(Device::Type device_type);

}  // namespace infini::ops

#endif
