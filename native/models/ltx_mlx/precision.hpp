#pragma once

#include "../ltx_runtime/ltx_convrot_policy.h"
#include <stdexcept>

namespace tc::ltx_mlx {
// Hardware capability includes both M5+ TensorOps and the required OS support.
// Retain an explicit BF16 route for quality/performance comparisons.
inline ltx_convrot_mode configured_convrot_mode(bool hardware_supported) {
    char error[256] = {};
    const auto mode = ltx_convrot_mode_requested(hardware_supported, error, sizeof(error));
    if (mode == LTX_CONVROT_INVALID) throw std::invalid_argument(error);
    return mode;
}

inline bool configured_convrot_w8a8(bool hardware_supported) {
    return configured_convrot_mode(hardware_supported) == LTX_CONVROT_W8A8;
}
}
