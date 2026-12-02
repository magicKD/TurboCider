#pragma once

#include "../../core/contracts.hpp"
#include <algorithm>
#include <stdexcept>

namespace tc::flux2 {
inline int denoise_start_step(const Request &request) {
    if (request.operation != "image.transform" || request.inputs.empty())
        return 0;
    const float strength = request.inputs.front().strength;
    if (!(strength >= 0.f && strength <= 1.f))
        throw std::invalid_argument("FLUX init-image strength must be 0...1");
    return strength == 0.f ? 0 : std::max(1, int(request.steps * strength));
}
} // namespace tc::flux2
