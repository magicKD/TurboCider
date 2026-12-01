#pragma once

#include <mlx/array.h>

namespace tc::dense_gpu {

// Matches the qualified MLX NAX rank-32 B projection and BF16 writeback.
bool convrot_lora_fused_b_enabled();
mlx::core::array convrot_lora_fused_b(const mlx::core::array &ranks,
    const mlx::core::array &up, float scale, const mlx::core::array &base);

} // namespace tc::dense_gpu
