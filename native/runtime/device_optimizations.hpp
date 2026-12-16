#pragma once
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace tc {
// Built-in device policy, independent of user-selected execution/profile JSON.
// Unknown hardware keeps the pre-M5 implementation. Add cases only with evidence.
struct DeviceOptimizations {
    const char *id = "legacy";
    const char *gpu = "";
    uint64_t memory = 0;
    bool z_image_suffix_streaming = false;
    bool z_image_hybrid_segments = false;
    bool z_image_memory_lifecycle = false;
    bool z_image_smallest_partition = false;
    bool external_automatic_partitions = false;
    bool coreml_output_copy = false;
    bool z_image_int8_streaming = false;
    bool qwen21_layer_streaming = false;
    bool qwen21_people_streaming = false;

    // Single-layer GPU streaming has no device-specific kernels. The profile
    // only authorizes the measured suffix and multi-layer optimizations.
    void validate_z_image_stream_budget(bool convrot, uint64_t budget) const {
        if (convrot && z_image_int8_streaming && !z_image_suffix_streaming &&
            budget != 0 && budget != (6ull << 30) && budget != (8ull << 30))
            throw std::invalid_argument("Z-Image INT8 streaming on Apple M5 16 GiB supports 6 or 8 GiB budgets");
    }
    unsigned z_image_stream_prefetch(bool convrot, bool hybrid, uint64_t budget,
                                     const char *override = nullptr) const {
        if (hybrid && !z_image_suffix_streaming)
            throw std::invalid_argument("Z-Image GPU+ANE streaming is only enabled for the measured M5 Pro 24 GiB device profile");
        validate_z_image_stream_budget(convrot, budget);
        if (override) {
            if (!z_image_suffix_streaming)
                throw std::invalid_argument("Z-Image prefetch overrides are only enabled for Apple M5 Pro 24 GiB");
            const std::string_view value(override);
            if (value.size() != 1 || value[0] < '1' || value[0] > '8')
                throw std::invalid_argument("TURBOCIDER_Z_STREAM_PREFETCH must be 1 through 8");
            return unsigned(value[0] - '0');
        }
        return convrot && hybrid && z_image_int8_streaming && budget < (8ull << 30) ? 2 : 1;
    }
};
inline constexpr uint64_t z_image_stream_default_budget(uint64_t physical) {
    constexpr uint64_t gib = 1ull << 30;
    if (physical <= 3 * gib) return 0;
    const uint64_t available = physical - 3 * gib;
    const uint64_t floor = available < 6 * gib ? available : 6 * gib;
    const uint64_t target = physical / 2 > floor ? physical / 2 : floor;
    return target < 10 * gib ? target : 10 * gib;
}
inline constexpr DeviceOptimizations legacy_device_optimizations{};
inline constexpr DeviceOptimizations measured_device_optimizations[] = {
    {"m4pro48-coreml-copy-v1", "Apple M4 Pro", 48ull << 30,
     false, false, false, false, false, true, false},
    {"m5pro24-v1", "Apple M5 Pro", 24ull << 30,
     true, true, true, true, true, true, true, true},
    {"m5-16-z-int8-gpu-stream-v1", "Apple M5", 16ull << 30,
     false, false, false, false, false, false, true, false, true},
};
inline const DeviceOptimizations &device_optimizations(std::string_view gpu, uint64_t memory) {
    for (const auto &profile : measured_device_optimizations)
        if (gpu == profile.gpu && memory == profile.memory)
            return profile;
    return legacy_device_optimizations;
}
} // namespace tc
