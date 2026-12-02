#include "bridge.hpp"
#include "platform.hpp"
#include "sha256_fd.hpp"
#include "../../runtime/streaming/preset_catalog.hpp"
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <vector>
#include <fstream>
namespace tc {
std::filesystem::path qwen21_dit_cache_root() {
    NSURL *url = [NSFileManager.defaultManager URLForDirectory:NSCachesDirectory
        inDomain:NSUserDomainMask appropriateForURL:nil create:YES error:nil];
    require(url != nil, "Cannot locate the user cache directory for DiT W8A8");
    return std::filesystem::path(url.fileSystemRepresentation) / "TurboCider" / "qwen21-dit-w8a8";
}
DeviceInfo device_info() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return {device ? std::string(device.name.UTF8String) : "unavailable",
            NSProcessInfo.processInfo.physicalMemory};
}
static bool z_image_qualified_m4_max() {
    // Automatic selection is restricted to the device qualified by the
    // matched Z-Image BF16 experiments, not every Metal-capable device.
    static const bool qualified = [] {
        if (@available(macOS 26.0, *)) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            return device && [device.name isEqualToString:@"Apple M4 Max"] &&
                   [device supportsFamily:MTLGPUFamilyApple9];
        }
        return false;
    }();
    return qualified;
}
bool z_image_mpp_swiglu_default() {
    return z_image_qualified_m4_max();
}
bool z_image_virtual_norm_default() {
    return z_image_qualified_m4_max();
}
bool z_image_small_shape_metal_default() {
    return z_image_qualified_m4_max();
}
FluxConfiguration flux_configuration(const std::filesystem::path &root,
                                     const std::string &model) {
    auto t = read_json(root / "transformer/config.json"),
         q = read_json(root / "text_encoder/config.json"), v = read_json(root / "vae/config.json");
    FluxConfiguration result;
    result.heads = [t[@"num_attention_heads"] intValue];
    result.hidden = result.heads * [t[@"attention_head_dim"] intValue];
    result.dual_layers = [t[@"num_layers"] intValue];
    result.single_layers = [t[@"num_single_layers"] intValue];
    require([t[@"attention_head_dim"] intValue] == 128 &&
                [t[@"in_channels"] intValue] == 128 && ![t[@"guidance_embeds"] boolValue],
            "unsupported FLUX.2 configuration");
    require((model == "flux2-klein-4b" && result.heads == 24 && result.dual_layers == 5 &&
             result.single_layers == 20) ||
            (model == "flux2-klein-9b" && result.heads == 32 && result.dual_layers == 8 &&
             result.single_layers == 24),
            "FLUX configuration does not match the selected model module");
    require([q[@"hidden_size"] intValue] > 0 && [q[@"num_hidden_layers"] intValue] == 36 &&
                [q[@"num_attention_heads"] intValue] == 32 &&
                [q[@"num_key_value_heads"] intValue] == 8 &&
                [t[@"joint_attention_dim"] intValue] == [q[@"hidden_size"] intValue] * 3,
            "unsupported Qwen3 configuration");
    require([v[@"latent_channels"] intValue] == 32, "unsupported Flux VAE");
    return result;
}
std::string sha256_file(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    require(stream.good(), "cannot open file for SHA-256: " + path.string());
    CC_SHA256_CTX context;
    require(CC_SHA256_Init(&context) == 1, "cannot initialize SHA-256");
    // App inference runs on libdispatch workers with a roughly 512 KiB stack.
    // A 1 MiB automatic buffer crashes before hashing LoRA/Core ML provenance.
    std::vector<char> buffer(1 << 20);
    while (stream.good()) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        auto count = stream.gcount();
        if (count > 0)
            require(CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(count)) == 1,
                    "cannot update SHA-256");
    }
    require(stream.eof(), "cannot read file for SHA-256: " + path.string());
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    require(CC_SHA256_Final(digest, &context) == 1, "cannot finalize SHA-256");
    static constexpr char hex[] = "0123456789abcdef";
    std::string result(CC_SHA256_DIGEST_LENGTH * 2, '0');
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        result[i * 2] = hex[digest[i] >> 4];
        result[i * 2 + 1] = hex[digest[i] & 15];
    }
    return result;
}
std::string sha256_file_or_empty(const std::filesystem::path &path) {
    try {
        return sha256_file(path);
    } catch (const std::invalid_argument &) {
        return {};
    }
}
std::string sha256_file(int source_fd, const std::atomic<bool> &cancelled) {
    return detail::sha256_fd(source_fd, cancelled);
}
std::string cached_checkpoint_sha256(const std::filesystem::path &path,
                                     CheckpointHashCache &cache, const char *model) {
    const std::string label = std::string(model) + " checkpoint";
    std::error_code error;
    auto absolute = std::filesystem::absolute(path, error);
    require(!error, "cannot resolve " + label + " path: " + path.string());
    auto bytes = std::filesystem::file_size(absolute, error);
    require(!error, "cannot inspect " + label + " size: " + absolute.string());
    auto mtime = std::filesystem::last_write_time(absolute, error);
    require(!error, "cannot inspect " + label + " timestamp: " + absolute.string());
    if (absolute != cache.path || bytes != cache.bytes || mtime != cache.mtime) {
        cache.sha256 = sha256_file_or_empty(absolute);
        require(!cache.sha256.empty(), "cannot hash " + label + ": " + absolute.string());
        auto final_bytes = std::filesystem::file_size(absolute, error);
        require(!error && final_bytes == bytes,
                label + " changed while it was being hashed: " + absolute.string());
        auto final_mtime = std::filesystem::last_write_time(absolute, error);
        require(!error && final_mtime == mtime,
                label + " changed while it was being hashed: " + absolute.string());
        cache.path = absolute;
        cache.bytes = bytes;
        cache.mtime = mtime;
    }
    return cache.sha256;
}
} // namespace tc

#include "../../backends/mlx.hpp"
#include <mlx/version.h>
namespace tc {
NSDictionary *system_info() {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    const auto &optimizations = device_optimizations(
        d ? d.name.UTF8String : "unavailable", [NSProcessInfo processInfo].physicalMemory);
    return @{
        @"abi" : @1,
        @"engine_version" : @"0.2.0-native-dev",
        @"gpu_available" : @(d != nil),
        @"public_streaming_catalog_has_records" : @(!streaming::production_streaming_preset_catalog().records.empty()),
        @"gpu" : d.name ?: @"unavailable",
        @"optimization_profile" : @{
            @"id" : @(optimizations.id),
            @"z_image_suffix_streaming" : @(optimizations.z_image_suffix_streaming),
            @"z_image_int8_streaming" : @(optimizations.z_image_int8_streaming),
            @"z_image_hybrid_segments" : @(optimizations.z_image_hybrid_segments),
            @"z_image_memory_lifecycle" : @(optimizations.z_image_memory_lifecycle),
            @"z_image_smallest_partition" : @(optimizations.z_image_smallest_partition),
            @"external_automatic_partitions" : @(optimizations.external_automatic_partitions),
            @"coreml_output_copy" : @(optimizations.coreml_output_copy),
            @"qwen21_layer_streaming" : @(optimizations.qwen21_layer_streaming)
        },
        @"physical_memory_bytes" : @([NSProcessInfo processInfo].physicalMemory),
        @"recommended_working_set_bytes" : @(d ? d.recommendedMaxWorkingSetSize : 0),
        @"os" : [NSProcessInfo processInfo].operatingSystemVersionString,
        @"mlx_version" : @(mx::version()),
        @"z_image_mpp_swiglu_default" : @(z_image_mpp_swiglu_default()),
        @"z_image_virtual_norm_default" : @(z_image_virtual_norm_default()),
        @"z_image_small_shape_metal_default" : @(z_image_small_shape_metal_default()),
        @"runtime_dependencies" : @[ @"libmlx", @"Metal", @"Foundation", @"ImageIO" ],
        @"python_runtime_required" : @NO
    };
}
} // namespace tc
