#include "bridge.hpp"
#include "../../models/relayvsr/pipeline.hpp"
#include "../../core/json_keys.hpp"
#include "../../models/qwen21/native_route.hpp"
#include <cmath>
namespace tc {
std::string json(id object) {
    NSError *error = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:object
                                                   options:NSJSONWritingSortedKeys
                                                     error:&error];
    if (!data)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return std::string((const char *)data.bytes, data.length);
}
static NSDictionary *dictionary(id value, const char *context) {
    require([value isKindOfClass:NSDictionary.class], std::string(context) + " must be an object");
    return value;
}
NSDictionary *parse_json(const char *s) {
    require(s, "missing JSON");
    NSData *data = [NSData dataWithBytes:s length:strlen(s)];
    auto result = dictionary([NSJSONSerialization JSONObjectWithData:data options:0 error:nil], "JSON");
    reject_duplicate_json_keys(std::string_view((const char *)data.bytes, data.length));
    return result;
}
NSDictionary *read_json(const std::filesystem::path &path) {
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
    require(data != nil, "missing file: " + path.string());
    return dictionary([NSJSONSerialization JSONObjectWithData:data options:0 error:nil],
                      path.c_str());
}
NSDictionary *read_config_json(const std::filesystem::path &path) {
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
    require(data != nil, "missing file: " + path.string());
    auto result = dictionary([NSJSONSerialization JSONObjectWithData:data options:0 error:nil], path.c_str());
    reject_duplicate_json_keys(std::string_view((const char *)data.bytes, data.length));
    return result;
}
std::string string_value(NSDictionary *d, NSString *k, const std::string &fallback) {
    dictionary(d, "container");
    id v = d[k];
    if (!v)
        return fallback;
    require([v isKindOfClass:NSString.class], std::string(k.UTF8String) + " must be string");
    const char *s = [v UTF8String];
    require(s, "invalid UTF-8");
    require(strlen(s) == [v lengthOfBytesUsingEncoding:NSUTF8StringEncoding],
            "embedded NUL is not allowed");
    return s;
}
static double numeric(NSDictionary *d, NSString *k, double fallback) {
    id v = d[k];
    if (!v)
        return fallback;
    require([v isKindOfClass:NSNumber.class] &&
                CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID(),
            std::string(k.UTF8String) + " must be numeric");
    double x = [v doubleValue];
    require(std::isfinite(x), "nonfinite number");
    return x;
}
static int number(NSDictionary *d, NSString *k, int fallback) {
    double x = numeric(d, k, fallback);
    require(x == std::floor(x) && x >= 0 && x <= 2147483647, "invalid integer");
    return int(x);
}
static uint64_t byte_count(NSDictionary *d, NSString *k, uint64_t fallback) {
    double x = numeric(d, k, double(fallback));
    constexpr double maximum = double(1ull << 50);
    require(x == std::floor(x) && x >= 0 && x <= maximum,
            "invalid byte count: " + std::string(k.UTF8String));
    return uint64_t(x);
}
static bool boolean(NSDictionary *d, NSString *k, bool fallback) {
    id v = d[k];
    if (!v)
        return fallback;
    require(CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID(),
            std::string(k.UTF8String) + " must be bool");
    return [v boolValue];
}
static void keys(NSDictionary *d, NSArray *allowed) {
    NSSet *set = [NSSet setWithArray:allowed];
    for (NSString *k in d)
        require([set containsObject:k], "unknown field: " + std::string(k.UTF8String));
}
static void parse_quantized_execution(NSDictionary *d, QuantizedExecutionConfig &c) {
    require([d isKindOfClass:NSDictionary.class], "quantized_execution must be an object");
    require(d[@"enabled"] && d[@"schema_version"], "quantized_execution object requires enabled and schema_version");
    keys(d, @[@"enabled", @"schema_version", @"mode", @"source_residency", @"decode_backend",
              @"precision_profile", @"granularity", @"prefetch_layers", @"persistent_dense_layers",
              @"oversized_layer_policy", @"ane_compute", @"allow_requantization"]);
    if (d[@"enabled"]) c.enabled = boolean(d, @"enabled", false);
    if (d[@"allow_requantization"]) c.allow_requantization = boolean(d, @"allow_requantization", false);
    auto integer = [&](NSString *key, std::optional<uint32_t> &field) {
        if (!d[key]) return;
        id value = d[key];
        require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID() &&
                    std::isfinite([value doubleValue]) && [value doubleValue] >= 0 &&
                    [value doubleValue] <= UINT32_MAX && [value doubleValue] == std::floor([value doubleValue]),
                std::string(key.UTF8String) + " must be uint32");
        field = [value unsignedIntValue];
    };
    integer(@"schema_version", c.schema_version); integer(@"prefetch_layers", c.prefetch_layers);
    integer(@"persistent_dense_layers", c.persistent_dense_layers);
    auto string = [&](NSString *key, std::optional<std::string> &field) { if (d[key]) field = string_value(d, key); };
    string(@"mode", c.mode); string(@"source_residency", c.source_residency);
    string(@"decode_backend", c.decode_backend); string(@"precision_profile", c.precision_profile);
    string(@"granularity", c.granularity); string(@"oversized_layer_policy", c.oversized_layer_policy);
    string(@"ane_compute", c.ane_compute);
    validate_quantized_execution(c);
}
static void parse_tiny_vae(NSDictionary *d, Request &r) {
    dictionary(d, "tiny_vae");
    keys(d, @[@"path", @"encoder", @"decoder", @"preview", @"interval"]);
    require(r.model == "qwen-image-2.1" || r.model == "z-image-turbo" ||
                r.model == "z-image-turbo-gguf",
            "tiny_vae supports Qwen Image 2.1 and Z-Image only");
    TinyVAEConfig c;
    c.path = string_value(d, @"path");
    c.encoder = string_value(d, @"encoder", c.encoder);
    c.decoder = string_value(d, @"decoder", c.decoder);
    c.preview = boolean(d, @"preview", false);
    c.interval = number(d, @"interval", 2);
    require(c.encoder == "original" || c.encoder == "tiny", "tiny_vae.encoder must be original or tiny");
    require(c.decoder == "original" || c.decoder == "tiny", "tiny_vae.decoder must be original or tiny");
    require(c.interval >= 1 && c.interval <= 50, "tiny_vae.interval must be 1...50");
    require(std::filesystem::path(c.path).is_absolute() && std::filesystem::is_regular_file(c.path),
            "tiny_vae.path must be an absolute existing safetensors file");
    r.tiny_vae = std::move(c);
}
static void parse_seedvr2_vae(NSDictionary *d, Request &r) {
    require(r.model == "seedvr2-3b", "seedvr2_vae is only supported by SeedVR2");
    dictionary(d, "seedvr2_vae");
    keys(d, @[@"encoder", @"decoder", @"convolution", @"history", @"tile_rows", @"allocator_cache_bytes",
        @"spatial", @"encoder_spatial", @"spatial_rows", @"spatial_disk_budget_bytes", @"share_upscale_history"]);
    SeedVR2VAEConfig config;
    config.encoder = string_value(d, @"encoder", config.encoder);
    config.decoder = string_value(d, @"decoder", config.decoder);
    config.convolution = string_value(d, @"convolution", config.convolution);
    config.history = string_value(d, @"history", config.history);
    config.share_upscale_history = boolean(d,@"share_upscale_history",false);
    config.spatial = string_value(d, @"spatial", config.spatial);
    config.encoder_spatial = string_value(d, @"encoder_spatial", config.encoder_spatial);
    config.spatial_rows = number(d, @"spatial_rows", config.spatial_rows);
    config.spatial_disk_budget_bytes = byte_count(d, @"spatial_disk_budget_bytes", config.spatial_disk_budget_bytes);
    config.tile_rows = number(d, @"tile_rows", config.tile_rows);
    config.allocator_cache_bytes = byte_count(d, @"allocator_cache_bytes", config.allocator_cache_bytes);
    require(config.decoder == "buffered" || config.decoder == "streaming", "SeedVR2 VAE decoder must be buffered or streaming");
    require(config.encoder == "buffered" || config.encoder == "streaming", "SeedVR2 VAE encoder must be buffered or streaming");
    require(config.history == "compact" || config.history == "frames", "SeedVR2 VAE history must be compact or frames");
    require(!config.share_upscale_history || (config.history=="frames" && config.convolution=="singleton2d" && config.spatial=="full"),
            "share_upscale_history requires frames, singleton2d and full decoder spatial scheduling");
    require(config.spatial == "full" || config.spatial == "file_rows", "SeedVR2 VAE spatial must be full or file_rows");
    require(config.encoder_spatial == "full" || config.encoder_spatial == "file_rows", "SeedVR2 VAE encoder_spatial must be full or file_rows");
    require(config.spatial_rows >= 8 && config.spatial_rows <= 128 && config.spatial_rows % 8 == 0,
        "SeedVR2 spatial row bands must be 8-aligned in 8...128");
    require(config.spatial_disk_budget_bytes > 0 && config.spatial_disk_budget_bytes <= (8ull << 30),
        "SeedVR2 spatial scratch budget must be positive and at most 8 GiB");
    require(config.convolution == "singleton2d" || config.convolution == "conv3d" ||
            config.convolution == "mixed3d" || config.convolution == "tiled3d", "unsupported SeedVR2 VAE convolution recipe");
    require(config.tile_rows >= 128 && config.tile_rows <= 65536 && config.tile_rows % 128 == 0,
            "SeedVR2 convolution tile rows must be a 128-aligned integer in 128...65536");
    require(config.allocator_cache_bytes <= (16ull << 30), "SeedVR2 allocator cache must be in 0...17179869184 bytes");
    r.seedvr2_vae = std::move(config);
}
static NSArray *ltx_option_keys() {
    return @[
        @"ltx_backend", @"ltx_video_vae", @"ltx_video_vae_path", @"ltx_fast_av", @"ltx_video_attention_batch",
        @"ltx_sol_stage1", @"ltx_sol_stage2", @"ltx_sol_tau",
        @"ltx_sol_dense_edge_blocks", @"ltx_sol_dense_edge_steps",
        @"ltx_stage2_text_rows", @"ltx_sparse_mode", @"ltx_sparse_radius",
        @"ltx_sparse_anchor_stride", @"ltx_sparse_tokens_per_frame",
        @"ltx_sparse_keep_blocks"
    ];
}
static void keys_with_ltx_options(NSDictionary *d, NSArray *allowed) {
    NSMutableArray *combined = [allowed mutableCopy];
    [combined addObjectsFromArray:ltx_option_keys()];
    keys(d, combined);
}
static void parse_ltx_options(NSDictionary *d, Request &r) {
    r.ltx_backend = string_value(d, @"ltx_backend", r.ltx_backend);
    r.ltx_video_vae = string_value(d, @"ltx_video_vae", r.ltx_video_vae);
    r.ltx_video_vae_path = string_value(d, @"ltx_video_vae_path");
    r.ltx_fast_av = boolean(d, @"ltx_fast_av", r.ltx_fast_av);
    r.ltx_video_attention_batch = boolean(
        d, @"ltx_video_attention_batch", r.ltx_video_attention_batch);
    r.ltx_sol_stage1 = boolean(d, @"ltx_sol_stage1", r.ltx_sol_stage1);
    r.ltx_sol_stage2 = boolean(d, @"ltx_sol_stage2", r.ltx_sol_stage2);
    r.ltx_sol_tau = numeric(d, @"ltx_sol_tau", r.ltx_sol_tau);
    r.ltx_sol_dense_edge_blocks = number(
        d, @"ltx_sol_dense_edge_blocks", r.ltx_sol_dense_edge_blocks);
    r.ltx_sol_dense_edge_steps = number(
        d, @"ltx_sol_dense_edge_steps", r.ltx_sol_dense_edge_steps);
    r.ltx_stage2_text_rows = number(
        d, @"ltx_stage2_text_rows", r.ltx_stage2_text_rows);
    r.ltx_sparse_mode = number(d, @"ltx_sparse_mode", r.ltx_sparse_mode);
    r.ltx_sparse_radius = number(d, @"ltx_sparse_radius", r.ltx_sparse_radius);
    r.ltx_sparse_anchor_stride = number(
        d, @"ltx_sparse_anchor_stride", r.ltx_sparse_anchor_stride);
    r.ltx_sparse_tokens_per_frame = number(
        d, @"ltx_sparse_tokens_per_frame", r.ltx_sparse_tokens_per_frame);
    r.ltx_sparse_keep_blocks = number(
        d, @"ltx_sparse_keep_blocks", r.ltx_sparse_keep_blocks);
}
static void parse_qwen21_reference_options(NSDictionary *d, Request &r) {
    if (d[@"qwen21_reference_pixel_budget"]) {
        require(!d[@"qwen21_reference_size"], "choose qwen21_reference_pixel_budget or qwen21_reference_size");
        r.qwen21_reference_pixel_budget = number(d, @"qwen21_reference_pixel_budget", 0);
        require(r.qwen21_reference_pixel_budget > 0, "qwen21_reference_pixel_budget must be positive");
    } else {
        r.qwen21_reference_size = number(d, @"qwen21_reference_size", r.qwen21_reference_size);
    }
}

static void parse_qwen21_options(NSDictionary *d, Request &r) {
    r.qwen21_denoiser_backend = string_value(d, @"qwen21_denoiser_backend", r.qwen21_denoiser_backend);
    r.qwen21_native_ane_cache = string_value(d, @"qwen21_native_ane_cache", r.qwen21_native_ane_cache);
    r.qwen21_native_w8_staging = string_value(d, @"qwen21_native_w8_staging", r.qwen21_native_w8_staging);
    if (d[@"qwen21_native_w8_staging"]) r.qwen21_native_w8_staging_specified = true;
    r.qwen21_native_scale_cache = boolean(d, @"qwen21_native_scale_cache", r.qwen21_native_scale_cache);
    if (d[@"qwen21_native_scale_cache"]) r.qwen21_native_scale_cache_specified = true;
    r.qwen21_native_lora_kernel = string_value(d, @"qwen21_native_lora_kernel", r.qwen21_native_lora_kernel);
    if (d[@"qwen21_native_lora_kernel"]) r.qwen21_native_lora_kernel_specified = true;
    if (d[@"qwen21_native_ane_cache"])
        require(!r.qwen21_native_ane_cache.empty(), "qwen21_native_ane_cache must be a nonempty absolute directory");
    if (d[@"qwen21_dit_cache"]) r.qwen21_dit_cache_explicit = true;
    r.hybrid_mlp_mode = string_value(d, @"hybrid_mlp_mode", r.hybrid_mlp_mode);
    r.qwen21_dit_cache = string_value(d, @"qwen21_dit_cache", r.qwen21_dit_cache);
    r.qwen21_stream_weight_budget_bytes = byte_count(d, @"qwen21_stream_weight_budget_bytes", 0);
    r.qwen21_w8a8 = boolean(d, @"qwen21_w8a8", r.qwen21_w8a8);
    if (d[@"qwen21_staged_fast"]) r.qwen21_staged_fast = boolean(d, @"qwen21_staged_fast", true);
    r.qwen21_dit_w8a8 = boolean(d, @"qwen21_dit_w8a8", r.qwen21_dit_w8a8);
    r.qwen21_dit_smoothquant_convrot = boolean(d, @"qwen21_dit_smoothquant_convrot", r.qwen21_dit_smoothquant_convrot);
    r.qwen21_gpu_w8a16 = boolean(d, @"qwen21_gpu_w8a16", r.qwen21_gpu_w8a16);
    parse_qwen21_reference_options(d, r);
    if (d[@"qwen21_gpu_full_ffn_blocks"]) {
        NSArray *blocks = d[@"qwen21_gpu_full_ffn_blocks"];
        require([blocks isKindOfClass:NSArray.class] && blocks.count <= 3,
                "qwen21_gpu_full_ffn_blocks must contain at most three layer indices");
        int previous = -1;
        for (id raw in blocks) {
            require([raw isKindOfClass:NSNumber.class] &&
                        CFGetTypeID((__bridge CFTypeRef)raw) != CFBooleanGetTypeID() &&
                        [raw doubleValue] == [raw intValue] &&
                        [raw intValue] > previous && [raw intValue] < 32,
                    "qwen21_gpu_full_ffn_blocks must be sorted unique indices in [0,31]");
            previous = [raw intValue];
            r.qwen21_gpu_full_ffn_blocks.push_back(previous);
        }
    }
}

void parse_memory_constrained(NSDictionary *d, MemoryConstrainedConfig &config) {
    require([d isKindOfClass:NSDictionary.class],
            "memory_constrained must be an object");
    keys(d, @[
        @"enabled", @"limit_bytes", @"buffer_percent", @"min_free_bytes",
        @"max_refill_slots", @"allow_quality_preserving_tiling"
    ]);
    if (d[@"enabled"]) {
        config.enabled = boolean(d, @"enabled", false);
        config.specified_fields |= MemoryFieldEnabled;
    }
    if (d[@"limit_bytes"]) {
        config.limit_bytes = byte_count(d, @"limit_bytes", 0);
        config.specified_fields |= MemoryFieldLimit;
    }
    if (d[@"buffer_percent"]) {
        config.buffer_percent =
            static_cast<unsigned>(number(d, @"buffer_percent", 15));
        config.specified_fields |= MemoryFieldBufferPercent;
    }
    if (d[@"min_free_bytes"]) {
        config.min_free_bytes = byte_count(d, @"min_free_bytes", 1ull << 30);
        config.specified_fields |= MemoryFieldMinFree;
    }
    if (d[@"max_refill_slots"]) {
        config.max_refill_slots =
            static_cast<unsigned>(number(d, @"max_refill_slots", 3));
        config.specified_fields |= MemoryFieldMaxRefillSlots;
    }
    if (d[@"allow_quality_preserving_tiling"]) {
        config.allow_quality_preserving_tiling = boolean(
            d, @"allow_quality_preserving_tiling", true);
        config.specified_fields |= MemoryFieldAllowTiling;
    }
}
Request request_from_json(NSDictionary *d) {
    int version = number(d, @"schema_version", 1);
    require(version == 1 || version == 2, "unsupported schema_version");
    Request r;
    NSDictionary *request_execution = d;
    if (version == 1) {
        keys_with_ltx_options(d, @[
            @"compile_gpu",  @"schema_version", @"model",
            @"prompt",       @"output",         @"execution",
            @"width",        @"height",         @"steps",
            @"seed",         @"frames",         @"dynamic_text",
            @"dump_tensors", @"ane_manifest", @"encoder_ane_manifest",
            @"allow_approximation",
            @"operation",    @"inputs",         @"fps",
            @"residency",    @"profile",        @"model_variant",
            @"prompt_enhancer_path", @"prompt_enhance", @"prompt_enhance_edit_experimental",
            @"qwen21_w8a8", @"qwen21_staged_fast", @"qwen21_dit_w8a8", @"qwen21_dit_smoothquant_convrot", @"qwen21_gpu_w8a16", @"qwen21_reference_size", @"qwen21_reference_pixel_budget", @"qwen21_dit_cache", @"qwen21_denoiser_backend",
            @"qwen21_gpu_full_ffn_blocks", @"qwen21_native_ane_cache", @"qwen21_native_w8_staging", @"qwen21_native_scale_cache", @"qwen21_native_lora_kernel",
            @"loras",        @"audio",          @"noise_path",
            @"vsa",          @"vsa_sparsity",   @"vsa_tile_size",
            @"vsa_prefix_mode", @"vsa_dense_first_n_steps",
            @"vsa_dense_layers", @"vsa_impl",
            @"lora_strategy", @"streaming_offload", @"memory_budget_bytes", @"qwen21_stream_weight_budget_bytes",
            @"hybrid_mlp_mode",
            @"quantized_cache", @"warmup_iterations", @"memory_constrained", @"seedvr2_vae", @"tiny_vae"
        ]);
        r.model = string_value(d, @"model", r.model);
        if (d[@"seedvr2_vae"]) parse_seedvr2_vae(d[@"seedvr2_vae"], r);
        if (d[@"tiny_vae"]) parse_tiny_vae(d[@"tiny_vae"], r);
        r.hybrid_mlp_mode = string_value(d, @"hybrid_mlp_mode", r.hybrid_mlp_mode);
        r.model_variant = string_value(d, @"model_variant", r.model_variant);
        r.prompt_enhancer_path = string_value(d, @"prompt_enhancer_path");
        r.prompt_enhance = boolean(d, @"prompt_enhance", false);
        r.prompt_enhance_edit_experimental = boolean(d, @"prompt_enhance_edit_experimental", false);
        parse_qwen21_options(d, r);
        auto model_descriptor = module_for(r.model).describe();
        auto descriptor = to_dictionary(model_descriptor);
        r.operation = string_value(d, @"operation",
                                   [descriptor[@"output"] isEqual:@"image+video"] ? model_descriptor.executor_operations.front() :
                                   [descriptor[@"output"] isEqual:@"image"] ? "image.generate"
                                                                            : "video.generate");
        r.prompt = string_value(d, @"prompt");
        r.output = string_value(d, @"output");
        r.execution = string_value(d, @"execution", "gpu");
        r.ane_manifest = string_value(d, @"ane_manifest");
        r.encoder_ane_manifest = string_value(d, @"encoder_ane_manifest");
        r.width = number(d, @"width", model_descriptor.width);
        r.height = number(d, @"height", model_descriptor.height);
        r.frames = number(d, @"frames", model_descriptor.frames);
        r.steps = number(d, @"steps", model_descriptor.steps);
        r.seed = number(d, @"seed", 42);
        r.fps = number(d, @"fps", r.model == rv::kModelID ? 0 : (model_descriptor.fps ? model_descriptor.fps : 24));
        r.compile_gpu = boolean(d, @"compile_gpu", false);
        r.compile_gpu_explicit = d[@"compile_gpu"] != nil;
        r.dynamic_text = boolean(d, @"dynamic_text", true);
        r.allow_approximation = boolean(d, @"allow_approximation", false);
        r.audio = boolean(d, @"audio", model_descriptor.default_audio);
        r.residency = string_value(d, @"residency", model_descriptor.default_residency);
        r.residency_specified = d[@"residency"] != nil;
        r.memory_budget_specified = d[@"memory_budget_bytes"] != nil;
        r.streaming_offload_specified = d[@"streaming_offload"] != nil;
        r.streaming_offload = boolean(d, @"streaming_offload", false);
        r.memory_budget_bytes = byte_count(d, @"memory_budget_bytes", 0);
        if (d[@"memory_constrained"])
            parse_memory_constrained(d[@"memory_constrained"],
                                     r.memory_constrained);
        r.quantized_cache = string_value(d, @"quantized_cache");
        parse_ltx_options(d, r);
        r.warmup_iterations = number(d, @"warmup_iterations", 0);
        require(r.warmup_iterations >= 0 && r.warmup_iterations <= 8,
                "warmup_iterations must be 0...8");
        r.profile = string_value(d, @"profile");
        r.noise_path = string_value(d, @"noise_path");
        r.vsa = boolean(d, @"vsa", false);
        r.vsa_sparsity = numeric(d, @"vsa_sparsity", r.vsa_sparsity);
        r.vsa_tile_size = number(d, @"vsa_tile_size", r.vsa_tile_size);
        r.vsa_prefix_mode = string_value(d, @"vsa_prefix_mode", r.vsa_prefix_mode);
        r.vsa_dense_first_n_steps = number(d, @"vsa_dense_first_n_steps", 0);
        r.vsa_impl = string_value(d, @"vsa_impl", r.vsa_impl);
        if (d[@"vsa_dense_layers"]) {
            NSArray *layers = d[@"vsa_dense_layers"];
            require([layers isKindOfClass:NSArray.class],
                    "vsa_dense_layers must be an array");
            for (id raw in layers) {
                require([raw isKindOfClass:NSNumber.class] &&
                            CFGetTypeID((__bridge CFTypeRef)raw) != CFBooleanGetTypeID() &&
                            [raw doubleValue] == [raw intValue] && [raw intValue] >= 0,
                        "vsa_dense_layers entries must be nonnegative integers");
                r.vsa_dense_layers.push_back([raw intValue]);
            }
        }
    } else {
        keys(d, @[
            @"schema_version", @"model", @"operation", @"inputs", @"outputs", @"sampling",
            @"execution", @"parameters", @"dump_tensors", @"model_variant", @"loras",
            @"lora_strategy"
        ]);
        r.model = string_value(d, @"model", r.model);
        r.model_variant = string_value(d, @"model_variant", r.model_variant);
        auto model_descriptor = module_for(r.model).describe();
        auto descriptor = to_dictionary(model_descriptor);
        r.operation = string_value(d, @"operation");
        require(!r.operation.empty(), "operation is required");
        NSArray *outputs = d[@"outputs"];
        require([outputs isKindOfClass:NSArray.class] && outputs.count == 1,
                "one primary output is required");
        auto output = dictionary(outputs[0], "output");
        keys(output, @[ @"kind", @"path", @"width", @"height", @"frames", @"fps", @"audio" ]);
        const auto expected_kind = model_descriptor.output == "image+video"
            ? (r.operation.starts_with("video.") ? "video" : "image") : model_descriptor.output;
        require(string_value(output, @"kind") == expected_kind,
                "output kind does not match model");
        r.output = string_value(output, @"path");
        r.width = number(output, @"width", [descriptor[@"default_width"] intValue]);
        r.height = number(output, @"height", [descriptor[@"default_height"] intValue]);
        r.frames = number(output, @"frames", [descriptor[@"default_frames"] intValue]);
        r.fps = number(output, @"fps", r.model == rv::kModelID ? 0 : (model_descriptor.fps ? model_descriptor.fps : 24));
        r.audio = boolean(output, @"audio", model_descriptor.default_audio);
        auto sampling = d[@"sampling"] ? dictionary(d[@"sampling"], "sampling") : @{};
        keys(sampling, @[ @"seed", @"steps" ]);
        r.seed = number(sampling, @"seed", 42);
        r.steps = number(sampling, @"steps", [descriptor[@"default_steps"] intValue]);
        auto execution = d[@"execution"] ? dictionary(d[@"execution"], "execution") : @{};
        request_execution = execution;
        keys_with_ltx_options(
            execution,
            @[ @"policy", @"profile", @"ane_manifest", @"encoder_ane_manifest", @"allow_approximation",
               @"residency", @"memory_budget_bytes", @"qwen21_stream_weight_budget_bytes", @"warmup_iterations",
               @"hybrid_mlp_mode",
               @"qwen21_w8a8", @"qwen21_staged_fast", @"qwen21_dit_w8a8", @"qwen21_dit_smoothquant_convrot", @"qwen21_gpu_w8a16", @"qwen21_gpu_full_ffn_blocks", @"qwen21_dit_cache", @"qwen21_denoiser_backend", @"qwen21_native_ane_cache", @"qwen21_native_w8_staging", @"qwen21_native_scale_cache", @"qwen21_native_lora_kernel",
               @"quantized_cache", @"memory_constrained", @"streaming", @"quantized_execution", @"seedvr2_vae" ]);
        if (execution[@"seedvr2_vae"]) parse_seedvr2_vae(execution[@"seedvr2_vae"], r);
        r.execution = string_value(execution, @"policy", "gpu");
        r.profile = string_value(execution, @"profile");
        r.ane_manifest = string_value(execution, @"ane_manifest");
        r.encoder_ane_manifest = string_value(execution, @"encoder_ane_manifest");
        r.allow_approximation = boolean(execution, @"allow_approximation", false);
        parse_qwen21_options(execution, r);
        r.residency = string_value(execution, @"residency", model_descriptor.default_residency);
        r.residency_specified = execution[@"residency"] != nil;
        r.memory_budget_specified = execution[@"memory_budget_bytes"] != nil;
        if (execution[@"streaming"])
            parse_streaming_input(execution[@"streaming"], r.streaming,
                                  r.streaming_selector, "request");
        r.memory_budget_bytes = byte_count(execution, @"memory_budget_bytes", 0);
        if (execution[@"memory_constrained"])
            parse_memory_constrained(execution[@"memory_constrained"],
                                     r.memory_constrained);
        r.quantized_cache = string_value(execution, @"quantized_cache");
        if (execution[@"quantized_execution"]) parse_quantized_execution(execution[@"quantized_execution"], r.quantized_execution);
        parse_ltx_options(execution, r);
        r.warmup_iterations = number(execution, @"warmup_iterations", 0);
        require(r.warmup_iterations >= 0 && r.warmup_iterations <= 8,
                "execution.warmup_iterations must be 0...8");
        auto parameters = d[@"parameters"] ? dictionary(d[@"parameters"], "parameters") : @{};
        keys(parameters, @[ @"dynamic_text", @"compile_gpu", @"noise_path",
                            @"prompt_enhancer_path", @"prompt_enhance", @"prompt_enhance_edit_experimental",
                            @"qwen21_reference_size", @"qwen21_reference_pixel_budget", @"tiny_vae",
                            @"streaming_offload", @"vsa", @"vsa_sparsity",
                            @"vsa_tile_size", @"vsa_prefix_mode",
                            @"vsa_dense_first_n_steps", @"vsa_dense_layers",
                            @"vsa_impl" ]);
        r.compile_gpu = boolean(parameters, @"compile_gpu", false);
        r.compile_gpu_explicit = parameters[@"compile_gpu"] != nil;
        r.dynamic_text = boolean(parameters, @"dynamic_text", true);
        if (parameters[@"tiny_vae"]) parse_tiny_vae(parameters[@"tiny_vae"], r);
        r.noise_path = string_value(parameters, @"noise_path");
        r.prompt_enhancer_path = string_value(parameters, @"prompt_enhancer_path");
        r.prompt_enhance = boolean(parameters, @"prompt_enhance", false);
        r.prompt_enhance_edit_experimental = boolean(parameters, @"prompt_enhance_edit_experimental", false);
        parse_qwen21_reference_options(parameters, r);
        r.streaming_offload = boolean(parameters, @"streaming_offload", false);
        r.streaming_offload_specified = parameters[@"streaming_offload"] != nil;
        r.vsa = boolean(parameters, @"vsa", false);
        r.vsa_sparsity = numeric(parameters, @"vsa_sparsity", r.vsa_sparsity);
        r.vsa_tile_size = number(parameters, @"vsa_tile_size", r.vsa_tile_size);
        r.vsa_prefix_mode = string_value(parameters, @"vsa_prefix_mode", r.vsa_prefix_mode);
        r.vsa_dense_first_n_steps = number(parameters, @"vsa_dense_first_n_steps", 0);
        r.vsa_impl = string_value(parameters, @"vsa_impl", r.vsa_impl);
        if (parameters[@"vsa_dense_layers"]) {
            NSArray *layers = parameters[@"vsa_dense_layers"];
            require([layers isKindOfClass:NSArray.class],
                    "vsa_dense_layers must be an array");
            for (id raw in layers) {
                require([raw isKindOfClass:NSNumber.class] &&
                            CFGetTypeID((__bridge CFTypeRef)raw) != CFBooleanGetTypeID() &&
                            [raw doubleValue] == [raw intValue] && [raw intValue] >= 0,
                        "vsa_dense_layers entries must be nonnegative integers");
                r.vsa_dense_layers.push_back([raw intValue]);
            }
        }
    }
    require(r.model == "ltx-2.5-distilled" || r.ltx_video_vae == "conv",
            "ltx_video_vae is only supported by LTX");
    require(r.ltx_video_vae_path.empty() ||
                (r.model == "ltx-2.5-distilled" && r.ltx_video_vae == "prunavaed" &&
                 std::filesystem::path(r.ltx_video_vae_path).is_absolute()),
            "ltx_video_vae_path requires prunavaed and an absolute path");
    if (r.tiny_vae && (r.tiny_vae->encoder == "tiny" || r.tiny_vae->decoder == "tiny")) {
        require(r.allow_approximation,
                "tiny VAE encoding/final decoding requires allow_approximation=true");
        require(!r.streaming_selector && !r.memory_constrained.enabled,
                "tiny VAE approximation is not calibrated for public streaming/memory-constrained presets");
    }
    if (r.tiny_vae && r.tiny_vae->preview)
        require(!r.streaming_selector && !r.memory_constrained.enabled,
                "tiny preview working set is not calibrated for public streaming/memory-constrained presets");
    r.lora_strategy = string_value(d, @"lora_strategy", r.lora_strategy);
    r.dump = string_value(d, @"dump_tensors");
    if (d[@"loras"]) {
        NSArray *loras = d[@"loras"];
        require([loras isKindOfClass:NSArray.class] && loras.count <= 8,
                "loras must contain at most 8 adapters");
        for (id value in loras) {
            auto lora = dictionary(value, "lora");
            keys(lora, @[ @"path", @"strength", @"role" ]);
            LoRAAsset adapter;
            adapter.path = string_value(lora, @"path");
            adapter.strength = float(numeric(lora, @"strength", 1.0));
            adapter.role = string_value(lora, @"role", "transformer");
            require(!adapter.path.empty(), "lora path is required");
            require(adapter.strength >= -8.0f && adapter.strength <= 8.0f,
                    "lora strength must be -8...8");
            require(adapter.role == "transformer" || adapter.role == "text_encoder" ||
                        adapter.role == "refiner",
                    "unsupported lora role");
            r.loras.push_back(std::move(adapter));
        }
    }
    if (d[@"inputs"]) {
        NSArray *inputs = d[@"inputs"];
        require([inputs isKindOfClass:NSArray.class] && inputs.count <= 32,
                "inputs must be an array of at most 32 assets");
        bool text_seen = !r.prompt.empty();
        for (id value in inputs) {
            auto input = dictionary(value, "input");
            keys(input, @[
                @"kind", @"role", @"path", @"text", @"audio_path", @"include_embedded_audio",
                @"strength"
            ]);
            InputAsset a;
            a.kind = string_value(input, @"kind");
            a.role = string_value(input, @"role");
            if (a.kind == "text") {
                require(a.role == "prompt" && !text_seen, "one prompt input is required");
                r.prompt = string_value(input, @"text");
                text_seen = true;
                continue;
            }
            a.path = string_value(input, @"path");
            require(!a.path.empty() && !a.role.empty(), "media input requires path and role");
            a.audio_path = string_value(input, @"audio_path");
            a.include_audio = boolean(input, @"include_embedded_audio", true);
            a.strength = float(numeric(input, @"strength", a.role == "first_frame" ? 1. : .75));
            require(a.strength >= 0 && a.strength <= 1, "strength must be 0...1");
            require(a.kind == "image" || a.kind == "audio" || a.kind == "video",
                    "unsupported media kind");
            r.inputs.push_back(std::move(a));
        }
    }
    if (r.streaming.specified()) r.streaming_requested = r.streaming;
    if (r.streaming_selector)
        r.streaming_selector_requested = r.streaming_selector;
    resolve_profile(r, request_execution, version == 1 ? @"execution" : @"policy");
    require(!(r.streaming.specified() && r.streaming_selector.has_value()),
            "streaming_config_conflict: manual and selector are mutually exclusive");
    if (r.streaming.specified()) validate_streaming_config(r.streaming);
    if (r.streaming_selector)
        validate_streaming_selector(*r.streaming_selector);
    validate_memory_constrained_request(
        r, [NSProcessInfo processInfo].physicalMemory);
    if (!r.encoder_ane_manifest.empty()) {
        require(r.allow_approximation,
                "encoder_ane_manifest requires allow_approximation=true");
        require(module_for(r.model).describe().supports_encoder_gpu_ane,
                "encoder_ane_manifest is currently supported for FLUX/Z-Image "
                "Qwen3, LTX Gemma4, H3/Qwen Image Qwen3-VL encoders only");
    }
    qwen21::validate_native_denoiser_request(r);
    if (r.execution == "gpu_ane" && !qwen21::native_w1_requested(r)) {
        require(!r.ane_manifest.empty(),
                "gpu_ane requires an explicit ANE manifest or partition directory");
        if (r.model == "ltx-2.5-distilled")
            validate_ltx_ane_profile(r.ane_manifest, r.width, r.height, r.frames, r.fps);
        else if (r.model == "wan2.1-1.3b-qad")
            validate_wan_ane_manifest(r.ane_manifest);
        else if (r.model == "flux2-klein-4b")
            require(r.allow_approximation,
                    "FLUX gpu_ane requires allow_approximation=true");
    }
    return r;
}
} // namespace tc
