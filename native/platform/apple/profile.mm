#include "bridge.hpp"
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>
namespace tc {
static void profile_keys(NSDictionary *d, NSArray *allowed) {
    auto keys = [NSSet setWithArray:allowed];
    for (NSString *key in d)
        require([keys containsObject:key], "unknown profile field: " + std::string(key.UTF8String));
}
static bool profile_number(id value) {
    return [value isKindOfClass:NSNumber.class] &&
           CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID();
}
void resolve_profile(Request &r, NSDictionary *request_execution, NSString *policy_key) {
    if (r.profile.empty())
        return;
    auto path = std::filesystem::absolute(r.profile);
    auto d = read_config_json(path);
    profile_keys(d, @[ @"schema_version", @"enabled", @"match", @"models" ]);
    require(profile_number(d[@"schema_version"]) &&
                ([d[@"schema_version"] doubleValue] == 1 || [d[@"schema_version"] doubleValue] == 2),
            "profile schema must be 1 or 2");
    const bool v2 = [d[@"schema_version"] intValue] == 2;
    require(d[@"enabled"] && CFGetTypeID((__bridge CFTypeRef)d[@"enabled"]) == CFBooleanGetTypeID(),
            "profile enabled must be boolean");
    if (![d[@"enabled"] boolValue]) {
        require(r.execution != "gpu_ane", "hybrid profile is disabled");
        if (r.execution == "profile") r.execution = "gpu";
        return;
    }
    NSDictionary *match = d[@"match"];
    require([match isKindOfClass:NSDictionary.class], "profile requires hardware match");
    profile_keys(match, @[ @"gpu_name", @"memory_bytes" ]);
    require([match[@"gpu_name"] isKindOfClass:NSString.class] &&
                profile_number(match[@"memory_bytes"]),
            "profile hardware identity has invalid types");
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    require(gpu && [match[@"gpu_name"] isEqual:gpu.name],
            "device profile GPU does not match this machine");
    uint64_t physical = NSProcessInfo.processInfo.physicalMemory;
    require([match[@"memory_bytes"] unsignedLongLongValue] == physical,
            "device profile memory does not match this machine");
    NSDictionary *models = d[@"models"];
    require([models isKindOfClass:NSDictionary.class], "profile models must be object");
    NSDictionary *model = models[@(r.model.c_str())];
    require([model isKindOfClass:NSDictionary.class], "profile does not contain requested model");
    NSMutableArray *allowed = [@[
        @"policy", @"residency", @"allow_approximation", @"ane_manifest", @"encoder_ane_manifest", @"memory_budget_bytes",
        @"allocator_cache_bytes", @"warmup_iterations", @"coreml_export",
        @"streaming_offload", @"quantized_cache", @"memory_constrained"
    ] mutableCopy];
    if (v2) [allowed addObject:@"streaming"];
    profile_keys(model, allowed);
    if (v2) {
        StreamingConfig profile_manual;
        std::optional<StreamingSelector> profile_selector;
        if (model[@"streaming"])
            parse_streaming_input(model[@"streaming"], profile_manual,
                                  profile_selector, "profile");
        if (r.streaming_selector_requested) {
            r.streaming = {};
            r.streaming_selector = r.streaming_selector_requested;
        } else if (r.streaming_requested) {
            r.streaming_selector.reset();
            if (profile_selector) {
                r.streaming = *r.streaming_requested;
            } else {
                overlay_streaming_config(profile_manual,
                                         *r.streaming_requested);
                r.streaming = std::move(profile_manual);
            }
        } else if (profile_selector) {
            r.streaming = {};
            r.streaming_selector = std::move(profile_selector);
        } else {
            r.streaming_selector.reset();
            r.streaming = std::move(profile_manual);
        }
    }
    r.residency_specified |= model[@"residency"] != nil;
    r.memory_budget_specified |= model[@"memory_budget_bytes"] != nil;
    r.streaming_offload_specified |= model[@"streaming_offload"] != nil;
    const MemoryConstrainedConfig request_memory = r.memory_constrained;
    MemoryConstrainedConfig effective_memory;
    if (model[@"memory_constrained"])
        parse_memory_constrained(model[@"memory_constrained"], effective_memory);
    overlay_memory_config(effective_memory, request_memory);
    r.memory_constrained = effective_memory;
    const auto policy = string_value(model, @"policy", "gpu");
    require(policy == "gpu" || policy == "auto" || policy == "gpu_ane",
            "unknown profile execution mode");
    if (!request_execution[policy_key] || r.execution == "profile") r.execution = policy;
    const auto residency = string_value(model, @"residency", r.residency);
    if (!request_execution[@"residency"]) r.residency = residency;
    auto path_default = [&](NSString *key, std::string &value) {
        const auto configured = string_value(model, key);
        if (!request_execution[key] && !configured.empty())
            value = (path.parent_path() / configured).lexically_normal().string();
    };
    path_default(@"quantized_cache", r.quantized_cache);
    if (model[@"streaming_offload"]) {
        require(CFGetTypeID((__bridge CFTypeRef)model[@"streaming_offload"]) ==
                    CFBooleanGetTypeID(),
                "profile streaming_offload must be boolean");
        if (!request_execution[@"streaming_offload"])
            r.streaming_offload = [model[@"streaming_offload"] boolValue];
    }
    if (model[@"allow_approximation"]) {
        require(CFGetTypeID((__bridge CFTypeRef)model[@"allow_approximation"]) ==
                    CFBooleanGetTypeID(),
                "profile approximation must be boolean");
        if (!request_execution[@"allow_approximation"])
            r.allow_approximation = [model[@"allow_approximation"] boolValue];
    }
    // A profile's denoiser partition belongs to its policy. An explicit GPU
    // request can still use a separately requested encoder partition.
    if (r.execution != "gpu" && r.allow_approximation) path_default(@"ane_manifest", r.ane_manifest);
    else (void)string_value(model, @"ane_manifest");
    if (r.allow_approximation) path_default(@"encoder_ane_manifest", r.encoder_ane_manifest);
    else (void)string_value(model, @"encoder_ane_manifest");
    auto bounded = [&](NSString *key, uint64_t fallback, uint64_t upper) {
        id value = model[key];
        if (!value)
            return fallback;
        require([value isKindOfClass:NSNumber.class] &&
                    CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID(),
                "profile budget must be numeric");
        double x = [value doubleValue];
        uint64_t n = [value unsignedLongLongValue];
        require(x >= 0 && x <= double(upper) && double(n) == x, "invalid profile budget");
        return n;
    };
    const auto memory_budget = bounded(@"memory_budget_bytes", r.memory_budget_bytes, physical);
    if (!request_execution[@"memory_budget_bytes"]) r.memory_budget_bytes = memory_budget;
    r.allocator_cache_bytes =
        bounded(@"allocator_cache_bytes", r.allocator_cache_bytes, physical / 4);
    const auto warmup = int(bounded(@"warmup_iterations", r.warmup_iterations, 8));
    if (!request_execution[@"warmup_iterations"]) r.warmup_iterations = warmup;
    auto content = json(d);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(content.data(), CC_LONG(content.size()), digest);
    for (auto byte : digest) {
        char pair[3];
        snprintf(pair, sizeof(pair), "%02x", byte);
        r.profile_identity += pair;
    }
}
} // namespace tc
