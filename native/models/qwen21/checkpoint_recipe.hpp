#pragma once
#include "../../core/contracts.hpp"
#include "sequence.hpp"
#include "reference_budget.hpp"
#include "viggle_adapter.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace tc::qwen21 {
// Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b:
// model_index.json and scheduler/scheduler_config.json. CFG=1, shift=1,
// use_dynamic_shifting=false, shift_terminal=null. FINAL sigma nodes,
// independent of canvas size, not the shifted Viggle adapter schedule.
inline constexpr std::array<float,9> turbo_sigma_nodes{
    1.f,.978453f,.95418f,.926626f,.89508f,.845148f,.704534f,.414568f,0.f};
inline constexpr std::string_view turbo_sampler_identity="qwen21-turbo-authored-fixed8-cfg1-v1";
inline bool turbo_checkpoint(const std::filesystem::path& path) {
    const auto name=path.filename().string();
    return name=="qwen_image_2.1_turbo_bf16.safetensors" || name=="qwen_image_2.1_turbo_int8_convrot.safetensors";
}
inline const char *checkpoint_model_variant(const std::filesystem::path &path) {
    return turbo_checkpoint(path) ? "qwen-image-2.1-turbo" : "qwen-image-2.1";
}
inline bool convrot_checkpoint(const std::filesystem::path& path) {
    const auto name=path.filename().string();
    return name=="qwen_image_2.1_int8_convrot.safetensors" || name=="qwen_image_2.1_turbo_int8_convrot.safetensors";
}
inline bool configured_convrot_packed() {
    const char* raw=std::getenv("TURBOCIDER_QWEN21_CONVROT_PACKED");
    if(raw && std::string_view(raw)!="0" && std::string_view(raw)!="1")
        throw std::invalid_argument("Qwen21 ConvRot packing requires0 or1");
    return !raw || std::string_view(raw)=="1";
}
// A single switch selects both components; component overrides allow the
// encoder and DiT to be measured independently against the same checkpoint.
// The runtime supplies the Metal capability: M5+ defaults to W8A8, while
// older GPUs retain floating activations. Overrides are useful for A/B runs.
inline bool configured_convrot_w8a8(bool encoder=false,bool hardware_supported=false) {
    const auto read=[](const char* key,const char* raw) {
        if(raw && std::string_view(raw)!="0" && std::string_view(raw)!="1")
            throw std::invalid_argument(std::string(key)+" requires 0 or 1");
        return raw && std::string_view(raw)=="1";
    };
    const char* common=std::getenv("TURBOCIDER_QWEN21_CONVROT_W8A8");
    const bool enabled=common ? read("TURBOCIDER_QWEN21_CONVROT_W8A8",common) : hardware_supported;
    const char* key=encoder ? "TURBOCIDER_QWEN21_CONVROT_W8A8_ENCODER" :
                             "TURBOCIDER_QWEN21_CONVROT_W8A8_DIT";
    const char* component=std::getenv(key);
    return component ? read(key,component) : enabled;
}
inline std::filesystem::path transformer_checkpoint_source(const std::filesystem::path& root) {
    // Existing base roots retain their preference. A separate Turbo/ConvRot
    // root uses the ORIGINAL filename and shared read-only companions. Never
    // rename Turbo to base: schedule and source must agree. A filename chooses
    // a recipe, not a content/quality verification certificate.
    for(const char* name:{"qwen_image_2.1_bf16.safetensors","qwen_image_2.1_int8_convrot.safetensors",
        "qwen_image_2.1_turbo_bf16.safetensors","qwen_image_2.1_turbo_int8_convrot.safetensors","qwen-image-2.1-Q4_K_M.gguf"}) {
        const auto path=root/"diffusion_models"/name;
        if(std::filesystem::is_regular_file(path))return path;
    }
    throw std::invalid_argument("missing supported Qwen Image 2.1 base/Turbo/ConvRot/GGUF checkpoint");
}
inline bool plain_gpu_reference_route(const Request& r) {
    return (r.execution == "gpu" || r.execution == "auto") &&
        r.hybrid_mlp_mode == "auto" && r.qwen21_denoiser_backend == "mlx" &&
        r.ane_manifest.empty() && r.encoder_ane_manifest.empty() && r.residency != "streamed";
}
inline constexpr int64_t maximum_streamed_turbo_canvas_pixels = 768 * 512;
inline constexpr int maximum_streamed_turbo_tiny_side = 1024;

// These are the two rank-32 assets registered by PoseStudioAssets. Match the
// name for planning and verify the content on the opened file before use.
inline const char *people_adapter_digest(const std::filesystem::path &path) {
    const auto name = path.filename();
    if (name == "VNCCS_QI2_PoseStudioV3.safetensors")
        return "52d63d76658f8098469e0346d287d88ad8e5ba6f76bb17ccfe57c7357bcbbdbb";
    if (name == "NSFW Qwen Lora.safetensors")
        return "c29f503f3515877882fd6b10f6849c78a4f2337c09021f4bd4b93d060c311aea";
    return nullptr;
}

inline bool convrot_stream_ane_requested(const Request &r);

// Only the fixed, base-model single-reference edit can reuse the decode
// graph. The shared streaming checks below still apply to both executors.
inline bool convrot_stream_ane_edit(const Request &r) {
    return r.model == "qwen-image-2.1" && r.operation == "image.edit" &&
        r.width == 1024 && r.height == 1024 && r.frames == 1 && !r.audio &&
        r.inputs.size() == 1 && r.loras.empty() && r.qwen21_reference_size == 1024 &&
        r.qwen21_reference_pixel_budget == 262144 && r.tiny_vae && r.tiny_vae->encoder == "original" &&
        !r.ane_manifest.empty() && convrot_stream_ane_requested(r);
}

// Request geometry only. The planner also checks the device policy and
// the installed model must supply both ConvRot components.
inline bool streamed_people_request(const Request &r) {
    if (r.residency != "streamed" || r.model_variant != "qwen-image-2.1-turbo" ||
        r.steps != 8 || !((r.execution == "gpu" && r.hybrid_mlp_mode == "auto" && r.ane_manifest.empty()) ||
                          convrot_stream_ane_edit(r)) ||
        r.qwen21_denoiser_backend != "mlx" || !r.encoder_ane_manifest.empty() ||
        !r.allow_approximation || r.qwen21_stream_weight_budget_bytes || !r.tiny_vae ||
        r.tiny_vae->decoder != "tiny" || r.tiny_vae->preview ||
        r.width > maximum_streamed_turbo_tiny_side || r.height > maximum_streamed_turbo_tiny_side)
        return false;
    if (r.operation == "image.edit") {
        if (r.inputs.empty() || r.inputs.size() > 3 || r.qwen21_reference_pixel_budget <= 0 ||
            r.qwen21_reference_pixel_budget > maximum_reference_pixel_budget) return false;
    } else if (r.operation != "image.generate" || !r.inputs.empty()) return false;
    if (r.loras.empty())
        return r.operation == "image.edit" && int64_t(r.width) * r.height > maximum_streamed_turbo_canvas_pixels;
    return r.loras.size() == 1 && r.loras.front().role == "transformer" && people_adapter_digest(r.loras.front().path);
}

inline void validate_people_stream_sources(bool convrot_dit, bool convrot_encoder, bool w8a8_available) {
    if (!convrot_dit || !convrot_encoder || !w8a8_available ||
        !configured_convrot_w8a8(false, w8a8_available) || !configured_convrot_w8a8(true, w8a8_available))
        throw std::invalid_argument("People Studio streaming requires ConvRot INT8 W8A8 for both the encoder and transformer");
}

inline bool standard_gpu_lora_route(const Request& r) {
    return r.execution == "gpu" && (plain_gpu_reference_route(r) || (!r.loras.empty() && streamed_people_request(r))) &&
        r.qwen21_dit_cache == "off" && !r.prompt_enhance && !r.streaming.active() &&
        !r.memory_constrained.enabled &&
        (r.lora_strategy == "auto" || r.lora_strategy == "inference_time");
}
inline bool is_viggle_adapter(const LoRAAsset& adapter) {
    return viggle_v021_adapter(std::filesystem::path(adapter.path).filename().string()) != nullptr;
}
inline bool ordinary_adapter_list(const Request& r) {
    return std::none_of(r.loras.begin(), r.loras.end(), is_viggle_adapter);
}
inline constexpr int64_t maximum_staged_turbo_canvas_pixels = 768 * 1536;
inline void validate_turbo_request(const Request& r) {
    const auto check=[](bool ok,const char* error){if(!ok)throw std::invalid_argument(error);};
    check(r.steps==8,"Qwen21 Turbo requires its authored eight-step schedule");
    check(r.loras.empty() || (standard_gpu_lora_route(r) && ordinary_adapter_list(r)),
          "Qwen21 Turbo adapters require ordinary GPU inference-time LoRA");
    check(r.qwen21_denoiser_backend=="mlx" && (r.execution=="gpu" || r.execution=="auto" ||
        (r.execution=="gpu_ane" && r.hybrid_mlp_mode=="runtime")),"Qwen21 Turbo supports ordinary MLX GPU or explicit runtime FFN ANE only");
    check(!r.qwen21_w8a8 && !r.qwen21_gpu_w8a16 && r.qwen21_gpu_full_ffn_blocks.empty() &&
        r.qwen21_dit_cache=="off" && !r.prompt_enhance && !r.streaming.active() && !r.memory_constrained.enabled && !r.memory_budget_bytes,
        "Turbo excludes frozen base manifests, temporal cache, PE and constrained/streaming recipes until separately validated");
    const bool shared_stream = r.residency == "streamed" && r.qwen21_reference_pixel_budget > 0 &&
        (r.execution == "gpu" || r.execution == "auto");
    const auto max_references = (plain_gpu_reference_route(r) || shared_stream) ? max_edit_references : 2;
    check((r.operation=="image.generate" && r.inputs.empty()) ||
          (r.operation=="image.edit" && !r.inputs.empty() && r.inputs.size()<=max_references),
          "Qwen21 Turbo reference count is outside the selected route's limit");
}
inline constexpr uint64_t convrot_stream_weight_budget_bytes = uint64_t(4) << 30;

inline bool resident_convrot_runtime_ane_requested(const Request &r) {
    return r.residency == "resident" && r.execution == "gpu_ane" && r.hybrid_mlp_mode == "runtime";
}
inline bool configured_convrot_dit_w8a8(const Request &r, bool hardware_supported) {
    // A resident Runtime ANE request keeps the qualified packed GPU fallback.
    // An explicit W8A8 override still takes part in conflict validation.
    return configured_convrot_w8a8(false, hardware_supported && !resident_convrot_runtime_ane_requested(r));
}
inline void validate_tiny_reference_encoding(const Request &r) {
    if (r.tiny_vae && r.tiny_vae->encoder == "tiny" && (r.operation != "image.edit" || r.inputs.empty()))
        throw std::invalid_argument("Qwen21 Tiny VAE reference encoding requires at least one reference image");
}

inline bool convrot_stream_ane_requested(const Request &r) {
    if (r.residency != "streamed" || r.execution != "gpu_ane" || r.hybrid_mlp_mode != "runtime")
        return false;
    const char *value = std::getenv("TURBOCIDER_QWEN21_CONVROT_STREAM_ANE");
    if (!value || std::string_view(value) != "1") return false;
#if TURBOCIDER_ENABLE_PRIVATE_ANE
    return true;
#else
    throw std::invalid_argument("Qwen21 ConvRot streaming Runtime ANE requires a private diagnostic build");
#endif
}

inline void validate_convrot_stream_request(const Request &r, bool turbo) {
    const bool runtime_ane = convrot_stream_ane_requested(r);
    const bool turbo_gpu = turbo && !runtime_ane && r.steps == 8;
    const bool generation = r.operation == "image.generate" && r.inputs.empty();
    const bool people = streamed_people_request(r);
    const bool ane_edit = turbo && runtime_ane && people && convrot_stream_ane_edit(r);
    const bool edit = (turbo_gpu || ane_edit) && r.operation == "image.edit" && !r.inputs.empty() && r.qwen21_reference_pixel_budget > 0;
    const bool tiny_generation = turbo_gpu && generation && r.tiny_vae && r.tiny_vae->decoder == "tiny";
    const bool canvas = r.width >= 64 && r.height >= 64 && r.width % 32 == 0 && r.height % 32 == 0 &&
        ((r.width <= 512 && r.height <= 512) ||
         ((tiny_generation || people) && r.width <= maximum_streamed_turbo_tiny_side && r.height <= maximum_streamed_turbo_tiny_side) ||
         (turbo_gpu && r.width <= 2048 && r.height <= 2048 &&
          int64_t(r.width) * r.height <= maximum_streamed_turbo_canvas_pixels));
    if (!canvas && turbo_gpu && generation)
        throw std::invalid_argument("Qwen21 ConvRot streaming supports Turbo text-to-image up to 1024x1024 with Tiny VAE final decoding and 32-aligned dimensions");
    if (!canvas || r.steps < 2 || r.steps > 40 || (!generation && !edit))
        throw std::invalid_argument("Qwen21 ConvRot streaming supports small text-to-image and eight-step Turbo GPU editing with a shared reference pixel budget");
    if (runtime_ane && r.qwen21_stream_weight_budget_bytes)
        throw std::invalid_argument("Qwen21 cached streamed weights currently require the ordinary GPU route");
    const bool ordinary_gpu = (r.execution == "gpu" || r.execution == "auto") &&
                              r.hybrid_mlp_mode == "auto" && r.ane_manifest.empty();
    const bool diagnostic = ane_edit || (runtime_ane && r.width == 512 && r.height == 512 && r.steps == 8 && !r.ane_manifest.empty());
    if (!r.allow_approximation || (!ordinary_gpu && !diagnostic) || r.qwen21_denoiser_backend != "mlx" ||
        !r.encoder_ane_manifest.empty() || (!r.loras.empty() && !people) ||
        r.prompt_enhance || r.qwen21_dit_cache != "off" || r.qwen21_w8a8 || r.qwen21_gpu_w8a16 ||
        r.qwen21_dit_w8a8 || r.qwen21_dit_smoothquant_convrot || !r.qwen21_gpu_full_ffn_blocks.empty() ||
        r.streaming.active() || r.streaming_offload || r.memory_constrained.enabled || r.memory_budget_bytes)
        throw std::invalid_argument("Qwen21 ConvRot streaming requires approximate MLX execution without unsupported adapters, prompt enhancement or another memory/cache recipe");
}

inline void validate_checkpoint_recipe(const Request& r,const std::filesystem::path& source,bool w8a8_available=false) {
    const auto variant = checkpoint_model_variant(source);
    const bool turbo = std::string_view(variant) == "qwen-image-2.1-turbo";
    if(r.model_variant!="auto" && r.model_variant!=variant)
        throw std::invalid_argument("Qwen21 requested model_variant differs from selected checkpoint; use a separate matching model root");
    validate_tiny_reference_encoding(r);
    if(turbo)validate_turbo_request(r);
    if (r.residency == "streamed") validate_convrot_stream_request(r, turbo);
    if(convrot_checkpoint(source)) {
        const auto check=[](bool ok,const char* error){if(!ok)throw std::invalid_argument(error);};
        const bool packed=configured_convrot_packed();
        const bool w8a8 = configured_convrot_dit_w8a8(r, w8a8_available);
        check(r.allow_approximation && (r.residency=="resident" || r.residency=="streamed" || r.residency=="component_staged") &&
            (r.loras.empty() || (turbo && standard_gpu_lora_route(r) && ordinary_adapter_list(r))) && r.qwen21_denoiser_backend=="mlx" &&
            !r.qwen21_w8a8 && !r.qwen21_gpu_w8a16 && r.qwen21_dit_cache=="off" &&
            !r.streaming.active() && !r.memory_constrained.enabled && !r.prompt_enhance,
            "Qwen21 ConvRot initial route requires explicit approximation, MLX and no base/student LoRA, frozen or temporal recipe");
        const bool streamed_runtime_ane = convrot_stream_ane_requested(r);
        check(!w8a8 || streamed_runtime_ane || ((r.execution=="gpu" || r.execution=="auto") &&
            r.ane_manifest.empty() && r.encoder_ane_manifest.empty()),
            "ConvRot Metal W8A8 requires ordinary GPU execution without ANE manifests");
        if(r.execution=="gpu_ane" && !streamed_runtime_ane) {
            const auto selected=[](const char* key,std::string_view value){const char* v=std::getenv(key);return v&&std::string_view(v)==value;};
            check(packed && r.hybrid_mlp_mode=="runtime" && r.residency=="resident" && !r.ane_manifest.empty() && r.encoder_ane_manifest.empty() &&
                selected("TURBOCIDER_ANE_BACKEND","private") && selected("TURBOCIDER_ALLOW_PRIVATE_ANE","1") &&
                selected("TURBOCIDER_PRIVATE_ANE_DATA_PATH","convrot_w8a8") && selected("TURBOCIDER_PRIVATE_ANE_FIXED_PROGRAM","1") &&
                selected("TURBOCIDER_RUNTIME_ANE_FP32_CHANNEL_JOIN","1"),
                "Qwen21 ConvRot ANE requires packed original F32 row coefficients, explicit fixed Private Comfy-H256 runtime/F32 join and GPU encoder");
            for(const char* key:{"TURBOCIDER_QWEN21_PRIVATE_QKV","TURBOCIDER_QWEN21_PRIVATE_QKV_PREFETCH",
                "TURBOCIDER_QWEN21_RUNTIME_PREFIX_SNAPSHOT","TURBOCIDER_QWEN21_RUNTIME_TEXT_PREFIX_SNAPSHOT"}) {
                const char* value=std::getenv(key);check(!value || std::string_view(value)=="0",
                    "ConvRot initial runtime does not borrow dense-BF16 QKV or prefix-cache qualification");
            }
        }
    }
}
} // namespace tc::qwen21
