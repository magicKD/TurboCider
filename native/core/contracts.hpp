#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "memory_contracts.hpp"
#include "streaming_contracts.hpp"
#include "quantized_execution.hpp"

namespace tc {
struct InputAsset {
    std::string kind, role, path, text, audio_path;
    bool include_audio = true;
    float strength = 0.75f;
};
struct LoRAAsset {
    std::string path;
    float strength = 1.0f;
    std::string role = "transformer";
};
struct SeedVR2VAEConfig {
    std::string encoder = "buffered";
    std::string decoder = "buffered";
    std::string convolution = "singleton2d";
    std::string history = "compact";
    bool share_upscale_history = false;
    std::string spatial = "full";
    std::string encoder_spatial = "full";
    int spatial_rows = 64;
    uint64_t spatial_disk_budget_bytes = 8ull << 30;
    int tile_rows = 16384;
    uint64_t allocator_cache_bytes = 4ull << 30;
};
struct TinyVAEConfig {
    std::string path, encoder = "original", decoder = "original";
    bool preview = false;
    int interval = 2;
};
struct Request {
    std::string model = "flux2-klein-4b";
    std::string operation = "image.generate";
    std::string prompt, output, execution = "gpu", dump, noise_path, ane_manifest;
    // Optional encoder-only Core ML manifest.  This is intentionally separate
    // from `ane_manifest`, which selects a denoiser/DiT partition.
    std::string encoder_ane_manifest;
    std::string profile, residency = "resident", quantized_cache;
    // Request-local hybrid MLP route. "auto" preserves legacy selection;
    // explicit modes avoid process-global diagnostic flags in resident/batch use.
    std::string hybrid_mlp_mode = "auto";
    std::string ltx_backend = "auto";
    // Optional pruned decoder at <model-root>/vae/prunavaed.safetensors.
    // Encoder and latent upsampler statistics continue to use the Conv VAE.
    std::string ltx_video_vae = "conv";
    std::string ltx_video_vae_path;
    std::string profile_identity;
    std::string model_variant = "auto";
    // Optional native Qwen3.5 PE-T2I prompt enhancer installation. Empty
    // keeps the normal Comfy Qwen21 text path; PE edit/vision is not implied.
    std::string prompt_enhancer_path;
    bool prompt_enhance = false;
    // Explicit opt-in only: native PE-I2I with experimental FP32 vision.
    // Does not qualify BF16 PE vision or edit-image quality.
    bool prompt_enhance_edit_experimental = false;
    // Explicit Qwen21-only W8A8 diagnostics in the public CLI contract.
    // The default remains the original 1024-reference BF16 GPU path.
    bool qwen21_w8a8 = false, qwen21_gpu_w8a16 = false;
    // Absent preserves the qualified CLI preset; false isolates ANE with BF16 GPU weights.
    std::optional<bool> qwen21_staged_fast;
    bool qwen21_dit_w8a8 = false;
    bool qwen21_dit_smoothquant_convrot = false;
    // Independent executor identity, separate from GPU/ANE device policy.
    // Explicit experimental opt-in; the existing MLX route remains default.
    std::string qwen21_denoiser_backend = "mlx";
    // Native W1 only: explicit absolute owner-managed private MIL/cache root.
    // Not a frozen Core ML manifest and never inferred from an environment path.
    std::string qwen21_native_ane_cache;
    // Native private W1 only; keep generic as the default/reference recipe.
    std::string qwen21_native_w8_staging = "generic";
    bool qwen21_native_w8_staging_specified = false;
    // Request-local compact W row scales only; never a persistent model cache.
    bool qwen21_native_scale_cache = false;
    bool qwen21_native_scale_cache_specified = false;
    // Explicit native GPU Viggle candidate only. Keep scalar as the baseline;
    // sgmma changes FP32 reduction order and carries a separate recipe.
    std::string qwen21_native_lora_kernel = "scalar";
    bool qwen21_native_lora_kernel_specified = false;
    int qwen21_reference_size = 1024;
    // Optional cap on the sum of the aligned reference rasters. Zero keeps
    // legacy per-image encoding selected by qwen21_reference_size.
    int qwen21_reference_pixel_budget = 0;
    std::string qwen21_dit_cache = "off";
    // Managed streamed weights, not a process RAM cap. Zero preserves the
    // minimum-residency recipe; positive budgets may retain exact DiT layers.
    uint64_t qwen21_stream_weight_budget_bytes = 0;
    // Explicit JSON off overrides diagnostic environment defaults. Requests
    // constructed without this option retain the legacy diagnostic route.
    bool qwen21_dit_cache_explicit = false;
    std::vector<int> qwen21_gpu_full_ffn_blocks;
    std::string lora_strategy = "auto";
    bool vsa = false;
    // Preserve the JSON decimal through top-k computation. A float-rounded
    // 0.9 retains 29 of 280 tiles after ceil(), while FastVideo's double
    // parameter correctly retains 28.
    double vsa_sparsity = 0.9;
    int vsa_tile_size = 64;
    std::string vsa_prefix_mode = "exempt";
    int vsa_dense_first_n_steps = 0;
    std::vector<int> vsa_dense_layers;
    std::string vsa_impl = "auto";
    uint64_t memory_budget_bytes = 0, allocator_cache_bytes = 512ull << 20;
    int warmup_iterations = 0;
    std::vector<InputAsset> inputs;
    std::vector<LoRAAsset> loras;
    int width = 512, height = 512, steps = 4, frames = 1, fps = 24;
    uint64_t seed = 42;
    bool compile_gpu = false;
    bool compile_gpu_explicit = false;
    bool dynamic_text = true, allow_approximation = false, audio = true;
    bool ltx_fast_av = true;
    // Strictly equivalent Video attention command batching. This is opt-in
    // because its full-request gain is device/schedule sensitive.
    bool ltx_video_attention_batch = false;
    // LTX quality-preserving GPU defaults stay dense.  These fields expose
    // the ltx-mac approximate fast path explicitly; the parser rejects it
    // unless allow_approximation is true.
    bool ltx_sol_stage1 = false;
    bool ltx_sol_stage2 = false;
    double ltx_sol_tau = 0.5;
    int ltx_sparse_mode = 0;
    int ltx_sparse_radius = 1;
    int ltx_sparse_anchor_stride = 0;
    int ltx_sparse_tokens_per_frame = 0;
    int ltx_sparse_keep_blocks = 0;
    int ltx_sol_dense_edge_blocks = 1;
    int ltx_sol_dense_edge_steps = 1;
    int ltx_stage2_text_rows = 0;
    // Reserved legacy GGUF hint. Native backends reject unsupported offload;
    // this never selects or launches an external inference engine.
    bool streaming_offload = false;
    // Explicit full-request low-memory add-on.  The legacy
    // memory_budget_bytes field remains a denoiser working-set hint.
    MemoryConstrainedConfig memory_constrained;
    StreamingConfig streaming;
    QuantizedExecutionConfig quantized_execution;
    std::optional<SeedVR2VAEConfig> seedvr2_vae;
    std::optional<TinyVAEConfig> tiny_vae;
    std::optional<StreamingConfig> streaming_requested;
    std::optional<StreamingSelector> streaming_selector;
    std::optional<StreamingSelector> streaming_selector_requested;
    bool residency_specified = false;
    bool memory_budget_specified = false;
    bool streaming_offload_specified = false;
};
struct Stage {
    std::string id;
    std::vector<std::string> dependencies;
    int iterations = 1;
};
struct Recipe {
    std::string model;
    std::vector<Stage> stages;
    bool executable = false;
};
} // namespace tc
