#include "../../runtime/build_identity.hpp"
#include "../../runtime/acceleration.hpp"
#include "flux.hpp"
#include "flux_streaming.hpp"
#include "denoise_schedule.hpp"
#include "../../components/text/qwen3.hpp"
#include "../../platform/apple/platform.hpp"
#include "../../runtime/residency.hpp"
#include "../../runtime/streaming/audit.hpp"
#include "../../runtime/streaming/canonical_encoding.hpp"
#include "../../runtime/streaming/resolved_request.hpp"
#include "../../runtime/streaming/source_lease.hpp"
#include "../../runtime/streaming/actual_receipt.hpp"
#include "../../media/image.hpp"
#include "../../backends/coreml.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace tc {
namespace {

// MLX allocator policy is process-wide. A request must not leave its cache
// budget installed for the next model, including when encoding throws.
class FluxRequestCacheLimit {
    size_t previous_;
  public:
    explicit FluxRequestCacheLimit(size_t limit)
        : previous_(mx::set_cache_limit(limit)) {}
    ~FluxRequestCacheLimit() { mx::set_cache_limit(previous_); }
    FluxRequestCacheLimit(const FluxRequestCacheLimit &) = delete;
    FluxRequestCacheLimit &operator=(const FluxRequestCacheLimit &) = delete;
};

bool flux_exact_streaming_requested(const Request &request) {
    if (!request.streaming.active()) return false;
    const auto stage = request.streaming.stages.find("denoiser");
    return stage != request.streaming.stages.end() &&
        stage->second.residency &&
        *stage->second.residency == "streamed";
}

StreamingConfig flux_standard_streamed_config() {
    StreamingConfig config;
    config.enabled = true;
    config.schema_version = 1;
    config.selection = "manual";
    config.retention = "request";
    config.stages.emplace("denoiser", StreamingStageConfig{
        .residency = "streamed", .block_group_size = 1, .slot_count = 2,
        .resident_prefix_blocks = 0, .prefetch_distance = 1, .io_workers = 1});
    return config;
}

uint64_t flux_component_bytes(const std::filesystem::path &directory,
                              uint64_t physical) {
    uint64_t bytes = 0;
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        // Match the directory-backed Weights loader's source set.
        if (entry.is_symlink() || !entry.is_regular_file() ||
            entry.path().extension() != ".safetensors")
            continue;
        const auto shard_bytes = entry.file_size();
        require(shard_bytes <= physical - bytes,
                "FLUX streamed component weights exceed physical memory: " +
                    directory.filename().string());
        bytes += shard_bytes;
    }
    require(bytes > 0, "missing FLUX streamed component weights: " + directory.string());
    return bytes;
}

void validate_flux_streamed_peak(ExecutionPlan &plan, uint64_t physical,
                                 uint64_t phase_bytes) {
    plan.memory_estimate_bytes = std::max(plan.memory_estimate_bytes.value_or(0), phase_bytes);
    ResidencyPolicy::validate_budget(plan, physical);
}

uint64_t flux_streamed_denoiser_bytes(const FluxStreamedAdmission &admission,
                                     uint64_t tokens) {
    return admission.denoiser_working_bytes + tokens * admission.denoiser_bytes_per_token;
}

std::string flux_exact_kernel_revision(const std::string &model) {
    return model + "-mlx-eager-block-v1";
}
std::string flux_component_policy(const std::string &model) {
    return model + "-components-v2-all-sources-request-cache";
}

void append_public_artifacts(
        const std::filesystem::path &root, std::string_view prefix,
        std::vector<streaming::SourceFileIdentity> &files) {
    std::error_code error;
    if (!std::filesystem::is_directory(root, error)) return;
    std::vector<std::filesystem::path> paths;
    std::filesystem::directory_iterator iterator(
        root, std::filesystem::directory_options::skip_permission_denied,
        error);
    require(!error, "streaming_source_identity: cannot enumerate FLUX artifacts");
    const std::filesystem::directory_iterator end;
    for (; iterator != end; iterator.increment(error)) {
        require(!error,
                "streaming_source_identity: cannot enumerate FLUX artifacts");
        std::error_code status_error;
        const auto &entry = *iterator;
        const bool symlink = entry.is_symlink(status_error);
        require(!status_error,
                "streaming_source_identity: cannot inspect FLUX artifact");
        const bool regular = entry.is_regular_file(status_error);
        require(!status_error,
                "streaming_source_identity: cannot inspect FLUX artifact");
        if (!symlink && regular &&
            entry.path().extension() == ".safetensors")
            paths.push_back(entry.path());
    }
    require(!error, "streaming_source_identity: cannot enumerate FLUX artifacts");
    std::sort(paths.begin(), paths.end());
    for (const auto &path : paths) {
        streaming::SourceFileIdentity file;
        const auto relative = std::filesystem::relative(path, root, error)
                                  .generic_string();
        file.logical_id = prefix.empty() ? relative :
            std::string(prefix) + "/" + relative;
        require(!error && !file.logical_id.empty(),
                "streaming_source_identity: invalid FLUX artifact path");
        file.path = path;
        files.push_back(std::move(file));
    }
}

streaming::PresetSourceIdentity flux_public_source_identity(
        const streaming::SourceLease &lease, const std::string &model) {
    if (lease.has_verified_content())
        return {model + "-bf16", model == "flux2-klein-4b"
                    ? "diffusers-bf16-single-file" : "diffusers-bf16-sharded",
                std::string(lease.artifact_digest()), "", 2};
    streaming::CanonicalEncoder encoder("flux2-public-source-v1");
    encoder.string_field("lease_digest", lease.digest());
    encoder.unsigned_field("artifact_count", lease.file_count());
    return {model + "-bf16", model == "flux2-klein-4b" ? "diffusers-bf16-single-file" : "diffusers-bf16-sharded", encoder.sha256(),
            std::string(lease.digest())};
}

streaming::PresetRuntimeIdentity flux_public_runtime_identity(const std::string &model) {
    return {tc::catalog_runtime_identity(), "public-streaming-runtime-v2",
            model + "-public-adapter-v3-all-component-lease",
            model == "flux2-klein-4b" ? "flux2-single-pread-bf16-lease-v1" : "flux2-sharded-pread-bf16-lease-v1",
            flux_exact_kernel_revision(model),
            "mlx-request-cache-policy-v1"};
}

std::string flux_public_feature_digest(const Request &request) {
    streaming::CanonicalEncoder encoder(
        request.model + "-public-workload-features-v1");
    encoder.boolean_field("inputs_empty", request.inputs.empty());
    encoder.boolean_field("loras_empty", request.loras.empty());
    encoder.boolean_field("ane_disabled", request.ane_manifest.empty());
    encoder.boolean_field(
        "encoder_ane_disabled", request.encoder_ane_manifest.empty());
    encoder.boolean_field("compile_gpu", request.compile_gpu);
    encoder.boolean_field("dynamic_text", request.dynamic_text);
    encoder.unsigned_field("reference_token_rows", 0);
    return encoder.sha256();
}

} // namespace

FluxStreamedAdmission validate_flux_streamed_installation(
        ExecutionPlan &plan, const std::filesystem::path &root, uint64_t physical,
        const Event *event, std::atomic<bool> *cancelled) {
    const auto &request = plan.request;
    require(request.residency == "streamed" &&
                (request.model == "flux2-klein-4b" || request.model == "flux2-klein-9b"),
            "FLUX streamed installation preflight requires a streamed Klein request");
    const auto vae_bytes = flux_component_bytes(root / "vae", physical);
    const uint64_t pixels = uint64_t(request.width) * request.height;
    const uint64_t vae_working_bytes = vae_bytes + pixels * 8192;
    const int remaining_steps = request.steps - flux2::denoise_start_step(request);
    if (remaining_steps == 0) {
        plan.memory_estimate_bytes = vae_working_bytes;
        validate_flux_streamed_peak(plan, physical, vae_working_bytes);
        return {vae_bytes, 0, 0, nullptr};
    }
    std::vector<streaming::SourceFileIdentity> text_files;
    append_public_artifacts(root / "text_encoder", "text_encoder", text_files);
    require(!text_files.empty(), "missing FLUX streamed text encoder weights");
    std::vector<std::string> text_ids;
    for (const auto &file : text_files) text_ids.push_back(file.logical_id);
    auto text = std::make_unique<FluxStreamedText>();
    text->source = streaming::SourceLease::capture(std::move(text_files));
    const Event silent = [](const std::string &, int, int) {};
    std::atomic<bool> not_cancelled = false;
    text->weights.load_lease(text->source, text_ids, event ? *event : silent,
                             cancelled ? *cancelled : not_cancelled);
    const auto text_working_bytes = flux_streamed_text_working_bytes(text->weights);
    const flux2::StreamingWorkload workload{
        uint32_t(request.width), uint32_t(request.height), 512, 0, uint32_t(remaining_steps)};
    const flux2::StreamingPlanView model((root / "transformer").string(),
        request.model, flux_standard_streamed_config(), workload);
    const auto &stage = model.layout().stages.front();
    // Text, VAE and denoiser execute in separate phases. The denoiser keeps
    // its fixed tensors and two retained pools plus token-dependent workspace.
    FluxStreamedAdmission admission{vae_bytes,
        stage.resident_bytes + stage.peak_pool_bytes + (1ull << 30),
        128ull * model.metadata().hidden_size(), std::move(text)};
    const auto peak = std::max({text_working_bytes, vae_working_bytes,
        flux_streamed_denoiser_bytes(admission, workload.caption_tokens + pixels / 256)});
    plan.memory_estimate_bytes = peak;
    validate_flux_streamed_peak(plan, physical, peak);
    return admission;
}

Flux::Flux(const std::filesystem::path &root, std::string model_id)
    : root_(root), model_id_(std::move(model_id)), tokenizer_(root / "tokenizer") {
    auto configuration = flux_configuration(root, model_id_);
    heads_ = configuration.heads; hidden_ = configuration.hidden;
    dual_layers_ = configuration.dual_layers; single_layers_ = configuration.single_layers;
}
Flux::~Flux() = default;

std::vector<streaming::SourceFileIdentity> Flux::streaming_source_files() const {
    require(model_id_ == "flux2-klein-4b" || model_id_ == "flux2-klein-9b",
            "streaming_artifact_verification_unsupported");
    std::vector<streaming::SourceFileIdentity> files;
    auto add = [&](std::string logical, std::filesystem::path path) {
        streaming::SourceFileIdentity file;
        file.logical_id = std::move(logical);
        file.path = std::move(path);
        files.push_back(std::move(file));
    };
    const auto transformer_root = root_ / "transformer";
    add("config.json", transformer_root / "config.json");
    std::error_code error;
    if (model_id_ == "flux2-klein-9b") {
        const auto index = transformer_root / "diffusion_pytorch_model.safetensors.index.json";
        require(std::filesystem::is_regular_file(index, error) && !error,
                "streaming_route_unsupported: FLUX index is missing");
        add("diffusion_pytorch_model.safetensors.index.json", index);
    } else {
        const auto weights = transformer_root / "diffusion_pytorch_model.safetensors";
        require(std::filesystem::is_regular_file(weights, error) && !error,
                "streaming_route_unsupported: FLUX 4B single-file weights are missing");
    }
    require(std::filesystem::is_directory(transformer_root, error) && !error,
            "streaming_route_unsupported: FLUX transformer directory is missing");
    // Capture every transformer shard before constructing metadata.  The
    // lease-backed metadata parser then treats the index as authoritative and
    // rejects missing, duplicate, or unexpected shard identities.
    append_public_artifacts(transformer_root, "", files);
    require(model_id_ == "flux2-klein-4b" ? files.size() == 2 : files.size() >= 4,
            "streaming_route_unsupported: FLUX transformer artifact set is invalid");
    add("text_encoder/config.json", root_ / "text_encoder/config.json");
    append_public_artifacts(root_ / "text_encoder", "text_encoder", files);
    add("vae/config.json", root_ / "vae/config.json");
    append_public_artifacts(root_ / "vae", "vae", files);
    add("tokenizer/tokenizer.json", root_ / "tokenizer/tokenizer.json");
    return files;
}

std::shared_ptr<const streaming::SourceLease>
Flux::verify_streaming_sources(std::atomic<bool> &cancelled) {
    streaming_content_identity_ = true;
    return streaming::SourceLease::capture_verified(streaming_source_files(), &cancelled);
}

std::shared_ptr<const streaming::ModelStreamingProbe>
Flux::probe_public_streaming(
        const streaming::PublicResolveInput &input) const {
    const auto &request = input.request;
    require((model_id_ == "flux2-klein-9b" || model_id_ == "flux2-klein-4b") && request.model == model_id_,
            "streaming_engine_model_mismatch");
    require(request.operation == "image.generate" && request.inputs.empty() &&
                request.frames == 1 && !request.audio &&
                request.execution == "gpu" && request.ane_manifest.empty() &&
                request.encoder_ane_manifest.empty() &&
                !request.allow_approximation && !request.compile_gpu &&
                request.loras.empty(),
            "streaming_route_unsupported: FLUX public card requires BF16 eager GPU text-to-image without LoRA/ANE/compiled graph");
    require(request.width >= 16 && request.height >= 16 &&
                request.width % 16 == 0 && request.height % 16 == 0,
            "streaming_workload_invalid: FLUX dimensions must be multiples of 16");
    auto files = streaming_source_files();
    auto lease = streaming::SourceLease::capture_for_query(
        std::move(files), streaming_content_identity_);
    flux2::StreamingMetadata metadata(lease, model_id_);
    metadata.check_unchanged();

    const auto tokenizer_fd = lease->duplicate_fd("tokenizer/tokenizer.json");
    Tokenizer request_tokenizer(tokenizer_fd.get(),
                                lease->file("tokenizer/tokenizer.json").bytes);
    const auto tokens = request_tokenizer.prompt(request.prompt, request.dynamic_text);
    lease->revalidate_after_drain();
    streaming::PresetWorkload workload;
    workload.model = model_id_;
    workload.operation = request.operation;
    workload.execution = request.execution;
    workload.device_class = input.device.device_class;
    workload.execution_container = input.execution_container;
    workload.width = static_cast<uint32_t>(request.width);
    workload.height = static_cast<uint32_t>(request.height);
    workload.frames = 1;
    workload.steps = static_cast<uint32_t>(request.steps);
    workload.batch = 1;
    workload.audio = false;
    workload.dynamic_text = request.dynamic_text;
    workload.approximation = false;
    workload.conditioning_revision = "qwen3-flux2-klein-v1";
    workload.vae_policy_revision = "flux2-vae-v1";
    workload.feature_digest = flux_public_feature_digest(request);
    workload.token_shapes.push_back({
        "qwen3", "qwen3-flux2-v1", "flux2-template-v1",
        static_cast<uint32_t>(tokens.valid),
        static_cast<uint32_t>(tokens.ids.size()),
        static_cast<uint32_t>(tokens.ids.size())});
    return std::make_shared<streaming::ValueModelStreamingProbe>(
        streaming::ValueModelStreamingProbe::Values{
            model_id_, flux_public_source_identity(*lease, model_id_),
            std::move(workload), flux_public_runtime_identity(model_id_),
            flux_component_policy(model_id_), std::move(lease)});
}

std::shared_ptr<const streaming::ModelStreamingSnapshot>
Flux::compile_public_streaming(
        std::shared_ptr<const streaming::ModelStreamingProbe> probe,
        const streaming::StreamingPresetRecord &record) const {
    auto value_probe = std::dynamic_pointer_cast<
        const streaming::ValueModelStreamingProbe>(probe);
    require(value_probe != nullptr, "streaming_public_probe_type_mismatch");
    require(value_probe->model_id() == model_id_ &&
                value_probe->component_policy_revision() ==
                    record.plan.component_policy_revision &&
                record.source == value_probe->source_identity() &&
                record.workload == value_probe->workload_identity() &&
                record.runtime == value_probe->runtime_identity(),
            "streaming_record_identity_mismatch");
    const auto &workload = value_probe->workload_identity();
    require(workload.token_shapes.size() == 1,
            "streaming_workload_invalid: FLUX token shape count");
    flux2::StreamingWorkload descriptor_workload{
        workload.width, workload.height,
        workload.token_shapes.front().padded_rows, 0, workload.steps};
    auto plan = std::make_shared<flux2::StreamingPlanView>(
        value_probe->lease_ptr(), model_id_, record.plan.canonical_config,
        descriptor_workload);
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    if (!record.plan.layout_digest.empty())
#endif
        require(plan->layout().digest == record.plan.layout_digest,
                "streaming_layout_digest_mismatch");
    return std::make_shared<streaming::ValueModelStreamingSnapshot>(
        streaming::ValueModelStreamingSnapshot::Values{
            model_id_, value_probe->source_identity(),
            value_probe->runtime_identity(), plan->descriptor(),
            plan->layout(), std::string(value_probe->component_policy_revision()),
            value_probe->lease_ptr()});
}

RunResult Flux::generate_resolved(
        std::shared_ptr<const streaming::ResolvedRequestExecution> execution,
        const Event &event, std::atomic<bool> &cancelled) {
    require(execution && execution->probe && execution->model_snapshot,
            "streaming_authority_mismatch");
    require(execution->request.streaming.active(),
            "streaming_actual_plan_mismatch");
    auto value_probe = std::dynamic_pointer_cast<
        const streaming::ValueModelStreamingProbe>(execution->probe);
    require(value_probe != nullptr, "streaming_public_probe_type_mismatch");
    auto lease = value_probe->lease_ptr();
    require(lease && execution->probe->source_lease() == lease.get() &&
                execution->model_snapshot->source_lease() == lease.get(),
            "streaming_source_lease_mismatch");
    require(execution->model_snapshot->model_id() == model_id_ &&
                execution->selection.record.source ==
                    execution->model_snapshot->source_identity() &&
                execution->selection.record.runtime ==
                    execution->model_snapshot->runtime_identity() &&
                execution->selection.record.plan.layout_digest ==
                    execution->model_snapshot->layout().digest &&
                execution->selection.record.plan.component_policy_revision ==
                    execution->model_snapshot->component_policy_revision(),
            "streaming_authority_mismatch");
    const auto target = execution->selection.exact_selector
                            .target_request_memory_bytes;
    require(target && streaming::supported_streaming_target(*target),
            "streaming_target_unsupported");
    require(!public_stream_lease_, "streaming_public_request_reentrant");
    public_stream_lease_ = std::move(lease);
    const auto previous_target = public_stream_target_bytes_;
    public_stream_target_bytes_ = *target;
    try {
        public_stream_lease_->revalidate_after_drain();
        const auto fd = public_stream_lease_->duplicate_fd("tokenizer/tokenizer.json");
        public_stream_tokenizer_ = std::make_unique<Tokenizer>(
            fd.get(), public_stream_lease_->file("tokenizer/tokenizer.json").bytes);
        public_stream_lease_->revalidate_after_drain();
        auto result = run(execution->request, event, cancelled, false);
        public_stream_target_bytes_ = previous_target;
        public_stream_tokenizer_.reset();
        public_stream_lease_.reset();
        return result;
    } catch (...) {
        public_stream_target_bytes_ = previous_target;
        public_stream_tokenizer_.reset();
        public_stream_lease_.reset();
        throw;
    }
}
void Flux::select_loras(const Request &request) {
    std::string identity;
    std::vector<LoRAAsset> normalized;
    normalized.reserve(request.loras.size());
    for (const auto &adapter : request.loras) {
        std::error_code error;
        auto canonical = std::filesystem::canonical(adapter.path, error);
        require(!error && std::filesystem::is_regular_file(canonical),
                "LoRA file missing: " + adapter.path);
        auto bytes = std::filesystem::file_size(canonical, error);
        require(!error, "cannot inspect LoRA size: " + canonical.string());
        auto mtime = std::filesystem::last_write_time(canonical, error);
        require(!error, "cannot inspect LoRA timestamp: " + canonical.string());
        auto key = canonical.string();
        auto found = lora_hash_cache_.find(key);
        if (found == lora_hash_cache_.end() || found->second.bytes != bytes ||
            found->second.mtime != mtime) {
            auto digest = sha256_file(canonical);
            auto final_bytes = std::filesystem::file_size(canonical, error);
            require(!error && final_bytes == bytes,
                    "LoRA changed while it was being hashed: " + canonical.string());
            auto final_mtime = std::filesystem::last_write_time(canonical, error);
            require(!error && final_mtime == mtime,
                    "LoRA changed while it was being hashed: " + canonical.string());
            lora_hash_cache_[key] = {bytes, mtime, std::move(digest)};
            found = lora_hash_cache_.find(key);
        }
        auto selected = adapter;
        selected.path = key;
        normalized.push_back(std::move(selected));
        identity += adapter.role + ":" + key + ":" + std::to_string(bytes) + ":" +
                    std::to_string(static_cast<long long>(mtime.time_since_epoch().count())) + ":" +
                    found->second.sha256 + ":" +
                    std::to_string(std::bit_cast<uint32_t>(adapter.strength)) + ";";
    }
    if (identity == cached_lora_identity_) return;
    cached_lora_identity_ = std::move(identity);
    active_loras_ = std::move(normalized);
    exact_stream_.reset();
    hybrid_.reset(); encoder_hybrid_.reset(); cached_conditioning_.reset(); cached_prompt_.clear();
    cached_encoder_manifest_.clear();
    hybrid_gpu_graph_ = {};
    single_gpu_graph_ = {};
    hybrid_gpu_mlp_start_ = -1;
    transformer_.clear(); affine_predecoded_ = false; vae_.clear(); mx::clear_cache();
}
LoadResult Flux::load(const Event &event, std::atomic<bool> &cancelled) {
    // Load image weights only: Qwen is intentionally staged during prompt encoding.
    require(device_info().physical_memory >= (16ull << 30),
            "insufficient memory for BF16 image weights");
    reset_public_component_cache();
    bool transformer_cold = transformer_.bytes() == 0;
    transformer_.load(root_ / "transformer", event, cancelled);
    if (transformer_cold) affine_predecoded_ = false;
    if (transformer_cold && !active_loras_.empty())
        transformer_.apply_loras(active_loras_, "transformer", event, cancelled);
    vae_.load(root_ / "vae", event, cancelled);
    event("prepare_image_weights", 0, 2);
    transformer_.materialize();
    event("prepare_image_weights", 1, 2);
    vae_.materialize();
    event("prepare_image_weights", 2, 2);
    checkpoint(cancelled);
    return {transformer_.bytes() + vae_.bytes(), mx::get_active_memory()};
}
void Flux::unload() {
    exact_stream_.reset();
    hybrid_.reset();
    encoder_hybrid_.reset();
    hybrid_gpu_graph_ = {};
    single_gpu_graph_ = {};
    hybrid_gpu_mlp_start_ = -1;
    cached_conditioning_.reset();
    cached_prompt_.clear();
    cached_encoder_manifest_.clear();
    transformer_.clear();
    affine_predecoded_ = false;
    vae_.clear();
    public_component_cache_ = false;
}
void Flux::reset_public_component_cache() {
    if (!public_stream_lease_ && !public_component_cache_) return;
    // Clear both incoming and outgoing public caches at a safe request
    // boundary. Preserve the marker on failure; catch paths cannot prove that
    // GPU work has drained and must not free potentially live arrays.
    mx::synchronize();
    encoder_hybrid_.reset();
    cached_conditioning_.reset();
    cached_prompt_.clear();
    cached_encoder_manifest_.clear();
    vae_.clear();
    public_component_cache_ = bool(public_stream_lease_);
    mx::clear_cache();
}
bool Flux::conditioning(const Request &r, const Tokens &tokens, const Event &event,
                        std::atomic<bool> &cancelled, FluxStreamedText *streamed_text) {
    const auto text_identity = streamed_text
        ? std::string(streamed_text->source->digest()) : std::string{};
    bool hit = cached_conditioning_.has_value() && cached_prompt_ == r.prompt &&
               cached_dynamic_ == r.dynamic_text &&
               cached_encoder_manifest_ == r.encoder_ane_manifest &&
               cached_streamed_text_identity_ == text_identity;
    if (hit) {
        if (streamed_text) streamed_text->source->revalidate_after_drain();
        event("text_cache_hit", 1, 1);
        return true;
    }
    // Keep preloaded image weights on machines with enough conservative headroom.
    // Smaller devices and explicit low budgets retain the staged text policy.
    bool retain =
        ResidencyPolicy::for_request(r, device_info().physical_memory).retain_images_during_text;
    if (!retain) {
        hybrid_.reset();
        transformer_.clear();
        affine_predecoded_ = false;
        vae_.clear();
    }
    cached_conditioning_.reset();
    mx::clear_cache();
    if (!r.encoder_ane_manifest.empty()) {
        const auto prefill = components::qwen3_prefill_plan(
            r.encoder_ane_manifest, int(tokens.ids.size()));
        for (const auto &lora : active_loras_)
            require(lora.role != "text_encoder",
                    "Qwen3 encoder hybrid does not yet support text-encoder LoRA");
        if (prefill.use_hybrid) {
            if (!encoder_hybrid_ || encoder_hybrid_->manifest != r.encoder_ane_manifest)
                encoder_hybrid_ = std::make_unique<HybridSession>(
                    r.encoder_ane_manifest, root_ / "text_encoder",
                    int(tokens.ids.size()), event, cancelled, r.warmup_iterations,
                    components::qwen3_checkpoint_path(root_ / "text_encoder"),
                    std::vector<LoRAAsset>{}, 0, 27, true);
            encoder_hybrid_->set_tokens(int(tokens.ids.size()));
            require(encoder_hybrid_->rows == prefill.compute_tokens,
                    "Qwen3 encoder manifest bucket changed during prefill setup");
        } else {
            encoder_hybrid_.reset();
            event("qwen3_encoder_gpu_" + prefill.reason, 1, 1);
        }
    } else {
        encoder_hybrid_.reset();
    }
    auto encoded = streamed_text ? encode_flux_streamed_text(tokens, *streamed_text, event, cancelled) :
                                   encode(tokens, event, cancelled, encoder_hybrid_.get());
    checkpoint(cancelled);
    cached_conditioning_ = encoded;
    cached_prompt_ = r.prompt;
    cached_dynamic_ = r.dynamic_text;
    cached_encoder_manifest_ = r.encoder_ane_manifest;
    cached_streamed_text_identity_ = text_identity;
    mx::clear_cache();
    return false;
}
void Flux::select_gpu_affine(const Request &r, const Event &event,
                              std::atomic<bool> &cancelled) {
    const char *candidate = std::getenv("TURBOCIDER_FLUX9_PREDECODE_AFFINE");
    if (!candidate) return;
#ifdef TURBOCIDER_ENABLE_QUANTIZED_EXECUTION_EXPERIMENTS
    require(std::strcmp(candidate, "1") == 0 && model_id_ == "flux2-klein-9b" &&
                r.execution == "gpu" && r.compile_gpu && r.allow_approximation &&
                r.residency == "resident" && !r.streaming.active() &&
                r.operation == "image.generate" && r.width == 512 && r.height == 512 &&
                r.steps == 4 && !r.dynamic_text && active_loras_.empty() && !hybrid_ &&
                device_info().physical_memory >= (48ull << 30) &&
                (!r.memory_budget_bytes || r.memory_budget_bytes >= (28ull << 30)),
            "FLUX9B affine predecode requires exact opted-in high-memory512/4 base GPU recipe");
    std::vector<std::string> prefixes;
    for (const auto &key : transformer_.sorted_keys()) {
        if (!key.ends_with(".weight")) continue;
        const auto prefix = key.substr(0, key.size() - 7);
        if (!transformer_.quantized(prefix)) continue;
        const auto &weight = transformer_.at(key);
        const auto &scales = transformer_.at(prefix + ".scales");
        require(transformer_.has(prefix + ".biases") && weight.ndim() == 2 &&
                    scales.ndim() == 2 && scales.dtype() == mx::bfloat16 &&
                    transformer_.at(prefix + ".biases").dtype() == mx::bfloat16 &&
                    scales.shape() == transformer_.at(prefix + ".biases").shape() &&
                    weight.shape(0) == scales.shape(0) && weight.shape(1) == scales.shape(1) * 4,
                "FLUX9B predecode requires complete original Q4/g32 planes");
        prefixes.push_back(prefix);
    }
    if (!affine_predecoded_) {
        require(prefixes.size() == 153 && hidden_ == 4096 && heads_ == 32 &&
                    dual_layers_ == 8 && single_layers_ == 24 && !transformer_.has_runtime_loras(),
                "FLUX9B predecode must cover every153 DiT Q4 projection");
        // Transactional: source arrays remain intact on cancellation/error.
        // This temporarily holds packed and decoded arrays; never a low-RAM route.
        Weights decoded = transformer_;
        for (size_t index = 0; index < prefixes.size(); ++index) {
            checkpoint(cancelled);
            decoded.dequantize({prefixes[index]}, mx::bfloat16);
            require(decoded.at(prefixes[index] + ".weight").dtype() == mx::bfloat16 &&
                        !decoded.quantized(prefixes[index]), "decoded BF16 operand required");
            event("affine_predecode_projection", int(index + 1), int(prefixes.size()));
        }
        transformer_ = std::move(decoded);
        affine_predecoded_ = true;
    } else {
        require(prefixes.empty(), "predecoded session must not contain packed projections");
    }
    event("affine_predecoded_gpu_route", 1, 1);
#else
    require(false, "FLUX9B affine predecode is experimental-only");
#endif
}
std::string Flux::select_acceleration(Request &r, int count, const Event &event,
                                      std::atomic<bool> &cancelled) {
    const bool automatic = r.execution == "auto";
    const AccelerationCase *matched = nullptr;
    if (automatic) {
        r.execution = "gpu";
        if (!r.allow_approximation || r.ane_manifest.empty()) {
            hybrid_.reset();
            return "gpu: no opted-in compatible local partition";
        }
        auto system = device_info();
        // Device and partition geometry come from the same measured case;
        // adding hardware must not bypass its validated MLP split.
        if (!has_hybrid_measurement(r.model, system.gpu, system.physical_memory)) {
            hybrid_.reset();
            return "gpu: automatic hybrid policy not validated on this hardware";
        }
        matched = hybrid_case(r, count, system.gpu, system.physical_memory);
        if (!matched) {
            hybrid_.reset();
            return "gpu: no measured hybrid case for operation, dimensions, steps and token bucket";
        }
        uint64_t estimate = (16ull << 30) + uint64_t(r.width) * r.height * 8192;
        if (device_info().physical_memory < estimate + (4ull << 30) ||
            (r.memory_budget_bytes && r.memory_budget_bytes < estimate)) {
            hybrid_.reset();
            return "gpu: hybrid memory budget unavailable";
        }
        r.execution = "gpu_ane";
    }
    if (r.execution != "gpu_ane") {
        hybrid_.reset();
        return "gpu: explicitly selected";
    }
    try {
        checkpoint(cancelled);
        if (automatic && hybrid_ && hybrid_->rows != matched->bucket)
            hybrid_.reset();
        if (!hybrid_ || hybrid_->manifest != r.ane_manifest)
            hybrid_ = std::make_unique<HybridSession>(r.ane_manifest, root_, count, event,
                                                      cancelled, r.warmup_iterations,
                                                      model_id_ == "flux2-klein-9b"
                                                          ? root_ / "transformer/diffusion_pytorch_model.safetensors.index.json"
                                                          : std::filesystem::path{},
                                                      active_loras_,
                                                      model_id_ == "flux2-klein-9b" ? 1536 : matched ? matched->bucket : 0,
                                                      model_id_ == "flux2-klein-9b" ? 24 : 0);
        require(count <= hybrid_->rows, "Core ML token bucket cannot serve this request");
        if (model_id_ == "flux2-klein-9b") {
            require(!automatic && hidden_ == 4096 && heads_ == 32 && single_layers_ == 24 &&
                        count == 1536 && hybrid_->hidden == hidden_ && hybrid_->block_count == 24 &&
                        hybrid_->rows == 1536 && hybrid_->mlp_width == 12288 &&
                        hybrid_->ane_mlp_start == 0 && hybrid_->ane_mlp_end == 4096 &&
                        hybrid_->checkpoint_sha_verified && active_loras_.empty(),
                    "FLUX9B experimental hybrid must match complete4096-prefix1536-row source geometry");
        }
        if (automatic) {
            require(hybrid_partition_matches(*matched, hybrid_->mlp_width,
                                              hybrid_->ane_mlp_start, hybrid_->ane_mlp_end),
                    std::string(matched->id) + " requires the validated " +
                        std::to_string(matched->ane_mlp_end) + "-channel ANE prefix");
        }
        return automatic ? std::string("gpu_ane: measured case ") + matched->id
                         : "gpu_ane: explicitly selected";
    } catch (const Cancelled &) {
        throw;
    } catch (const std::exception &error) {
        if (!automatic)
            throw;
        hybrid_.reset();
        mx::clear_cache();
        r.execution = "gpu";
        event("acceleration_gpu_fallback", 1, 1);
        return std::string("gpu: ") + error.what();
    }
}
RunResult Flux::prepare(const Request &requested, bool warmup, const Event &event,
                        std::atomic<bool> &cancelled) {
    if (warmup)
        return run(requested, event, cancelled, true);
    require(!flux_exact_streaming_requested(requested),
            "streaming_route_unsupported: FLUX exact streaming does not "
            "support prepare-only requests");
    require(requested.residency != "streamed",
            "FLUX streamed residency requires generation or full warmup");
    auto r = requested;
    auto begin = Clock::now();
    auto plan = make_plan(r);
    require(r.model == model_id_ && !r.prompt.empty(), "FLUX preparation requires a prompt");
    ResidencyPolicy::validate_budget(plan, device_info().physical_memory);
    FluxRequestCacheLimit cache_limit(r.allocator_cache_bytes);
    reset_public_component_cache();
    select_loras(r);
    auto tokens = tokenizer_.prompt(r.prompt, r.dynamic_text);
    bool hit = conditioning(r, tokens, event, cancelled);
    load(event, cancelled);
    int count = int(tokens.ids.size()) + (r.width / 16) * (r.height / 16);
    for (auto &input : r.inputs)
        if (r.operation == "image.edit") {
            auto image = load_image_tensor(input.path, r.width, r.height, true);
            count += (image.shape(1) / 16) * (image.shape(2) / 16);
        }
    auto selection = select_acceleration(r, count, event, cancelled);
    if (!r.compile_gpu_explicit && r.execution == "gpu" && model_id_ == "flux2-klein-4b" &&
        !std::getenv("TURBOCIDER_FLUX_EAGER_BLOCKS"))
        r.compile_gpu = true;
    plan = make_plan(r);
    event(r.execution == "gpu_ane" ? "route_gpu_ane" : "route_gpu", 1, 1);
    RunResult result;
    result.prepared = true;
    result.selection = selection;
    result.prompt_cache_hit = hit;
    result.request = r;
    // `select_acceleration` may resolve `auto` to a concrete GPU/ANE route
    // and the second `make_plan` above captures the resulting compile and
    // execution flags.  Preserve that resolved plan in the preparation
    // result so load-only telemetry describes the same route as generation.
    result.plan = std::move(plan);
    result.text_tokens = int(tokens.ids.size());
    result.total_tokens = count;
    result.timings.wall = std::chrono::duration<double>(Clock::now() - begin).count();
    result.active_bytes = mx::get_active_memory();
    if (hybrid_)
        result.hybrid = hybrid_->metrics();
    if (encoder_hybrid_)
        result.encoder_hybrid = encoder_hybrid_->metrics();
    return result;
}
RunResult Flux::generate(const Request &r, const Event &event, std::atomic<bool> &cancelled) {
    return run(r, event, cancelled, false);
}
RunResult Flux::run(const Request &requested, const Event &event, std::atomic<bool> &cancelled,
                    bool warmup) try {
    require(!streaming_quarantined_, "streaming_process_quarantined: restart the process");
    auto r = requested;
    const bool exact_streaming = flux_exact_streaming_requested(r);
    const bool streamed_residency = r.residency == "streamed";
    const bool streamed_denoiser = exact_streaming || streamed_residency;
    const bool public_streaming = public_stream_lease_ != nullptr;
    require(!public_streaming ||
                (exact_streaming && public_stream_target_bytes_ != 0),
            "streaming_public_binding_mismatch");
    auto begin = Clock::now();
    auto plan = make_plan(r);
    require(r.model == model_id_, "model executor unavailable; see static acceptance plan");
    require(!r.prompt.empty() && (warmup || !r.output.empty()), "prompt and output are required");
    require(warmup || std::filesystem::path(r.output).extension() == ".png",
            "native image output must be .png");
    const int start_step = flux2::denoise_start_step(r);
    const int denoise_steps = r.steps - start_step;
    const bool streamed_vae_only = streamed_residency && denoise_steps == 0;
    const bool ignore_init_image = streamed_residency && r.operation == "image.transform" && start_step == 0;
    if (exact_streaming)
        require(start_step == 0,
                "streaming_route_unsupported: FLUX exact streaming requires a full denoise schedule");
    if (ignore_init_image)
        require(std::filesystem::is_regular_file(r.inputs.front().path),
                "cannot read image: " + r.inputs.front().path);
    const auto physical = device_info().physical_memory;
    std::optional<FluxStreamedAdmission> installed_streaming;
    if (streamed_residency) {
        installed_streaming = validate_flux_streamed_installation(plan, root_, physical, &event, &cancelled);
        r.execution = "gpu";
        plan.request.execution = "gpu";
    } else if (!exact_streaming) {
        ResidencyPolicy::validate_budget(plan, physical);
    }
    auto residency = ResidencyPolicy::for_request(r, physical);
    mx::reset_peak_memory();
    FluxRequestCacheLimit cache_limit(r.allocator_cache_bytes);
    reset_public_component_cache();
    select_loras(r);
    if (streamed_denoiser) {
        require((model_id_ == "flux2-klein-9b" || model_id_ == "flux2-klein-4b") && active_loras_.empty(),
                "streaming_route_unsupported: FLUX exact streaming supports "
                "Klein 4B/9B BF16 without LoRA");
        // Exact retention is request-scoped. Never let a preceding resident
        // request or failed exact executor coexist with the compiled slots.
        mx::synchronize();
        exact_stream_.reset();
        // Request-boundary release before constructing slot backing. These
        // calls are intentionally outside the block/class/pass steady path.
        streaming::audit_increment(
            streaming::AuditCounter::CacheClearOrUnloadCalls, 2);
        transformer_.clear();
        affine_predecoded_ = false;
        hybrid_.reset();
        hybrid_gpu_graph_ = {};
        if (streamed_residency) {
            encoder_hybrid_.reset();
            single_gpu_graph_ = {};
            vae_.clear();
        }
        hybrid_gpu_mlp_start_ = -1;
        mx::clear_cache();
    }
    Tokens tokens;
    if (r.execution != "gpu_ane" && r.execution != "auto")
        hybrid_.reset();
    auto dump = [&](const std::string &name, const Tensor &a) {
        if (!r.dump.empty()) {
            std::filesystem::create_directories(r.dump);
            mx::save_safetensors((std::filesystem::path(r.dump) / (name + ".safetensors")).string(),
                                 {{"tensor", a}});
        }
    };
    double text_s = 0;
    bool prompt_hit = false;
    std::optional<Tensor> text;
    if (!streamed_vae_only) {
        tokens = (public_stream_tokenizer_ ? *public_stream_tokenizer_ : tokenizer_)
                     .prompt(r.prompt, r.dynamic_text);
        const auto text_start = Clock::now();
        prompt_hit = conditioning(r, tokens, event, cancelled,
                                  installed_streaming ? installed_streaming->text.get() : nullptr);
        if (installed_streaming) installed_streaming->text.reset();
        text_s = std::chrono::duration<double>(Clock::now() - text_start).count();
        text = *cached_conditioning_;
    }
    std::optional<Tensor> reference_latents, clean_latents;
    std::vector<float> reference_ids;
    auto image_start = Clock::now();
    if (!ignore_init_image && !r.inputs.empty()) {
        vae_.load(root_ / "vae", event, cancelled);
        for (size_t index = 0; index < r.inputs.size(); ++index) {
            checkpoint(cancelled);
            auto image = load_image_tensor(r.inputs[index].path, r.width, r.height,
                                           r.operation == "image.edit");
            if (installed_streaming) {
                const uint64_t pixels = uint64_t(image.shape(1)) * image.shape(2);
                validate_flux_streamed_peak(plan, physical, installed_streaming->vae_weight_bytes + pixels * 8192);
            }
            dump("input_image_" + std::to_string(index), image);
            auto encoded = encode_image(image, event, cancelled);
            dump("image_latent_" + std::to_string(index), encoded);
            if (r.operation == "image.transform")
                clean_latents = encoded;
            else {
                reference_latents =
                    reference_latents ? mx::concatenate({*reference_latents, encoded}, 1) : encoded;
                int h = image.shape(1) / 16, w = image.shape(2) / 16;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        reference_ids.push_back(float(10 + 10 * index));
                        reference_ids.push_back(float(y));
                        reference_ids.push_back(float(x));
                        reference_ids.push_back(0);
                    }
            }
        }
    }
    if ((streamed_residency && !streamed_vae_only) || residency.release_before_denoise) {
        vae_.clear();
        mx::clear_cache();
    }
    const double image_s = ignore_init_image ? 0 : std::chrono::duration<double>(Clock::now() - image_start).count();
    int actual_tokens = int(tokens.ids.size()) + (r.width / 16) * (r.height / 16) +
                        (reference_latents ? reference_latents->shape(1) : 0);
    require(actual_tokens <= 20000, "request exceeds native token workspace budget");
    if (installed_streaming && !streamed_vae_only)
        validate_flux_streamed_peak(plan, physical, flux_streamed_denoiser_bytes(*installed_streaming, actual_tokens));
    auto hybrid_start = Clock::now();
    auto selection = streamed_residency ?
        std::string(streamed_vae_only ? "gpu: VAE-only transform" :
                    "gpu: streamed BF16 text encoder and denoiser") :
        select_acceleration(r, actual_tokens, event, cancelled);
    if (!streamed_denoiser && !r.compile_gpu_explicit && r.execution == "gpu" && model_id_ == "flux2-klein-4b" &&
        !std::getenv("TURBOCIDER_FLUX_EAGER_BLOCKS"))
        r.compile_gpu = true;
    event(r.execution == "gpu_ane" ? "route_gpu_ane" : "route_gpu", 1, 1);
    if (!streamed_residency)
        plan = make_plan(r);
    double hybrid_s = std::chrono::duration<double>(Clock::now() - hybrid_start).count();
    if (text) dump("conditioning", *text);
    checkpoint(cancelled);
    if (!streamed_denoiser) {
        if (affine_predecoded_ && !std::getenv("TURBOCIDER_FLUX9_PREDECODE_AFFINE")) {
            mx::synchronize();
            transformer_.clear();
            affine_predecoded_ = false;
            single_gpu_graph_ = {};
        }
        bool transformer_cold = transformer_.bytes() == 0;
        transformer_.load(root_ / "transformer", event, cancelled);
        if (transformer_cold) affine_predecoded_ = false;
        if (transformer_cold && !active_loras_.empty())
            transformer_.apply_loras(active_loras_, "transformer", event,
                                     cancelled);
        select_gpu_affine(r, event, cancelled);
    }
    auto z = mx::astype(mx::random::normal({1, 128, r.height / 16, r.width / 16}, mx::float32, 0, 1,
                                           mx::random::key(r.seed)),
                        mx::bfloat16);
    z = mx::transpose(mx::reshape(z, {1, 128, (r.height / 16) * (r.width / 16)}), {0, 2, 1});
    mx::eval(z);
    dump("initial_latent", z);
    auto sigmas = flux_gpu_sigmas(z.shape(1), r.steps);
    if (start_step > 0) {
        require(clean_latents.has_value(), "FLUX transform is missing its encoded init image");
        auto sigma = Tensor(sigmas[start_step]);
        z = (Tensor(1.f) - sigma) * (*clean_latents) + sigma * z;
        mx::eval(z);
        dump("conditioned_initial_latent", z);
    }
    if (streamed_denoiser && denoise_steps > 0) {
        require(r.execution == "gpu" && !hybrid_ && !r.compile_gpu,
                "streaming_route_unsupported: FLUX streaming requires the eager GPU route");
        require(exact_stream_generation_ != UINT64_MAX,
                "FLUX exact request generation overflow");
        ++exact_stream_generation_;
        const flux2::StreamingWorkload workload{
            uint32_t(r.width), uint32_t(r.height),
            uint32_t(text->shape(1)),
            uint32_t(reference_latents ? reference_latents->shape(1) : 0),
            uint32_t(denoise_steps)};
        if (public_stream_lease_) {
            exact_stream_ = std::make_unique<FluxExactStream>(
                public_stream_lease_, model_id_, r.streaming, workload,
                transformer_, event, cancelled, exact_stream_generation_);
            exact_stream_->enable_receipt({
                exact_stream_->plan().layout().digest,
                exact_stream_->implementation(),
                public_stream_lease_->generation()});
        } else {
            exact_stream_ = std::make_unique<FluxExactStream>(
                root_ / "transformer", model_id_,
                streamed_residency ? flux_standard_streamed_config() : r.streaming, workload,
                transformer_, event, cancelled, exact_stream_generation_);
        }
    }
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    if (exact_stream_) exact_stream_->test_set_drain_failure(test_fail_drain_);
#endif
    if (exact_stream_) exact_stream_->start();
    auto dit_start = Clock::now();
    const int progress_start = streamed_residency ? start_step : 0;
    const int progress_total = r.steps - progress_start;
    for (int i = start_step; i < r.steps; ++i) {
        checkpoint(cancelled);
        event("denoise", i - progress_start, progress_total);
        auto model_input = reference_latents ? mx::concatenate({z, *reference_latents}, 1) : z;
        auto noise = denoise(model_input, *text, sigmas[i], r.height, r.width, event, cancelled,
                             reference_ids, r.compile_gpu,
                             exact_stream_.get(), uint32_t(i - start_step));
        if (reference_latents)
            noise = slice_axis(noise, 1, 0, z.shape(1));
        mx::eval(noise);
        dump("noise_" + std::to_string(i), noise);
        z = euler_step(z, noise, sigmas[i + 1] - sigmas[i]);
        mx::eval(z);
        dump("latent_" + std::to_string(i), z);
        require(mx::all(mx::isfinite(z)).item<bool>(), "nonfinite latent");
        event("denoise", i + 1 - progress_start, progress_total);
    }
    double dit_s = denoise_steps > 0 ? std::chrono::duration<double>(Clock::now() - dit_start).count() : 0;
    std::optional<BlockResidencyMetrics> exact_residency;
    std::optional<StreamingRuntimeMetrics> exact_runtime;
    std::shared_ptr<const streaming::ActualExecutionReceipt> exact_receipt;
    if (exact_stream_) {
        exact_stream_->finish();
        const auto counters = exact_stream_->counters();
        const auto pager = exact_stream_->pager_metrics();
        const auto &compiled = exact_stream_->plan().layout();
        const auto &stage = compiled.stages.front();
        require(counters.pool_creates == 2 && counters.slot_bundles == 4 &&
                    counters.fills == uint64_t(stage.groups.size()) *
                        uint64_t(denoise_steps) &&
                    counters.groups_submitted == counters.fills &&
                    pager.slot_fills == counters.fills,
                "FLUX exact counters differ from the retained two-class layout");

        BlockResidencyMetrics residency_metrics;
        residency_metrics.enabled = true;
        residency_metrics.active_blocks = uint32_t(stage.groups.size());
        residency_metrics.streamed_blocks = uint32_t(stage.groups.size());
        residency_metrics.refill_slots = uint32_t(counters.slot_bundles);
        residency_metrics.memory_budget_bytes = public_streaming ?
            public_stream_target_bytes_ : r.memory_budget_bytes;
        residency_metrics.block_bytes = std::max(
            exact_stream_->plan().metadata().dual_block_bytes(),
            exact_stream_->plan().metadata().single_block_bytes());
        residency_metrics.estimated_working_set_bytes =
            stage.resident_bytes + stage.peak_pool_bytes;
        residency_metrics.request_bytes_loaded =
            pager.resident_bytes_loaded + pager.streamed_bytes_loaded;
        residency_metrics.request_slot_allocations = counters.slot_bundles;
        residency_metrics.request_slot_refills = counters.fills;
        residency_metrics.request_slot_fills = counters.fills;
        residency_metrics.request_load_seconds =
            pager.resident_load_seconds + pager.streamed_load_seconds;
        residency_metrics.request_wait_seconds = counters.wait_seconds;
        residency_metrics.request_refill_load_seconds =
            pager.streamed_load_seconds;
        residency_metrics.request_max_refill_seconds =
            pager.maximum_fill_seconds;
        residency_metrics.request_max_refill_block =
            int(pager.maximum_fill_group);
        exact_residency = std::move(residency_metrics);

        StreamingRuntimeMetrics runtime;
        runtime.implementation = exact_stream_->implementation();
        runtime.layout_digest = compiled.digest;
        runtime.resident_prefix_blocks = stage.prefix;
        runtime.block_group_size = stage.group_size;
        runtime.slot_count = stage.slot_count;
        runtime.prefetch_distance = stage.distance;
        runtime.io_workers = stage.workers;
        runtime.group_count = uint32_t(stage.groups.size());
        runtime.pass_count = stage.pass_count;
        runtime.startup_policy = "prefetch_window_before_prefix";
        runtime.pass_transition = "reload";
        runtime.retention = public_streaming ?
            "request" : "request;multi_pool=retain_all";
        runtime.reader_revision = 1;
        runtime.weight_format = model_id_ == "flux2-klein-4b" ?
            "diffusers-bf16-single-file" : "diffusers-bf16-sharded";
        runtime.kernel_revision = flux_exact_kernel_revision(model_id_);
        runtime.conditioning_recipe = "qwen3-flux2-klein-v1";
        runtime.upsample_boundary = "no-upsample;release-before-vae";
        runtime.component_policy_revision = public_stream_lease_ ?
            flux_component_policy(model_id_) : streamed_residency ?
            "flux2-streamed-components-v2-layerwise-text" : "flux2-private-components-v1";
        runtime.multi_pool_policy = "retain_all";
        runtime.pool_count = static_cast<uint32_t>(stage.pools.size());
        runtime.slot_bundle_count = counters.slot_bundles;
        runtime.refill_worker_count = stage.workers;
        runtime.drained = true;
        if (public_stream_lease_) {
            const auto stage_receipt = exact_stream_->receipt();
            require(stage_receipt != nullptr,
                    "streaming_actual_receipt_missing");
            exact_receipt = std::make_shared<
                const streaming::ActualExecutionReceipt>(
                    streaming::make_actual_execution_receipt(
                        exact_stream_->implementation(), compiled.digest,
                        flux_component_policy(model_id_),
                        std::vector<streaming::ActualStageReceipt>{
                            *stage_receipt}));
        }
        exact_runtime = std::move(runtime);

        // The executor has drained and destroyed both slot pools. Resident
        // fixed tensors are request-scoped as well and must be released before
        // loading the VAE.
        streaming::audit_increment(
            streaming::AuditCounter::CacheClearOrUnloadCalls, 2);
        transformer_.clear();
        affine_predecoded_ = false;
        exact_stream_.reset();
        mx::clear_cache();
    }
    std::optional<HybridMetrics> hybrid_metrics;
    if (hybrid_)
        hybrid_metrics = hybrid_->metrics();
    checkpoint(cancelled);
    if (!streamed_denoiser && residency.release_after_denoise) {
        transformer_.clear();
        affine_predecoded_ = false;
        hybrid_.reset();
        mx::clear_cache();
    }
    if (public_stream_lease_) {
        std::vector<std::string> artifacts;
        for (const auto &file : public_stream_lease_->descriptor().files)
            if (file.logical_id.starts_with("vae/") &&
                file.logical_id.ends_with(".safetensors"))
                artifacts.push_back(file.logical_id);
        std::sort(artifacts.begin(), artifacts.end());
        vae_.load_lease(public_stream_lease_, artifacts, event, cancelled);
    } else {
        vae_.load(root_ / "vae", event, cancelled);
    }
    auto decode_start = Clock::now();
    auto pixels = decode(z, r.height, r.width, event, cancelled, r.dump);
    dump("pixels_nhwc", pixels);
    require(mx::all(mx::isfinite(pixels)).item<bool>(), "nonfinite decoded pixels");
    double decode_s = std::chrono::duration<double>(Clock::now() - decode_start).count();
    checkpoint(cancelled);
    if (!warmup) {
        event("export", 0, 1);
        checkpoint(cancelled);
        save_png(pixels, r.output);
        event("export", 1, 1);
    } else
        event("warmup_complete", 1, 1);

    if (streamed_residency || residency.release_after_decode) {
        vae_.clear();
        mx::clear_cache();
    }
    double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    RunResult result;
    result.selection = selection;
    result.warmup = warmup;
    result.request = r;
    result.plan = std::move(plan);
    result.reference_tokens = reference_latents ? reference_latents->shape(1) : 0;
    result.actual_steps = denoise_steps;
    result.text_tokens = int(tokens.ids.size());
    result.valid_text_tokens = tokens.valid;
    result.prompt_cache_hit = prompt_hit;
    result.timings = {seconds, text_s, image_s, hybrid_s, dit_s, decode_s};
    result.peak_bytes = mx::get_peak_memory();
    result.active_bytes = mx::get_active_memory();
    result.hybrid = hybrid_metrics;
    result.block_residency = std::move(exact_residency);
    result.streaming_runtime = std::move(exact_runtime);
    result.streaming_receipt = std::move(exact_receipt);
    if (encoder_hybrid_)
        result.encoder_hybrid = encoder_hybrid_->metrics();
    return result;
} catch (...) {
    if (exact_stream_) {
        if (!exact_stream_->drain_safely()) {
            streaming_quarantined_ = true;
        } else {
            exact_stream_.reset();
            transformer_.clear();
            affine_predecoded_ = false;
        }
    }
    throw;
}
} // namespace tc
