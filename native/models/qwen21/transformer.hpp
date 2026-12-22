#pragma once
#include "../../backends/mlx.hpp"
#include <array>
#include <atomic>
#include "sequence.hpp"
#include "diagnostic_block_observer.hpp"
#include "staged_attention_quantization.hpp"

namespace tc::qwen21 {
class StreamedPrefixCache;
struct ReferenceLatents {
    Tensor latents; // [1,height*width,channels], normalized VAE latents
    ReferenceGeometry geometry;
};

struct TransformerConfig {
    int layers = 32;
    int heads = 32;
    int head_dim = 128;
    int channels = 64;
    int context_dim = 4096;
    std::array<int, 3> rope_axes{16, 56, 56};
    float epsilon = 1e-6f;
    int hidden() const { return heads * head_dim; }
    bool operator==(const TransformerConfig &) const = default;
};

// Normally one request owns a Transformer. The resident Session can explicitly
// retain one instance for a matched-conditioning prefix-KV experiment.
class Transformer {
  public:
    // Request-local, evaluated M=2 values. Construction is private so a
    // caller cannot attach another source, shape or unfinished graph.
    class PreparedTimestepCondition {
      public:
        PreparedTimestepCondition(const PreparedTimestepCondition &)=default;
        PreparedTimestepCondition(PreparedTimestepCondition &&)=default;
        PreparedTimestepCondition &operator=(const PreparedTimestepCondition &)=default;
        PreparedTimestepCondition &operator=(PreparedTimestepCondition &&)=default;
        const Tensor &modulation() const { return modulation_; }
        const Tensor &raw_output_scale() const { return raw_output_scale_; }
        const std::string &source_sha256() const { return source_sha256_; }
        uint32_t sigma_bits() const { return sigma_bits_; }
        mx::Dtype dtype() const { return dtype_; }
        uint64_t logical_bytes() const { return modulation_.nbytes()+raw_output_scale_.nbytes(); }
        uint64_t capacity_bytes() const { return capacity_bytes_; }
      private:
        friend class Transformer;
        PreparedTimestepCondition(std::weak_ptr<const uint8_t> owner,std::string source,
            uint32_t sigma,mx::Dtype dtype,Tensor modulation,Tensor raw_output_scale,uint64_t capacity)
            : owner_(std::move(owner)),source_sha256_(std::move(source)),sigma_bits_(sigma),dtype_(dtype),
              modulation_(std::move(modulation)),raw_output_scale_(std::move(raw_output_scale)),capacity_bytes_(capacity) {}
        std::weak_ptr<const uint8_t> owner_;
        std::string source_sha256_;
        uint32_t sigma_bits_;
        mx::Dtype dtype_;
        Tensor modulation_,raw_output_scale_;
        uint64_t capacity_bytes_;
    };
    // Exact authored Turbo8 sigmas, BF16, no LoRA/packed time projections.
    // All returned values are complete independent leaves before publication.
    // A Transformer prepares once; prefix geometry/reset does not invalidate
    // these externally owned frames. Another Transformer cannot consume them.
    std::vector<PreparedTimestepCondition> prepare_timestep_conditions(
        const std::vector<float> &sigmas,mx::Dtype,const std::string &source_sha256);
    static const std::vector<std::string> &timestep_condition_weight_names();
    // Evaluated values only: no Transformer, compiled function or weight bank.
    // The Session must additionally bind this entry to its checkpoint/LoRA
    // identity and route. Tensor identities retain their immutable owners.
    struct PrefixSnapshot {
        TransformerConfig config;
        std::vector<Tensor> keys, values;
        std::optional<Tensor> text;
        std::vector<ReferenceLatents> references;
        int text_length = 0, height = 0, width = 0, prefix_length = 0;
        mx::Dtype dtype = mx::bfloat16;
        uint64_t bytes = 0; // Compact K/V buffers; conditioning is shared.
        // Nonempty only for an explicitly tagged runtime arithmetic bank.
        // Ordinary GPU callers must never silently import this provenance.
        std::string runtime_recipe;
    };
    Transformer(const Weights &, TransformerConfig = {}, const std::vector<Tensor> *fused_qkv = nullptr,
                const std::vector<Tensor> *corrected_qkv = nullptr,bool corrected_qkv_direct=false,bool lora_swiglu=false);
    Transformer(const Transformer &) = delete;
    Transformer &operator=(const Transformer &) = delete;
    // Idle, opt-in diagnostic only. Borrowed observations never escape forward.
    void set_diagnostic_block_observer(DiagnosticBlockObserver observer) {
        diagnostic_block_observer_ = std::move(observer);
    }
    void reset();
    bool prefix_matches(const Tensor &text, int height, int width,
                        const std::vector<ReferenceLatents> &references) const;
    // The explicit composition exports ONLY conditioning K/V. DB residuals
    // stay in this Transformer and are never serialized into PrefixSnapshot.
    std::optional<PrefixSnapshot> export_prefix_snapshot(uint64_t max_bytes,
                                                       bool allow_db_cache = false,
                                                       bool allow_direct_qkv = false,bool allow_lora_swiglu = false,
                                                       const std::string &runtime_recipe = {}) const;
    bool import_prefix_snapshot(const PrefixSnapshot &, const Tensor &text,
                                int height, int width,
                                const std::vector<ReferenceLatents> &references,
                                bool allow_direct_qkv = false,bool allow_lora_swiglu = false,
                                const std::string &runtime_recipe = {});
    Tensor forward(const Tensor &latents, const Tensor &text, float timestep,
                   int latent_height, int latent_width, bool cache_prefix = true,
                   std::unordered_map<std::string, Tensor> *trace = nullptr,
                   const std::vector<ReferenceLatents> &references = {},
                   const PreparedTimestepCondition *prepared_timestep = nullptr);
    size_t cached_layers() const;
    void stream_prefix(StreamedPrefixCache &);
    // Read-only ownership diagnostics; never evaluate or retain tensors.
    struct PrefixStorageInfo {
        uint64_t logical_bytes=0,backing_bytes=0;
        uint32_t arrays=0;
        bool evaluated=true,compact=true;
    };
    PrefixStorageInfo prefix_storage() const;
    // The caller resolves device/request policy once. Existing environment
    // choices remain in effect unless this effective configuration is applied.
    // Reconfiguration invalidates prefix and compiled state from the old recipe.
    void configure_staged_optimizations(int attention_bits, bool qk_norm_rope,
                                         std::shared_ptr<CiderCache> cider_cache = {});
    int staged_attention_bits() const { return staged_attention_bits_; }
    bool staged_attention_cider_w8a8() const { return staged_attention_cider_; }
    int staged_attention_cached_layers() const {
        int count = 0;
        for (const auto &entry : staged_attention_) count += bool(entry);
        return count;
    }
    uint64_t staged_attention_cache_bytes() const {
        uint64_t bytes = 0;
        for (const auto &entry : staged_attention_) if (entry) bytes += entry->bytes();
        return bytes;
    }
    double staged_attention_pack_seconds() const { return staged_attention_pack_seconds_; }
    uint64_t corrected_qkv_decode_blocks()const{return corrected_qkv_decode_blocks_;}
    uint64_t lora_swiglu_decode_blocks()const{return lora_swiglu_decode_blocks_;}
    bool graph_geometry_matches(const Tensor &, int, int, const std::vector<ReferenceLatents> &) const;
    // Host graph construction/trace counters, not GPU library/kernel counts.
    void enable_graph_counters() { graph_counters_enabled_ = true; }
    uint64_t block_graph_builds() const { return block_graph_builds_.load(std::memory_order_relaxed); }
    uint64_t block_graph_traces() const { return block_graph_traces_.load(std::memory_order_relaxed); }
    // The caller restores lazy checkpoint arrays before each forward. After
    // each GPU block completes, discard its compiled constants and weights.
    void set_layer_release(std::function<void(const std::string &)> fn) {
        release_layer_ = std::move(fn);
    }
    using LayerWeights=std::function<const Weights &(int)>;
    using RetireWeights=std::function<void(int)>;
    enum class StreamedBlocks { Compiled, Chunked, SingleEdit1024 };
    // Explicit private streaming: W is a dynamic graph argument, never a
    // captured slot value. ALL block/KV outputs complete before retirement.
    // LoRA factors are request-owned and outlive this transformer.
    void set_layer_weights(LayerWeights acquire, RetireWeights retire,
                           const Weights *loras = nullptr, StreamedBlocks mode = StreamedBlocks::Compiled) {
        require(bool(acquire)==bool(retire),"Qwen streamed source/retirement callbacks must be paired");
        require(mode != StreamedBlocks::SingleEdit1024 || (acquire && config_ == TransformerConfig{} &&
                (!loras || (loras->has_runtime_loras() && !decode_mlp_ && !prefill_mlp_ && !plan_mlp_))),
                "Qwen 1024 edit blocks require the original streamed transformer and GPU-only adapter projections");
        layer_weights_=std::move(acquire);retire_weights_=std::move(retire);
        streamed_loras_ = loras;
        streamed_blocks_ = mode;
        prefill_blocks_.clear();decode_blocks_.clear();
    }
    // Decode-only FFN split: prefill remains exact GPU so cached
    // conditioning is unchanged. Caller owns the callback's runtime.
    using DecodeMLP = std::function<Tensor(int, const Tensor &)>;
    using StageMLP = std::function<void(int, int)>;
    // Optional QKV split boundary: stage three weights, then return owned
    // [1,rows,3*hidden] raw Q/K/V projections. Norm/RoPE/attention stay in
    // the compiled block; a failed runtime must recompute all Q/K/V on GPU.
    using ProjectQKV = std::function<Tensor(int, const Tensor &)>;
    enum class QKVPlan { Hybrid, HybridTimed, GpuProbe, Gpu };
    using PlanQKV = std::function<QKVPlan(int, int)>;
    using ObserveQKV = std::function<void(int, int, double)>;
    void set_stage_qkv(StageMLP fn) { stage_qkv_ = std::move(fn); }
    void set_project_qkv(ProjectQKV fn) { project_qkv_ = std::move(fn); }
    void set_plan_qkv(PlanQKV fn) { plan_qkv_ = std::move(fn); }
    void set_observe_qkv(ObserveQKV fn) { observe_qkv_ = std::move(fn); }
    // Explicit internal composition consent. Caller separately owns/admitted
    // both fixed executors, source/drain scopes and their shared device budget.
    // Ordinary QKV+split-MLP remains rejected unless explicitly enabled.
    void set_joint_runtime_qkv_mlp(bool enabled,bool conservative_cache=false) {
        joint_runtime_qkv_mlp_=enabled;joint_runtime_conservative_cache_=enabled&&conservative_cache;
    }
    void set_runtime_cache_skip(std::function<void()> fn) { runtime_cache_skip_=std::move(fn); }
    // SplitUntimed requires a callback returning owned/evaluated FFN output,
    // never a lazy view into the next Core ML prediction's shared backing.
    enum class MLPPlan { Split, SplitUntimed, GpuProbe, Gpu };
    using PlanMLP = std::function<MLPPlan(int, int)>;
    using ObserveMLP = std::function<void(int, int, double)>;
    // Full GPU probes and split blocks report the same whole-block window.
    // Ordinary GPU decisions stay lazy and are not timing samples.
    void set_plan_mlp(PlanMLP fn) { plan_mlp_ = std::move(fn); }
    void set_observe_mlp(ObserveMLP fn) { observe_mlp_ = std::move(fn); }
    void set_stage_mlp(StageMLP fn) { stage_mlp_ = std::move(fn); }
    void set_decode_mlp(DecodeMLP fn, int first_block = 0) {
        require(first_block >= 0 && first_block < config_.layers,
                "Qwen21 decode MLP first block is outside the transformer");
        decode_mlp_ = std::move(fn); decode_first_block_ = first_block; decode_blocks_.clear();
    }
    void set_prefill_mlp(DecodeMLP fn, int first_block = 0, bool capture_tile_tails = false) {
        require(first_block >= 0 && first_block < config_.layers,
                "Qwen21 tiled prefill first block is outside the transformer");
        prefill_mlp_ = std::move(fn); prefill_first_block_ = first_block;
        capture_tile_tails_ = capture_tile_tails; prefill_blocks_.clear();
    }
    const Tensor &prefill_tile_tail(int block) const {
        require(block >= 0 && block < config_.layers &&
                    prefill_tile_tails_.size() == size_t(config_.layers) &&
                    prefill_tile_tails_[block].has_value(),
                "Qwen21 repeated prefill missing the matched prefix FFN tile tail");
        return *prefill_tile_tails_[block];
    }
    // Explicit diagnostic: capture each decode FFN output for reuse on the
    // immediately following denoise step. Never enabled by default.
    enum class FFNCacheMode { Off, Capture, Reuse, ReuseLast16, ReuseEvenAndCapture };
    void set_ffn_cache_mode(FFNCacheMode mode) { ffn_cache_mode_ = mode; }
    int last_ffn_captured_blocks() const { return last_ffn_captured_blocks_; }
    int last_ffn_reused_blocks() const { return last_ffn_reused_blocks_; }
    uint64_t ffn_cache_logical_bytes() const {
        uint64_t bytes=0;for(const auto &value:cached_ffn_)bytes+=value.nbytes();return bytes;
    }
    void clear_step_cache() {
        cached_ffn_.clear(); ffn_cache_mode_ = FFNCacheMode::Off;
        clear_db_residuals();
        db_cached_steps_ = 0; db_step_ = -1;
        last_ffn_captured_blocks_=last_ffn_reused_blocks_=0;
    }
    // Request-local decode-only DBCache. Presets retain F8/W8; a restricted
    // diagnostic can compare F1/W4 without changing the ordinary route.
    void configure_db_cache(bool enabled, float threshold = 0.08f,
                            int total_steps = 0, int max_consecutive = 2,
                            int front_blocks = 8, int warmup_steps = 8) {
        db_cache_enabled_ = enabled; db_threshold_ = threshold; db_total_steps_ = total_steps;
        db_max_consecutive_ = max_consecutive;
        db_front_blocks_ = front_blocks; db_warmup_steps_ = warmup_steps;
        clear_step_cache();
    }
    void set_db_cache_step(int step) { db_step_ = step; }
    int db_cached_steps() const { return db_cached_steps_; }
    int db_cache_front_blocks() const { return db_front_blocks_; }
    int db_cache_warmup_steps() const { return db_warmup_steps_; }
    static constexpr int db_front_blocks = 8;
    static constexpr int db_back_blocks = 0;

  private:
    struct KV { Tensor key, value; };
    const Weights &weights_;
    std::shared_ptr<const uint8_t> timestep_condition_owner_;
    std::string timestep_condition_source_;
    std::array<uintptr_t,4> timestep_condition_weight_ids_{};
    void validate_timestep_condition(const PreparedTimestepCondition &,float,mx::Dtype) const;
    Tensor project_dit(const Tensor &, const Weights &, const std::string &) const;
    // Only the eight non-block projections persist for this request. Full
    // transformer block matrices retain their existing per-layer lifetime.
    mutable std::unordered_map<std::string, std::vector<Tensor>> cider_dit_small_cache_;
    DiagnosticBlockObserver diagnostic_block_observer_;
    std::function<void(const std::string &)> release_layer_;
    TransformerConfig config_;
    int staged_attention_bits_ = 0;
    bool staged_attention_cider_ = false;
    std::shared_ptr<CiderCache> cider_cache_;
    std::vector<std::optional<StagedAttentionWeights>> staged_attention_;
    double staged_attention_pack_seconds_ = 0;
    std::atomic<uint64_t> block_graph_builds_{0}, block_graph_traces_{0};
    bool graph_counters_enabled_ = false;
    // Session-owned diagnostic bank; Q/K/V are concatenated once per model
    // load rather than rebuilding 3 GiB of matrices on every image request.
    const std::vector<Tensor> *fused_qkv_ = nullptr;
    const std::vector<Tensor> *corrected_qkv_ = nullptr;
    bool corrected_qkv_direct_=false;
    bool corrected_qkv_enabled()const{return corrected_qkv_||corrected_qkv_direct_;}
    uint64_t corrected_qkv_decode_blocks_=0;
    struct SwigluTerms {
        std::array<Tensor,2> up{Tensor(0.f),Tensor(0.f)};
        std::array<float,2> scale{};
        std::array<size_t,2> index{};
    };
    bool lora_swiglu_enabled_=false;
    uint64_t lora_swiglu_decode_blocks_=0;
    std::vector<SwigluTerms> lora_swiglu_terms_;
    bool metal_qk_rope_ = false;
    bool metal_qk_norm_rope_ = false;
    int reference_local_attention_ = 0; // 1: later references; 2: last reference only; 3: later references in final 16 blocks
    bool profile_gpu_blocks_ = false;
    bool profile_gpu_ops_ = false;
    bool profile_prefill_segments_ = false;
    bool prefill_last_target_only_ = false;
    std::vector<KV> prefix_;
    StreamedPrefixCache *prefix_stream_ = nullptr;
    FFNCacheMode ffn_cache_mode_ = FFNCacheMode::Off;
    std::vector<Tensor> cached_ffn_;
    int last_ffn_captured_blocks_=0,last_ffn_reused_blocks_=0;
    bool db_cache_enabled_ = false;
    float db_threshold_ = 0.08f;
    int db_max_consecutive_ = 2;
    int db_front_blocks_ = 8, db_warmup_steps_ = 8;
    int db_step_ = -1, db_total_steps_ = 0, db_cached_steps_ = 0, db_consecutive_steps_ = 0;
    int db_last_step_ = -1;
    std::optional<Tensor> db_prev_front_residual_, db_middle_residual_;
    void clear_db_residuals();
    std::optional<Tensor> cached_text_;
    std::vector<Tensor> cached_references_;
    // Only the unfinished 1024-row FFN tile's prefix input is needed to
    // reproduce the same W8A8 tile boundary on a repeated target prefill.
    std::vector<std::optional<Tensor>> prefill_tile_tails_;
    bool capture_tile_tails_ = false;
    std::vector<ReferenceGeometry> reference_geometry_;
    SequenceGeometry sequence_;
    std::optional<Tensor> cosine_, sine_;
    int text_length_ = 0, height_ = 0, width_ = 0;
    using BlockFunction = std::function<std::vector<Tensor>(const std::vector<Tensor> &)>;
    // FFN split and QKV-input modes each alter the compiled graph ABI.
    // Keep their variants separate, including resident route switches.
    using BlockVariants = std::array<BlockFunction, 4>;
    std::vector<BlockVariants> prefill_blocks_, decode_blocks_, capture_blocks_, reuse_blocks_,
                               reuse_last16_blocks_, half_reuse_blocks_;
    DecodeMLP decode_mlp_;
    StageMLP stage_qkv_;
    ProjectQKV project_qkv_;
    PlanQKV plan_qkv_;
    ObserveQKV observe_qkv_;
    bool joint_runtime_qkv_mlp_=false;
    bool joint_runtime_conservative_cache_=false;
    std::function<void()> runtime_cache_skip_;
    PlanMLP plan_mlp_;
    ObserveMLP observe_mlp_;
    StageMLP stage_mlp_;
    DecodeMLP prefill_mlp_;
    LayerWeights layer_weights_;
    RetireWeights retire_weights_;
    const Weights *streamed_loras_ = nullptr;
    StreamedBlocks streamed_blocks_ = StreamedBlocks::Compiled;
    int prefill_first_block_ = 0, decode_first_block_ = 0;
    Tensor embedding(float timestep, mx::Dtype) const;
    bool plain_prefix_route(bool allow_db_cache = false, bool allow_direct_qkv = false,bool allow_lora_swiglu = false) const;
    void geometry(int text_length, int height, int width, const std::vector<ReferenceGeometry> &);
};
} // namespace tc::qwen21
