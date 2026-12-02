#pragma once
#include "../../runtime/session.hpp"
#include "../../core/tokenizer.hpp"
#include "../../backends/mlx.hpp"
#include "../../runtime/streaming/source_lease.hpp"
#include <unordered_map>
namespace tc {
class HybridSession;
class FluxExactStream;

struct FluxStreamedText {
    std::shared_ptr<const streaming::SourceLease> source;
    Weights weights;
};

struct FluxStreamedAdmission {
    uint64_t vae_weight_bytes;
    uint64_t denoiser_working_bytes;
    uint64_t denoiser_bytes_per_token;
    std::unique_ptr<FluxStreamedText> text;
};
FluxStreamedAdmission validate_flux_streamed_installation(
    ExecutionPlan &, const std::filesystem::path &, uint64_t physical,
    const Event * = nullptr, std::atomic<bool> * = nullptr);
uint64_t flux_streamed_text_working_bytes(const Weights &);
Tensor encode_flux_streamed_text(
    const Tokens &, FluxStreamedText &, const Event &, std::atomic<bool> &);
class Flux : public ModelSession {
    std::filesystem::path root_;
    std::string model_id_;
    int hidden_ = 0, heads_ = 0, dual_layers_ = 0, single_layers_ = 0;
    mutable Tokenizer tokenizer_;
    std::unique_ptr<HybridSession> hybrid_;
    std::unique_ptr<HybridSession> encoder_hybrid_;
    std::unique_ptr<FluxExactStream> exact_stream_;
    uint64_t exact_stream_generation_ = 0;
    bool streaming_quarantined_ = false;
    mutable bool streaming_content_identity_ = false;
    std::vector<streaming::SourceFileIdentity> streaming_source_files() const;
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    bool test_fail_drain_ = false;
#endif
    Weights transformer_, vae_;
    bool affine_predecoded_ = false;
    void select_gpu_affine(const Request &, const Event &, std::atomic<bool> &);
    std::string cached_prompt_;
    std::string cached_encoder_manifest_;
    std::string cached_streamed_text_identity_;
    bool cached_dynamic_ = true;
    std::optional<Tensor> cached_conditioning_;
    std::function<std::vector<Tensor>(const std::vector<Tensor> &)> hybrid_gpu_graph_;
    // Geometry belongs to this model session; weights stay explicit inputs.
    std::function<std::vector<Tensor>(const std::vector<Tensor> &)> single_gpu_graph_;
    int hybrid_gpu_mlp_start_ = -1;
    std::vector<LoRAAsset> active_loras_;
    std::string cached_lora_identity_;
    struct LoRAFileHash {
        std::uintmax_t bytes = 0;
        std::filesystem::file_time_type mtime{};
        std::string sha256;
    };
    std::unordered_map<std::string, LoRAFileHash> lora_hash_cache_;
    std::shared_ptr<const streaming::SourceLease> public_stream_lease_;
    std::unique_ptr<Tokenizer> public_stream_tokenizer_;
    bool public_component_cache_ = false;
    uint64_t public_stream_target_bytes_ = 0;
    void reset_public_component_cache();

  public:
    std::string select_acceleration(Request &, int, const Event &, std::atomic<bool> &);
    void select_loras(const Request &);
    bool conditioning(const Request &, const Tokens &, const Event &, std::atomic<bool> &,
                      FluxStreamedText * = nullptr);
    RunResult run(const Request &, const Event &, std::atomic<bool> &, bool);
    RunResult prepare(const Request &, bool, const Event &, std::atomic<bool> &) override;
    explicit Flux(const std::filesystem::path &, std::string model_id);
    ~Flux();
    bool streaming_quarantined() const noexcept override { return streaming_quarantined_; }
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    void test_set_streaming_drain_failure(bool value) override { test_fail_drain_ = value; }
#endif
    LoadResult load(const Event &, std::atomic<bool> &) override;
    void unload() override;
    Tensor encode(const Tokens &, const Event &, std::atomic<bool> &, HybridSession * = nullptr);
    Tensor denoise(const Tensor &, const Tensor &, float, int, int, const Event &,
                   std::atomic<bool> &, const std::vector<float> &reference_ids = {},
                   bool compile_blocks = false,
                   FluxExactStream *exact_stream = nullptr,
                   uint32_t stream_pass = 0);
    Tensor encode_image(const Tensor &, const Event &, std::atomic<bool> &);
    Tensor decode(const Tensor &, int, int, const Event &, std::atomic<bool> &,
                  const std::string &);
    RunResult generate(const Request &, const Event &, std::atomic<bool> &) override;
    std::shared_ptr<const streaming::SourceLease>
    verify_streaming_sources(std::atomic<bool> &) override;
    std::shared_ptr<const streaming::ModelStreamingProbe>
    probe_public_streaming(
        const streaming::PublicResolveInput &) const override;
    std::shared_ptr<const streaming::ModelStreamingSnapshot>
    compile_public_streaming(
        std::shared_ptr<const streaming::ModelStreamingProbe>,
        const streaming::StreamingPresetRecord &) const override;
    RunResult generate_resolved(
        std::shared_ptr<const streaming::ResolvedRequestExecution>,
        const Event &, std::atomic<bool> &) override;
};
} // namespace tc
