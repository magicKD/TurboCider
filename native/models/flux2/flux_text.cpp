#include "flux.hpp"
#include "../../components/text/qwen3.hpp"
#include <algorithm>
#include <array>

namespace tc {
namespace {
constexpr auto embedding_name = "model.embed_tokens.weight";

std::string layer_namespace(int layer) {
    return "model.layers." + std::to_string(layer) + ".";
}
} // namespace

uint64_t flux_streamed_text_working_bytes(const Weights &weights) {
    const auto config = components::Qwen3Conditioning::flux_klein();
    const auto &embedding = weights.at(embedding_name);
    require(embedding.dtype() == mx::bfloat16 && embedding.ndim() == 2 &&
                embedding.shape(0) > 0 && embedding.shape(1) > 0,
            "FLUX streamed text requires a dense BF16 embedding");
    constexpr std::array required{
        "input_layernorm.weight", "post_attention_layernorm.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight",
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight"};
    const auto keys = weights.sorted_keys();
    uint64_t largest = embedding.nbytes();
    for (int layer = 0; layer <= config.output_layers.back(); ++layer) {
        const auto prefix = layer_namespace(layer);
        for (const auto *name : required)
            (void)weights.at(prefix + name);
        uint64_t bytes = 0;
        for (auto key = std::lower_bound(keys.begin(), keys.end(), prefix);
             key != keys.end() && key->starts_with(prefix); ++key) {
            const auto &value = weights.at(*key);
            require(value.dtype() == mx::bfloat16 && value.size() > 0,
                    "FLUX streamed text requires dense BF16 weights: " + *key);
            bytes += value.nbytes();
        }
        largest = std::max(largest, bytes);
    }
    // One layer (or the embedding) plus Qwen3 activations, host reads and
    // allocator headroom for the 512-token conditioning window.
    return largest + (1ull << 30);
}

Tensor encode_flux_streamed_text(const Tokens &tokens, FluxStreamedText &text,
                                 const Event &event, std::atomic<bool> &cancelled) {
    auto &weights = text.weights;
    auto config = components::Qwen3Conditioning::flux_klein();
    const auto vocabulary = weights.at(embedding_name).shape(0);
    require(std::all_of(tokens.ids.begin(), tokens.ids.end(),
                        [vocabulary](int id) { return id >= 0 && id < vocabulary; }),
            "FLUX token is outside the installed vocabulary");
    checkpoint(cancelled);
    const auto ids = Tensor(tokens.ids.data(), {int(tokens.ids.size())}, mx::int32);
    auto embedding = weights.embedding_rows(ids, "model.embed_tokens", mx::bfloat16);
    mx::eval(embedding);
    weights.erase(embedding_name);
    const int layers = config.output_layers.back() + 1;
    components::Qwen3ConditioningState state(tokens, mx::expand_dims(embedding, 0),
                                             std::move(config));
    for (int layer = 0; layer < layers; ++layer) {
        state.advance(weights, event, cancelled);
        state.materialize();
        weights.erase_prefix(layer_namespace(layer));
    }
    auto result = state.finish(event);
    text.source->revalidate_after_drain();
    return result;
}

Tensor Flux::encode(const Tokens &tokens, const Event &event,
                     std::atomic<bool> &cancelled, HybridSession *encoder_hybrid) {
    Weights weights;
    if (public_stream_lease_) {
        std::vector<std::string> artifacts;
        for (const auto &file : public_stream_lease_->descriptor().files)
            if (file.logical_id.starts_with("text_encoder/") &&
                file.logical_id.ends_with(".safetensors"))
                artifacts.push_back(file.logical_id);
        std::sort(artifacts.begin(), artifacts.end());
        weights.load_lease(public_stream_lease_, artifacts, event, cancelled);
    } else {
        weights.load(root_ / "text_encoder", event, cancelled);
    }
    if (!active_loras_.empty())
        weights.apply_loras(active_loras_, "text_encoder", event, cancelled);
    return components::qwen3_conditioning(
        tokens, weights, components::Qwen3Conditioning::flux_klein(), event, cancelled,
        encoder_hybrid);
}
} // namespace tc
