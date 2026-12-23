#include "transformer.hpp"
#include "cider_w8a8.hpp"
#include "diagnostic_options.hpp"
#include "checkpoint_recipe.hpp"
#include "streamed_prefix_cache.hpp"
#include "metal/qk_norm_rope.hpp"
#include "metal/qkv_projection.hpp"
#include "metal/lora_qkv_prepare.hpp"
#include "metal/lora_swiglu.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <algorithm>
#include <string_view>
#include <unordered_set>
#include <bit>

namespace tc::qwen21 {
namespace {
Tensor owned_prefix_copy(const Tensor& value) {
    // A plain copy can alias its source. Preserve all dtype bytes while
    // forcing separate, compact storage outside the compiled block.
    return mx::copy(mx::contiguous(mx::astype(value,value.dtype(),std::optional<bool>{true})));
}
bool compact_stream_prefix() {
    const auto* value=std::getenv("TURBOCIDER_QWEN21_STREAM_COMPACT_KV");
    require(!value || std::string_view(value)=="0" || std::string_view(value)=="1",
        "streamed prefix compaction control requires 0 or 1");
    return !value || std::string_view(value)=="1";
}
Tensor rotate(const Tensor &x, const Tensor &cosine, const Tensor &sine) {
    auto shape = x.shape();
    auto paired_shape = shape;
    paired_shape.back() /= 2;
    paired_shape.push_back(2);
    auto paired = mx::reshape(mx::astype(x, mx::float32), paired_shape);
    // Single-output slices avoid MLX compiled multi-output sibling cycles
    // retaining captured, materialized weights (upstream mlx issue #3932).
    auto a = mx::squeeze(slice_axis(paired, -1, 0, 1), -1);
    auto b = mx::squeeze(slice_axis(paired, -1, 1, 2), -1);
    auto c = mx::reshape(cosine, {1, 1, shape[2], shape[3] / 2});
    auto s = mx::reshape(sine, {1, 1, shape[2], shape[3] / 2});
    return mx::astype(mx::reshape(mx::stack({a * c - b * s, a * s + b * c}, -1), shape), x.dtype());
}
Tensor layer_norm(const Tensor &x, float eps) {
    return mx::fast::layer_norm(x, {}, {}, eps);
}
Tensor gelu(const Tensor &x) {
    static auto compiled = mx::compile([](const std::vector<Tensor> &args) {
        const auto &a = args[0];
        auto scalar = [&](float v) { return Tensor(v, a.dtype()); };
        return std::vector<Tensor>{scalar(0.5f) * a *
            (scalar(1.f) + mx::tanh(scalar(0.7978845608028654f) *
                                  (a + scalar(0.044715f) * mx::power(a, scalar(3.f)))))};
    }, true);
    return compiled({x})[0];
}
}

Transformer::Transformer(const Weights &weights, TransformerConfig config,
                         const std::vector<Tensor> *fused_qkv,const std::vector<Tensor> *corrected_qkv,bool corrected_qkv_direct,bool lora_swiglu)
    : weights_(weights), config_(config), fused_qkv_(fused_qkv),corrected_qkv_(corrected_qkv),corrected_qkv_direct_(corrected_qkv_direct),lora_swiglu_enabled_(lora_swiglu) {
    if(lora_swiglu_enabled_) {
        require(!fused_qkv_&&!corrected_qkv_&&config.hidden()==4096&&config.head_dim==128&&config.epsilon==1e-6f&&
            weights.runtime_lora_bf16_fp32_ranks()&&weights.runtime_lora_b_epilogue(),"typed LoRA SwiGLU requires original joint r128 GPU geometry without packed QKV");
        const auto snapshot=weights.runtime_lora_snapshot();lora_swiglu_terms_.reserve(config.layers);
        for(int layer=0;layer<config.layers;++layer){
            const auto p="transformer_blocks."+std::to_string(layer)+".img_mlp.gate_up";
            const auto found=std::find_if(snapshot.bindings.begin(),snapshot.bindings.end(),[&](const auto &b){return b.prefix==p;});
            require(found!=snapshot.bindings.end()&&found->ordered_terms.size()==2&&weights.at(p+".weight").shape()==mx::Shape{24576,4096}&&
                weights.at(p+".weight").dtype()==mx::bfloat16&&!weights.has(p+".bias")&&!weights.convrot(p)&&!weights.quantized(p)&&!weights.nvfp4(p),
                "typed LoRA SwiGLU requires original dense BF16 gate/up and two complete correction terms");
            SwigluTerms terms;std::array<bool,2> seen{};
            for(size_t i=0;i<found->ordered_terms.size();++i){const auto &t=found->ordered_terms[i];
                const int kind=t.output_start==0&&t.output_end==12288?0:t.output_start==12288&&t.output_end==24576?1:-1;
                require(kind>=0&&!seen[kind]&&t.down.shape()==mx::Shape{128,4096}&&t.up.shape()==mx::Shape{12288,128}&&
                    t.down.dtype()==mx::bfloat16&&t.up.dtype()==mx::bfloat16&&t.up.flags().row_contiguous&&
                    t.source_adapter_ordinal==0&&std::isfinite(t.scale),"typed LoRA SwiGLU requires distinct original r128 gate/up factors and ranges");
                seen[kind]=true;terms.up[kind]=t.up;terms.scale[kind]=t.scale;terms.index[kind]=i;
            }
            require(seen[0]&&seen[1],"typed LoRA SwiGLU correction coverage incomplete");lora_swiglu_terms_.push_back(std::move(terms));
        }
    }
    require(!corrected_qkv_||!corrected_qkv_direct_,"corrected QKV storage routes are exclusive");
    require(!corrected_qkv_enabled() || (!fused_qkv_ && (!corrected_qkv_||corrected_qkv_->size()==size_t(config.layers)) &&
        config.head_dim==128 && config.epsilon==1e-6f && weights.runtime_lora_bf16_fp32_ranks() && weights.runtime_lora_b_epilogue()),
        "corrected QKV needs a complete independent bank and original joint BF16 A/B recipe");
    require(!fused_qkv_ || fused_qkv_->size() == size_t(config_.layers),
            "Qwen21 fused QKV bank must cover every transformer layer");
    require(!fused_qkv_ || config_.epsilon == 1e-6f,
            "Qwen21 fused QKV probe requires the calibrated RMSNorm epsilon");
    metal_qk_rope_ = option_enabled(std::getenv("TURBOCIDER_QWEN21_METAL_QK_ROPE"));
    metal_qk_norm_rope_ = option_enabled(std::getenv("TURBOCIDER_QWEN21_METAL_QK_NORM_ROPE"));
    const char *local_references = std::getenv("TURBOCIDER_QWEN21_REF_LOCAL_ATTENTION");
    reference_local_attention_ = local_references && std::string(local_references) == "1" ? 1 :
                                 local_references && std::string(local_references) == "2" ? 2 :
                                 local_references && std::string(local_references) == "3" ? 3 : 0;
    require(!metal_qk_norm_rope_ || !metal_qk_rope_,
            "Qwen21 Q/K norm-RoPE fusion supersedes the paired RoPE kernel");
    profile_gpu_blocks_ = option_enabled(std::getenv("TURBOCIDER_QWEN21_PROFILE_GPU_BLOCKS"));
    profile_gpu_ops_ = option_enabled(std::getenv("TURBOCIDER_QWEN21_PROFILE_GPU_OPS"));
    profile_prefill_segments_ = option_enabled(std::getenv("TURBOCIDER_QWEN21_PROFILE_PREFILL_SEGMENTS"));
    prefill_last_target_only_ = option_enabled(std::getenv(
        "TURBOCIDER_QWEN21_PREFILL_LAST_TARGET_ONLY_DIAGNOSTIC"));
    require(int(profile_gpu_blocks_) + int(profile_gpu_ops_) + int(profile_prefill_segments_) <= 1,
            "select only one Qwen21 GPU profiling mode");
    require(config.layers > 0 && config.heads > 0 && config.head_dim > 0 &&
            config.channels > 0 && config.context_dim > 0, "invalid Qwen21 transformer dimensions");
    int sum = 0;
    for (int axis : config.rope_axes) {
        require(axis > 0 && axis % 2 == 0, "Qwen21 RoPE axes must be positive and even");
        sum += axis;
    }
    require(sum == config.head_dim, "Qwen21 RoPE axes must sum to head dimension");
}

void Transformer::configure_staged_optimizations(int attention_bits, bool qk_norm_rope,
                                                   std::shared_ptr<CiderCache> cider_cache) {
    cider_dit_small_cache_.clear();
    require(attention_bits == 0 || attention_bits == 4 || attention_bits == 8,
            "Qwen21 staged attention bits must be 0, 4 or 8");
    require((!attention_bits && !qk_norm_rope) || config_ == TransformerConfig{},
            "Qwen21 staged optimizations require the standard transformer geometry");
    require(!qk_norm_rope || (!metal_qk_rope_ && !fused_qkv_),
            "Qwen21 Q/K norm-RoPE fusion cannot combine with another fused QKV/RoPE kernel");
    const bool cider = bool(cider_cache);
    require(!cider || attention_bits == 8, "DiT W8A8 requires 8-bit attention weights");
    if (attention_bits == staged_attention_bits_ && qk_norm_rope == metal_qk_norm_rope_ &&
        cider_cache == cider_cache_) return;
    staged_attention_bits_ = attention_bits;
    staged_attention_cider_ = cider;
    cider_cache_ = std::move(cider_cache);
    metal_qk_norm_rope_ = qk_norm_rope;
    reset();
    staged_attention_.resize(attention_bits ? config_.layers : 0);
    prefill_blocks_.clear(); decode_blocks_.clear(); capture_blocks_.clear();
    reuse_blocks_.clear(); reuse_last16_blocks_.clear(); half_reuse_blocks_.clear();
}

void Transformer::clear_db_residuals() {
    db_prev_front_residual_.reset(); db_middle_residual_.reset();
    db_consecutive_steps_ = 0; db_last_step_ = -1;
}

void Transformer::reset() {
    cider_dit_small_cache_.clear();
    for (auto &entry : staged_attention_) entry.reset();
    staged_attention_pack_seconds_ = 0;
    prefix_.clear();
    if (prefix_stream_) prefix_stream_->clear();
    cached_ffn_.clear();
    clear_db_residuals(); db_cached_steps_ = 0;
    cached_text_.reset();
    cached_references_.clear();
    prefill_tile_tails_.clear();
}

size_t Transformer::cached_layers() const {
    return prefix_stream_ ? prefix_stream_->layers() : prefix_.size();
}

void Transformer::stream_prefix(StreamedPrefixCache &storage) {
    require(!prefix_stream_ && retire_weights_ && (prefix_.empty() || prefix_.size() == size_t(config_.layers)),
            "Qwen prefix streaming requires a weight-streamed layer boundary");
    for (const auto &kv : prefix_) {
        auto key = owned_prefix_copy(kv.key), value = owned_prefix_copy(kv.value);
        mx::eval(key, value);
        storage.append(key, value);
    }
    prefix_.clear();
    prefix_stream_ = &storage;
}

bool Transformer::prefix_matches(const Tensor &text, int height, int width,
                                 const std::vector<ReferenceLatents> &references) const {
    if (cached_layers() != size_t(config_.layers) || !cached_text_ ||
        cached_text_->id() != text.id() || text_length_ != text.shape(1) ||
        height_ != height || width_ != width ||
        references.size() != cached_references_.size() ||
        references.size() != reference_geometry_.size()) return false;
    for (size_t i = 0; i < references.size(); ++i)
        if (references[i].latents.id() != cached_references_[i].id() ||
            !(references[i].geometry == reference_geometry_[i])) return false;
    return true;
}

Transformer::PrefixStorageInfo Transformer::prefix_storage() const {
    PrefixStorageInfo info;
    std::unordered_set<const void*> buffers;
    for(const auto& kv:prefix_)for(const auto* value:{&kv.key,&kv.value}) {
        ++info.arrays;info.logical_bytes+=value->nbytes();
        const bool ready=value->is_available();
        info.evaluated=info.evaluated && ready;
        info.compact=info.compact && ready && !value->has_primitive() &&
            value->inputs().empty() && value->siblings().empty() &&
            value->flags().row_contiguous && value->offset()==0 && value->data_size()==value->size();
        if(ready && value->data_shared_ptr() && buffers.insert(value->data_shared_ptr().get()).second)
            info.backing_bytes+=value->buffer_size();
    }
    return info;
}

bool Transformer::graph_geometry_matches(const Tensor &text, int height, int width,
                                         const std::vector<ReferenceLatents> &references) const {
    if (!cosine_ || text.ndim() != 3 || text_length_ != text.shape(1) || height_ != height ||
        width_ != width || references.size() != reference_geometry_.size()) return false;
    for (size_t i = 0; i < references.size(); ++i)
        if (references[i].geometry != reference_geometry_[i]) return false;
    return true;
}

bool Transformer::plain_prefix_route(bool allow_db_cache, bool allow_direct_qkv,bool allow_lora_swiglu) const {
    // Only the explicit original-buffer path may share ordinary-prefill K/V.
    // Keep packed storage, DB composition and every callback guard separate.
    if (allow_direct_qkv && (!corrected_qkv_direct_ || corrected_qkv_ || allow_db_cache)) return false;
    if (allow_lora_swiglu && (!lora_swiglu_enabled_ || allow_db_cache)) return false;
    return !staged_attention_bits_ && !joint_runtime_qkv_mlp_ && !joint_runtime_conservative_cache_ && !runtime_cache_skip_ && !diagnostic_block_observer_ && !fused_qkv_ && !corrected_qkv_ &&
        (!corrected_qkv_direct_ || allow_direct_qkv) && (!lora_swiglu_enabled_ || allow_lora_swiglu) && !metal_qk_rope_ && !metal_qk_norm_rope_ &&
        !reference_local_attention_ && !prefill_last_target_only_ &&
        !profile_gpu_blocks_ && !profile_gpu_ops_ && !profile_prefill_segments_ &&
        !decode_mlp_ && !prefill_mlp_ && !project_qkv_ && !plan_mlp_ &&
        !plan_qkv_ && !stage_mlp_ && !stage_qkv_ && !observe_mlp_ && !observe_qkv_ &&
        !capture_tile_tails_ && (!db_cache_enabled_ || allow_db_cache) &&
        ffn_cache_mode_ == FFNCacheMode::Off;
}

std::optional<Transformer::PrefixSnapshot>
Transformer::export_prefix_snapshot(uint64_t max_bytes, bool allow_db_cache, bool allow_direct_qkv,bool allow_lora_swiglu,
                                    const std::string &runtime_recipe) const {
    if (!runtime_recipe.empty() && (allow_db_cache || allow_direct_qkv || allow_lora_swiglu)) return std::nullopt;
    if (!plain_prefix_route(allow_db_cache, allow_direct_qkv,allow_lora_swiglu) || !cached_text_ ||
        prefix_.size() != size_t(config_.layers) || sequence_.prefix_length <= 0 ||
        cached_references_.size() != reference_geometry_.size()) return std::nullopt;
    PrefixSnapshot snapshot;
    snapshot.runtime_recipe = runtime_recipe;
    snapshot.config = config_;
    snapshot.text = cached_text_;
    snapshot.text_length = text_length_;
    snapshot.height = height_;
    snapshot.width = width_;
    snapshot.prefix_length = sequence_.prefix_length;
    snapshot.dtype = cached_text_->dtype();
    const mx::Shape shape{1, config_.heads, snapshot.prefix_length, config_.head_dim};
    for (const auto &kv : prefix_) {
        for (const auto *value : {&kv.key, &kv.value}) {
            if (value->shape() != shape || value->dtype() != snapshot.dtype ||
                value->nbytes() > max_bytes - snapshot.bytes) return std::nullopt;
            snapshot.bytes += value->nbytes();
        }
    }
    std::vector<Tensor> completed{*snapshot.text};
    for (size_t i = 0; i < cached_references_.size(); ++i) {
        snapshot.references.push_back({cached_references_[i], reference_geometry_[i]});
        completed.push_back(cached_references_[i]);
    }
    for (const auto &kv : prefix_) {
        // MLX copy alone aliases its source buffer. Explicit same-dtype
        // AsType(copy=true) outside compile forces a value-preserving copy;
        // the live prefix_ owner prevents allocator donation. Contiguous
        // compacts transposed/sliced head rows instead of retaining targets.
        snapshot.keys.push_back(owned_prefix_copy(kv.key));
        snapshot.values.push_back(owned_prefix_copy(kv.value));
        completed.push_back(snapshot.keys.back());
        completed.push_back(snapshot.values.back());
    }
    mx::eval(completed);
    auto leaf = [](const Tensor &value) {
        return value.is_available() && !value.has_primitive() &&
            value.inputs().empty() && value.siblings().empty();
    };
    if (!leaf(*snapshot.text)) return std::nullopt;
    for (const auto &reference : snapshot.references)
        if (!leaf(reference.latents)) return std::nullopt;
    for (size_t i = 0; i < snapshot.keys.size(); ++i) {
        for (const auto *value : {&snapshot.keys[i], &snapshot.values[i]})
            if (!leaf(*value) || !value->flags().row_contiguous ||
                value->data_size() != value->size()) return std::nullopt;
        if (snapshot.keys[i].buffer().ptr() == prefix_[i].key.buffer().ptr() ||
            snapshot.values[i].buffer().ptr() == prefix_[i].value.buffer().ptr()) return std::nullopt;
    }
    return snapshot;
}

bool Transformer::import_prefix_snapshot(const PrefixSnapshot &snapshot, const Tensor &text,
                                        int height, int width,
                                        const std::vector<ReferenceLatents> &references,
                                        bool allow_direct_qkv,bool allow_lora_swiglu,
                                        const std::string &runtime_recipe) {
    if (snapshot.runtime_recipe != runtime_recipe ||
        (!runtime_recipe.empty() && (allow_direct_qkv || allow_lora_swiglu)) ||
        !plain_prefix_route(false, allow_direct_qkv,allow_lora_swiglu) || snapshot.config != config_ || !snapshot.text ||
        snapshot.keys.size() != size_t(config_.layers) ||
        snapshot.values.size() != snapshot.keys.size() ||
        text.ndim() != 3 || text.shape(0) != 1 || text.shape(1) <= 0 ||
        text.shape(2) != config_.context_dim || text.id() != snapshot.text->id() ||
        text.dtype() != snapshot.dtype || snapshot.text_length != text.shape(1) ||
        !text.is_available() || text.has_primitive() || !text.inputs().empty() || !text.siblings().empty() ||
        height <= 0 || width <= 0 || height != snapshot.height || width != snapshot.width ||
        references.size() != snapshot.references.size() || references.size() > max_edit_references) return false;
    std::vector<ReferenceGeometry> reference_geometry;
    int previous_slot = 0;
    int64_t prefix_length = text.shape(1);
    for (size_t i = 0; i < references.size(); ++i) {
        const auto &reference = references[i];
        const auto &expected = snapshot.references[i];
        const auto &g = reference.geometry;
        const int64_t reference_tokens = int64_t(g.height) * g.width;
        if (g.height <= 0 || g.width <= 0 || g.text_slot < previous_slot ||
            g.text_slot > text.shape(1) || g != expected.geometry ||
            reference_tokens > std::numeric_limits<int>::max() - prefix_length ||
            reference.latents.id() != expected.latents.id() ||
            reference.latents.shape() != mx::Shape{1, int(reference_tokens), config_.channels} ||
            reference.latents.dtype() != snapshot.dtype || !reference.latents.is_available() ||
            reference.latents.has_primitive() || !reference.latents.inputs().empty() ||
            !reference.latents.siblings().empty()) return false;
        previous_slot = g.text_slot;
        prefix_length += reference_tokens;
        reference_geometry.push_back(g);
    }
    if (prefix_length != snapshot.prefix_length ||
        prefix_length + int64_t(height) * width > std::numeric_limits<int>::max()) return false;
    const mx::Shape shape{1, config_.heads, int(prefix_length), config_.head_dim};
    uint64_t bytes = 0;
    for (size_t i = 0; i < snapshot.keys.size(); ++i) {
        for (const auto *value : {&snapshot.keys[i], &snapshot.values[i]}) {
            if (value->shape() != shape || value->dtype() != snapshot.dtype ||
                !value->is_available() || value->has_primitive() ||
                !value->inputs().empty() || !value->siblings().empty() ||
                !value->flags().row_contiguous || value->data_size() != value->size() ||
                value->nbytes() > std::numeric_limits<uint64_t>::max() - bytes) return false;
            bytes += value->nbytes();
        }
    }
    if (bytes != snapshot.bytes) return false;
    // Validate every value before changing the current request. Geometry must
    // run before installing the bank because a shape change resets prefix_.
    geometry(text.shape(1), height, width, reference_geometry);
    reset();
    prefix_.reserve(snapshot.keys.size());
    for (size_t i = 0; i < snapshot.keys.size(); ++i)
        prefix_.push_back({snapshot.keys[i], snapshot.values[i]});
    cached_text_ = text;
    for (const auto &reference : references) cached_references_.push_back(reference.latents);
    return true;
}

Tensor Transformer::project_dit(const Tensor &input, const Weights &weights, const std::string &name) const {
    if (!cider_cache_) return linear(input, weights, name);
    require(!weights.has_runtime_loras(), "DiT W8A8 requires base weights");
    auto pack = [&]() {
        const auto &weight = weights.at(name + ".weight");
        auto bank = cider_cache_->pack(weight, "dit/" + name);
        return bank;
    };
    std::vector<Tensor> temporary;
    const std::vector<Tensor> *packed = nullptr;
    if (!name.starts_with("transformer_blocks.")) {
        auto found = cider_dit_small_cache_.find(name);
        if (found == cider_dit_small_cache_.end()) {
            require(cider_dit_small_cache_.size() < 8,
                    "Cider non-block cache exceeds eight request-local projections");
            found = cider_dit_small_cache_.emplace(name, pack()).first;
        }
        packed = &found->second;
    } else {
        temporary = pack();
        packed = &temporary;
    }
    auto output = cider_project(input, *packed, 0);
    return weights.has(name + ".bias") ? output + weights.at(name + ".bias") : output;
}

Tensor Transformer::embedding(float timestep, mx::Dtype dtype) const {
    // Reference constructs these constants in NumPy double then casts to MLX
    // float32. Small frequency errors can cross a BF16 rounding boundary.
    static const Tensor frequencies = [] {
        std::vector<float> values(128);
        for (int i = 0; i < 128; ++i)
            values[i] = float(std::exp(-std::log(10000.0) * double(i) / 128.0));
        return Tensor(values.data(), {128}, mx::float32);
    }();
    auto times = Tensor(std::vector<float>{timestep, 0.f}.data(), {2, 1}, mx::float32);
    auto angles = (times * 1000.f) * frequencies;
    auto input = mx::astype(mx::concatenate({mx::cos(angles), mx::sin(angles)}, -1), dtype);
    return project_dit(silu(project_dit(input, weights_, "time_text_embed.timestep_embedder.linear_1")),
                  weights_, "time_text_embed.timestep_embedder.linear_2");
}

const std::vector<std::string> &Transformer::timestep_condition_weight_names() {
    static const std::vector<std::string> names{
        "time_text_embed.timestep_embedder.linear_1.weight",
        "time_text_embed.timestep_embedder.linear_2.weight",
        "modulation.1.weight", "norm_out.linear.weight"};
    return names;
}

namespace {
bool timestep_leaf(const Tensor &value) {
    return value.is_available() && !value.has_primitive() && value.inputs().empty() && value.siblings().empty();
}
uint64_t timestep_backing_bytes(const Tensor &value) {
    return mx::allocator::allocator().size(value.data_shared_ptr()->buffer);
}
}

std::vector<Transformer::PreparedTimestepCondition> Transformer::prepare_timestep_conditions(
        const std::vector<float> &sigmas,mx::Dtype dtype,const std::string &source_sha256) {
    require(!timestep_condition_owner_,"Qwen timestep conditions require a fresh unprepared Transformer");
    require(dtype==mx::bfloat16 && !weights_.has_runtime_loras() && !cider_cache_,
        "Qwen timestep conditions require original BF16 time projections without LoRA or Cider packs");
    require(source_sha256.size()==64 && source_sha256.find_first_not_of("0123456789abcdef")==std::string::npos,
        "Qwen timestep conditions require a verified lowercase source SHA256");
    require(sigmas.size()==8,"Qwen timestep conditions require all eight authored sigmas");
    for(size_t step=0;step<sigmas.size();++step)
        require(std::bit_cast<uint32_t>(sigmas[step])==std::bit_cast<uint32_t>(turbo_sigma_nodes[step]),
            "Qwen timestep conditions require exact authored F32 sigma bits");
    const int h=config_.hidden();
    const std::array<mx::Shape,4> shapes{mx::Shape{h,256},mx::Shape{h,h},mx::Shape{4*h,h},mx::Shape{h,h}};
    std::array<uintptr_t,4> ids{};
    const auto &names=timestep_condition_weight_names();
    std::unordered_set<const void *> source_buffers;
    for(size_t i=0;i<names.size();++i) {
        const auto &weight=weights_.at(names[i]);
        require(weight.dtype()==mx::bfloat16 && weight.shape()==shapes[i] && timestep_leaf(weight),
            "Qwen timestep conditions require evaluated original M2 BF16 source geometry");
        require(!weights_.has(names[i].substr(0,names[i].size()-7)+".bias"),
            "Qwen timestep conditions require bias-free original time projections");
        ids[i]=weight.id();source_buffers.insert(weight.data_shared_ptr()->buffer.ptr());
    }
    auto owner=std::make_shared<const uint8_t>(0);
    std::unordered_set<const void *> output_buffers;
    std::vector<PreparedTimestepCondition> result;result.reserve(sigmas.size());
    for(const float sigma:sigmas) {
        // Keep every original M=2 expression and its BF16 boundaries. In
        // particular, do not reuse one silu node between the two projections.
        auto temb=embedding(sigma,dtype);
        auto modulation=project_dit(silu(temb),weights_,"modulation.1");
        auto raw_output_scale=project_dit(silu(temb),weights_,"norm_out.linear");
        mx::eval(modulation,raw_output_scale);mx::synchronize();
        require(modulation.dtype()==dtype && modulation.shape()==mx::Shape{2,4*h} &&
            raw_output_scale.dtype()==dtype && raw_output_scale.shape()==mx::Shape{2,h} &&
            timestep_leaf(modulation) && timestep_leaf(raw_output_scale),
            "Qwen timestep preparation retained an unfinished graph or changed full M2 output geometry");
        uint64_t capacity=0;
        for(const auto *value:{&modulation,&raw_output_scale}) {
            const void *buffer=value->data_shared_ptr()->buffer.ptr();
            require(!source_buffers.contains(buffer) && output_buffers.insert(buffer).second,
                "Qwen timestep preparation must own independent compact output backing");
            const auto bytes=timestep_backing_bytes(*value);
            require(bytes>=value->nbytes() && bytes<=((value->nbytes()+16383)/16384)*16384,
                "Qwen timestep output backing exceeds its compact aligned bound");
            capacity+=bytes;
        }
        result.push_back(PreparedTimestepCondition(owner,source_sha256,std::bit_cast<uint32_t>(sigma),dtype,
            std::move(modulation),std::move(raw_output_scale),capacity));
    }
    // Publication is atomic: failed/unfinished preparation leaves no usable
    // identity and the caller must not release any original source owner.
    timestep_condition_source_=source_sha256;
    timestep_condition_weight_ids_=ids;
    timestep_condition_owner_=std::move(owner);
    return result;
}

void Transformer::validate_timestep_condition(const PreparedTimestepCondition &condition,float sigma,mx::Dtype dtype) const {
    const auto owner=condition.owner_.lock();
    require(owner && timestep_condition_owner_ && owner==timestep_condition_owner_,
        "Qwen timestep condition owner mismatch");
    require(condition.source_sha256_==timestep_condition_source_ && condition.source_sha256_.size()==64,
        "Qwen timestep condition source identity mismatch");
    require(condition.sigma_bits_==std::bit_cast<uint32_t>(sigma),"Qwen timestep condition sigma bits mismatch");
    require(dtype==mx::bfloat16 && condition.dtype_==dtype && !weights_.has_runtime_loras() && !cider_cache_,
        "Qwen timestep condition dtype or arithmetic route mismatch");
    const int h=config_.hidden();
    require(condition.modulation_.dtype()==dtype && condition.modulation_.shape()==mx::Shape{2,4*h} &&
        condition.raw_output_scale_.dtype()==dtype && condition.raw_output_scale_.shape()==mx::Shape{2,h} &&
        timestep_leaf(condition.modulation_) && timestep_leaf(condition.raw_output_scale_),
        "Qwen timestep condition full M2 leaf geometry mismatch");
    const auto &names=timestep_condition_weight_names();size_t present=0;
    for(size_t i=0;i<names.size();++i) {
        require(!weights_.has(names[i].substr(0,names[i].size()-7)+".bias"),
            "Qwen timestep condition source binding changed");
        if(weights_.has(names[i])) {
            ++present;
            require(weights_.at(names[i]).id()==timestep_condition_weight_ids_[i],
                "Qwen timestep condition source binding changed");
        }
    }
    require(present==0 || present==names.size(),"Qwen timestep condition source retirement is incomplete");
}

void Transformer::geometry(int text_length, int height, int width, const std::vector<ReferenceGeometry> &references) {
    if (cosine_ && text_length == text_length_ && height == height_ && width == width_ && references == reference_geometry_) return;
    auto sequence = make_sequence_geometry(text_length, height, width, references);
    reset();
    prefill_blocks_.clear();
    decode_blocks_.clear();
    capture_blocks_.clear();
    reuse_blocks_.clear();
    reuse_last16_blocks_.clear();
    half_reuse_blocks_.clear();
    text_length_ = text_length;
    height_ = height;
    width_ = width;
    reference_geometry_ = references;
    sequence_ = std::move(sequence);
    int tokens = int(sequence_.positions.size());
    std::vector<float> cos_values, sin_values;
    cos_values.reserve(size_t(tokens) * config_.head_dim / 2);
    sin_values.reserve(cos_values.capacity());
    for (int token = 0; token < tokens; ++token) {
        const auto &position = sequence_.positions[token];
        for (int axis = 0; axis < 3; ++axis) {
            int dim = config_.rope_axes[axis];
            for (int i = 0; i < dim; i += 2) {
                float omega = 1.f / std::pow(10000.f, float(i) / dim);
                float angle = float(position[axis]) * omega;
                cos_values.push_back(std::cos(angle));
                sin_values.push_back(std::sin(angle));
            }
        }
    }
    cosine_ = Tensor(cos_values.data(), {tokens, config_.head_dim / 2}, mx::float32);
    sine_ = Tensor(sin_values.data(), {tokens, config_.head_dim / 2}, mx::float32);
}

Tensor Transformer::forward(const Tensor &latents, const Tensor &text, float timestep,
                            int height, int width, bool cache_prefix,
                            std::unordered_map<std::string, Tensor> *trace,
                            const std::vector<ReferenceLatents> &references,
                            const PreparedTimestepCondition *prepared_timestep) try {
    require(height > 0 && width > 0 && latents.ndim() == 3 && latents.shape(0) == 1 &&
            latents.shape(1) == height * width && latents.shape(2) == config_.channels,
            "Qwen21 latent shape must be [1,H*W,channels]");
    require(text.ndim() == 3 && text.shape(0) == 1 && text.shape(1) > 0 &&
            text.shape(2) == config_.context_dim && text.dtype() == latents.dtype(),
            "Qwen21 text shape/dtype mismatch");
    require(std::isfinite(timestep) && timestep >= 0.f && timestep <= 1.f,
            "Qwen21 timestep must be a normalized sigma in [0,1]");
    if(prepared_timestep) {
        require(!trace,"Qwen prepared timestep conditions do not support tracing");
        validate_timestep_condition(*prepared_timestep,timestep,latents.dtype());
    }
    std::vector<ReferenceGeometry> reference_geometry;
    bool same_references = references.size() == cached_references_.size();
    for (size_t i = 0; i < references.size(); ++i) {
        const auto &r = references[i];
        require(r.latents.ndim() == 3 && r.latents.shape(0) == 1 && r.latents.dtype() == latents.dtype() &&
                r.latents.shape(2) == config_.channels && r.latents.shape(1) == int64_t(r.geometry.height) * r.geometry.width,
                "Qwen21 reference latent shape/dtype mismatch");
        reference_geometry.push_back(r.geometry);
        if (i >= cached_references_.size() || r.latents.id() != cached_references_[i].id()) same_references = false;
    }
    geometry(text.shape(1), height, width, reference_geometry);
    // MLX arrays are immutable values: identity binds the cache without a GPU
    // synchronization/hash of a many-megabyte conditioning tensor each step.
    if (!cache_prefix || !cached_text_ || cached_text_->id() != text.id() || !same_references) reset();
    bool reuse = cache_prefix && cached_layers() == size_t(config_.layers);
    last_ffn_captured_blocks_=last_ffn_reused_blocks_=0;
    const bool split_mlp = reuse ? bool(decode_mlp_) : bool(prefill_mlp_);
    require(!staged_attention_bits_ ||
                (cache_prefix && release_layer_ && !trace && !fused_qkv_ &&
                 !layer_weights_ && !retire_weights_ && !project_qkv_ && !stage_qkv_ &&
                 !plan_qkv_ && !plan_mlp_ && !prefill_mlp_ &&
                 !diagnostic_block_observer_ && !weights_.has_runtime_loras() &&
                 ffn_cache_mode_ == FFNCacheMode::Off),
            "Qwen21 attention cache requires layer-released base hybrid decode without dynamic weights, QKV or step-FFN reuse");
    if(lora_swiglu_enabled_)require(!trace&&!split_mlp&&!project_qkv_&&!fused_qkv_&&!corrected_qkv_&&!metal_qk_rope_&&!metal_qk_norm_rope_&&
        !reference_local_attention_&&!prefill_last_target_only_&&!db_cache_enabled_&&!diagnostic_block_observer_&&!profile_gpu_blocks_&&!profile_gpu_ops_&&!profile_prefill_segments_&&
        ffn_cache_mode_==FFNCacheMode::Off&&!layer_weights_&&!release_layer_&&!plan_mlp_&&!stage_mlp_&&!observe_mlp_&&!plan_qkv_&&!stage_qkv_&&!observe_qkv_&&
        !decode_mlp_&&!prefill_mlp_,"typed LoRA SwiGLU requires complete ordinary GPU blocks without profiling, callbacks or temporal reuse");
    if(corrected_qkv_enabled())require(!trace&&!split_mlp&&!project_qkv_&&!fused_qkv_&&!metal_qk_rope_&&!metal_qk_norm_rope_ &&
        !reference_local_attention_&&!prefill_last_target_only_&&!db_cache_enabled_&&ffn_cache_mode_==FFNCacheMode::Off,
        "corrected QKV requires ordinary full blocks and unchanged prefill");
    if (diagnostic_block_observer_)
        require(!trace && !split_mlp && !fused_qkv_ && !corrected_qkv_enabled() && !project_qkv_ &&
                    !metal_qk_rope_ && !metal_qk_norm_rope_ && !reference_local_attention_ &&
                    !prefill_last_target_only_ && !profile_gpu_blocks_ && !profile_gpu_ops_ &&
                    !profile_prefill_segments_ && !db_cache_enabled_ &&
                    ffn_cache_mode_ == FFNCacheMode::Off,
                "Qwen block observer requires the ordinary full GPU block recipe");
    require(bool(stage_qkv_) == bool(project_qkv_),
            "Qwen21 QKV stage and projection callbacks must be paired");
    require(!plan_qkv_ || (project_qkv_ && observe_qkv_),
            "Qwen21 planned QKV needs paired projection and completed-block observer");
    if(joint_runtime_qkv_mlp_)require(!trace&&!weights_.has_runtime_loras()&&!fused_qkv_&&!corrected_qkv_enabled()&&
        !lora_swiglu_enabled_&&!metal_qk_rope_&&!metal_qk_norm_rope_&&!reference_local_attention_&&
        !prefill_last_target_only_&&(!db_cache_enabled_||joint_runtime_conservative_cache_)&&ffn_cache_mode_==FFNCacheMode::Off&&!layer_weights_&&!release_layer_,
        "explicit joint runtime QKV/MLP requires ordinary base arithmetic without other graph/cache routes");
    require(bool(runtime_cache_skip_)==joint_runtime_conservative_cache_,"runtime cache skip callback requires paired explicit joint consent");
    if(joint_runtime_conservative_cache_)require(joint_runtime_qkv_mlp_ && runtime_cache_skip_ && db_cache_enabled_ &&
        config_.layers==32 && config_.hidden()==4096 && height==32 && width==32 && db_total_steps_==40 &&
        db_front_blocks_==8 && db_warmup_steps_==8 && db_max_consecutive_==1 && db_threshold_==0.15f,
        "joint runtime cache requires explicit base512 conservative40/F8W8 and a paired skip callback");
    require(!project_qkv_ || ((!split_mlp || joint_runtime_qkv_mlp_) && !fused_qkv_),
            "Qwen21 QKV tier needs its own GPU FFN and cannot combine with another QKV tier");
    require(!plan_mlp_ || bool(observe_mlp_), "Qwen21 planned MLP requires a completed-block observer");
    const bool half_reuse_ffn = reuse && ffn_cache_mode_ == FFNCacheMode::ReuseEvenAndCapture;
    const bool capture_ffn = reuse && (ffn_cache_mode_ == FFNCacheMode::Capture || half_reuse_ffn);
    const bool reuse_last16_ffn = reuse && ffn_cache_mode_ == FFNCacheMode::ReuseLast16;
    const bool reuse_ffn = reuse && (ffn_cache_mode_ == FFNCacheMode::Reuse ||
                                      reuse_last16_ffn || half_reuse_ffn);
    require(!db_cache_enabled_ || (config_.layers > db_front_blocks_ + db_back_blocks &&
                (db_front_blocks_ == 1 || db_front_blocks_ == 8) &&
                (db_warmup_steps_ == 4 || db_warmup_steps_ == 8) &&
                db_threshold_ > 0.f && db_threshold_ <= 0.5f &&
                db_max_consecutive_ >= 1 && db_max_consecutive_ <= 8 &&
                db_total_steps_ >= 20 && db_step_ >= 0 && db_step_ < db_total_steps_),
            "Qwen21 DBCache geometry, threshold, step or consecutive skip bound is invalid");
    if (db_cache_enabled_) {
        // A traced, repeated or discontinuous forward cannot prove that the
        // saved middle residual belongs to the immediately preceding step.
        // Step zero starts a new request even when the prefix KV stays warm.
        if (trace || db_step_ == 0 ||
            (db_last_step_ >= 0 && db_step_ != db_last_step_ + 1))
            clear_db_residuals();
        if (db_step_ == 0) db_cached_steps_ = 0;
    }
    const bool db_decode = db_cache_enabled_ && reuse && !trace && db_step_ >= 1;
    require(!db_decode || ffn_cache_mode_ == FFNCacheMode::Off,
            "Qwen21 DBCache cannot combine with step-FFN reuse");
    require(!(capture_ffn || reuse_ffn) || !trace,
            "Qwen21 FFN step cache is incompatible with tracing");
    if (reuse_ffn) require(cached_ffn_.size() == size_t(config_.layers),
                           "Qwen21 GPU FFN cache is missing a complete preceding decode step");
    std::vector<Tensor> previous_ffn;
    if (half_reuse_ffn) previous_ffn = std::move(cached_ffn_);
    if (capture_ffn) cached_ffn_.clear();
    require(!split_mlp || !trace, "Qwen21 MLP split trace is not supported");
    // Flag0 keeps the original producer positions: modulation at step start,
    // norm_out.linear only after all blocks. Only prepared values bypass them.
    std::optional<Tensor> temb;
    if(!prepared_timestep)temb.emplace(embedding(timestep,latents.dtype()));
    auto modulation = prepared_timestep ? prepared_timestep->modulation_ : project_dit(silu(*temb), weights_, "modulation.1");
    if (trace) { trace->emplace("temb", slice_axis(*temb, 0, 0, 1)); trace->emplace("modulation", slice_axis(modulation, 0, 0, 1)); }
    auto mod_target = mx::split(mx::reshape(slice_axis(modulation, 0, 0, 1), {1, 1, 4 * config_.hidden()}), 4, -1);
    auto mods = mod_target;
    Tensor hidden = project_dit(latents, weights_, "img_in");
    const Tensor db_input = hidden;
    int prefix_length = sequence_.prefix_length;
    if (!reuse) {
        auto f = mx::astype(text, mx::float32);
        auto scale = mx::astype(weights_.at("txt_in.text_norm.weight"), mx::float32) + 1.f;
        auto normalized = mx::astype(f * mx::rsqrt(mx::mean(f * f, -1, true) + config_.epsilon) * scale, text.dtype());
        auto context = project_dit(gelu(project_dit(normalized, weights_, "txt_in.in_layer")), weights_, "txt_in.out_layer");
        std::vector<Tensor> parts;
        for (const auto &segment : sequence_.segments) {
            if (segment.causal)
                parts.push_back(slice_axis(context, 1, segment.text_start, segment.text_start + segment.end - segment.start));
            else if (segment.image_index < int(references.size()))
                parts.push_back(project_dit(references[segment.image_index].latents, weights_, "img_in"));
            else parts.push_back(hidden);
        }
        hidden = mx::concatenate(parts, 1);
        auto mod_prefix = mx::split(mx::reshape(slice_axis(modulation, 0, 1, 2), {1, 1, 4 * config_.hidden()}), 4, -1);
        for (int i = 0; i < 4; ++i)
            mods[i] = mx::concatenate({mx::broadcast_to(mod_prefix[i], {1, prefix_length, config_.hidden()}),
                                      mx::broadcast_to(mod_target[i], {1, height * width, config_.hidden()})}, 1);
    }
    auto cosine = reuse ? slice_axis(*cosine_, 0, prefix_length, cosine_->shape(0)) : *cosine_;
    auto sine = reuse ? slice_axis(*sine_, 0, prefix_length, sine_->shape(0)) : *sine_;
    if (trace) {
        trace->emplace("input", hidden);
        trace->emplace("cosine", cosine);
        trace->emplace("sine", sine);
        for (int i = 0; i < 4; ++i) trace->emplace("mod" + std::to_string(i), mods[i]);
    }
    std::vector<KV> new_prefix;
    if (trace || release_layer_) { prefill_blocks_.clear(); decode_blocks_.clear(); capture_blocks_.clear();
                 reuse_blocks_.clear(); reuse_last16_blocks_.clear(); half_reuse_blocks_.clear(); }
    // Decode modulation is identical across blocks. Materialize its gate once
    // per forward, and fuse the split-path residual's elementwise operations.
    // The full-GPU block retains its existing compiled arithmetic.
    std::optional<Tensor> split_gate;
    if (split_mlp) split_gate = mx::tanh(mods[3]);
    static auto split_residual = mx::compile([](const std::vector<Tensor> &a) {
        return std::vector<Tensor>{a[0] + a[1] * a[2]};
    });
    // No later layer needs the final block's text and reference outputs.
    // Prefix keys and values are still saved for every decode step.
    // A final one-row FFN tile takes the MLX matrix-vector path. Keep that
    // prefill intact, including the reference rows of the last block.
    const bool fast_edit = streamed_blocks_ == StreamedBlocks::SingleEdit1024 &&
        !(streamed_loras_ && !reuse && prefix_length % 512 == 1);
    const bool target_only_prefill = !trace && (prefill_last_target_only_ || fast_edit);
    std::optional<Tensor> db_middle_input;
    bool db_skip = false;
    for (int i = 0; i < config_.layers; ++i) {
        if (db_decode && i == db_front_blocks_) {
            // Match cache-dit's relative L1 change of the front-block
            // residual. Only a completed earlier decode step can supply the
            // middle-block residual; never reuse first-step prefix outputs.
            auto front_residual = mx::astype(hidden - db_input, mx::float32);
            if (db_prev_front_residual_ && db_middle_residual_ &&
                db_step_ >= db_warmup_steps_ && db_step_ < db_total_steps_ - 1 &&
                db_consecutive_steps_ < db_max_consecutive_) {
                auto numerator = mx::sum(mx::abs(front_residual - *db_prev_front_residual_));
                auto denominator = mx::sum(mx::abs(*db_prev_front_residual_)) + 1e-6f;
                const float change = (numerator / denominator).item<float>();
                db_skip = std::isfinite(change) && change < db_threshold_;
            }
            db_prev_front_residual_ = mx::copy(front_residual);
            mx::eval(*db_prev_front_residual_);
            require(db_prev_front_residual_->is_available() &&
                        !db_prev_front_residual_->has_primitive() &&
                        db_prev_front_residual_->inputs().empty() &&
                        db_prev_front_residual_->siblings().empty(),
                    "Qwen21 DBCache front residual retained an unfinished graph");
            if (db_skip) {
                hidden = hidden + *db_middle_residual_;
                mx::eval(hidden);
                ++db_cached_steps_;
                ++db_consecutive_steps_;
                if(runtime_cache_skip_)runtime_cache_skip_();
                i = config_.layers - db_back_blocks - 1;
                continue;
            }
            db_middle_input = hidden;
            db_consecutive_steps_ = 0;
        }
        const bool target_only_block = target_only_prefill && !reuse && i == config_.layers - 1;
        // On the final decode step the immediately preceding hybrid FFN
        // output can be reused without touching Core ML's shared backing.
        // The capture path below owns an independent copy per layer.
        const bool reuse_ffn_block = reuse_ffn && (!half_reuse_ffn || i % 2 == 0) &&
            (!reuse_last16_ffn || i >= config_.layers / 2);
        const bool split_candidate = split_mlp &&
            (reuse ? i >= decode_first_block_ : i >= prefill_first_block_) && !reuse_ffn_block;
        const int ffn_rows = target_only_block ? height * width : hidden.shape(1);
        const auto plan = split_candidate ? (plan_mlp_ ? plan_mlp_(i, ffn_rows) : MLPPlan::Split)
                                          : MLPPlan::Gpu;
        const bool split_this = plan == MLPPlan::Split || plan == MLPPlan::SplitUntimed;
        const bool quantized_attention = reuse && staged_attention_bits_ != 0;
        if (quantized_attention) {
            require(split_this && decode_first_block_ == 0,
                    "Qwen21 attention cache requires split FFN coverage for every decode layer");
            auto &saved = staged_attention_.at(i);
            if (!saved) {
                const auto started = Clock::now();
                const auto stem = "transformer_blocks." + std::to_string(i) + ".attn.";
                for (const char *name : {"to_q", "to_k", "to_v", "to_out.0"})
                    require(!weights_.has(stem + name + ".bias"),
                            "Qwen21 staged attention requires bias-free projections");
                saved.emplace(quantize_staged_attention({weights_.at(stem + "to_q.weight"),
                    weights_.at(stem + "to_k.weight"), weights_.at(stem + "to_v.weight"),
                    weights_.at(stem + "to_out.0.weight")}, staged_attention_bits_, staged_attention_cider_,
                    "attention/block" + std::to_string(i), cider_cache_.get()));
                staged_attention_pack_seconds_ +=
                    std::chrono::duration<double>(Clock::now() - started).count();
            }
            require(saved->bits == staged_attention_bits_ && saved->cider_w8a8 == staged_attention_cider_,
                    "Qwen21 staged attention cache recipe changed");
        }
        const int qkv_rows = hidden.shape(1);
        const auto qkv_plan = project_qkv_ && !trace && plan_qkv_ ?
            plan_qkv_(i, qkv_rows) : QKVPlan::Hybrid;
        const bool external_qkv = bool(project_qkv_) && !trace &&
            (qkv_plan == QKVPlan::Hybrid || qkv_plan == QKVPlan::HybridTimed);
        const bool measured_qkv = bool(project_qkv_) && !trace &&
            (qkv_plan == QKVPlan::HybridTimed || qkv_plan == QKVPlan::GpuProbe);
        const bool measured_block = plan_mlp_ && (plan == MLPPlan::Split || plan == MLPPlan::GpuProbe);
        std::vector<std::string> dynamic_keys;
        std::vector<Tensor> dynamic_sources;
        bool dynamic_convrot_w8a8 = false;
        if(layer_weights_) {
            bool streamed_convrot_split=false;
#if TURBOCIDER_ENABLE_PRIVATE_ANE
            const char* opt_in=std::getenv("TURBOCIDER_QWEN21_CONVROT_STREAM_ANE");
            streamed_convrot_split=!streamed_loras_ && split_this && plan==MLPPlan::SplitUntimed && reuse && plan_mlp_ &&
                retire_weights_ && !stage_mlp_ && !prefill_mlp_ &&
                ((references.empty() && height==32 && width==32) ||
                 (streamed_blocks_==StreamedBlocks::SingleEdit1024 && references.size()==1 && height==64 && width==64)) &&
                opt_in && std::string_view(opt_in)=="1";
#endif
            require((!split_this || streamed_convrot_split) && !external_qkv && !fused_qkv_ && !trace &&
                !capture_ffn && !reuse_ffn_block && !db_cache_enabled_,"Qwen streamed blocks require complete GPU arithmetic or the explicit untimed ConvRot FFN split");
            const auto &source=layer_weights_(i);const auto p="transformer_blocks."+std::to_string(i)+".";
            dynamic_convrot_w8a8 = source.convrot_w8a8();
            require(!streamed_convrot_split || dynamic_convrot_w8a8,"Qwen streamed ConvRot FFN split requires W8A8 source weights");
            for(const auto &key:source.sorted_keys())if(key.starts_with(p)) {
                dynamic_keys.push_back(key);dynamic_sources.push_back(source.at(key));
            }
            require(!dynamic_keys.empty(),"Qwen streamed layer has no dynamic original weights");
        }
        auto &functions = half_reuse_ffn ? half_reuse_blocks_ : reuse_last16_ffn ? reuse_last16_blocks_ :
                               reuse_ffn ? reuse_blocks_ : capture_ffn ? capture_blocks_
                               : reuse ? decode_blocks_ : prefill_blocks_;
        if (functions.size() <= size_t(i)) functions.resize(size_t(i) + 1);
        auto &function = functions[i][(split_this ? 1 : 0) + (external_qkv ? 2 : 0)];
        if (!function) {
            if (graph_counters_enabled_) block_graph_builds_.fetch_add(1, std::memory_order_relaxed);
            const bool profile_ops = profile_gpu_ops_ && !split_this && i == 0;
            const bool profile_segments = profile_prefill_segments_ && !reuse && !split_this && i == 0;
            // Bound the 24,576-column FP32 gate/up projection on long sequences.
            // Only the token-local MLP can be split without changing attention.
            const bool chunk_ffn = streamed_blocks_ != StreamedBlocks::Compiled && dynamic_convrot_w8a8 && hidden.shape(1) > 2304 &&
                !capture_ffn && !reuse_ffn_block && !trace && (!split_this || streamed_blocks_ == StreamedBlocks::SingleEdit1024);
            const bool single_edit = chunk_ffn && fast_edit;
            auto block = [this, i, reuse, prefix_length, split_this, external_qkv, capture_ffn, chunk_ffn, single_edit,
                          quantized_attention, attention_bits = staged_attention_bits_,
                          attention_cider = staged_attention_cider_,
                          target_only_block,
                          reuse_ffn_block,
                          profile_ops, profile_segments,
                          metal_rope = metal_qk_rope_, fused_norm_rope = metal_qk_norm_rope_,
                          local_references = reference_local_attention_,
                          dynamic_keys, dynamic_convrot_w8a8,
                          tracing = trace != nullptr](const std::vector<Tensor> &args) {
                if (graph_counters_enabled_) block_graph_traces_.fetch_add(1, std::memory_order_relaxed);
                Weights dynamic;
                if (!dynamic_keys.empty()) {
                    dynamic.bind_arrays(dynamic_keys, args, args.size() - dynamic_keys.size());
                    dynamic.set_convrot_w8a8(dynamic_convrot_w8a8);
                    if (streamed_loras_)
                        dynamic.copy_runtime_loras_from(*streamed_loras_, "transformer_blocks." + std::to_string(i) + ".", single_edit);
                }
                const Weights &weights=dynamic_keys.empty() ? weights_ : dynamic;
                // The last prefill block exports only target queries. Without
                // a fused QKV/RoPE kernel, avoid projecting and rotating Q for
                // the discarded text/reference rows; K/V still cover every
                // row for target attention and the next-step prefix cache.
                const bool short_q = target_only_block && !fused_qkv_ && !external_qkv && !single_edit &&
                                     !fused_norm_rope && !metal_rope;
                auto mark_start = Clock::now();
                if (profile_ops) {
                    mx::eval(args);
                    mark_start = Clock::now();
                }
                auto mark = [&](const char *phase, std::initializer_list<Tensor> values) {
                    if (!profile_ops) return;
                    mx::eval(std::vector<Tensor>(values));
                    std::cerr << "{\"qwen21_gpu_op\":\"" << phase << "\",\"block\":" << i
                              << ",\"phase\":\"" << (reuse ? "decode" : "prefill")
                              << "\",\"seconds\":" << std::chrono::duration<double>(Clock::now() - mark_start).count()
                              << "}" << std::endl;
                    mark_start = Clock::now();
                };
                auto hidden = args[0];
                std::vector<Tensor> mods(args.begin() + 1, args.begin() + 5);
                const auto &cosine = args[5], &sine = args[6];
                std::string p = "transformer_blocks." + std::to_string(i);
                auto input = layer_norm(hidden, config_.epsilon) * (Tensor(1.f, hidden.dtype()) + mods[0]);
                auto attention_input = input;
                mark("attention_input_norm", {input});
                Tensor q(0.f), k(0.f), v(0.f);
                if (quantized_attention) {
                    q = staged_attention_project(input, args, 9, attention_bits, attention_cider);
                    k = staged_attention_project(input, args, 12, attention_bits, attention_cider);
                    v = heads(staged_attention_project(input, args, 15, attention_bits, attention_cider),
                              config_.heads, config_.head_dim);
                } else if (external_qkv) {
                    q = args[args.size() - 3];
                    k = args[args.size() - 2];
                    v = heads(args.back(), config_.heads, config_.head_dim);
                } else if (fused_qkv_) {
                    auto all = metal::project_prepare_qkv(input, fused_qkv_->at(i),
                        weights.at(p + ".attn.norm_q.weight"),
                        weights.at(p + ".attn.norm_k.weight"),
                        cosine, sine, 32);
                    q = all[0]; k = all[1]; v = all[2];
                } else if(reuse && corrected_qkv_enabled()) {
                    std::array<Tensor,3> low{Tensor(0.f),Tensor(0.f),Tensor(0.f)},up{Tensor(0.f),Tensor(0.f),Tensor(0.f)};
                    std::array<Tensor,3> bases{Tensor(0.f),Tensor(0.f),Tensor(0.f)};
                    std::array<float,3> scales{1.f,1.f,1.f};const auto snapshot=weights.runtime_lora_snapshot();
                    for(int projection=0;projection<3;++projection){
                        const std::string name=p+".attn.to_"+std::string(projection==0?"q":projection==1?"k":"v");
                        const auto b=std::find_if(snapshot.bindings.begin(),snapshot.bindings.end(),[&](const auto &x){return x.prefix==name;});
                        require(b!=snapshot.bindings.end()&&b->ordered_terms.size()==1,"complete single QKV adapter term required");
                        const auto &t=b->ordered_terms[0];require(t.output_start==0&&t.output_end==config_.hidden()&&t.down.shape(0)==128,
                            "corrected QKV requires the complete original r128 projection");
                        auto rank=weights.lora_input_ranks(input,name,0,config_.hidden());require(rank.size()==1,"one online A rank required");
                        low[projection]=rank[0];up[projection]=t.up;scales[projection]=t.scale;
                        if(corrected_qkv_direct_)bases[projection]=weights.at(name+".weight");
                    }
                    auto all=corrected_qkv_direct_?metal::prepare_corrected_qkv_direct(input,bases,low,up,scales,
                        weights.at(p+".attn.norm_q.weight"),weights.at(p+".attn.norm_k.weight"),cosine,sine,32):
                        metal::prepare_corrected_qkv(input,corrected_qkv_->at(i),low,up,scales,
                        weights.at(p+".attn.norm_q.weight"),weights.at(p+".attn.norm_k.weight"),cosine,sine,32);
                    q=all[0];k=all[1];v=all[2];
                } else if (single_edit) {
                    // H256 and activation quantization have identical inputs for
                    // all three projections. The prefix never aliases the shared
                    // allocation: the Metal pass writes independent head buffers.
                    auto raw = weights.project_many(input,
                        {p + ".attn.to_q", p + ".attn.to_k", p + ".attn.to_v"}, true);
                    auto prepared = metal::prepare_streamed_qkv(raw[0], raw[1], raw[2],
                        weights.at(p + ".attn.norm_q.weight"), weights.at(p + ".attn.norm_k.weight"),
                        cosine, sine, reuse ? &args[7] : nullptr, reuse ? &args[8] : nullptr);
                    q = prepared[0]; k = prepared[1]; v = prepared[2];
                } else if(reuse && !cider_cache_ && weights.convrot_w8a8() && convrot_shared_a8_enabled()) {
                    // Decode outputs are consumed within this block. Preserve
                    // independent prefill V storage: its prefix enters the KV
                    // cache and must not pin a full shared Q/K/V allocation.
                    const auto all=weights.project_many(input,
                        {p+".attn.to_q",p+".attn.to_k",p+".attn.to_v"});
                    q=all[0];k=all[1];v=heads(all[2],config_.heads,config_.head_dim);
                } else {
                    q = project_dit(short_q ? slice_axis(input, 1, prefix_length, input.shape(1)) : input,
                               weights, p + ".attn.to_q");
                    k = project_dit(input, weights, p + ".attn.to_k");
                    v = heads(project_dit(input, weights, p + ".attn.to_v"), config_.heads, config_.head_dim);
                }
                const bool sync_attention = chunk_ffn && !single_edit;
                if (sync_attention) mx::eval(q, k, v);
                mark("qkv_projection", {q, k, v});
                const bool prepared_qk = single_edit || fused_qkv_ || (reuse && corrected_qkv_enabled());
                if (prepared_qk) {
                    // Q/K normalization and RoPE are part of the projection.
                } else if (fused_norm_rope) {
                    auto pair = metal::prepare_qk(q, k,
                        weights.at(p + ".attn.norm_q.weight"), weights.at(p + ".attn.norm_k.weight"),
                        cosine, sine, config_.epsilon);
                    q = pair[0]; k = pair[1];
                } else {
                    q = mx::fast::rms_norm(heads(q, config_.heads, config_.head_dim),
                                           weights.at(p + ".attn.norm_q.weight"), config_.epsilon);
                    k = mx::fast::rms_norm(heads(k, config_.heads, config_.head_dim),
                                           weights.at(p + ".attn.norm_k.weight"), config_.epsilon);
                }
                if (!prepared_qk && !fused_norm_rope && metal_rope) {
                    auto pair = rope_pairs_pair(q, k, cosine, sine);
                    q = pair[0]; k = pair[1];
                } else if (!prepared_qk && !fused_norm_rope) {
                    q = rotate(q,
                        short_q ? slice_axis(cosine, 0, prefix_length, cosine.shape(0)) : cosine,
                        short_q ? slice_axis(sine, 0, prefix_length, sine.shape(0)) : sine);
                    k = rotate(k, cosine, sine);
                }
                if (sync_attention) mx::eval(q, k);
                mark("qk_norm_rope", {q, k});
                Tensor output = hidden;
                auto pk = k, pv = v;
                if (reuse) {
                    if (!single_edit) {
                        k = mx::concatenate({args[7], k}, 2);
                        v = mx::concatenate({args[8], v}, 2);
                    }
                    output = attend(q, k, v);
                } else if (target_only_block) {
                    // This is the last block: no later layer consumes its
                    // reference/text *outputs*. Cache their K/V as usual, but
                    // evaluate attention and FFN only for target queries.
                    pk = slice_axis(k, 2, 0, prefix_length);
                    pv = slice_axis(v, 2, 0, prefix_length);
                    output = attend(short_q ? q : slice_axis(q, 2, prefix_length, q.shape(2)), k, v);
                } else {
                    pk = slice_axis(k, 2, 0, prefix_length);
                    pv = slice_axis(v, 2, 0, prefix_length);
                    std::vector<Tensor> segments;
                    if (profile_segments) mx::eval(q, k, v);
                    for (const auto &segment : sequence_.segments) {
                        auto segment_start = profile_segments ? Clock::now() : Clock::time_point{};
                        auto keys = slice_axis(k, 2, 0, segment.end);
                        auto values = slice_axis(v, 2, 0, segment.end);
                        if (local_references && !segment.causal && segment.image_index > 0 &&
                            (local_references == 1 ||
                             (local_references == 2 &&
                              segment.image_index + 1 == int(reference_geometry_.size())) ||
                             (local_references == 3 && i >= config_.layers / 2)) &&
                            segment.image_index < int(reference_geometry_.size())) {
                            // Keep all earlier text and this reference's own
                            // image tokens, but avoid scanning earlier images
                            // again for each later reference. Target queries
                            // below still attend to the complete prefix.
                            std::vector<Tensor> key_parts, value_parts;
                            for (const auto &prior : sequence_.segments) {
                                if (prior.start >= segment.start) break;
                                if (!prior.causal) continue;
                                key_parts.push_back(slice_axis(k, 2, prior.start, prior.end));
                                value_parts.push_back(slice_axis(v, 2, prior.start, prior.end));
                            }
                            key_parts.push_back(slice_axis(k, 2, segment.start, segment.end));
                            value_parts.push_back(slice_axis(v, 2, segment.start, segment.end));
                            keys = mx::concatenate(key_parts, 2);
                            values = mx::concatenate(value_parts, 2);
                        }
                        auto attended = attend(slice_axis(q, 2, segment.start, segment.end),
                            keys, values, false, {}, false, segment.causal ? "causal" : "");
                        if (profile_segments) {
                            mx::eval(attended);
                            std::cerr << "{\"qwen21_prefill_attention_segment\":" << segments.size()
                                      << ",\"kind\":\"" << (segment.causal ? "text" :
                                         segment.image_index == int(reference_geometry_.size()) ? "target" : "reference")
                                      << "\",\"query_rows\":" << segment.end - segment.start
                                      << ",\"key_rows\":" << keys.shape(2)
                                      << ",\"seconds\":" << std::chrono::duration<double>(Clock::now() - segment_start).count()
                                      << "}" << std::endl;
                        }
                        segments.push_back(std::move(attended));
                    }
                    output = mx::concatenate(segments, 1);
                }
                if (chunk_ffn) {
                    if (sync_attention) mx::eval(output);
                    if (!reuse) {
                        pk = mx::contiguous(pk);
                        pv = mx::contiguous(pv);
                        mx::eval(pk, pv);
                    } else {
                        pk = pv = Tensor(0.f);
                    }
                    q = k = v = attention_input = Tensor(0.f);
                }
                mark("attention", {output});
                if (target_only_block) {
                    hidden = slice_axis(hidden, 1, prefix_length, hidden.shape(1));
                    for (int gate = 1; gate < 4; ++gate)
                        mods[gate] = slice_axis(mods[gate], 1, prefix_length, mods[gate].shape(1));
                }
                auto projected = quantized_attention
                    ? staged_attention_project(output, args, 18, attention_bits, attention_cider)
                    : project_dit(output, weights, p + ".attn.to_out.0");
                mark("attention_output_projection", {projected});
                hidden = single_edit ? split_residual({hidden, mx::tanh(mods[1]), projected})[0]
                                     : hidden + mx::tanh(mods[1]) * projected;
                auto after_attention = hidden;
                input = layer_norm(hidden, config_.epsilon) * (Tensor(1.f, hidden.dtype()) + mods[2]);
                if (chunk_ffn) {
                    if (sync_attention) mx::eval(hidden, input);
                    output = projected = Tensor(0.f);
                }
                mark("attention_residual_ffn_input", {input});
                if (split_this) return reuse ? std::vector<Tensor>{hidden, input} :
                    std::vector<Tensor>{hidden, input, pk, pv};
                Tensor ff = input, feed = input;
                if (reuse_ffn_block) {
                    feed = args[9];
                } else if (chunk_ffn) {
                    std::vector<Tensor> parts;
                    // Two batches cover the target. The layer retirement fence
                    // below still waits for all readers of the streamed weights.
                    const int chunk = single_edit ? 2048 : 512;
                    for (int start = 0; start < input.shape(1); start += chunk) {
                        const auto rows = slice_axis(input, 1, start, std::min(start + chunk, input.shape(1)));
                        auto gate = project_dit(rows, weights, p + ".img_mlp.gate_up");
                        const int half = gate.shape(-1) / 2;
                        auto left = slice_axis(gate, -1, 0, half);
                        auto right = slice_axis(gate, -1, half, gate.shape(-1));
                        static auto swiglu = mx::compile([](const std::vector<Tensor> &a) {
                            return std::vector<Tensor>{a[0] * mx::sigmoid(a[0]) * a[1]};
                        }, true);
                        auto product = single_edit ? swiglu({left, right})[0] : silu(left) * right;
                        auto down = project_dit(product, weights, p + ".img_mlp.out");
                        if (single_edit) mx::async_eval(down);
                        else mx::eval(down);
                        parts.push_back(std::move(down));
                    }
                    feed = mx::concatenate(parts, 1);
                } else {
                    if (reuse && lora_swiglu_enabled_) {
                        const auto name=p+".img_mlp.gate_up";const auto &terms=lora_swiglu_terms_.at(i);
                        auto base=mx::matmul(input,mx::transpose(weights.at(name+".weight")));
                        auto ranks=weights.lora_input_ranks(input,name,0,config_.hidden());require(ranks.size()==2,"two online F32 gate/up ranks required");
                        ff=metal::prepare_lora_swiglu(base,ranks[terms.index[0]],terms.up[0],ranks[terms.index[1]],terms.up[1],terms.scale[0],terms.scale[1],16,128);
                    } else if (weights.has(p + ".img_mlp.gate_up.weight")) {
                        auto gate_up = project_dit(input, weights, p + ".img_mlp.gate_up");
                        const int half = gate_up.shape(-1) / 2;
                        ff = silu(slice_axis(gate_up, -1, 0, half)) *
                             slice_axis(gate_up, -1, half, gate_up.shape(-1));
                    } else {
                        ff = silu(project_dit(input, weights, p + ".img_mlp.gate_layer")) * project_dit(input, weights, p + ".img_mlp.proj");
                    }
                    feed = project_dit(ff, weights, p + ".img_mlp.out");
                }
                mark("ffn_gate_up", {ff});
                hidden = single_edit ? split_residual({hidden, mx::tanh(mods[3]), feed})[0]
                                     : hidden + mx::tanh(mods[3]) * feed;
                mark("ffn_down_residual", {hidden});
                if (tracing) return std::vector<Tensor>{hidden, pk, pv, attention_input, q, k, v, output, projected, after_attention, input, ff};
                if (capture_ffn) return std::vector<Tensor>{hidden, feed};
                return reuse ? std::vector<Tensor>{hidden} : std::vector<Tensor>{hidden, pk, pv};
            };
            // Packing evaluates weights and cannot run while MLX traces. A decode
            // with cached attention plus external FFN contains no project_dit calls,
            // so preserve its original compiled block and fusion behavior.
            const bool cider_packs_in_block = bool(cider_cache_) &&
                !(quantized_attention && split_this);
            auto compiled = chunk_ffn || profile_ops || profile_segments || cider_packs_in_block ? BlockFunction(block) : mx::compile(block);
            function = std::move(compiled);
        }
        std::vector<Tensor> args{hidden, mods[0], mods[1], mods[2], mods[3], cosine, sine};
        if (reuse) {
            if (prefix_stream_) {
                auto [key, value] = prefix_stream_->load(i);
                args.push_back(std::move(key));
                args.push_back(std::move(value));
            } else {
                args.push_back(prefix_[i].key);
                args.push_back(prefix_[i].value);
            }
        }
        if (reuse_ffn_block) {
            args.push_back(half_reuse_ffn ? previous_ffn[i] : cached_ffn_[i]);
            ++last_ffn_reused_blocks_;
        }
        if (quantized_attention) {
            // Exactly seven block inputs and two prefix K/V arrays precede
            // this bank. The cache gate excludes every other dynamic ABI.
            require(args.size() == 9, "Qwen21 staged attention block argument layout changed");
            const auto &packed = staged_attention_.at(i)->arrays;
            args.insert(args.end(), packed.begin(), packed.end());
        }
        // Probe complete blocks from the same materialized upstream inputs,
        // including staging, QKV join, attention and GPU FFN. The GPU probe
        // uses the ordinary fused/lazy block rather than an external QKV ABI.
        if (measured_qkv) mx::eval(args);
        auto qkv_start = measured_qkv ? Clock::now() : Clock::time_point{};
        if (external_qkv) {
            const int rows = qkv_rows;
            stage_qkv_(i, rows); // may overlap the GPU attention-input norm
            auto normed = layer_norm(hidden, config_.epsilon) *
                          (Tensor(1.f, hidden.dtype()) + mods[0]);
            auto projected = project_qkv_(i, normed);
            require(projected.shape() == mx::Shape{1, rows, 3 * config_.hidden()} &&
                        projected.dtype() == hidden.dtype(),
                    "Qwen21 external QKV projection shape/dtype mismatch");
            auto three = mx::split(projected, 3, -1);
            args.insert(args.end(), three.begin(), three.end());
        }
        args.insert(args.end(),dynamic_sources.begin(),dynamic_sources.end());
        // Diagnostic only: force each pure-GPU block boundary so the elapsed
        // time can be attributed to that block. This destroys normal lazy
        // scheduling and must never be used as a production speed benchmark.
        const bool profile_block = profile_gpu_blocks_ && !split_mlp;
        if (profile_block) mx::eval(args);
        auto block_start = profile_block ? Clock::now() : Clock::time_point{};
        // Exclude ALL prior work (also request modulation/input preparation)
        // from BOTH measured routes. Ordinary full GPU blocks remain lazy.
        if (measured_block) mx::eval(args);
        auto measured_start = measured_block ? Clock::now() : Clock::time_point{};
        if (split_this && stage_mlp_) stage_mlp_(i, ffn_rows);
        // A diagnostic replay must retain the actual allocation, not merely
        // the MTLBuffer. Pinning Data before invoking the compiled block stops
        // MLX donation from overwriting its upstream input/modulation/cache.
        // The ordinary path creates no owners, evals, or function copies.
        const bool observe_block = diagnostic_block_observer_ && i == 0;
        std::vector<std::shared_ptr<void>> diagnostic_owners;
        if (observe_block) {
            mx::eval(args);
            diagnostic_owners.reserve(args.size());
            for (const auto &argument : args) {
                require(argument.is_available() && bool(argument.data_shared_ptr()),
                        "diagnostic block input did not complete");
                diagnostic_owners.push_back(argument.data_shared_ptr());
            }
        }
        auto outputs = function(args);
        if(reuse && corrected_qkv_enabled())++corrected_qkv_decode_blocks_;
        if(reuse && lora_swiglu_enabled_)++lora_swiglu_decode_blocks_;
        if (observe_block) {
            mx::eval(outputs);
            diagnostic_block_observer_({i, reuse, prefix_length, weights_, sequence_.segments,
                                        args, outputs, function});
        }
        if (profile_block) {
            mx::eval(outputs);
            std::cerr << "{\"qwen21_gpu_block\":" << i
                      << ",\"phase\":\"" << (reuse ? "decode" : "prefill")
                      << "\",\"seconds\":" << std::chrono::duration<double>(Clock::now() - block_start).count()
                      << "}" << std::endl;
        }
        hidden = outputs[0];
        if (capture_ffn && !split_this) cached_ffn_.push_back(outputs[1]);
        if (split_this) {
            Tensor feed = outputs[1];
            if (!reuse && capture_tile_tails_ && cache_prefix &&
                outputs[1].shape(1) > height * width) {
                const int tail_rows = prefix_length % (height * width);
                if (tail_rows) {
                    if (prefill_tile_tails_.empty()) prefill_tile_tails_.resize(config_.layers);
                    auto tail = mx::copy(slice_axis(outputs[1], 1,
                        prefix_length - tail_rows, prefix_length));
                    mx::eval(tail); // own only the unfinished prefix tile, not all prefill rows
                    prefill_tile_tails_[i] = std::move(tail);
                }
            }
            feed = reuse ? decode_mlp_(i, feed) : prefill_mlp_(i, feed);
            if (capture_ffn) {
                // HybridMLP returns a lazy view of its reusable Core ML
                // output buffer. Own and finish this feed *before* the next
                // layer can overwrite the buffer; a plain Tensor assignment
                // would silently poison the final-step FFN cache.
                auto owned = mx::copy(feed);
                mx::eval(owned);
                cached_ffn_.push_back(owned);
            }
            const auto gate = target_only_block
                ? slice_axis(*split_gate, 1, prefix_length, split_gate->shape(1)) : *split_gate;
            hidden = split_residual({hidden, gate, feed})[0];
            // Frozen callbacks can borrow reusable Core ML backing and must
            // finish the residual here. Runtime's untimed callback instead
            // returns owned/evaluated output, so its residual can stay lazy.
            if (plan != MLPPlan::SplitUntimed) mx::eval(hidden);
        }
        if (measured_block) {
            if (!split_this) mx::eval(outputs);
            observe_mlp_(i, ffn_rows, std::chrono::duration<double>(Clock::now() - measured_start).count());
        }
        if (measured_qkv) {
            mx::eval(outputs);
            observe_qkv_(i, qkv_rows, std::chrono::duration<double>(Clock::now() - qkv_start).count());
        }
        if (trace) {
            trace->emplace("block" + std::to_string(i), hidden);
            // Offline calibration uses the *actual* post-attention, modulated
            // FFN input; approximating it from the block output misses the
            // per-step adaptive norm and creates invalid A8 statistics.
            trace->emplace("mlp_input" + std::to_string(i), outputs[10]);
        }
        if (trace && i == 0) {
            const char *names[] = {"attention_input", "q", "k", "v", "attention", "projected", "after_attention", "mlp_input", "ff"};
            for (int j = 0; j < 9; ++j) trace->emplace(names[j], outputs[3 + j]);
        }
        if (!reuse && cache_prefix) {
            auto kv = split_this ? KV{outputs[2], outputs[3]} : KV{outputs[1], outputs[2]};
            if (prefix_stream_) {
                auto key = owned_prefix_copy(kv.key), value = owned_prefix_copy(kv.value);
                mx::eval(key, value);
                prefix_stream_->append(key, value);
            } else new_prefix.push_back(std::move(kv));
        }
        if (release_layer_) {
            // Own only prefix rows, not a view retaining all target K/V.
            // Synchronize every result before releasing compiled constants.
            mx::eval(outputs);
            if (!reuse && cache_prefix) {
                auto &kv = new_prefix.back();
                kv.key = mx::copy(kv.key); kv.value = mx::copy(kv.value);
                mx::eval(kv.key, kv.value);
            }
            functions[i] = {};
            release_layer_("transformer_blocks." + std::to_string(i) + ".");
        }
        if(retire_weights_) {
            mx::eval(outputs);mx::eval(hidden);
            if(!reuse && cache_prefix && !prefix_stream_ && compact_stream_prefix()) {
                // Prefix slices otherwise retain every target token in the
                // full prefill K/V backing for all remaining denoise steps.
                // Complete exact owned copies before the slot is retired.
                auto& kv=new_prefix.back();
                auto key=owned_prefix_copy(kv.key),value=owned_prefix_copy(kv.value);
                mx::eval(key,value);
                kv={std::move(key),std::move(value)};
            }
            retire_weights_(i);
        }
        if (db_decode && i == config_.layers - db_back_blocks - 1) {
            require(db_middle_input.has_value(), "Qwen21 DBCache middle-block input is missing");
            db_middle_residual_ = mx::copy(hidden - *db_middle_input);
            // HybridMLP's Core ML output backing is reused at the next
            // prediction. The subtraction creates a separate value; MLX copy
            // alone would alias its input. Finish that residual before any
            // later prediction can overwrite external output backing.
            mx::eval(*db_middle_residual_);
            require(db_middle_residual_->is_available() &&
                        !db_middle_residual_->has_primitive() &&
                        db_middle_residual_->inputs().empty() &&
                        db_middle_residual_->siblings().empty(),
                    "Qwen21 DBCache middle residual retained an unfinished graph");
        }
    }
    if (!reuse && !target_only_prefill)
        hidden = slice_axis(hidden, 1, prefix_length, hidden.shape(1));
    auto out_scale = mx::reshape(slice_axis(prepared_timestep ? prepared_timestep->raw_output_scale_ :
        project_dit(silu(*temb), weights_, "norm_out.linear"), 0, 0, 1), {1, 1, config_.hidden()});
    auto result = project_dit(layer_norm(hidden, config_.epsilon) * (Tensor(1.f, hidden.dtype()) + out_scale), weights_, "proj_out");
    if (cache_prefix && !reuse) {
        prefix_ = std::move(new_prefix);
        cached_text_ = text;
        for (const auto &r : references) cached_references_.push_back(r.latents);
    }
    if (capture_ffn) {
        mx::eval(cached_ffn_);
        last_ffn_captured_blocks_=int(cached_ffn_.size());
    }
    if (trace) { prefill_blocks_.clear(); decode_blocks_.clear(); capture_blocks_.clear();
                 reuse_blocks_.clear(); reuse_last16_blocks_.clear(); half_reuse_blocks_.clear(); }
    if (db_cache_enabled_ && !trace) db_last_step_ = db_step_;
    return result;
} catch (...) {
    // A callback or trace failure may occur after front residual publication.
    // Never let a retry consume that partially executed step's caches.
    clear_step_cache();
    if (staged_attention_bits_) {
        reset();
        prefill_blocks_.clear(); decode_blocks_.clear(); capture_blocks_.clear();
        reuse_blocks_.clear(); reuse_last16_blocks_.clear(); half_reuse_blocks_.clear();
    }
    throw;
}
} // namespace tc::qwen21
