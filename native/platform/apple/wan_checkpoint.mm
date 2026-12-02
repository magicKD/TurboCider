#import <Foundation/Foundation.h>

#include "../../models/wan/checkpoint.hpp"
#include "streaming_metadata.hpp"

#include <algorithm>
#include <limits>
#include <set>

namespace tc::wan {
namespace {
using Arrays = std::unordered_map<std::string, Tensor>;
using Matrices = std::unordered_map<std::string, components::AffineMatrix>;
namespace metadata = streaming::metadata;

NSDictionary *object(id value, const std::string &name) {
    require([value isKindOfClass:NSDictionary.class], "Wan checkpoint expects object: " + name);
    return (NSDictionary *)value;
}

void integer(NSDictionary *config, NSString *key, int expected) {
    id value = config[key];
    require([value isKindOfClass:NSNumber.class] &&
                CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID() &&
                [value doubleValue] == expected,
            "unsupported Wan checkpoint config: " + std::string(key.UTF8String));
}
std::vector<std::string> quantized_keys(NSDictionary *manifest, const DiTConfig &geometry) {
    integer(manifest, @"format_version", 1);
    integer(manifest, @"num_blocks", geometry.layers);
    NSDictionary *config = object(manifest[@"config"], "config");
    require([config[@"_class_name"] isEqual:@"WanTransformer3DModel"], "not a Wan DiT checkpoint");
    integer(config, @"num_layers", geometry.layers);
    integer(config, @"num_attention_heads", geometry.heads);
    integer(config, @"attention_head_dim", geometry.head_dim);
    integer(config, @"ffn_dim", geometry.ffn_dim);
    integer(config, @"freq_dim", geometry.frequency_dim);
    integer(config, @"text_dim", geometry.text_dim);
    integer(config, @"in_channels", geometry.channels);
    integer(config, @"out_channels", geometry.channels);
    require([config[@"patch_size"] isEqual:@[@1, @2, @2]] &&
                [config[@"qk_norm"] isEqual:@"rms_norm_across_heads"] &&
                [config[@"cross_attn_norm"] isEqual:@YES] &&
                [config[@"eps"] isKindOfClass:NSNumber.class] &&
                [config[@"eps"] doubleValue] == 1e-6,
            "unsupported Wan patch, normalization or epsilon");
    for (NSString *key in @[@"image_dim", @"added_kv_proj_dim"])
        require(config[key] == nil || config[key] == NSNull.null,
                "Wan image conditioning is not supported by this checkpoint loader");
    NSDictionary *spec = object(manifest[@"quantization"], "quantization");
    require([spec[@"mode"] isEqual:@"affine"], "Wan checkpoint requires affine quantization");
    integer(spec, @"bits", 8);
    integer(spec, @"group_size", 64);
    NSDictionary *quantized = object(manifest[@"quantized_keys"], "quantized_keys");
    require(quantized.count > 0, "Wan checkpoint quantized key declaration is empty");
    std::vector<std::string> result;
    for (NSString *key in quantized) {
        std::string name(key.UTF8String);
        require(name.ends_with(".weight"), "Wan quantized key must name a weight");
        NSDictionary *record = object(quantized[key], name);
        require([record[@"dequantized_dtype"] isEqual:@"fp16"] &&
                    [record[@"has_biases"] isEqual:@YES],
                "Wan INT8 checkpoint requires fp16 affine weights with offsets");
        result.push_back(std::move(name));
    }
    return result;
}

// Non-block tensors (patch, conditioning, output) share the final index.
int group_index(const std::string &name, int layers) {
    if (!name.starts_with("blocks.")) return layers;
    const auto end = name.find('.', 7);
    const auto index = name.substr(7, end == std::string::npos ? end : end - 7);
    require(end != std::string::npos && !index.empty() && index.size() <= 2 &&
                index.find_first_not_of("0123456789") == std::string::npos,
            "invalid Wan block key: " + name);
    const int block = std::stoi(index);
    require(block < layers && index == std::to_string(block),
            "Wan block index out of range: " + name);
    return block;
}

Matrices affine_matrices(const Arrays &arrays, const std::vector<std::string> &keys,
                         std::atomic<bool> &cancelled) {
    Matrices matrices;
    std::set<std::string> consumed;
    for (const auto &name : keys) {
        checkpoint(cancelled);
        auto packed = arrays.find(name), scales = arrays.find(name + ".scales"),
             offsets = arrays.find(name + ".biases");
        require(packed != arrays.end() && scales != arrays.end() && offsets != arrays.end(),
                "missing declared Wan quantized tensor: " + name);
        require(scales->second.dtype() == mx::float16, "Wan affine scales must be fp16");
        matrices.emplace(name, components::AffineMatrix(packed->second, scales->second,
                                                        offsets->second, 64, 8));
        consumed.insert(name);
        consumed.insert(name + ".scales");
        consumed.insert(name + ".biases");
    }
    for (const auto &[name, value] : arrays) {
        if (!consumed.count(name)) {
            require(!name.ends_with(".scales") && !name.ends_with(".biases") &&
                        value.dtype() == mx::float16,
                    "undeclared or unsupported Wan tensor: " + name);
        }
    }
    return matrices;
}
} // namespace

struct Checkpoint::Stream {
    struct Field {
        std::string name;
        mx::Shape shape;
        mx::Dtype dtype;
        uint64_t offset, bytes;
    };
    struct Group {
        std::vector<Field> fields;
        std::vector<std::string> affine_keys;
        size_t bytes = 0;
    };

    std::shared_ptr<const streaming::SourceLease> lease;
    streaming::OwnedSourceFd weights;
    std::vector<Group> groups;
    std::optional<int> active_block;
    StreamingStats stats;

    std::pair<Arrays, Matrices> read_group(int index, std::atomic<bool> &cancelled) {
        const auto &group = groups.at(index);
        lease->revalidate_open_files();
        Arrays arrays;
        for (const auto &field : group.fields) {
            checkpoint(cancelled);
            Tensor value(mx::allocator::malloc(field.bytes), field.shape, field.dtype);
            metadata::pread_exact(weights.get(), value.data<char>(), field.bytes, field.offset,
                                  "Wan streamed tensor is truncated", require);
            arrays.emplace(field.name, std::move(value));
        }
        auto matrices = affine_matrices(arrays, group.affine_keys, cancelled);
        lease->revalidate_open_files();
        checkpoint(cancelled);
        stats.bytes_read += group.bytes;
        return {std::move(arrays), std::move(matrices)};
    }
};

Checkpoint::Checkpoint() = default;
Checkpoint::~Checkpoint() = default;

void Checkpoint::load(const std::filesystem::path &root, const Event &event,
                      std::atomic<bool> &cancelled) {
    require(root.is_absolute() && std::filesystem::is_directory(root),
            "Wan checkpoint root must be an existing absolute directory");
    require(arrays_.empty() && !stream_, "Wan checkpoint already loaded");
    checkpoint(cancelled);
    auto manifest_path = root / "mlx_dit.json";
    auto weights_path = root / "mlx_dit.safetensors";
    require(std::filesystem::is_regular_file(manifest_path) &&
                std::filesystem::is_regular_file(weights_path), "Wan checkpoint files missing");
    NSData *data = [NSData dataWithContentsOfFile:@(manifest_path.c_str())];
    require(data != nil, "cannot read Wan checkpoint manifest");
    const auto keys = quantized_keys(metadata::json_dictionary(data, "invalid Wan manifest", require),
                                     config_);
    event("wan_load_dit", 0, 1);
    auto arrays = mx::load_safetensors(weights_path.string()).first;
    auto matrices = affine_matrices(arrays, keys, cancelled);
    std::set<int> blocks;
    for (const auto &[name, _] : arrays) {
        const int block = group_index(name, config_.layers);
        if (block != config_.layers) blocks.insert(block);
    }
    require(blocks.size() == size_t(config_.layers), "Wan checkpoint has missing blocks");
    checkpoint(cancelled);
    arrays_ = std::move(arrays);
    quantized_ = std::move(matrices);
    event("wan_load_dit", 1, 1);
}

void Checkpoint::index_stream(std::shared_ptr<const streaming::SourceLease> lease,
                              uint64_t budget_bytes, const Event &event,
                              std::atomic<bool> &cancelled) {
    require(arrays_.empty() && !stream_, "Wan checkpoint already loaded");
    require(bool(lease), "Wan block streaming requires a checkpoint source lease");
    checkpoint(cancelled);
    event("wan_index_dit", 0, 1);
    lease->revalidate_after_drain();
    auto stream = std::make_unique<Stream>();
    stream->lease = std::move(lease);
    stream->weights = stream->lease->duplicate_fd("mlx_dit.safetensors");
    const auto config_fd = stream->lease->duplicate_fd("mlx_dit.json");
    const auto config_bytes = stream->lease->file("mlx_dit.json").bytes;
    const auto file_bytes = stream->lease->file("mlx_dit.safetensors").bytes;
    constexpr uint64_t max_metadata = 16ull << 20;
    require(config_bytes && config_bytes <= max_metadata, "invalid Wan manifest size");
    const auto manifest = metadata::read_json_dictionary(config_fd.get(), config_bytes, 0,
        "Wan streamed manifest is truncated", "invalid Wan manifest", require);
    stream->groups.resize(config_.layers + 1);
    for (const auto &key : quantized_keys(manifest, config_))
        stream->groups[group_index(key, config_.layers)].affine_keys.push_back(key);
    const auto header = metadata::read_safetensors_header(stream->weights.get(), file_bytes,
        max_metadata, "Wan streamed header is truncated", "invalid Wan safetensors header", require);
    const uint64_t payload_bytes = file_bytes - header.payload_offset;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (NSString *key in header.root) {
        checkpoint(cancelled);
        if ([key isEqual:@"__metadata__"]) continue;
        std::string name(key.UTF8String);
        const auto tensor = object(header.root[key], name);
        id raw_dtype = tensor[@"dtype"];
        require([raw_dtype isEqual:@"F16"] || [raw_dtype isEqual:@"U32"],
                "unsupported Wan streamed tensor dtype: " + name);
        const auto dtype = [raw_dtype isEqual:@"F16"] ? mx::float16 : mx::uint32;
        id raw_shape = tensor[@"shape"];
        id offsets = tensor[@"data_offsets"];
        require([raw_shape isKindOfClass:NSArray.class] && [raw_shape count] <= 5 &&
                    [offsets isKindOfClass:NSArray.class] && [offsets count] == 2,
                "invalid Wan streamed tensor shape or offsets: " + name);
        mx::Shape shape;
        uint64_t bytes = dtype.size();
        for (id axis in (NSArray *)raw_shape) {
            const auto dim = metadata::json_unsigned_integer(axis, "Wan tensor dimension", require);
            require(dim > 0 && dim <= std::numeric_limits<int>::max() && dim <= payload_bytes / bytes,
                    "invalid Wan streamed tensor dimension: " + name);
            bytes *= dim;
            shape.push_back(static_cast<int>(dim));
        }
        const auto begin = metadata::json_unsigned_integer(offsets[0], "Wan tensor start", require);
        const auto end = metadata::json_unsigned_integer(offsets[1], "Wan tensor end", require);
        require(begin <= end && end <= payload_bytes && end - begin == bytes,
                "invalid Wan streamed tensor byte range: " + name);
        ranges.emplace_back(begin, end);
        auto &group = stream->groups[group_index(name, config_.layers)];
        group.fields.push_back({std::move(name), std::move(shape), dtype,
                                header.payload_offset + begin, bytes});
        group.bytes += bytes;
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t covered = 0;
    for (const auto &[begin, end] : ranges) {
        require(begin == covered, "Wan streamed safetensors ranges overlap or have a gap");
        covered = end;
    }
    require(covered == payload_bytes, "Wan streamed safetensors payload is not indexed");
    for (auto &group : stream->groups) {
        require(!group.fields.empty(), "Wan streamed checkpoint is missing a tensor group");
        std::sort(group.fields.begin(), group.fields.end(), [](const auto &a, const auto &b) {
            return a.offset < b.offset;
        });
    }
    const auto max_block = std::max_element(stream->groups.begin(), stream->groups.end() - 1,
        [](const auto &a, const auto &b) { return a.bytes < b.bytes; });
    const auto required = stream->groups.back().bytes + max_block->bytes;
    require(!budget_bytes || budget_bytes >= required,
            "Wan streamed DiT memory_budget_bytes must cover fixed tensors and one block (minimum " +
                std::to_string(required) + " bytes); activations and other stages need additional memory");
    stream->lease->revalidate_after_drain();
    checkpoint(cancelled);
    stream_ = std::move(stream);
    event("wan_index_dit", 1, 1);
}

void Checkpoint::load_streamed_fixed(const Event &event, std::atomic<bool> &cancelled) {
    require(stream_ && arrays_.empty(), "Wan streamed fixed tensors are already loaded or not indexed");
    event("wan_load_dit", 0, 1);
    auto [arrays, matrices] = stream_->read_group(config_.layers, cancelled);
    arrays_ = std::move(arrays);
    quantized_ = std::move(matrices);
    event("wan_load_dit", 1, 1);
}

void Checkpoint::begin_block(int block, std::atomic<bool> &cancelled) {
    if (!stream_) return;
    require(block >= 0 && block < config_.layers && !arrays_.empty() && !stream_->active_block,
            "Wan streamed checkpoint requires exactly one active block");
    auto [arrays, matrices] = stream_->read_group(block, cancelled);
    arrays_.merge(arrays);
    quantized_.merge(matrices);
    stream_->active_block = block;
    ++stream_->stats.blocks_loaded;
    stream_->stats.peak_block_bytes = std::max(stream_->stats.peak_block_bytes,
                                                stream_->groups[block].bytes);
}

void Checkpoint::end_block() {
    if (!stream_ || !stream_->active_block) return;
    const auto &group = stream_->groups[*stream_->active_block];
    for (const auto &key : group.affine_keys) quantized_.erase(key);
    for (const auto &field : group.fields) arrays_.erase(field.name);
    stream_->active_block.reset();
}

void Checkpoint::validate_stream_source() const {
    if (stream_) stream_->lease->revalidate_after_drain();
}

StreamingStats Checkpoint::streaming_stats() const { return stream_ ? stream_->stats : StreamingStats{}; }

const Tensor &Checkpoint::at(const std::string &name) const {
    auto found = arrays_.find(name);
    require(found != arrays_.end(), "missing Wan weight: " + name);
    return found->second;
}

bool Checkpoint::has(const std::string &name) const { return arrays_.count(name) != 0; }

Tensor Checkpoint::linear(const Tensor &x, const std::string &prefix) const {
    auto found = quantized_.find(prefix + ".weight");
    Tensor y = x;
    if (found != quantized_.end()) {
        y = found->second.project(x);
    } else {
        const auto &weight = at(prefix + ".weight");
        require(weight.ndim() == 2 && x.ndim() > 0 && weight.shape(1) == x.shape(-1),
                "invalid Wan dense projection: " + prefix);
        y = mx::matmul(x, mx::transpose(weight));
    }
    if (has(prefix + ".bias")) {
        const auto &bias = at(prefix + ".bias");
        require(bias.ndim() == 1 && bias.shape(0) == y.shape(-1),
                "invalid Wan linear bias: " + prefix);
        y = y + bias;
    }
    return y;
}

const components::AffineMatrix &Checkpoint::affine(const std::string &key) const {
    auto found = quantized_.find(key);
    require(found != quantized_.end(), "Wan projection is not declared affine: " + key);
    return found->second;
}

size_t Checkpoint::bytes() const {
    size_t result = 0;
    for (const auto &[_, value] : arrays_) result += value.nbytes();
    return result;
}

void Checkpoint::clear() { quantized_.clear(); arrays_.clear(); stream_.reset(); }

} // namespace tc::wan
