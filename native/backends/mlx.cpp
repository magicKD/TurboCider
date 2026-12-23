#include "mlx.hpp"
#include "../third_party/cider/w8a8_primitive.h"
#include "convrot_rotation.hpp"
#include "affine_gpu_fp32.hpp"
#include "affine_gpu_mpp.hpp"
#include "affine_gpu_shared.hpp"
#include "dense_gpu_projection.hpp"
#include "dense_gpu_lora_b.hpp"
#include "convrot_lora_fused_b.hpp"
#include "../models/z_image/metal/affine_gate_up_q8.hpp"
#include "mlx_fd_reader.hpp"
#include "lora_metadata.hpp"
#include "gguf_read_snapshot.hpp"
#include "../core/gguf.hpp"
#include "../runtime/streaming/source_lease.hpp"
#include "../platform/apple/platform.hpp"
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>
namespace tc {
bool convrot_w8a8_available() { return cider::convrot_w8a8_available(); }
bool dense_gpu::convrot_lora_fused_b_enabled(bool streamed_edit) {
    static const auto gpu = [] {
        const auto *value = std::getenv("TURBOCIDER_QWEN21_CONVROT_LORA_FUSED_B");
        require(!value || std::string_view(value) == "0" || std::string_view(value) == "1",
            "ConvRot fused LoRA B requires 0 or 1");
        const auto *tf32 = std::getenv("MLX_ENABLE_TF32");
        const auto *architecture = std::getenv("MLX_METAL_GPU_ARCH");
        if ((value && std::string_view(value) == "0") || (tf32 && std::string_view(tf32) != "1") ||
            (architecture && *architecture) || !convrot_w8a8_available()) return std::string{};
        return device_info().gpu;
    }();
    return gpu == (streamed_edit ? "Apple M5" : "Apple M5 Pro");
}

Tensor dense_gpu::convrot_lora_rank32_a(const Tensor &x, const Tensor &down, bool ffn) {
    require(x.ndim() == 3 && x.shape(0) == 1 && x.shape(1) >= 2 &&
        (x.shape(2) == 4096 || (ffn && x.shape(2) == 12288)) && x.dtype() == mx::bfloat16 &&
        down.shape() == mx::Shape{32, x.shape(2)} && down.dtype() == mx::bfloat16,
        "ConvRot rank-32 A has unsupported operands");
    // The original 512-row FFN uses MLX split-K, even when increasing the
    // row count would select a different GEMM. Match those FP32 partitions
    // on the original BF16 inputs. Attention uses a single accumulation.
    const int m = x.shape(1), k = x.shape(2);
    const int parts = ffn ? (k == 4096 ? 2 : 3) : 1;
    constexpr int bm = 16, bn = 32, lanes = 32;
    static auto kernel = mx::fast::metal_kernel("tc_convrot_lora_rank32_a", {"x", "down"}, {"out"}, R"metal(
        using namespace mpp::tensor_ops;
        const uint row = threadgroup_position_in_grid.y * BM;
        const uint part = threadgroup_position_in_grid.x;
        auto a = tensor(const_cast<device bfloat *>(x) + part * BK,
            dextents<int, 2>{BK, M}, array<int, 2>{1, K});
        auto b = tensor(const_cast<device bfloat *>(down) + part * BK,
            dextents<int, 2>{BK, N}, array<int, 2>{1, K});
        auto aa = a.slice(0, row), bb = b.slice(0, 0);
        matmul2d<matmul2d_descriptor(BM, N, BK, false, true, false), execution_simdgroup> op;
        auto acc = op.template get_destination_cooperative_tensor<decltype(aa), decltype(bb), float>();
        op.run(aa, bb, acc);
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto index = acc.get_multidimensional_index(i);
            if (row + index[1] < M)
                out[((part * M + row + index[1]) * N) + index[0]] = acc[i];
        }
    )metal", "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n");
    auto ranks = kernel({x, down}, {{parts, m, bn}}, {mx::float32},
        {parts * lanes, (m + bm - 1) / bm, 1}, {lanes, 1, 1},
        {{"M", m}, {"N", bn}, {"K", k}, {"BK", k / parts}, {"BM", bm}}, {}, false, {})[0];
    if (parts == 1) return ranks;
    auto result = slice_axis(ranks, 0, 0, 1);
    for (int part = 1; part < parts; ++part)
        result = result + slice_axis(ranks, 0, part, part + 1);
    return result;
}

Tensor dense_gpu::convrot_lora_fused_b(const Tensor &ranks, const Tensor &up, float scale, const Tensor &base) {
    constexpr int tile_m = 16, tile_n = 32, rank = 32, lanes = 32;
    require(ranks.ndim() == 3 && ranks.shape(0) == 1 && ranks.shape(1) > 0 && ranks.shape(2) == rank &&
        ranks.dtype() == mx::float32 && up.ndim() == 2 && up.shape(0) > 0 && up.shape(1) == rank &&
        (up.dtype() == mx::float32 || up.dtype() == mx::bfloat16) && std::isfinite(scale) &&
        base.shape() == mx::Shape{1, ranks.shape(1), up.shape(0)} && base.dtype() == mx::bfloat16,
        "ConvRot fused LoRA B has unsupported operands");
    const int rows = ranks.shape(1), columns = up.shape(0);
    const int groups = rows > 1536 ? 1 : 4;
    static auto kernel = mx::fast::metal_kernel("tc_convrot_lora_rank32_b", {"ranks", "up", "base", "scale"}, {"out"}, R"metal(
        using namespace mpp::tensor_ops;
        const uint row = threadgroup_position_in_grid.y * BM;
        const uint col = (threadgroup_position_in_grid.x * GROUPS + simdgroup_index_in_threadgroup) * BN;
        if (col >= N) return;
        auto a = tensor(const_cast<device float *>(ranks), dextents<int, 2>{K, M}, array<int, 2>{1, K});
        auto b = tensor(const_cast<device float *>(up), dextents<int, 2>{K, N}, array<int, 2>{1, K});
        auto a0 = a.slice(0, row), b0 = b.slice(0, col);
        auto a1 = a.slice(16, row), b1 = b.slice(16, col);
        // MLX Steel NAX uses two relaxed K16 multiply-accumulate steps for rank 32.
        constexpr auto recipe = matmul2d_descriptor(BM, BN, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<recipe, execution_simdgroup> op;
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        op.run(a0, b0, acc);
        op.run(a1, b1, acc);
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto index = acc.get_multidimensional_index(i);
            if (row + index[1] >= M || col + index[0] >= N) continue;
            const auto offset = (row + index[1]) * N + col + index[0];
            // Keep the original FP32 rounding between scale and base addition.
            volatile float delta = acc[i] * scale;
            out[offset] = bfloat(float(base[offset]) + delta);
        }
    )metal", "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n");
    return kernel({ranks, mx::astype(up, mx::float32), base, Tensor(scale, mx::float32)}, {base.shape()}, {base.dtype()},
        {((columns + groups * tile_n - 1) / (groups * tile_n)) * groups * lanes, (rows + tile_m - 1) / tile_m, 1},
        {groups * lanes, 1, 1}, {{"M", rows}, {"N", columns}, {"K", rank}, {"GROUPS", groups}, {"BM", tile_m}, {"BN", tile_n}},
        {}, false, {})[0];
}

ConvrotW8A8Stats convrot_w8a8_stats() {
    const auto value=cider::convrot_w8a8_stats();
    return {value.projections,value.activation_rows};
}
ConvrotW8A8QuantStats convrot_w8a8_quant_stats() {
    const auto value=cider::convrot_w8a8_quant_stats();
    return {value.dispatches,value.activation_rows};
}
bool convrot_shared_a8_enabled() {
    const auto *value=std::getenv("TURBOCIDER_QWEN21_CONVROT_SHARED_A8");
    require(!value || std::string_view(value)=="0" || std::string_view(value)=="1",
        "ConvRot shared A8 control requires 0 or 1");
    return value && std::string_view(value)=="1";
}
void Weights::set_convrot_w8a8(bool enabled) {
    require(!enabled || convrot_w8a8_available(),
        "ConvRot W8A8 requires M5 Metal TensorOps and macOS 26.4 or later");
    if(enabled)for(const auto& [key,value]:values_)if(key.ends_with(".comfy_quant")) {
        const auto stem=key.substr(0,key.size()-std::strlen(".comfy_quant"));
        require(at(stem+".weight").dtype()==mx::int8 && has(stem+".weight_scale") &&
            at(stem+".weight_scale").dtype()==mx::float32,
            "ConvRot W8A8 requires original signed I8/F32 row-scale sources; reload before changing packed recipe");
    }
    convrot_w8a8_=enabled;
}
namespace {
// MLX 0.32.0 (our pinned runtime) selects fused attention internally. Newer
// runtimes additionally let the caller force it. Keep both public signatures
// usable without dropping the explicit preference when it is available.
template <typename Attention>
Tensor compatible_sdpa(Attention attention, const Tensor &q, const Tensor &k,
                       const Tensor &v, float scale, const std::optional<Tensor> &mask,
                       bool force_fused, const std::string &mask_mode) {
    if constexpr (std::is_invocable_v<Attention, const Tensor &, const Tensor &,
                                      const Tensor &, float, const std::string &,
                                      std::optional<Tensor>, const std::optional<Tensor> &,
                                      bool, mx::StreamOrDevice>)
        return attention(q, k, v, scale, mask_mode, mask, {}, force_fused,
                         mx::StreamOrDevice{});
    else
        return attention(q, k, v, scale, mask_mode, mask, {},
                         mx::StreamOrDevice{});
}

struct LoRAPair { std::optional<Tensor> down, up, alpha; };
static bool remove_suffix(std::string &value, const std::string &suffix) {
    if (!value.ends_with(suffix)) return false;
    value.resize(value.size() - suffix.size()); return true;
}
static std::string strip_lora_prefix(std::string value) {
    for (const auto *prefix : {"base_model.model.", "transformer.", "diffusion_model.", "model."})
        if (value.starts_with(prefix)) { value.erase(0, std::strlen(prefix)); break; }
    return value;
}
static std::vector<std::string> lora_targets(std::string stem) {
    stem = strip_lora_prefix(stem);
    std::vector<std::string> result{stem};
    std::smatch match;
    if (std::regex_match(stem, match, std::regex("^double_blocks\\.([0-9]+)\\.(.+)$"))) {
        std::string prefix = "transformer_blocks." + std::string(match[1]) + ".";
        auto tail = std::string(match[2]);
        if (tail == "img_attn.qkv") return {prefix + "attn.to_q", prefix + "attn.to_k", prefix + "attn.to_v"};
        if (tail == "txt_attn.qkv") return {prefix + "attn.add_q_proj", prefix + "attn.add_k_proj", prefix + "attn.add_v_proj"};
    }
    if (std::regex_match(stem, match, std::regex("^single_blocks\\.([0-9]+)\\.(.+)$"))) {
        std::string prefix = "single_transformer_blocks." + std::string(match[1]) + ".attn.";
        auto tail = std::string(match[2]);
        if (tail == "linear1") return {prefix + "to_qkv_mlp_proj"};
        if (tail == "linear2") return {prefix + "to_out"};
    }
    return result;
}

static const Tensor &convrot_h256() {
    // comfy-quants uses regular_hadamard(4), recursively Kronecker-squared
    // until 256.  This is not the same row/column ordering as MLX's built-in
    // Sylvester Hadamard transform.  Normalize H4 up front so H256 is
    // orthonormal (0.5^4 == 1/sqrt(256)).
    static const Tensor matrix = [] {
        static const float values[] = {
             .5f,  .5f,  .5f, -.5f,
             .5f,  .5f, -.5f,  .5f,
             .5f, -.5f,  .5f,  .5f,
            -.5f,  .5f,  .5f,  .5f,
        };
        auto h4 = Tensor(values, {4, 4}, mx::float32);
        auto h16 = mx::kron(h4, h4);
        auto h256 = mx::kron(h16, h16);
        mx::eval(h256);
        return h256;
    }();
    return matrix;
}

static Tensor convrot_rotate_dense(const Tensor &x) {
    require(x.shape(-1) % 256 == 0, "ConvRot input must align to 256 values");
    auto grouped_shape = x.shape();
    grouped_shape.back() = x.shape(-1) / 256;
    grouped_shape.push_back(256);
    auto grouped = mx::reshape(x, grouped_shape);
    auto hadamard = mx::astype(convrot_h256(), x.dtype());
    return mx::reshape(mx::matmul(grouped, hadamard), x.shape());
}

static Tensor convrot_rotate_metal(const Tensor &x) {
    require(x.shape(-1) % 256 == 0, "ConvRot input must align to 256 values");
    require(x.dtype() == mx::bfloat16 || x.dtype() == mx::float16 ||
                x.dtype() == mx::float32,
            "Metal ConvRot requires a floating-point activation");
    // Only the existing explicit Metal ConvRot path takes this candidate.
    // Dense-H / legacy default, other devices, small modulation vectors and
    // unmeasured dtypes keep their previous implementation. Four independent
    // SIMD groups keep H256 entirely in registers, with the same radix-4
    // ordering and final BF16 rounding as the original shared-memory kernel.
    static const bool qualified_device = device_info().gpu == "Apple M4 Max";
    const auto quad_rows = x.size() / size_t(x.shape(-1));
    if (qualified_device && x.dtype() == mx::bfloat16 && quad_rows >= 1024 && quad_rows <= 4224 &&
        (x.shape(-1) == 3840 || x.shape(-1) == 10240))
        return convrot_kernel::rotate(x, convrot_kernel::Rotation::SimdRegister);
    /* H_256 = H_4 kron H_4 kron H_4 kron H_4.  One threadgroup owns one
     * contiguous 256-value tile, reducing the transform from a dense
     * 256x256 matmul to four radix-4 butterflies.  Accumulation stays FP32
     * and the final store rounds once to the input dtype. */
    static auto kernel = mx::fast::metal_kernel(
        "tc_convrot_h256", {"x", "columns"}, {"out"},
        "threadgroup float current[256]; "
        "threadgroup float next[256]; "
        "uint lane = thread_index_in_threadgroup; "
        "uint K = uint(columns); "
        "uint base = threadgroup_position_in_grid.y * K + "
        "            threadgroup_position_in_grid.x * 256; "
        "current[lane] = float(x[base + lane]); "
        "threadgroup_barrier(mem_flags::mem_threadgroup); "
        "for (uint stride = 1; stride < 256; stride *= 4) { "
        "  uint digit = (lane / stride) & 3; "
        "  uint butterfly = lane - digit * stride; "
        "  float a = current[butterfly]; "
        "  float b = current[butterfly + stride]; "
        "  float c = current[butterfly + 2 * stride]; "
        "  float d = current[butterfly + 3 * stride]; "
        "  switch (digit) { "
        "    case 0: next[lane] = a + b + c - d; break; "
        "    case 1: next[lane] = a + b - c + d; break; "
        "    case 2: next[lane] = a - b + c + d; break; "
        "    default: next[lane] = -a + b + c + d; break; "
        "  } "
        "  threadgroup_barrier(mem_flags::mem_threadgroup); "
        "  current[lane] = next[lane]; "
        "  threadgroup_barrier(mem_flags::mem_threadgroup); "
        "} "
        "out[base + lane] = T(current[lane] * 0.0625f); ");
    const int columns = x.shape(-1);
    const int rows = static_cast<int>(x.size() / columns);
    return kernel({x, Tensor(columns)}, {x.shape()}, {x.dtype()},
                  {columns, rows, 1}, {256, 1, 1}, {{"T", x.dtype()}}, {},
                  false, {})[0];
}

static Tensor convrot_rotate(const Tensor &x, bool metal) {
    return metal ? convrot_rotate_metal(x) : convrot_rotate_dense(x);
}

static Tensor convrot_w8a8_project(const Tensor& rotated,const Tensor& codes,
                                  const Tensor& row_scales,mx::Dtype output_dtype=mx::float32) {
    require(rotated.ndim()>0 && rotated.shape(-1)>0,"invalid ConvRot W8A8 activation geometry");
    const auto rows=rotated.size()/size_t(rotated.shape(-1));
    require(rows>0 && rows<=size_t(std::numeric_limits<int>::max()-128),
        "ConvRot W8A8 activation row count overflows");
    auto shape=rotated.shape();shape.back()=codes.shape(0);
    const auto *control=std::getenv("TURBOCIDER_QWEN21_CONVROT_TYPED_OUTPUT");
    require(!control || std::string_view(control)=="0" || std::string_view(control)=="1",
        "ConvRot typed output control requires 0 or 1");
    auto input=mx::reshape(rotated,{int(rows),rotated.shape(-1)});
    // Preserve the old F32 projection for partial/split consumers. Ordinary
    // projections retain the same F32 accumulator/scale math and perform
    // their existing output rounding directly in the GEMM store epilogue.
    auto projected=control && std::string_view(control)=="0" ?
        mx::astype(cider::convrot_linear(input,codes,row_scales),output_dtype) :
        cider::convrot_linear_typed(input,codes,row_scales,output_dtype);
    return mx::reshape(projected,shape);
}

}
void Weights::set_affine_quantization(int group_size, int bits) {
    require((group_size == 32 || group_size == 64 || group_size == 128) &&
                (bits == 4 || bits == 8), "unsupported explicit affine geometry");
    require(!affine_bits_ || (affine_bits_ == bits && affine_group_size_ == group_size),
            "conflicting saved affine geometry");
    affine_group_size_ = group_size;
    affine_bits_ = bits;
}

void Weights::read_affine_metadata(const std::unordered_map<std::string, std::string> &metadata) {
    const auto group = metadata.find("tc_affine_group_size");
    const auto bits = metadata.find("tc_affine_bits");
    if (group == metadata.end() && bits == metadata.end()) return;
    require(group != metadata.end() && bits != metadata.end(), "incomplete saved affine geometry");
    require((group->second == "32" || group->second == "64" || group->second == "128") &&
                (bits->second == "4" || bits->second == "8"), "invalid saved affine geometry");
    set_affine_quantization(std::stoi(group->second), std::stoi(bits->second));
}

void Weights::load(const std::filesystem::path &p, const Event &event,
                   std::atomic<bool> &cancelled) {
    if (!values_.empty())
        return;
    require(std::filesystem::is_directory(p), "missing component: " + p.string());
    std::vector<std::filesystem::path> shards;
    for (auto &f : std::filesystem::directory_iterator(p)) {
        // Diffusers index directories can contain convenience symlinks (for
        // example a link to a ComfyUI single-file checkpoint).  Loading those
        // alongside the real shards would duplicate tensors and can make a
        // partially downloaded model look valid until a late duplicate-key
        // or memory failure.  Only immutable regular shard files belong to a
        // directory-backed component; direct single-file paths remain
        // supported by load_file().
        if (!f.is_symlink() && f.is_regular_file() && f.path().extension() == ".safetensors")
            shards.push_back(f.path());
    }
    std::sort(shards.begin(), shards.end());
    require(!shards.empty(), "no safetensors in " + p.string());
    try {
        int i = 0;
        for (auto &f : shards) {
            checkpoint(cancelled);
            event("load_" + p.filename().string(), i, int(shards.size()));
            auto data = mx::load_safetensors(f.string());
            read_affine_metadata(data.second);
            for (auto &[k, v] : data.first) {
                require(!values_.count(k), "duplicate tensor: " + k);
                values_.emplace(k, v);
            }
            ++i;
        }
    } catch (...) {
        clear();
        throw;
    }
}
void Weights::load_lease(
        const std::shared_ptr<const streaming::SourceLease> &lease,
        const std::vector<std::string> &logical_ids, const Event &event,
        std::atomic<bool> &cancelled) {
    require(lease != nullptr, "missing streaming source lease");
    require(values_.empty(), "weights are already loaded");
    require(!logical_ids.empty(), "streaming lease has no weight artifacts");
    try {
        int index = 0;
        for (const auto &logical_id : logical_ids) {
            checkpoint(cancelled);
            auto duplicate = lease->duplicate_fd(logical_id);
            auto reader = std::make_shared<MlxLeaseFdReader>(
                MlxOwnedFd(duplicate.release()), logical_id);
            event("load_" + logical_id, index,
                  static_cast<int>(logical_ids.size()));
            auto data = mx::load_safetensors(reader);
            read_affine_metadata(data.second);
            for (auto &[key, value] : data.first) {
                require(!values_.count(key), "duplicate tensor: " + key);
                values_.emplace(key, std::move(value));
            }
            lease_readers_.push_back(std::move(reader));
            ++index;
        }
        require(!values_.empty(), "streaming lease contains no tensors");
        source_leases_.push_back(lease);
    } catch (...) {
        clear();
        throw;
    }
}
void Weights::load_file(const std::filesystem::path &path, const std::string &prefix) {
    auto data = mx::load_safetensors(path.string());
    read_affine_metadata(data.second);
    for (auto &[name, value] : data.first)
        if (name.starts_with(prefix)) {
            auto key = name.substr(prefix.size());
            require(!values_.count(key), "duplicate weight: " + key);
            values_.emplace(key, value);
        }
    require(!values_.empty(), "no tensors match component prefix");
}
void Weights::load_gguf_file(const std::filesystem::path &path) {
    require(values_.empty(), "GGUF weights are already loaded");
    require(std::filesystem::is_regular_file(path) && path.extension() == ".gguf",
            "GGUF checkpoint missing: " + path.string());
    try {
        GgufReadSnapshot snapshot(path);
        validate_native_gguf(snapshot.path());
        auto data = mx::load_gguf(snapshot.path().string());
        snapshot.check_unchanged();
        for (auto &[name, value] : data.first) {
            require(!values_.count(name), "duplicate GGUF tensor: " + name);
            values_.emplace(std::move(name), std::move(value));
        }
        require(!values_.empty(), "GGUF checkpoint contains no tensors");
    } catch (...) {
        clear();
        throw;
    }
}
void Weights::remap_keys(const std::function<std::string(const std::string &)> &transform) {
    std::unordered_map<std::string, Tensor> remapped;
    remapped.reserve(values_.size());
    for (auto &[key, value] : values_) {
        auto target = transform(key);
        require(!target.empty(), "weight key remap produced an empty key");
        require(!remapped.count(target), "duplicate weight after key remap: " + target);
        remapped.emplace(std::move(target), std::move(value));
    }
    values_ = std::move(remapped);
}
void Weights::fuse_keys(const std::string &target, const std::vector<std::string> &sources,
                        int axis) {
    require(!sources.empty(), "cannot fuse an empty weight list");
    std::vector<Tensor> pieces;
    pieces.reserve(sources.size());
    for (const auto &source : sources) {
        auto found = values_.find(source);
        require(found != values_.end(), "missing weight needed for fusion: " + source);
        pieces.push_back(found->second);
    }
    require(!values_.count(target), "fused weight already exists: " + target);
    values_.emplace(target, mx::concatenate(pieces, axis));
    for (const auto &source : sources)
        values_.erase(source);
}

std::vector<std::string> Weights::sorted_keys() const {
    std::vector<std::string> keys;
    keys.reserve(values_.size());
    for (const auto &[key, _] : values_)
        keys.push_back(key);
    std::sort(keys.begin(), keys.end());
    return keys;
}

void Weights::bind_arrays(const std::vector<std::string> &keys,
                          const std::vector<Tensor> &arrays, size_t offset) {
    require(offset <= arrays.size() && keys.size() <= arrays.size() - offset,
            "weight binding array range is invalid");
    // Rebinding releases old source/LoRA ownership but keeps the caller's
    // declared packed geometry, including Q4/g64 and Q8/g128.
    const int group_size = affine_group_size_;
    const int bits = affine_bits_;
    clear();
    affine_group_size_ = group_size;
    affine_bits_ = bits;
    values_.reserve(keys.size());
    for (size_t index = 0; index < keys.size(); ++index)
        values_.emplace(keys[index], arrays[offset + index]);
}

bool Weights::quantized(const std::string &prefix) const {
    return has(prefix + ".weight") && has(prefix + ".scales") &&
           !has(prefix + ".comfy_quant") &&
           at(prefix + ".weight").dtype() == mx::uint32;
}

void Weights::quantize_dense_range(const std::string &prefix, int row_start, int row_end,
                                   int col_start, int col_end, int group_size) {
    require(!quantized(prefix) && !convrot(prefix) && !nvfp4(prefix) &&
                !has(prefix + ".scales") && !has(prefix + ".biases") &&
                !has_runtime_loras(),
            "W8 conversion requires dense weights without runtime LoRA: " + prefix);
    auto key = prefix + ".weight";
    const auto &weight = at(key);
    require(weight.ndim() == 2 &&
                (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float16) &&
                row_start >= 0 && row_end <= weight.shape(0) && row_start < row_end &&
                col_start >= 0 && col_end <= weight.shape(1) && col_start < col_end &&
                (group_size == 32 || group_size == 64 || group_size == 128) &&
                (col_end - col_start) % group_size == 0,
            "invalid W8 dense matrix shard: " + prefix);
    auto sliced = slice_axis(slice_axis(weight, 0, row_start, row_end), 1, col_start, col_end);
    auto arrays = mx::quantize(mx::astype(sliced, mx::float16), group_size, 8, "affine");
    require(arrays.size() == 3, "MLX affine W8 conversion did not return scales and biases");
    mx::eval(arrays);
    values_.at(key) = std::move(arrays[0]);
    values_.emplace(prefix + ".scales", std::move(arrays[1]));
    values_.emplace(prefix + ".biases", std::move(arrays[2]));
}

void Weights::quantize_dense_indices(const std::string &prefix,
                                     const std::vector<int> &channels,
                                     int axis, int group_size) {
    require(!quantized(prefix) && !convrot(prefix) && !nvfp4(prefix) &&
                !has(prefix + ".scales") && !has(prefix + ".biases") &&
                !has_runtime_loras(),
            "routed W8 conversion requires dense weights without runtime LoRA: " + prefix);
    const auto key = prefix + ".weight";
    const auto &weight = at(key);
    require(weight.ndim() == 2 &&
                (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float16) &&
                (axis == 0 || axis == 1) && !channels.empty() &&
                (group_size == 32 || group_size == 64 || group_size == 128) &&
                (axis == 0 ? weight.shape(1) : int(channels.size())) % group_size == 0,
            "invalid routed W8 matrix geometry: " + prefix);
    int previous = -1;
    for (int channel : channels) {
        require(channel > previous && channel < weight.shape(axis),
                "routed W8 channels must be increasing in range: " + prefix);
        previous = channel;
    }
    auto indexes = Tensor(channels.data(), {int(channels.size())}, mx::int32);
    auto selected = mx::take(weight, indexes, axis);
    auto arrays = mx::quantize(mx::astype(selected, mx::float16), group_size, 8, "affine");
    require(arrays.size() == 3, "MLX routed affine W8 conversion failed");
    mx::eval(arrays);
    values_.at(key) = std::move(arrays[0]);
    values_.emplace(prefix + ".scales", std::move(arrays[1]));
    values_.emplace(prefix + ".biases", std::move(arrays[2]));
}

void Weights::select_dense_indices(const std::string &prefix,
                                   const std::vector<int> &channels, int axis) {
    require(!quantized(prefix) && !convrot(prefix) && !nvfp4(prefix) &&
                !has(prefix + ".scales") && !has(prefix + ".biases") &&
                !has_runtime_loras(),
            "routed BF16 selection requires dense weights without runtime LoRA: " + prefix);
    const auto key = prefix + ".weight";
    const auto &weight = at(key);
    require(weight.ndim() == 2 && weight.dtype() == mx::bfloat16 &&
                (axis == 0 || axis == 1) && !channels.empty(),
            "invalid routed BF16 matrix geometry: " + prefix);
    int previous = -1;
    for (int channel : channels) {
        require(channel > previous && channel < weight.shape(axis),
                "routed BF16 channels must be increasing in range: " + prefix);
        previous = channel;
    }
    auto indexes = Tensor(channels.data(), {int(channels.size())}, mx::int32);
    auto selected = mx::take(weight, indexes, axis);
    mx::eval(selected);
    values_.at(key) = std::move(selected);
}

bool Weights::convrot(const std::string &prefix) const {
    if (!has(prefix + ".weight") || !has(prefix + ".comfy_quant"))
        return false;
    const auto dtype = at(prefix + ".weight").dtype();
    const bool raw = dtype == mx::int8 && has(prefix + ".weight_scale");
    const bool packed = dtype == mx::uint32 && has(prefix + ".scales") &&
                        has(prefix + ".biases");
    return raw || packed;
}

bool Weights::nvfp4(const std::string &prefix) const {
    return has(prefix + ".weight") && has(prefix + ".weight_scale_2") &&
           (has(prefix + ".nvfp4_scales") || has(prefix + ".weight_scale"));
}

size_t Weights::pack_comfy_nvfp4() {
    std::vector<std::string> prefixes;
    for (const auto &[key, _] : values_)
        if (key.ends_with(".weight_scale_2"))
            prefixes.push_back(key.substr(0, key.size() - std::strlen(".weight_scale_2")));
    for (const auto &prefix : prefixes) {
        require(!has(prefix + ".pre_quant_scale"), "NVFP4 pre_quant_scale is not supported");
        if (has(prefix + ".nvfp4_scales")) continue;
        const auto &raw = at(prefix + ".weight");
        const auto &scales = at(prefix + ".weight_scale");
        const auto &global = at(prefix + ".weight_scale_2");
        require(raw.ndim() == 2 && raw.dtype() == mx::uint8 && raw.shape(1) % 8 == 0 &&
                    scales.dtype() == mx::uint8 && global.size() == 1 && global.dtype() == mx::float32,
                "invalid Comfy NVFP4 storage: " + prefix);
        const int rows = raw.shape(0), columns = raw.shape(1) / 8;
        const int row_tiles = (rows + 127) / 128, column_tiles = (columns + 3) / 4;
        require(scales.size() == size_t(row_tiles) * column_tiles * 512,
                "invalid tiled Comfy NVFP4 scales: " + prefix);
        // Comfy: high nibble first, cuBLAS tiled E4M3 scales. MLX: low
        // nibble first, row-major scales. No additional weight quantization.
        auto swapped = mx::bitwise_or(mx::left_shift(raw, Tensor(4, mx::uint8)),
                                       mx::right_shift(raw, Tensor(4, mx::uint8)));
        auto packed = mx::view(swapped, mx::uint32);
        auto reordered = mx::reshape(mx::transpose(
            mx::reshape(scales, {row_tiles, column_tiles, 32, 4, 4}), {0, 3, 2, 1, 4}),
            {row_tiles * 128, column_tiles * 4});
        reordered = slice_axis(slice_axis(reordered, 0, 0, rows), 1, 0, columns);
        mx::eval(packed, reordered, global);
        require(std::isfinite(global.item<float>()) && global.item<float>() > 0,
                "invalid Comfy NVFP4 global scale: " + prefix);
        values_.at(prefix + ".weight") = packed;
        values_.emplace(prefix + ".nvfp4_scales", reordered);
        values_.erase(prefix + ".weight_scale");
    }
    return prefixes.size();
}

void Weights::cast_unquantized_float32(mx::Dtype dtype) {
    std::vector<Tensor> converted;
    for (auto &[key, value] : values_) {
        // ConvRot scale tensors are deliberately FP32.  Comfy's manual-cast
        // path casts the ordinary model parameters to the model dtype while
        // retaining these dequantization scales for FP32 multiplication.
        if (value.dtype() != mx::float32 || key.ends_with(".weight_scale") ||
            key.ends_with(".scales") || key.ends_with(".biases"))
            continue;
        value = mx::astype(value, dtype);
        converted.push_back(value);
    }
    if (!converted.empty())
        mx::eval(converted);
}

size_t Weights::pack_convrot_q8() {
    return pack_convrot_q8(
        32, std::getenv("TURBOCIDER_Z_CONVROT_FP32_SCALES")
                ? mx::float32
                : mx::bfloat16);
}

size_t Weights::pack_convrot_q8(int group_size, mx::Dtype scale_dtype) {
    require(!convrot_w8a8_,"ConvRot W8A8 consumes original I8 rows; packing would change its source contract");
    require(group_size == 32 || group_size == 64 || group_size == 128,
            "unsupported ConvRot affine group size");
    std::vector<std::string> prefixes;
    for (const auto &[key, _] : values_)
        if (key.ends_with(".comfy_quant"))
            prefixes.push_back(key.substr(0, key.size() - std::strlen(".comfy_quant")));
    std::sort(prefixes.begin(), prefixes.end());

    size_t packed_count = 0;
    for (const auto &prefix : prefixes) {
        auto weight_key = prefix + ".weight";
        auto scale_key = prefix + ".weight_scale";
        auto found = values_.find(weight_key);
        if (found == values_.end() || found->second.dtype() == mx::uint32)
            continue;
        require(found->second.dtype() == mx::int8 && has(scale_key),
                "invalid raw ConvRot tensors: " + prefix);
        const auto &weight = found->second;
        const auto &row_scale = at(scale_key);
        require(weight.ndim() == 2 && weight.shape(1) % 256 == 0 &&
                    row_scale.ndim() == 2 && row_scale.shape(0) == weight.shape(0) &&
                    row_scale.shape(1) == 1,
                "invalid ConvRot Q8 packing geometry: " + prefix);

        // Comfy ConvRot stores signed q in [-128, 127] with one scale for an
        // entire output row. MLX affine Q8 consumes unsigned bytes and
        // reconstructs scale*q+bias per group. The q+128 / -128*scale mapping
        // is exact; repeating the row scale over the requested MLX groups only
        // changes layout. BF16 scale storage is the existing fast Z-Image
        // profile; LTX uses FP32 scales to match its Python MLX reference.
        auto unsigned_weight = mx::astype(
            mx::astype(weight, mx::int32) + Tensor(128, mx::int32), mx::uint8);
        auto packed = mx::view(unsigned_weight, mx::uint32);
        auto scales = mx::repeat(mx::astype(row_scale, scale_dtype),
                                 weight.shape(1) / group_size, 1);
        auto biases = scales * Tensor(-128.f, scale_dtype);
        mx::eval({packed, scales, biases});

        found->second = std::move(packed);
        values_.emplace(prefix + ".scales", std::move(scales));
        values_.emplace(prefix + ".biases", std::move(biases));
        values_.erase(scale_key);
        ++packed_count;
    }
    return packed_count;
}

namespace {
struct QuantizedGeometry {
    int group_size = 0;
    int bits = 0;
};

QuantizedGeometry quantized_geometry(const Tensor &weight, const Tensor &scales,
                                     int logical_input, int expected_group = 32, int expected_bits = 0) {
    require(weight.ndim() == 2 && weight.dtype() == mx::uint32 && scales.ndim() == 2 &&
                weight.shape(0) == scales.shape(0) && scales.shape(1) > 0 && logical_input > 0 &&
                logical_input % scales.shape(1) == 0,
            "invalid MLX affine quantization geometry");
    const int group_size = logical_input / scales.shape(1);
    require((weight.shape(1) * 32) % logical_input == 0,
            "invalid packed MLX GGUF weight width");
    const int bits = weight.shape(1) * 32 / logical_input;
    require(group_size == expected_group && (bits == 4 || bits == 8) &&
                (!expected_bits || bits == expected_bits),
            "packed affine source differs from declared geometry");
    return {group_size, bits};
}
}

int Weights::logical_input_width(const std::string &prefix) const {
    const auto &weight = at(prefix + ".weight");
    require(weight.ndim() == 2, "logical affine width requires rank2 weight");
    if (convrot(prefix) && weight.dtype() == mx::uint32) {
        require(weight.shape(1) <= std::numeric_limits<int>::max() / 4,
                "packed ConvRot logical width overflows: " + prefix);
        return weight.shape(1) * 4;
    }
    if (!quantized(prefix)) return weight.shape(1);
    const auto &scales = at(prefix + ".scales");
    require(scales.ndim() == 2 && scales.shape(1) > 0, "logical affine width requires rank2 scales");
    const int logical_input = scales.shape(1) * affine_group_size_;
    quantized_geometry(weight, scales, logical_input, affine_group_size_, affine_bits_);
    return logical_input;
}

Tensor Weights::project(const Tensor &x, const std::string &prefix) const {
    const auto &weight = at(prefix + ".weight");
    Tensor output = x;
    if (nvfp4(prefix)) {
        require(has(prefix + ".nvfp4_scales") && weight.dtype() == mx::uint32 &&
                    weight.ndim() == 2 && weight.shape(1) * 8 == x.shape(-1),
                "NVFP4 weights must be packed before projection: " + prefix);
        // Weight-only W4A16: input_scale is intentionally unused. This is
        // not NVIDIA's activation-quantized W4A4 Tensor Core execution.
        auto product = mx::quantized_matmul(x, weight, at(prefix + ".nvfp4_scales"),
                                            std::nullopt, true, 16, 4, "nvfp4");
        output = mx::astype(mx::astype(product, mx::float32) * at(prefix + ".weight_scale_2"), x.dtype());
    } else if (convrot(prefix)) {
        const bool packed = weight.dtype() == mx::uint32;
        const int logical_input = packed ? weight.shape(1) * 4 : weight.shape(1);
        require(weight.ndim() == 2 && logical_input % 256 == 0,
                "invalid ConvRot geometry: " + prefix);
        const int input = x.shape(-1);
        require(input == logical_input && input % 256 == 0,
                "ConvRot input does not match " + prefix);
        auto rotated = convrot_rotate(x, metal_convrot_);
        if (convrot_w8a8_) {
            output=convrot_w8a8_project(rotated,weight,at(prefix+".weight_scale"),x.dtype());
        } else if (packed) {
            const auto &scales = at(prefix + ".scales");
            require(scales.ndim() == 2 && scales.shape(0) == weight.shape(0) &&
                        logical_input % scales.shape(1) == 0,
                    "invalid packed ConvRot scale geometry: " + prefix);
            const int group_size = logical_input / scales.shape(1);
            require(group_size == 32 || group_size == 64 || group_size == 128,
                    "unsupported packed ConvRot group size: " + prefix);
            output = mx::astype(
                mx::quantized_matmul(rotated, weight, scales,
                                     at(prefix + ".biases"), true,
                                     group_size, 8, "affine"),
                x.dtype());
        } else {
            rotated = mx::astype(rotated, mx::float32);
            auto dense = mx::astype(weight, mx::float32) *
                         mx::astype(at(prefix + ".weight_scale"), mx::float32);
            output = mx::astype(mx::matmul(rotated, mx::transpose(dense)), x.dtype());
        }
    } else if (quantized(prefix)) {
        const auto &scales = at(prefix + ".scales");
        auto geometry = quantized_geometry(weight, scales, x.shape(-1), affine_group_size_, affine_bits_);
        std::optional<Tensor> biases;
        if (has(prefix + ".biases"))
            biases = at(prefix + ".biases");
        if(qwen_affine_shared_down_ && prefix.ends_with(".img_mlp.out") && x.ndim()==3 && x.shape(0)==1 && x.shape(1)>=32) {
            require(bool(biases),"Qwen shared packed down requires explicit affine bias plane");
            output=affine_gpu::projection_shared(x,weight,scales,*biases,geometry.bits,
                0,weight.shape(0),0,x.shape(-1),64,64,64,x.dtype());
        } else output = mx::quantized_matmul(x, weight, scales, biases, true,
                                            geometry.group_size, geometry.bits, "affine");
    } else {
        auto dense = weight;
        if (dense.ndim() != 2)
            dense = mx::reshape(dense, {dense.shape(0), int(dense.size() / dense.shape(0))});
        output = mx::matmul(x, mx::transpose(dense));
    }
    output=add_runtime_projection_loras(x,std::move(output),prefix);
    if (has(prefix + ".bias"))
        output = output + mx::astype(at(prefix + ".bias"), output.dtype());
    return output;
}

Tensor Weights::add_runtime_projection_loras(const Tensor &x,Tensor output,const std::string &prefix) const {
    auto runtime = runtime_loras_.find(prefix);
    if (runtime != runtime_loras_.end()) {
        const bool fused_b = convrot_w8a8_ && prefix.starts_with("transformer_blocks.") &&
            x.ndim() == 3 && x.shape(0) == 1 && output.dtype() == mx::bfloat16 &&
            (streamed_edit_lora_ ? x.shape(1) >= 2 :
                (prefix.ends_with(".img_mlp.gate_up") && x.shape(1) >= 512 && output.shape(-1) >= 8192)) &&
            dense_gpu::convrot_lora_fused_b_enabled(streamed_edit_lora_) && convrot(prefix);
        for (const auto &adapter : runtime->second) {
            // Both matmuls use the original activation and FP32 rank math.
            // Prepared factors move only the lossless operand conversions.
            const bool prepared = !runtime_lora_fp16_ && !runtime_lora_bf16_fp32_ranks_ &&
                !runtime_lora_b_epilogue_;
            const auto &down = prepared && adapter.down_fp32 ? *adapter.down_fp32 : adapter.down;
            const auto &up = prepared && adapter.up_fp32 ? *adapter.up_fp32 : adapter.up;
            auto low = fused_b && streamed_edit_lora_ && prepared
                ? dense_gpu::convrot_lora_rank32_a(x, adapter.down, prefix.find(".img_mlp.") != std::string::npos)
                : runtime_lora_rank(x,down,0,x.shape(-1));
            if (adapter.output_start == 0 && adapter.output_end == output.shape(-1)) {
                if (fused_b && prepared && low.shape(-1) == 32 && (up.dtype() == mx::float32 || up.dtype() == mx::bfloat16))
                    output = dense_gpu::convrot_lora_fused_b(low, up, adapter.scale, output);
                else output = runtime_lora_add_b(low,up,0,up.shape(0),adapter.scale,output,0);
            } else {
                require(adapter.output_start >= 0 && adapter.output_end <= output.shape(-1) &&
                            adapter.output_start < adapter.output_end,
                        "invalid runtime LoRA output range: " + prefix);
                auto middle = runtime_lora_add_b(low,up,0,up.shape(0),adapter.scale,output,adapter.output_start);
                std::vector<Tensor> pieces;
                if (adapter.output_start)
                    pieces.push_back(slice_axis(output, -1, 0, adapter.output_start));
                pieces.push_back(std::move(middle));
                if (adapter.output_end < output.shape(-1))
                    pieces.push_back(slice_axis(output, -1, adapter.output_end,
                                                output.shape(-1)));
                output = mx::concatenate(pieces, -1);
            }
        }
    }
    return output;
}

std::vector<Tensor> Weights::project_many(
    const Tensor &x, const std::vector<std::string> &prefixes) const {
    return project_many(x, prefixes, false);
}

std::vector<Tensor> Weights::project_many(
    const Tensor &x, const std::vector<std::string> &prefixes, bool prefer_shared_a8) const {
    require(!prefixes.empty(), "cannot project an empty prefix list");
    bool shared_convrot = true;
    for (const auto &prefix : prefixes) {
        if (!convrot(prefix)) {
            shared_convrot = false;
            break;
        }
    }
    if (!shared_convrot) {
        std::vector<Tensor> outputs;
        outputs.reserve(prefixes.size());
        for (const auto &prefix : prefixes)
            outputs.push_back(project(x, prefix));
        return outputs;
    }

    // Q/K/V and K/V projections often consume exactly the same activation.
    // Make the ConvRot dependency explicit once so MLX does not build and run
    // two or three equivalent 256-wide Hadamard transforms.
    auto rotated = convrot_rotate(x, metal_convrot_);
    std::optional<std::vector<Tensor>> shared_outputs;
    if (convrot_w8a8_ && (convrot_shared_a8_enabled() ||
            (prefer_shared_a8 && !std::getenv("TURBOCIDER_QWEN21_CONVROT_SHARED_A8")))) {
        require(rotated.ndim()>0 && rotated.shape(-1)>0,"invalid shared ConvRot activation geometry");
        const auto rows=rotated.size()/size_t(rotated.shape(-1));
        require(rows>0 && rows<=size_t(std::numeric_limits<int>::max()-128),
            "shared ConvRot activation row count overflows");
        std::vector<Tensor> codes,scales;
        for(const auto& prefix:prefixes) {
            codes.push_back(at(prefix+".weight"));scales.push_back(at(prefix+".weight_scale"));
        }
        const auto *control=std::getenv("TURBOCIDER_QWEN21_CONVROT_TYPED_OUTPUT");
        require(!control || std::string_view(control)=="0" || std::string_view(control)=="1",
            "ConvRot typed output control requires 0 or 1");
        const auto dtype=control && std::string_view(control)=="0" ? mx::float32 : x.dtype();
        shared_outputs=cider::convrot_linear_many_typed(
            mx::reshape(rotated,{int(rows),rotated.shape(-1)}),codes,scales,dtype);
    }

    // Experimental FFN-only path: two independent MLX QMM dispatches become
    // one kernel with a shared [M=32,K=32] activation tile and separate Q8
    // affine decode/accumulators for W1 and W3.  It is opt-in until component
    // and final-image qualification establish an acceptable error envelope.
    const bool joint_gate_up = !convrot_w8a8_ && prefixes.size() == 2 &&
        std::getenv("TURBOCIDER_Z_CONVROT_FUSED_GATE_UP_Q8") != nullptr;
    if (joint_gate_up) {
        const auto &gate_weight = at(prefixes[0] + ".weight");
        const auto &up_weight = at(prefixes[1] + ".weight");
        const auto &gate_scales = at(prefixes[0] + ".scales");
        const auto &up_scales = at(prefixes[1] + ".scales");
        const auto &gate_biases = at(prefixes[0] + ".biases");
        const auto &up_biases = at(prefixes[1] + ".biases");
        const bool eligible = rotated.dtype() == mx::bfloat16 &&
            gate_weight.dtype() == mx::uint32 && up_weight.dtype() == mx::uint32 &&
            gate_scales.dtype() == mx::bfloat16 && gate_biases.dtype() == mx::bfloat16 &&
            up_scales.dtype() == mx::bfloat16 && up_biases.dtype() == mx::bfloat16 &&
            gate_weight.shape() == up_weight.shape() &&
            gate_scales.shape() == up_scales.shape() &&
            gate_weight.shape(1) * 4 == rotated.shape(-1) &&
            gate_scales.shape(1) * 32 == rotated.shape(-1);
        if (eligible) {
            auto outputs = z_metal::affine_gate_up_q8(rotated, gate_weight, gate_scales,
                                                       gate_biases, up_weight, up_scales,
                                                       up_biases);
            // Preserve the exact existing extension order: base QMM result,
            // then LoRA accumulation against unrotated x, then optional bias.
            for (size_t i = 0; i < outputs.size(); ++i) {
                outputs[i] = add_runtime_projection_loras(x, std::move(outputs[i]), prefixes[i]);
                if (has(prefixes[i] + ".bias"))
                    outputs[i] = outputs[i] + mx::astype(at(prefixes[i] + ".bias"), outputs[i].dtype());
            }
            return outputs;
        }
    }
    std::vector<Tensor> outputs;
    outputs.reserve(prefixes.size());
    size_t projection=0;
    for (const auto &prefix : prefixes) {
        const auto &weight = at(prefix + ".weight");
        const bool packed = weight.dtype() == mx::uint32;
        const int logical_input = packed ? weight.shape(1) * 4 : weight.shape(1);
        require(weight.ndim() == 2 && logical_input == x.shape(-1),
                "shared ConvRot input does not match " + prefix);
        Tensor output = x;
        if (convrot_w8a8_) {
            if(shared_outputs) {
                auto shape=x.shape();shape.back()=weight.shape(0);
                output=mx::astype(mx::reshape((*shared_outputs)[projection],shape),x.dtype());
            }else output=convrot_w8a8_project(rotated,weight,at(prefix+".weight_scale"),x.dtype());
        } else if (packed) {
            const auto &scales = at(prefix + ".scales");
            require(scales.ndim() == 2 && scales.shape(0) == weight.shape(0) &&
                        logical_input % scales.shape(1) == 0,
                    "invalid shared ConvRot scale geometry: " + prefix);
            const int group_size = logical_input / scales.shape(1);
            require(group_size == 32 || group_size == 64 || group_size == 128,
                    "unsupported shared ConvRot group size: " + prefix);
            output = mx::astype(
                mx::quantized_matmul(rotated, weight, scales,
                                     at(prefix + ".biases"), true,
                                     group_size, 8, "affine"),
                x.dtype());
        } else {
            auto dense = mx::astype(weight, mx::float32) *
                         mx::astype(at(prefix + ".weight_scale"), mx::float32);
            output = mx::astype(
                mx::matmul(mx::astype(rotated, mx::float32),
                           mx::transpose(dense)),
                x.dtype());
        }
        // LoRA consumes the ORIGINAL unrotated activation. Preserve each
        // adapter's FP32 rank/delta and sequential output rounding, then the
        // original projection bias. Only the frozen base shares H256.
        output=add_runtime_projection_loras(x,std::move(output),prefix);
        if (has(prefix + ".bias"))
            output = output + mx::astype(at(prefix + ".bias"), output.dtype());
        outputs.push_back(std::move(output));
        ++projection;
    }
    return outputs;
}

Tensor Weights::project_base_slice(const Tensor &x, const std::string &prefix,
                              int row_start, int row_end,
                              int col_start, int col_end,
                              bool add_bias) const {
    const auto &weight = at(prefix + ".weight");
    require(weight.ndim() == 2 && row_start >= 0 && row_start < row_end &&
                row_end <= weight.shape(0) && col_start >= 0 &&
                col_start < col_end && x.shape(-1) == col_end - col_start,
            "invalid sliced projection geometry: " + prefix);

    Tensor output = x;
    if (convrot(prefix)) {
        // Base projection only: project_slice applies gate/up LoRA below;
        // channel callers join full corrected hidden before ONE down-LoRA.
        output=project_range(x,prefix,row_start,row_end,col_start,col_end);
    } else if (quantized(prefix)) {
        const auto &all_scales = at(prefix + ".scales");
        // Derive full width using the declared group, never guess between
        // indistinguishable Q4/g64 and Q8/g32 packed plane shapes.
        // Inferring geometry from `col_end` is wrong for partial slices: the
        // slice endpoint is a logical coordinate, not a full tensor width.
        const int logical_input = logical_input_width(prefix);
        const auto geometry = quantized_geometry(weight, all_scales, logical_input, affine_group_size_, affine_bits_);
        require(col_end <= logical_input &&
                    col_start % geometry.group_size == 0 &&
                    col_end % geometry.group_size == 0 &&
                    (col_start * geometry.bits) % 32 == 0 &&
                    (col_end * geometry.bits) % 32 == 0,
                "quantized projection slice must align to packed groups: " + prefix);
        auto q = slice_axis(weight, 0, row_start, row_end);
        q = slice_axis(q, 1, col_start * geometry.bits / 32,
                      col_end * geometry.bits / 32);
        auto scales = slice_axis(all_scales, 0, row_start, row_end);
        scales = slice_axis(scales, 1, col_start / geometry.group_size,
                            col_end / geometry.group_size);
        std::optional<Tensor> biases;
        if (has(prefix + ".biases")) {
            biases = slice_axis(at(prefix + ".biases"), 0, row_start, row_end);
            biases = slice_axis(*biases, 1, col_start / geometry.group_size,
                                col_end / geometry.group_size);
        }
        if(qwen_affine_shared_down_ && prefix.ends_with(".img_mlp.out") && x.ndim()==3 && x.shape(0)==1 && x.shape(1)>=32) {
            require(has(prefix+".biases"),"Qwen shared packed down requires original affine planes");
            output=affine_gpu::projection_shared(x,weight,all_scales,at(prefix+".biases"),geometry.bits,
                row_start,row_end,col_start,col_end,64,64,64,x.dtype());
        } else output = mx::quantized_matmul(x, q, scales, biases, true,
                                            geometry.group_size, geometry.bits,"affine");
    } else {
        require(!convrot(prefix) && !nvfp4(prefix),
                "sliced projection supports dense or affine MLX weights: " + prefix);
        auto selected = slice_axis(weight, 0, row_start, row_end);
        selected = slice_axis(selected, 1, col_start, col_end);
        output = mx::matmul(x, mx::transpose(selected));
    }
    if (add_bias && has(prefix + ".bias"))
        output = output + mx::astype(slice_axis(at(prefix + ".bias"), 0, row_start, row_end),output.dtype());
    return output;
}

Tensor Weights::runtime_lora_low(const Tensor &x, const RuntimeLoRA &adapter,
                                int col_start, int col_end,
                                LoRAWorkspace *workspace) const {
    const auto rank_dtype = runtime_lora_fp16_ ? mx::float16 : mx::float32;
    if (workspace) {
        for (const auto &entry : workspace->entries_) {
            if (entry.owner == this && entry.input.id() == x.id() &&
                entry.down.id() == adapter.down.id() &&
                entry.column_start == col_start && entry.column_end == col_end &&
                entry.rank_dtype == rank_dtype && entry.bf16_operands == runtime_lora_bf16_fp32_ranks_)
                return entry.low;
        }
    }
    auto low = runtime_lora_rank(x, adapter.down, col_start, col_end);
    if (workspace)
        workspace->entries_.push_back({this, x, adapter.down, low,
                                       col_start, col_end, rank_dtype, runtime_lora_bf16_fp32_ranks_});
    return low;
}

Tensor Weights::project_slice(const Tensor &x, const std::string &prefix,
                              int row_start, int row_end, int col_start, int col_end, bool add_bias, LoRAWorkspace *workspace) const {
    return project_slice_rank_impl(x,prefix,row_start,row_end,col_start,col_end,add_bias,nullptr,workspace);
}
Tensor Weights::apply_runtime_lora_slice(const Tensor &base, const Tensor &x,
                                       const std::string &prefix,
                                       int row_start, int row_end,
                                       int col_start, int col_end, bool add_bias,
                                       LoRAWorkspace *workspace) const {
    const auto &weight = at(prefix + ".weight");
    require(weight.ndim() == 2, "supplied-base LoRA requires matrix weights: " + prefix);
    if (quantized(prefix))
        require(at(prefix + ".scales").ndim() == 2,
                "supplied-base LoRA requires matrix scales: " + prefix);
    const int logical_input = logical_input_width(prefix);
    require(x.ndim() > 0 && row_start >= 0 && row_start < row_end &&
                row_end <= weight.shape(0) && col_start >= 0 && col_start < col_end &&
                col_end <= logical_input && x.shape(-1) == col_end - col_start,
            "invalid supplied-base LoRA slice geometry: " + prefix);
    auto expected_shape = x.shape();
    expected_shape.back() = row_end - row_start;
    require(base.shape() == expected_shape,
            "supplied base projection shape does not match LoRA slice: " + prefix);
    return project_slice_rank_impl(x,prefix,row_start,row_end,col_start,col_end,add_bias,nullptr,workspace,&base);
}


Tensor Weights::project_slice_with_ranks(const Tensor &x,const std::string &prefix,const std::vector<Tensor> &ranks,
    int rs,int re,int cs,int ce,bool bias) const {
    return project_slice_rank_impl(x,prefix,rs,re,cs,ce,bias,&ranks);
}
Tensor Weights::runtime_lora_rank(const Tensor &x,const Tensor &down,int cs,int ce) const {
    require(!runtime_lora_bf16_fp32_ranks_ || !runtime_lora_fp16_,"BF16 operand/F32 ranks cannot use FP16 rank arithmetic");
    require(down.ndim()==2 && cs>=0 && ce>cs && ce<=down.shape(1) && x.shape(-1)==ce-cs,
            "runtime LoRA rank column/input geometry mismatch");
    if(runtime_lora_bf16_fp32_ranks_ && x.dtype()==mx::bfloat16 && down.dtype()==mx::bfloat16 &&
        x.ndim()==3 && x.shape(0)==1 && x.shape(1)>=32 && down.shape(0)>=64 && down.flags().row_contiguous)
        return dense_gpu::projection_range(x,down,0,down.shape(0),cs,ce,16,true,64);
    const auto dtype=runtime_lora_fp16_?mx::float16:mx::float32;
    return mx::matmul(mx::astype(x,dtype),mx::transpose(mx::astype(slice_axis(down,1,cs,ce),dtype)));
}
bool Weights::runtime_lora_b_eligible(const Tensor &low,const Tensor &up) const {
    require(!runtime_lora_b_epilogue_ || !runtime_lora_fp16_,"fused BF16 B epilogue cannot use FP16 A-ranks");
    return runtime_lora_b_epilogue_ && low.ndim()==3 && low.shape(0)==1 && low.shape(1)>=128 &&
        low.dtype()==mx::float32 && low.shape(2)>=64 && up.ndim()==2 && up.dtype()==mx::bfloat16 && up.flags().row_contiguous;
}
Tensor Weights::runtime_lora_scaled_b(const Tensor &low,const Tensor &up,int first,int last,float scale) const {
    if(runtime_lora_b_eligible(low,up))
        return dense_gpu::lora_b_epilogue(low,up,first,last,scale,mx::float32);
    const auto dtype=runtime_lora_fp16_?mx::float16:mx::float32;
    return mx::astype(mx::matmul(low,mx::transpose(mx::astype(slice_axis(up,0,first,last),dtype))),mx::float32)*Tensor(scale,mx::float32);
}
Tensor Weights::runtime_lora_add_b(const Tensor &low,const Tensor &up,int first,int last,float scale,const Tensor &base,int begin) const {
    if(runtime_lora_b_eligible(low,up) && base.ndim()==3 && base.shape(0)==1 &&
        base.shape(1)==low.shape(1) && base.flags().row_contiguous)
        return dense_gpu::lora_b_epilogue(low,up,first,last,scale,base.dtype(),base,begin);
    auto delta=runtime_lora_scaled_b(low,up,first,last,scale);
    return mx::astype(mx::astype(slice_axis(base,-1,begin,begin+last-first),mx::float32)+delta,base.dtype());
}
std::vector<Tensor> Weights::lora_input_ranks(const Tensor &x,const std::string &prefix,int cs,int ce) const {
    require(cs>=0 && ce>cs && x.shape(-1)==ce-cs,"invalid shared LoRA rank input geometry: "+prefix);
    std::vector<Tensor> result;
    auto found=runtime_loras_.find(prefix);
    if(found==runtime_loras_.end())return result;
    for(const auto &adapter:found->second) {
        require(ce<=adapter.down.shape(1),"shared LoRA rank column range mismatch");
        result.push_back(runtime_lora_rank(x,adapter.down,cs,ce));
    }
    return result;
}
Tensor Weights::project_slice_rank_impl(const Tensor &x,const std::string &prefix,
    int row_start,int row_end,int col_start,int col_end,bool add_bias,const std::vector<Tensor> *ranks, LoRAWorkspace *workspace, const Tensor *base) const {
    auto output = base ? *base : project_base_slice(x,prefix,row_start,row_end,col_start,col_end,false);
    auto runtime = runtime_loras_.find(prefix);
    if(ranks)require(ranks->size()==(runtime==runtime_loras_.end()?0:runtime->second.size()),"shared projection rank adapter count mismatch");
    size_t rank_index=0;
    if (runtime != runtime_loras_.end()) {
        for (const auto &adapter : runtime->second) {
            const size_t index=rank_index++;
            const int first = std::max(row_start, adapter.output_start);
            const int last = std::min(row_end, adapter.output_end);
            if (first >= last) continue;
            // A matrix slice must also slice the LoRA's input columns. For a
            // fused gate/up adapter, intersect its global output row range
            // before selecting the corresponding low-rank B rows.
            const auto rank_dtype = runtime_lora_fp16_ ? mx::float16 : mx::float32;
            auto low = ranks ? ranks->at(index) : runtime_lora_low(x,adapter,col_start,col_end,workspace);
            auto expected=x.shape();expected.back()=adapter.down.shape(0);
            require(low.shape()==expected && low.dtype()==rank_dtype,"shared projection rank shape/dtype mismatch");
            const int begin = first - row_start, end = last - row_start;
            auto middle = runtime_lora_add_b(low,adapter.up,first-adapter.output_start,last-adapter.output_start,
                adapter.scale,output,begin);
            if (begin == 0 && end == row_end - row_start) output = std::move(middle);
            else {
                std::vector<Tensor> pieces;
                if (begin) pieces.push_back(slice_axis(output, -1, 0, begin));
                pieces.push_back(std::move(middle));
                if (end < row_end - row_start)
                    pieces.push_back(slice_axis(output, -1, end, row_end - row_start));
                output = mx::concatenate(pieces, -1);
            }
        }
    }
    if (add_bias && has(prefix + ".bias"))
        output = output + mx::astype(
            slice_axis(at(prefix + ".bias"), 0, row_start, row_end),
            output.dtype());
    return output;
}

Tensor Weights::lora_delta_slice(const Tensor &x, const std::string &prefix,
                                 int row_start, int row_end,
                                 int col_start, int col_end,
                                 std::optional<mx::Dtype> output_dtype, LoRAWorkspace *workspace) const {
    return lora_delta_slice_rank_impl(&x,x.shape(),x.dtype(),prefix,row_start,row_end,col_start,col_end,output_dtype,nullptr,workspace);
}
Tensor Weights::lora_delta_slice_with_ranks(const Tensor &x,const std::string &prefix,const std::vector<Tensor> &ranks,
    int rs,int re,int cs,int ce,std::optional<mx::Dtype> dtype) const {
    return lora_delta_slice_rank_impl(&x,x.shape(),x.dtype(),prefix,rs,re,cs,ce,dtype,&ranks);
}
Tensor Weights::lora_delta_from_ranks(const mx::Shape &shape,mx::Dtype input_dtype,const std::string &prefix,
    const std::vector<Tensor> &ranks,int rs,int re,int cs,int ce,std::optional<mx::Dtype> dtype) const {
    return lora_delta_slice_rank_impl(nullptr,shape,input_dtype,prefix,rs,re,cs,ce,dtype,&ranks);
}
Tensor Weights::lora_delta_slice_rank_impl(const Tensor *x,const mx::Shape &input_shape,mx::Dtype input_dtype,
    const std::string &prefix,int row_start,int row_end,
    int col_start,int col_end,std::optional<mx::Dtype> output_dtype,const std::vector<Tensor> *ranks, LoRAWorkspace *workspace) const {
    const auto &weight = at(prefix + ".weight");
    require(weight.ndim() == 2 && row_start >= 0 && row_start < row_end &&
                row_end <= weight.shape(0) && col_start >= 0 && col_start < col_end &&
                !input_shape.empty() && input_shape.back() == col_end - col_start && (x || ranks),
            "invalid runtime LoRA delta slice geometry: " + prefix);
    auto result_shape = input_shape;
    result_shape.back() = row_end - row_start;
    const auto destination_dtype = output_dtype.value_or(input_dtype);
    // Most runtime adapters cover the full requested projection slice. Avoid
    // materializing and adding a full-sized FP32 zero tensor before their
    // low-rank result (notably the gate/up Core ML correction each block).
    std::optional<Tensor> result;
    auto runtime = runtime_loras_.find(prefix);
    if(ranks)require(ranks->size()==(runtime==runtime_loras_.end()?0:runtime->second.size()),"shared delta rank adapter count mismatch");
    if (runtime == runtime_loras_.end()) return mx::zeros(result_shape, destination_dtype);
    size_t contributors=0;
    for(const auto &adapter:runtime->second)
        if(std::max(row_start,adapter.output_start)<std::min(row_end,adapter.output_end))++contributors;
    size_t rank_index=0;
    for (const auto &adapter : runtime->second) {
        const size_t index=rank_index++;
        const int first = std::max(row_start, adapter.output_start);
        const int last = std::min(row_end, adapter.output_end);
        if (first >= last) continue;
        const auto rank_dtype = runtime_lora_fp16_ ? mx::float16 : mx::float32;
        require(col_end<=adapter.down.shape(1),"shared delta rank column range mismatch");
        auto low = ranks ? ranks->at(index) : runtime_lora_low(*x,adapter,col_start,col_end,workspace);
        auto expected=input_shape;expected.back()=adapter.down.shape(0);
        require(low.shape()==expected && low.dtype()==rank_dtype,"shared delta rank shape/dtype mismatch");
        const int begin = first - row_start, end = last - row_start;
        // Exactly one intersecting adapter can scale/cast directly. Stacked
        // deltas still aggregate in F32 and round ONCE after the sum.
        if(contributors==1 && begin==0 && end==row_end-row_start && runtime_lora_b_eligible(low,adapter.up))
            return dense_gpu::lora_b_epilogue(low,adapter.up,first-adapter.output_start,last-adapter.output_start,
                adapter.scale,destination_dtype);
        auto delta=runtime_lora_scaled_b(low,adapter.up,first-adapter.output_start,last-adapter.output_start,adapter.scale);
        if (begin || end != row_end - row_start) {
            std::vector<Tensor> pieces;
            if (begin) {
                auto shape = result_shape; shape.back() = begin;
                pieces.push_back(mx::zeros(shape, mx::float32));
            }
            pieces.push_back(std::move(delta));
            if (end != row_end - row_start) {
                auto shape = result_shape; shape.back() = row_end - row_start - end;
                pieces.push_back(mx::zeros(shape, mx::float32));
            }
            delta = mx::concatenate(pieces, -1);
        }
        result = result ? *result + delta : delta;
    }
    return result ? mx::astype(*result, destination_dtype) :
                    mx::zeros(result_shape, destination_dtype);
}

Tensor Weights::project_range(const Tensor &x, const std::string &prefix,
                              int row_start, int row_end,
                              int col_start, int col_end) const {
    require(convrot(prefix), "project_range requires ConvRot weights: " + prefix);
    const auto &weight = at(prefix + ".weight");
    const int logical_input = weight.dtype() == mx::uint32
                                  ? weight.shape(1) * 4
                                  : weight.shape(1);
    require(weight.ndim() == 2 && row_start >= 0 && row_start < row_end &&
                row_end <= weight.shape(0) && col_start >= 0 && col_start < col_end &&
                col_end <= logical_input && col_start % 256 == 0 &&
                col_end % 256 == 0 && x.shape(-1) == col_end - col_start,
            "invalid ConvRot projection range: " + prefix);
    auto rotated = convrot_rotate(x, metal_convrot_);
    if(convrot_w8a8_) {
        auto q=slice_axis(slice_axis(weight,0,row_start,row_end),1,col_start,col_end);
        auto scales=slice_axis(at(prefix+".weight_scale"),0,row_start,row_end);
        return mx::astype(convrot_w8a8_project(rotated,q,scales),x.dtype());
    }
    if (weight.dtype() == mx::uint32) {
        const auto &all_scales = at(prefix + ".scales");
        const auto &all_biases = at(prefix + ".biases");
        require(all_scales.ndim() == 2 &&
                    all_scales.shape(0) == weight.shape(0) &&
                    logical_input % all_scales.shape(1) == 0,
                "invalid packed ConvRot scale geometry: " + prefix);
        const int group_size = logical_input / all_scales.shape(1);
        require(group_size == 32 || group_size == 64 || group_size == 128,
                "unsupported packed ConvRot group size: " + prefix);
        auto q = slice_axis(weight, 0, row_start, row_end);
        q = slice_axis(q, 1, col_start / 4, col_end / 4);
        auto scales = slice_axis(all_scales, 0, row_start, row_end);
        scales = slice_axis(scales, 1, col_start / group_size,
                            col_end / group_size);
        auto biases = slice_axis(all_biases, 0, row_start, row_end);
        biases = slice_axis(biases, 1, col_start / group_size,
                            col_end / group_size);
        return mx::astype(mx::quantized_matmul(rotated, q, scales, biases, true,
                                               group_size, 8, "affine"),
                          x.dtype());
    }
    auto q = slice_axis(weight, 0, row_start, row_end);
    q = slice_axis(q, 1, col_start, col_end);
    auto scale = slice_axis(at(prefix + ".weight_scale"), 0, row_start, row_end);
    auto dense = mx::astype(q, mx::float32) * mx::astype(scale, mx::float32);
    return mx::astype(mx::matmul(mx::astype(rotated, mx::float32),
                                 mx::transpose(dense)), x.dtype());
}

Tensor Weights::project_range_fp32(const Tensor &x,const std::string &prefix,int rb,int re,int cb,int ce) const {
    if(convrot_w8a8_)return project_base_slice_fp32(x,prefix,rb,re,cb,ce);
    require(convrot(prefix) && at(prefix+".weight").dtype()==mx::uint32 && !has_runtime_loras(),
            "F32 ConvRot partial requires packed base-only source: "+prefix);
    if(affine_bf16_fp32_partial_) {
        require(x.dtype()==mx::bfloat16 && at(prefix+".scales").dtype()==mx::bfloat16 &&
                at(prefix+".biases").dtype()==mx::bfloat16,"BF16-rounded partial requires original BF16 activation/metadata");
        return mx::astype(project_range(x,prefix,rb,re,cb,ce),mx::float32);
    }
    if(affine_fp32_mpp_)return affine_gpu::projection_shared(convrot_rotate(x,metal_convrot_),at(prefix+".weight"),
        at(prefix+".scales"),at(prefix+".biases"),8,rb,re,cb,ce,64,64,64,mx::float32);
    return affine_gpu::projection_fp32(convrot_rotate(x,metal_convrot_),at(prefix+".weight"),
        at(prefix+".scales"),at(prefix+".biases"),8,rb,re,cb,ce);
}

Tensor Weights::project_base_slice_fp32(const Tensor &x,const std::string &prefix,int rb,int re,int cb,int ce) const {
    const auto &weight=at(prefix+".weight");
    if(convrot(prefix)) {
        if(convrot_w8a8_) {
            require(weight.dtype()==mx::int8 && weight.ndim()==2 && rb>=0 && re>rb && re<=weight.shape(0) &&
                cb>=0 && ce>cb && ce<=weight.shape(1) && cb%256==0 && ce%256==0 && x.shape(-1)==ce-cb,
                "ConvRot W8A8 F32 base partial requires aligned original I8 source");
            auto q=slice_axis(slice_axis(weight,0,rb,re),1,cb,ce);
            auto scales=slice_axis(at(prefix+".weight_scale"),0,rb,re);
            return convrot_w8a8_project(convrot_rotate(x,metal_convrot_),q,scales);
        }
        require(weight.dtype()==mx::uint32,"F32 ConvRot partial requires original packed source: "+prefix);
        if(at(prefix+".scales").dtype()==mx::float32) {
            // Original Comfy per-row F32 coefficients must not silently become
            // BF16/FP16 to fit the typed-MPP metadata contract. Use the same
            // established affine Q8 operator as the full GPU path, but retain
            // its F32 output BEFORE the ordinary projection's final BF16 cast.
            const auto& scales=at(prefix+".scales");const auto& biases=at(prefix+".biases");
            const int width=weight.shape(1)*4;
            require(weight.ndim()==2 && scales.ndim()==2 && scales.shape(0)==weight.shape(0) && scales.shape(1)>0 &&
                biases.shape()==scales.shape() && biases.dtype()==mx::float32 && width%scales.shape(1)==0 &&
                rb>=0 && re>rb && re<=weight.shape(0) && cb>=0 && ce>cb && ce<=width && cb%256==0 && ce%256==0 &&
                x.shape(-1)==ce-cb,"F32-coefficient ConvRot partial geometry differs");
            const int group=width/scales.shape(1);
            require(group==32 || group==64 || group==128,"unsupported F32 ConvRot affine group");
            auto q=slice_axis(slice_axis(weight,0,rb,re),1,cb/4,ce/4);
            auto s=slice_axis(slice_axis(scales,0,rb,re),1,cb/group,ce/group);
            auto b=slice_axis(slice_axis(biases,0,rb,re),1,cb/group,ce/group);
            return mx::quantized_matmul(mx::astype(convrot_rotate(x,metal_convrot_),mx::float32),q,s,b,true,group,8,"affine");
        }
        if(affine_bf16_fp32_partial_) {
            require(x.dtype()==mx::bfloat16 && at(prefix+".scales").dtype()==mx::bfloat16 &&
                    at(prefix+".biases").dtype()==mx::bfloat16,"BF16-rounded partial requires original BF16 activation/metadata");
            return mx::astype(project_base_slice(x,prefix,rb,re,cb,ce,false),mx::float32);
        }
        if(affine_fp32_mpp_)return affine_gpu::projection_shared(convrot_rotate(x,metal_convrot_),weight,
            at(prefix+".scales"),at(prefix+".biases"),8,rb,re,cb,ce,64,64,64,mx::float32);
        return affine_gpu::projection_fp32(convrot_rotate(x,metal_convrot_),weight,
            at(prefix+".scales"),at(prefix+".biases"),8,rb,re,cb,ce);
    }
    require(!quantized(prefix) && !nvfp4(prefix),"F32 base partial requires dense or packed ConvRot source: "+prefix);
    return dense_gpu::projection_range(x,weight,rb,re,cb,ce,32,true);
}

Tensor Weights::embedding_rows(const Tensor &ids,const std::string &prefix) const {
    return embedding_rows(ids, prefix, mx::float16);
}

Tensor Weights::embedding_rows(const Tensor &ids, const std::string &prefix, mx::Dtype dtype) const {
    require(ids.ndim()==1 && ids.dtype()==mx::int32 && ids.size()>0,
            "embedding gather requires nonempty rank1 int32 IDs");
    const auto &weight=at(prefix+".weight");
    require(weight.ndim()==2 && !convrot(prefix) && !nvfp4(prefix),
            "embedding gather requires dense or affine rank2 source");
    if(!quantized(prefix))return mx::take(weight,ids,0);
    const auto &scales=at(prefix+".scales");
    require(dtype == mx::float16 || dtype == mx::bfloat16, "unsupported affine embedding dtype");
    const auto geometry=quantized_geometry(weight,scales,logical_input_width(prefix),affine_group_size_,affine_bits_);
    std::optional<Tensor> biases;
    if(has(prefix+".biases"))biases=mx::take(at(prefix+".biases"),ids,0);
    return mx::dequantize(mx::take(weight,ids,0),mx::take(scales,ids,0),biases,
        geometry.group_size,geometry.bits,"affine",std::nullopt,dtype);
}

void Weights::dequantize(const std::vector<std::string> &prefixes) {
    dequantize(prefixes, mx::float16);
}
void Weights::dequantize(const std::vector<std::string> &prefixes,
                          mx::Dtype dense_dtype) {
    require(dense_dtype == mx::float16 || dense_dtype == mx::bfloat16,
            "affine dense operands require an explicit supported 16-bit dtype");
    for (const auto &prefix : prefixes) {
        if (convrot(prefix)) {
            const auto &packed = at(prefix + ".weight");
            const bool affine = packed.dtype() == mx::uint32;
            const int logical_input = affine ? packed.shape(1) * 4 : packed.shape(1);
            require(packed.ndim() == 2 && logical_input % 256 == 0,
                    "invalid ConvRot geometry: " + prefix);
            int group_size = 0;
            if (affine) {
                const auto &scales = at(prefix + ".scales");
                require(scales.ndim() == 2 && scales.shape(0) == packed.shape(0) &&
                            logical_input % scales.shape(1) == 0,
                        "invalid packed ConvRot scale geometry: " + prefix);
                group_size = logical_input / scales.shape(1);
                require(group_size == 32 || group_size == 64 || group_size == 128,
                        "unsupported packed ConvRot group size: " + prefix);
            }
            auto rotated = affine
                ? mx::dequantize(packed, at(prefix + ".scales"),
                                 at(prefix + ".biases"), group_size, 8, "affine",
                                 std::nullopt, mx::float32)
                : mx::astype(packed, mx::float32) *
                      mx::astype(at(prefix + ".weight_scale"), mx::float32);
            auto dense = convrot_rotate(rotated, metal_convrot_);
            dense = mx::astype(dense, mx::bfloat16);
            mx::eval(dense);
            values_.at(prefix + ".weight") = std::move(dense);
            values_.erase(prefix + ".weight_scale");
            values_.erase(prefix + ".scales");
            values_.erase(prefix + ".biases");
            values_.erase(prefix + ".comfy_quant");
            continue;
        }
        if (!quantized(prefix))
            continue;
        auto weight = at(prefix + ".weight");
        auto scales = at(prefix + ".scales");
        const int logical_input = logical_input_width(prefix);
        auto geometry = quantized_geometry(weight, scales, logical_input, affine_group_size_, affine_bits_);
        std::optional<Tensor> biases;
        if (has(prefix + ".biases"))
            biases = at(prefix + ".biases");
        auto dense = mx::dequantize(weight, scales, biases, geometry.group_size,
                                    geometry.bits, "affine", std::nullopt, dense_dtype);
        mx::eval(dense);
        values_.at(prefix + ".weight") = std::move(dense);
        values_.erase(prefix + ".scales");
        values_.erase(prefix + ".biases");
    }
}
const Tensor &Weights::at(const std::string &k) const {
    auto i = values_.find(k);
    require(i != values_.end(), "missing weight: " + k);
    return i->second;
}
bool Weights::has(const std::string &k) const {
    return values_.count(k);
}
void Weights::erase(const std::string &key) {
    values_.erase(key);
    runtime_loras_.erase(key);
}
void Weights::erase_prefix(const std::string &prefix) {
    for (auto it = values_.begin(); it != values_.end();) {
        if (it->first.starts_with(prefix))
            it = values_.erase(it);
        else
            ++it;
    }
    for (auto it = runtime_loras_.begin(); it != runtime_loras_.end();) {
        if (it->first.starts_with(prefix))
            it = runtime_loras_.erase(it);
        else
            ++it;
    }
}
void Weights::clear() {
    values_.clear();
    runtime_loras_.clear();
    lease_readers_.clear();
    source_leases_.clear();
    lora_source_count_ = 0;
    native_lora_rejection_.clear();
    affine_group_size_ = 32;
    affine_bits_ = 0;
}

size_t Weights::prepare_runtime_lora_fp32_factors() {
    std::vector<Tensor> conversions;
    std::vector<std::optional<Tensor> *> destinations;
    size_t bytes = 0;
    auto prepare = [&](const Tensor &factor, std::optional<Tensor> &destination) {
        if (factor.dtype() != mx::float16 && factor.dtype() != mx::bfloat16) return;
        bytes += factor.size() * mx::float32.size();
        if (!destination) {
            conversions.push_back(mx::astype(factor, mx::float32));
            destinations.push_back(&destination);
        }
    };
    for (auto &[prefix, adapters] : runtime_loras_) {
        if (!convrot(prefix)) continue;
        for (auto &adapter : adapters) {
            prepare(adapter.down, adapter.down_fp32);
            prepare(adapter.up, adapter.up_fp32);
        }
    }
    if (!conversions.empty()) mx::eval(conversions);
    for (size_t i = 0; i < conversions.size(); ++i)
        *destinations[i] = std::move(conversions[i]);
    return bytes;
}

Weights::RuntimeLoRASnapshot Weights::runtime_lora_snapshot() const {
    RuntimeLoRASnapshot result;
    result.native_metadata_compatible = native_lora_rejection_.empty();
    result.native_rejection_reason = native_lora_rejection_;
    result.fp16_rank_math = runtime_lora_fp16_;
    for (const auto& [prefix, terms] : runtime_loras_) {
        ResolvedLoRABinding binding{prefix,{}};
        for (const auto& term : terms)
            binding.ordered_terms.push_back({term.down,term.up,term.down.dtype(),term.up.dtype(),
                term.scale,term.output_start,term.output_end,term.source_adapter_ordinal,
                bool(term.source_lease),term.source_logical_id,term.source_role,term.source_lease,term.source_strength});
        result.bindings.push_back(std::move(binding));
    }
    std::sort(result.bindings.begin(),result.bindings.end(),
        [](const auto& a,const auto& b) { return a.prefix<b.prefix; });
    return result;
}

size_t Weights::bytes() const {
    size_t n = 0;
    for (auto &[k, v] : values_)
        n += v.nbytes();
    for (const auto &[_, adapters] : runtime_loras_)
        for (const auto &adapter : adapters) {
            n += adapter.down.nbytes() + adapter.up.nbytes();
            if (adapter.down_fp32) n += adapter.down_fp32->nbytes();
            if (adapter.up_fp32) n += adapter.up_fp32->nbytes();
        }
    return n;
}
void Weights::materialize() {
    std::vector<Tensor> arrays;
    arrays.reserve(values_.size() + runtime_loras_.size() * 2);
    for (auto &[key, value] : values_)
        arrays.push_back(value);
    for (const auto &[_, adapters] : runtime_loras_)
        for (const auto &adapter : adapters) {
            arrays.push_back(adapter.down);
            arrays.push_back(adapter.up);
        }
    mx::eval(arrays);
}
size_t Weights::apply_loras(const std::vector<LoRAAsset> &adapters, const std::string &role,
                            const Event &event, std::atomic<bool> &cancelled,
                            bool inference_time, bool strict_targets) {
    return apply_loras_impl(adapters,role,event,cancelled,inference_time,{},{},strict_targets);
}
size_t Weights::apply_loras_leased(const std::vector<LoRAAsset> &adapters,const std::string &role,
    const Event &event,std::atomic<bool> &cancelled,bool inference_time,
    const std::shared_ptr<const streaming::SourceLease> &lease,const std::vector<std::string> &ids, bool strict_targets) {
    require(lease && lease->has_verified_content(),"LoRA lease requires native verified content");
    return apply_loras_impl(adapters,role,event,cancelled,inference_time,lease,ids,strict_targets);
}
size_t Weights::apply_loras_lease(const std::shared_ptr<const streaming::SourceLease>& lease,
    const std::vector<std::string>& ids,const std::vector<LoRAAsset>& adapters,
    const std::string& role,const Event& event,std::atomic<bool>& cancelled,
    bool inference_time,bool strict_targets) {
    return apply_loras_leased(adapters,role,event,cancelled,inference_time,lease,ids,strict_targets);
}
size_t Weights::apply_loras_impl(const std::vector<LoRAAsset> &adapters,const std::string &role,
    const Event &event,std::atomic<bool> &cancelled,bool inference_time,
    const std::shared_ptr<const streaming::SourceLease> &lease,const std::vector<std::string> &ids, bool strict_targets) try {
    require(!lease || ids.size()==adapters.size(),"LoRA lease logical ids must match adapters");
    if(lease)lease->revalidate_after_drain();
    size_t applied = 0;
    for (size_t index = 0; index < adapters.size(); ++index) {
        const auto &adapter = adapters[index];
        if (adapter.role != role) continue;
        checkpoint(cancelled); event("load_lora", int(index), int(adapters.size()));
        std::shared_ptr<mlx::core::io::Reader> reader;
        if(lease) {
            require(lease->file(ids.at(index)).canonical_target_path==std::filesystem::canonical(adapter.path),
                    "LoRA lease does not bind the requested adapter");
            auto duplicate=lease->duplicate_fd(ids.at(index));
            reader=std::make_shared<MlxLeaseFdReader>(MlxOwnedFd(duplicate.release()),ids.at(index));
            // dup shares the header cursor with the lease and earlier readers.
            // Header parsing is owner-thread serial; lazy tensor reads use
            // this reader's pread overload and do not share cursor state.
            reader->seek(0,std::ios_base::beg);
        }
        auto data=reader?mx::load_safetensors(reader):mx::load_safetensors(adapter.path);
        if(reader)lease_readers_.push_back(reader);
        const auto metadata=lora_metadata::inspect(data.second);
        std::map<std::string, LoRAPair> pairs;
        for (auto &[raw, value] : data.first) {
            auto stem = raw;
            auto assign = [&](std::optional<Tensor>& destination) {
                if (destination && native_lora_rejection_.empty())
                    native_lora_rejection_="ambiguous LoRA factor/alpha suffix: "+stem;
                destination=value; // Preserve the legacy resolver's behavior.
            };
            if (remove_suffix(stem, ".lora_A.default.weight") || remove_suffix(stem, ".lora_A.weight") ||
                remove_suffix(stem, ".lora_down.weight")) assign(pairs[stem].down);
            else if (remove_suffix(stem, ".lora_B.default.weight") || remove_suffix(stem, ".lora_B.weight") ||
                     remove_suffix(stem, ".lora_up.weight")) assign(pairs[stem].up);
            else if (remove_suffix(stem, ".alpha") || remove_suffix(stem, ".lora_alpha")) assign(pairs[stem].alpha);
            else {
                if (native_lora_rejection_.empty()) native_lora_rejection_="unsupported LoRA tensor: "+raw;
                if (strict_targets) throw std::invalid_argument("unsupported LoRA tensor: " + raw);
            }
        }
        size_t adapter_applied = 0;
        for (auto &[stem, pair] : pairs) {
            if (!pair.down && !pair.up) {
                if (native_lora_rejection_.empty()) native_lora_rejection_="orphan LoRA alpha: "+stem;
                require(!strict_targets, "orphan LoRA alpha: " + stem);
                continue;
            }
            require(pair.down && pair.up, "incomplete LoRA pair: " + stem);
            const auto &down = *pair.down, &up = *pair.up;
            require(down.ndim() == 2 && up.ndim() == 2 && down.shape(0) == up.shape(1),
                    "invalid LoRA rank geometry: " + stem);
            if (strict_targets)
                require(down.shape(0) > 0 && down.shape(1) > 0 && up.shape(0) > 0,
                        "LoRA rank and dimensions must be positive: " + stem);
            float scale = adapter.strength;
            std::optional<float> tensor_alpha;
            if (pair.alpha) {
                require(pair.alpha->size() == 1, "LoRA alpha must be scalar: " + stem);
                // item<T>() reads storage as T; it does not convert BF16,
                // FP16 or integer scalar metadata to a floating-point value.
                const auto alpha = mx::astype(*pair.alpha, mx::float32).item<float>();
                require(std::isfinite(alpha), "LoRA alpha must be finite: " + stem);
                tensor_alpha = alpha;
                scale *= alpha / float(down.shape(0));
            }
            require(std::isfinite(scale), "LoRA effective scale must be finite: " + stem);
            if (native_lora_rejection_.empty())
                native_lora_rejection_=metadata.rejection_for(down.shape(0),tensor_alpha);
            auto bind_runtime = [&](const std::string& prefix,const Tensor& selected,
                                    int first,int last) {
                runtime_loras_[prefix].push_back({down,selected,scale,first,last,
                    lora_source_count_+index,lease,lease?ids[index]:std::string{},adapter.role,adapter.strength,{},{}});
            };
            const auto targets = lora_targets(stem);
            const auto applied_before_pair = adapter_applied;
            auto resolve_target_key = [&](const std::string &target) {
                auto key = target.ends_with(".weight") ? target : target + ".weight";
                // FLUX owns a real `to_out.0.weight`; Z-Image's Comfy layout
                // instead calls that same logical projection `out.weight`.
                // Preserve the exact key whenever it exists and use the
                // Z-Image spelling only as a fallback.
                if (!values_.count(key) && target.ends_with(".attention.to_out.0"))
                    key = target.substr(0, target.size() - std::strlen("to_out.0")) +
                          "out.weight";
                return key;
            };
            std::map<std::string, int> target_key_counts;
            for (const auto &target : targets)
                ++target_key_counts[resolve_target_key(target)];
            int offset = 0;
            int64_t consumed_output_rows = 0;
            for (const auto &target : targets) {
                auto key = resolve_target_key(target);
                auto found = values_.find(key);
                if (found != values_.end()) {
                    auto base = found->second;
                    auto prefix = key.substr(0, key.size() - std::strlen(".weight"));
                    const bool packed = quantized(prefix) || convrot(prefix);
                    if (packed && !inference_time) {
                        dequantize({prefix});
                        found = values_.find(key);
                        base = found->second;
                    }
                    const int logical_input = logical_input_width(prefix);
                    require(base.ndim() == 2 && logical_input == down.shape(1),
                            "LoRA input does not match " + target);
                    int rows = base.shape(0);
                    require(offset + rows <= up.shape(0),
                            "LoRA output does not match " + target);
                    auto selected = targets.size() == 1
                                        ? up
                                        : slice_axis(up, 0, offset, offset + rows);
                    offset += rows;
                    consumed_output_rows += rows;
                    if (inference_time) {
                        // If multiple logical targets resolve to one fused
                        // base projection, preserve the adapter's row slice.
                        // Distinct q/k/v projections each have their own
                        // output coordinate system and therefore start at 0.
                        const bool shared_projection = target_key_counts[key] > 1;
                        const int output_start = shared_projection ? offset - rows : 0;
                        const int output_end = shared_projection ? offset : rows;
                        bind_runtime(prefix,selected,output_start,output_end);
                    } else {
                        auto delta = mx::matmul(mx::astype(selected, mx::float32),
                                                mx::astype(down, mx::float32)) *
                                     Tensor(scale, mx::float32);
                        found->second = mx::astype(mx::astype(base, mx::float32) + delta,
                                                   base.dtype());
                        mx::eval(found->second);
                    }
                    ++adapter_applied;
                    continue;
                }

                // Comfy Qwen21 packs the separately trained gate/up projections
                // into [gate; up]. Preserve both low-rank branches separately
                // at inference time: BF16 weight merging is lossy for a
                // distilled adapter, and each branch has its own A matrix.
                std::smatch qwen_mlp;
                if (inference_time && std::regex_match(target, qwen_mlp,
                        std::regex("^transformer_blocks\\.([0-9]+)\\.img_mlp\\.(gate_layer|proj)$"))) {
                    auto prefix = "transformer_blocks." + std::string(qwen_mlp[1]) + ".img_mlp.gate_up";
                    auto fused = values_.find(prefix + ".weight");
                    if (fused != values_.end()) {
                        const auto &base = fused->second;
                        require(base.ndim() == 2 && base.shape(0) == 2 * up.shape(0) &&
                                    logical_input_width(prefix) == down.shape(1),
                                "Qwen21 fused gate/up LoRA geometry does not match " + target);
                        int start = qwen_mlp[2] == "gate_layer" ? 0 : up.shape(0);
                        bind_runtime(prefix,up,start,start+up.shape(0));
                        consumed_output_rows += up.shape(0);
                        ++adapter_applied;
                        continue;
                    }
                }

                // Comfy's Z-Image single-file format stores Q/K/V as one
                // [3*dim, dim] tensor.  Apply ordinary, independently stored
                // LoRA projections to the corresponding in-memory row slice;
                // no merged checkpoint is written to disk.
                std::smatch projection;
                if (std::regex_match(target, projection,
                                     std::regex("^(.+\\.attention)\\.to_([qkv])$"))) {
                    auto fused_prefix = std::string(projection[1]) + ".qkv";
                    const bool packed = quantized(fused_prefix) || convrot(fused_prefix);
                    if (packed && !inference_time)
                        dequantize({fused_prefix});
                    auto fused = values_.find(fused_prefix + ".weight");
                    if (fused == values_.end()) continue;
                    auto base = fused->second;
                    const int logical_input = logical_input_width(fused_prefix);
                    require(base.ndim() == 2 && base.shape(0) % 3 == 0 &&
                                logical_input == down.shape(1),
                            "Z-Image fused QKV geometry does not match " + target);
                    int rows = base.shape(0) / 3;
                    require(up.shape(0) == rows,
                            "Z-Image LoRA output does not match " + target);
                    consumed_output_rows += rows;
                    char which = std::string(projection[2])[0];
                    int begin = which == 'q' ? 0 : (which == 'k' ? rows : 2 * rows);
                    if (inference_time) {
                        bind_runtime(fused_prefix,up,begin,begin+rows);
                        ++adapter_applied;
                        continue;
                    }
                    auto delta = mx::matmul(mx::astype(up, mx::float32),
                                            mx::astype(down, mx::float32)) *
                                 Tensor(scale, mx::float32);
                    auto merged = mx::astype(
                        mx::astype(slice_axis(base, 0, begin, begin + rows), mx::float32) + delta,
                        base.dtype());
                    std::vector<Tensor> pieces;
                    if (begin) pieces.push_back(slice_axis(base, 0, 0, begin));
                    pieces.push_back(merged);
                    if (begin + rows < base.shape(0))
                        pieces.push_back(slice_axis(base, 0, begin + rows, base.shape(0)));
                    fused->second = mx::concatenate(pieces, 0);
                    mx::eval(fused->second);
                    ++adapter_applied;
                }
            }
            if (adapter_applied-applied_before_pair!=targets.size() || consumed_output_rows!=up.shape(0))
                if (native_lora_rejection_.empty()) native_lora_rejection_="LoRA target/output range was not fully consumed: "+stem;
            if (strict_targets) {
                require(adapter_applied - applied_before_pair == targets.size(),
                        "LoRA target did not match all " + role + " weights: " + stem);
                require(consumed_output_rows == up.shape(0),
                        "LoRA output rows do not exactly match target weights: " + stem);
            }
        }
        require(adapter_applied > 0, "LoRA did not match any " + role + " weights: " + adapter.path);
        applied += adapter_applied; event("load_lora", int(index + 1), int(adapters.size()));
    }
    if(lease) {
        // Ensure no path-based/lazy adapter read can escape the verification
        // scope. Only A/B sources are materialized, never dense merged weights.
        std::vector<Tensor> sources;
        if(inference_time)for(const auto &[prefix,entries]:runtime_loras_)
            for(const auto &entry:entries){sources.push_back(entry.down);sources.push_back(entry.up);}
        if(!sources.empty())mx::eval(sources);
        lease->revalidate_after_drain();checkpoint(cancelled);
    }
    lora_source_count_ += adapters.size();
    return applied;
} catch (...) {
    // LoRA deltas replace weight entries as they are materialized.  If a
    // later pair is malformed, allocation fails, or cancellation arrives,
    // retaining those partially modified entries would let a same-identity
    // retry skip fusion and run a corrupt session.  Drop the component so the
    // owning model must reload the immutable base checkpoint before retrying.
    // This is fail-closed without retaining a second full checkpoint-sized
    // rollback copy in unified memory.
    clear();
    throw;
}
Tensor linear(const Tensor &x, const Weights &w, const std::string &p) {
    return w.project(x, p);
}
Tensor silu(const Tensor &x) {
    static auto compiled = mx::compile(
        [](const std::vector<Tensor> &a) { return std::vector<Tensor>{a[0] * mx::sigmoid(a[0])}; },
        true);
    return compiled({x})[0];
}
Tensor rms(const Tensor &x, const Tensor &w, float eps) {
    auto f = mx::astype(x, mx::float32);
    // MLX's fast RMSNorm is a fused Metal primitive.  Keep the former FP32
    // accumulation/weight contract and cast only the final value back to the
    // activation dtype so existing BF16 parity is preserved.
    if (!std::getenv("TURBOCIDER_DISABLE_FUSED_RMSNORM"))
        return mx::astype(mx::fast::rms_norm(f, mx::astype(w, mx::float32), eps),
                          x.dtype());
    return mx::astype(f * mx::rsqrt(mx::mean(mx::square(f), -1, true) + eps) *
                          mx::astype(w, mx::float32),
                      x.dtype());
}
Tensor norm(const Tensor &x) {
    return mx::fast::layer_norm(x, {}, {}, 1e-6f);
}
Tensor slice_axis(const Tensor &x, int axis, int start, int stop) {
    if (axis < 0)
        axis += x.ndim();
    mx::Shape a(x.ndim(), 0), b = x.shape();
    a[axis] = start;
    b[axis] = stop;
    return mx::slice(x, a, b);
}
Tensor heads(const Tensor &x, int n, int d) {
    return mx::transpose(mx::reshape(x, {1, x.shape(1), n, d}), {0, 2, 1, 3});
}
Tensor attend(const Tensor &q, const Tensor &k, const Tensor &v, bool f32,
              const std::optional<Tensor> &mask, bool force_fused,
              const std::string &mask_mode) {
    auto dtype = q.dtype();
    auto a = compatible_sdpa(mx::fast::scaled_dot_product_attention,
        f32 ? mx::astype(q, mx::float32) : q, f32 ? mx::astype(k, mx::float32) : k,
        f32 ? mx::astype(v, mx::float32) : v, 1.f / std::sqrt(float(q.shape(-1))), mask,
        force_fused, mask_mode);
    if (f32)
        a = mx::astype(a, dtype);
    return mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {1, q.shape(2), q.shape(1) * q.shape(3)});
}
Tensor rope_pairs(const Tensor &x, const Tensor &cos, const Tensor &sin) {
    auto f = mx::reshape(mx::astype(x, mx::float32), {1, x.shape(1), x.shape(2), 64, 2});
    auto parts = mx::split(f, 2, -1);
    auto a = mx::squeeze(parts[0], -1), b = mx::squeeze(parts[1], -1);
    auto c = mx::reshape(cos, {1, 1, x.shape(2), 64}), s = mx::reshape(sin, {1, 1, x.shape(2), 64});
    return mx::astype(mx::reshape(mx::stack({a * c - b * s, b * c + a * s}, -1), x.shape()),
                      x.dtype());
}
std::vector<Tensor> rope_pairs_pair(const Tensor &q, const Tensor &k,
                                    const Tensor &cos, const Tensor &sin) {
    require(q.shape() == k.shape() && q.ndim() == 4 && q.shape(-1) % 2 == 0,
            "paired RoPE geometry mismatch");
    require(cos.shape() == sin.shape() && cos.size() == size_t(q.shape(2) * q.shape(3) / 2),
            "paired RoPE frequency geometry mismatch");
    // Rotate Q and K in one native Metal dispatch.  FLUX repeats one
    // [sequence, head_dim / 2] frequency table across all heads, so the
    // modulo maps a flat Q/K pair back to its shared frequency element.
    static auto kernel = mx::fast::metal_kernel(
        "tc_rope_qk", {"q", "k", "cosine", "sine", "pair_count", "frequency_span"},
        {"q_out", "k_out"},
        "uint pair = thread_position_in_grid.x; "
        "if (pair < uint(pair_count)) { "
        "  uint frequency = pair % uint(frequency_span); uint base = pair * 2; "
        "  float c = float(cosine[frequency]); float s = float(sine[frequency]); "
        "  float qa = float(q[base]); float qb = float(q[base + 1]); "
        "  float ka = float(k[base]); float kb = float(k[base + 1]); "
        "  q_out[base] = T(qa * c - qb * s); "
        "  q_out[base + 1] = T(qb * c + qa * s); "
        "  k_out[base] = T(ka * c - kb * s); "
        "  k_out[base + 1] = T(kb * c + ka * s); "
        "}");
    const int pairs = int(q.size() / 2);
    const int frequency_span = q.shape(2) * q.shape(3) / 2;
    return kernel({q, k, cos, sin, Tensor(pairs), Tensor(frequency_span)},
                  {q.shape(), k.shape()}, {q.dtype(), k.dtype()}, {pairs, 1, 1},
                  {256, 1, 1}, {{"T", q.dtype()}}, {}, false, {});
}
std::vector<float> flux_gpu_sigmas(int tokens, int steps) {
    double m200 = .00016927 * tokens + .45666666, mu = m200;
    if (tokens <= 4300) {
        double m10 = 8.73809524e-5 * tokens + 1.89833333;
        double a = (m200 - m10) / 190.;
        mu = a * steps + (m200 - 200. * a);
    }
    auto t = mx::linspace(1., 1. / steps, steps, mx::float32);
    auto e = mx::exp(Tensor(float(mu)));
    auto values = e / (e + mx::power(1.f / t - 1.f, Tensor(1.f)));
    mx::eval(values);
    std::vector<float> result(values.data<float>(), values.data<float>() + steps);
    result.push_back(0);
    return result;
}
Tensor euler_step(const Tensor &x, const Tensor &noise, float dt) {
    if (x.dtype() == mx::float32) {
        static auto step = mx::compile(
            [](const std::vector<Tensor> &a) { return std::vector<Tensor>{a[0] + a[2] * a[1]}; },
            true);
        return step({x, noise, Tensor(dt)})[0];
    }
    // Custom Metal kernel participates in MLX's dependency/allocator system.
    // Keep the reference BF16 multiply rounding before the residual addition.
    static auto kernel =
        mx::fast::metal_kernel("tc_euler", {"x", "noise", "dt", "count"}, {"out"},
                               "uint i = thread_position_in_grid.x; if(i < uint(count)) { T "
                               "product = T(noise[i] * dt); out[i] = T(x[i] + product); }");
    auto d = mx::astype(Tensor(dt), x.dtype());
    return kernel({x, noise, d, Tensor(int(x.size()))}, {x.shape()}, {x.dtype()},
                  {int(x.size()), 1, 1}, {256, 1, 1}, {{"T", x.dtype()}}, {}, false, {})[0];
}
} // namespace tc

namespace tc {
// DispatchQueue is serial but does not guarantee a stable OS thread. Persistent
// tensors need streams valid across callers; execution_mutex serializes access.
void configure_streams() {
    using namespace tc;
    static auto cpu = mx::new_thread_unsafe_stream(mx::Device(mx::Device::cpu));
    static auto gpu = mx::new_thread_unsafe_stream(mx::Device(mx::Device::gpu));
    mx::set_default_stream(cpu);
    mx::set_default_stream(gpu);
    mx::set_default_device(mx::Device(mx::Device::gpu));
}
} // namespace tc
