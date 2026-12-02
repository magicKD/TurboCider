#include "models/wan/checkpoint.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string_view>

namespace {
using namespace tc;

template <class Fn>
void rejects(Fn action, std::string_view expected) {
    try {
        action();
    } catch (const std::exception &error) {
        require(std::string_view(error.what()).find(expected) != std::string_view::npos,
                "unexpected rejection: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("missing rejection: " + std::string(expected));
}

void write_checkpoint(const std::filesystem::path &root) {
    std::filesystem::create_directories(root);
    std::unordered_map<std::string, Tensor> tensors = {
        {"stem.weight", mx::full({2, 64}, 0.25f, mx::float16)},
        {"stem.bias", mx::full({2}, 1.0f, mx::float16)},
    };
    std::ofstream manifest(root / "mlx_dit.json");
    manifest << R"({"format_version":1,"num_blocks":30,"config":{
        "_class_name":"WanTransformer3DModel","num_layers":30,"num_attention_heads":12,
        "attention_head_dim":128,"ffn_dim":8960,"freq_dim":256,"text_dim":4096,
        "in_channels":16,"out_channels":16,"patch_size":[1,2,2],
        "qk_norm":"rms_norm_across_heads","cross_attn_norm":true,"eps":0.000001},
        "quantization":{"mode":"affine","bits":8,"group_size":64},"quantized_keys":{)";
    for (int index = 0; index < 30; ++index) {
        const auto prefix = "blocks." + std::to_string(index) + ".proj";
        const uint32_t word = uint32_t(index + 1) * 0x01010101u;
        tensors.emplace(prefix + ".weight", mx::full({2, 16}, Tensor(word, mx::uint32)));
        tensors.emplace(prefix + ".weight.scales", mx::full({2, 1}, 0.125f, mx::float16));
        tensors.emplace(prefix + ".weight.biases", mx::full({2, 1}, -0.5f, mx::float16));
        tensors.emplace(prefix + ".bias", mx::full({2}, 1.0f, mx::float16));
        if (index) manifest << ',';
        manifest << '"' << prefix << R"(.weight":{"dequantized_dtype":"fp16","has_biases":true})";
    }
    manifest << "}}";
    manifest.close();
    mx::save_safetensors((root / "mlx_dit.safetensors").string(), std::move(tensors), {{"test", "wan"}});
}

void exercise(const std::filesystem::path &root) {
    constexpr size_t fixed_bytes = 2 * 64 * 2 + 2 * 2;
    constexpr size_t block_bytes = 2 * 16 * 4 + 3 * 2 * 2;
    std::atomic<bool> cancelled = false;
    const Event event = [](const std::string &, int, int) {};
    auto lease = streaming::SourceLease::capture({
        {.logical_id = "mlx_dit.json", .path = root / "mlx_dit.json"},
        {.logical_id = "mlx_dit.safetensors", .path = root / "mlx_dit.safetensors"},
    });
    wan::Checkpoint resident;
    resident.load(root, event, cancelled);
    require(resident.bytes() == fixed_bytes + 30 * block_bytes, "invalid resident fixture size");
    wan::Checkpoint streamed;
    rejects([&] { streamed.index_stream(lease, fixed_bytes + block_bytes - 1, event, cancelled); },
            "must cover fixed tensors and one block");
    require(!streamed.streamed(), "budget failure retained a checkpoint index");
    streamed.index_stream(lease, fixed_bytes + block_bytes, event, cancelled);
    require(streamed.bytes() == 0 && streamed.streaming_stats().bytes_read == 0,
            "Wan metadata indexing loaded tensor payload");
    streamed.load_streamed_fixed(event, cancelled);
    require(streamed.bytes() == fixed_bytes, "fixed stage loaded block weights");

    const auto input = mx::ones({1, 64}, mx::float16);
    require(mx::array_equal(resident.linear(input, "stem"), streamed.linear(input, "stem")).item<bool>(),
            "streamed fixed projection differs from resident");
    cancelled = true;
    rejects([&] { streamed.begin_block(0, cancelled); }, "generation cancelled");
    require(streamed.bytes() == fixed_bytes && streamed.streaming_stats().blocks_loaded == 0,
            "cancelled refill published an active block");
    cancelled = false;
    for (int pass = 0; pass < 3; ++pass) {
        for (int index = 0; index < 30; ++index) {
            const auto prefix = "blocks." + std::to_string(index) + ".proj";
            const auto next = "blocks." + std::to_string((index + 1) % 30) + ".proj.weight";
            streamed.begin_block(index, cancelled);
            require(!streamed.has(next) && streamed.bytes() == fixed_bytes + block_bytes,
                    "another block is resident alongside the active block");
            rejects([&] { streamed.begin_block((index + 1) % 30, cancelled); }, "one active block");
            auto actual = streamed.linear(input, prefix);
            auto expected = resident.linear(input, prefix);
            mx::eval(actual, expected);
            streamed.end_block();
            require(mx::array_equal(actual, expected).item<bool>(), "streamed affine projection differs");
            require(!streamed.has(prefix + ".weight") && streamed.bytes() == fixed_bytes,
                    "evaluated block weights were not evicted");
        }
        streamed.validate_stream_source();
    }
    const auto stats = streamed.streaming_stats();
    require(stats.blocks_loaded == 90 && stats.bytes_read == fixed_bytes + 90 * block_bytes &&
                stats.peak_block_bytes == block_bytes, "streaming counters do not match actual block reads");

    std::ofstream weights(root / "mlx_dit.safetensors", std::ios::app | std::ios::binary);
    weights.put('x');
    weights.close();
    rejects([&] { streamed.begin_block(0, cancelled); }, "streaming_source_lease");
    rejects([&] { streamed.validate_stream_source(); }, "streaming_source_lease");
}
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 2, "expected fixture directory");
        const std::filesystem::path root(argv[1]);
        mx::set_default_device(mx::Device::cpu);
        write_checkpoint(root / "cpu");
        exercise(root / "cpu");
        std::cout << "PASS Wan block streaming: CPU affine parity, three passes, budget, cancellation, and source identity\n";
        const char *gpu = std::getenv("TURBOCIDER_TEST_GPU");
        if (gpu && std::string_view(gpu) == "1") {
            require(mx::is_available(mx::Device::gpu), "Metal GPU requested but unavailable");
            mx::set_default_device(mx::Device::gpu);
            write_checkpoint(root / "gpu");
            exercise(root / "gpu");
            std::cout << "PASS Wan block streaming: Metal GPU affine parity and eviction\n";
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
