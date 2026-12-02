#pragma once

#include "../../components/weights/affine.hpp"
#include "../../runtime/streaming/source_lease.hpp"

namespace tc::wan {

struct DiTConfig {
    int heads = 12;
    int head_dim = 128;
    int layers = 30;
    int ffn_dim = 8960;
    int frequency_dim = 256;
    int text_dim = 4096;
    int channels = 16;
    std::vector<int> patch = {1, 2, 2};
    float epsilon = 1e-6f;
    int hidden() const { return heads * head_dim; }
};

struct StreamingStats {
    size_t blocks_loaded = 0;
    size_t bytes_read = 0;
    size_t peak_block_bytes = 0;
};

// Native loader for the version-1 MLX Wan checkpoint. Conversion from upstream
// weights is an offline concern. Loading never imports Python or downloads data.
class Checkpoint {
    struct Stream;
    std::unordered_map<std::string, Tensor> arrays_;
    std::unordered_map<std::string, components::AffineMatrix> quantized_;
    std::unique_ptr<Stream> stream_;
    DiTConfig config_;

  public:
    Checkpoint();
    ~Checkpoint();
    void load(const std::filesystem::path &root, const Event &, std::atomic<bool> &);
    void index_stream(std::shared_ptr<const streaming::SourceLease>, uint64_t budget_bytes,
                      const Event &, std::atomic<bool> &);
    void load_streamed_fixed(const Event &, std::atomic<bool> &);
    bool streamed() const { return bool(stream_); }
    void begin_block(int, std::atomic<bool> &);
    void end_block();
    void validate_stream_source() const;
    StreamingStats streaming_stats() const;
    const DiTConfig &config() const { return config_; }
    const Tensor &at(const std::string &) const;
    bool has(const std::string &) const;
    Tensor linear(const Tensor &, const std::string &) const;
    const components::AffineMatrix &affine(const std::string &) const;
    size_t bytes() const;
    void clear();
};

} // namespace tc::wan
