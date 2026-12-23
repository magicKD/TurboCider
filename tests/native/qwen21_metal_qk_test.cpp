#include "../../native/models/qwen21/metal/qk_norm_rope.hpp"
#include "../../native/backends/mlx.hpp"
#include <cmath>
#include <cstring>
#include <iostream>

namespace mx = tc::mx;

static void require_exact(const mx::array &expected, const mx::array &actual) {
    auto a = mx::contiguous(expected), b = mx::contiguous(actual);
    mx::eval(a, b);
    tc::require(a.shape() == b.shape() && a.dtype() == b.dtype() &&
                std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) == 0,
                "Qwen21 streamed QKV changed BF16 bits or layout");
}

int main() {
    try {
        tc::configure_streams();
        mx::set_cache_limit(128ull << 20);
        // Include the 4096-token decode and odd and maximum prompt lengths
        // for a 1024px target with a 512px reference.
        for (int n : {17, 1024, 1048, 2178, 3202, 4226, 4096, 4120, 4608, 5095, 5147, 5632}) {
            auto q = mx::astype(mx::random::normal({1, n, 4096}, mx::float32,
                                mx::random::key(n)), mx::bfloat16);
            auto k = mx::astype(mx::random::normal({1, n, 4096}, mx::float32,
                                mx::random::key(n + 77)), mx::bfloat16);
            auto qw = mx::full({128}, 1.f, mx::bfloat16);
            auto kw = mx::full({128}, .75f, mx::bfloat16);
            auto phase = mx::reshape(mx::arange(0, n * 64, mx::float32) / 133.f, {n, 64});
            auto cosine = mx::cos(phase), sine = mx::sin(phase);
            auto qq = mx::fast::rms_norm(tc::heads(q, 32, 128), qw, 1e-6f);
            auto kk = mx::fast::rms_norm(tc::heads(k, 32, 128), kw, 1e-6f);
            {
                // Nonconstant weights expose the BF16 boundary before gamma.
                auto random = [n](mx::Shape shape, int seed) {
                    return mx::astype(mx::random::normal(shape, mx::float32,
                                      mx::random::key(n + seed)), mx::bfloat16);
                };
                auto wq = random({128}, 7), wk = random({128}, 8), v = random(q.shape(), 9);
                auto rotate = [&](const mx::array &x, const mx::array &weight) {
                    auto norm = mx::fast::rms_norm(tc::heads(x, 32, 128), weight, 1e-6f);
                    return tc::rope_pairs(norm, cosine, sine);
                };
                auto qr = rotate(q, wq), kr = rotate(k, wk), vr = tc::heads(v, 32, 128);
                auto actual = tc::qwen21::metal::prepare_streamed_qkv(q, k, v, wq, wk, cosine, sine);
                require_exact(qr, actual.at(0));
                require_exact(kr, actual.at(1));
                require_exact(vr, actual.at(2));
                if (n == 4096) {
                    for (int rows : {999, 1051, 1536}) {
                        auto pk = random({1, 32, rows, 128}, 30);
                        auto pv = random(pk.shape(), 31);
                        auto joined = tc::qwen21::metal::prepare_streamed_qkv(
                            q, k, v, wq, wk, cosine, sine, &pk, &pv);
                        require_exact(qr, joined.at(0));
                        require_exact(mx::concatenate({pk, kr}, 2), joined.at(1));
                        require_exact(mx::concatenate({pv, vr}, 2), joined.at(2));
                    }
                }
                if (n == 17) {
                    bool rejected = false;
                    try {
                        tc::qwen21::metal::prepare_streamed_qkv(q, k, v, qw, kw, cosine, mx::astype(sine, mx::bfloat16));
                    } catch (const std::invalid_argument &) { rejected = true; }
                    tc::require(rejected, "Qwen21 streamed QKV accepted non-FP32 phase");
                    rejected = false;
                    try {
                        tc::qwen21::metal::prepare_streamed_qkv(q, k, v, qw, kw, cosine, sine, &kr);
                    } catch (const std::invalid_argument &) { rejected = true; }
                    tc::require(rejected, "Qwen21 streamed QKV accepted an unpaired prefix");
                }
            }
            auto expected = tc::rope_pairs_pair(qq, kk, cosine, sine);
            auto actual = tc::qwen21::metal::prepare_qk(q, k, qw, kw, cosine, sine, 1e-6f);
            tc::require(actual.size() == 2 && actual[0].shape() == expected[0].shape() &&
                        actual[0].dtype() == mx::bfloat16, "Qwen21 fused Q/K shape or dtype mismatch");
            for (int part = 0; part < 2; ++part) {
                auto a = mx::astype(actual[part], mx::float32);
                auto b = mx::astype(expected[part], mx::float32);
                mx::eval(a, b);
                auto rel = mx::sqrt(mx::sum(mx::square(a - b)) /
                                    mx::sum(mx::square(b))).item<float>();
                tc::require(std::isfinite(rel) && rel < .01f, "Qwen21 fused Q/K norm-RoPE error too large");
                std::cout << "n=" << n << " part=" << part << " relative_l2=" << rel << '\n';
            }
        }
        std::cout << "PASS Qwen21 fused Q/K RMSNorm-RoPE and exact streamed QKV with prefix\n";
        return 0;
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
