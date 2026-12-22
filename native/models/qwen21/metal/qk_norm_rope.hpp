#pragma once

#include <mlx/mlx.h>
#include <mlx/fast.h>
#include <cstdint>
#include <stdexcept>

namespace tc::qwen21::metal {
namespace mx = mlx::core;

// Streamed Turbo edits. Preserve the two BF16 rounding boundaries in
// native MLX RMSNorm, followed by the separate FP32 products in rotate().
// As in lora_qkv_prepare.hpp, disable contraction only for the rotation.
// Write head-major K/V with the existing prefix already in place.
inline std::vector<mx::array> prepare_streamed_qkv(
    const mx::array &q, const mx::array &k, const mx::array &v,
    const mx::array &qw, const mx::array &kw, const mx::array &cosine, const mx::array &sine,
    const mx::array *prefix_k = nullptr, const mx::array *prefix_v = nullptr) {
    if (q.ndim() != 3 || q.shape(0) != 1 || q.shape(1) <= 0 || q.shape(2) != 4096 ||
        q.shape() != k.shape() || q.shape() != v.shape() || q.dtype() != mx::bfloat16 ||
        k.dtype() != q.dtype() || v.dtype() != q.dtype() ||
        qw.shape() != mx::Shape{128} || kw.shape() != qw.shape() ||
        qw.dtype() != q.dtype() || kw.dtype() != q.dtype() ||
        cosine.shape() != mx::Shape{q.shape(1), 64} || sine.shape() != cosine.shape() ||
        cosine.dtype() != mx::float32 || sine.dtype() != mx::float32)
        throw std::invalid_argument("Qwen21 streamed QKV geometry or dtype mismatch");
    if (bool(prefix_k) != bool(prefix_v) ||
        (prefix_k && (prefix_k->ndim() != 4 || prefix_k->shape(0) != 1 || prefix_k->shape(1) != 32 ||
                      prefix_k->shape(2) <= 0 || prefix_k->shape(3) != 128 ||
                      prefix_k->shape() != prefix_v->shape() ||
                      prefix_k->dtype() != q.dtype() || prefix_v->dtype() != q.dtype())))
        throw std::invalid_argument("Qwen21 streamed QKV prefix mismatch");
    const int rows = q.shape(1), prefix = prefix_k ? prefix_k->shape(2) : 0;
    if (uint64_t(rows) + prefix > UINT32_MAX / 4096)
        throw std::invalid_argument("Qwen21 streamed QKV index overflow");
    static auto kernel = mx::fast::metal_kernel(
        "tc_qwen21_edit_qkv", {"q", "k", "v", "qw", "kw", "cosine", "sine", "pk", "pv", "n", "prefix"},
        {"qo", "ko", "vo"}, R"metal(
        uint lane = thread_index_in_simdgroup;
        uint task = thread_position_in_grid.x / 32;
        uint row = task / 32, head = task % 32;
        uint total = uint(n) + uint(prefix);
        if (row >= total) return;
        uint kv_dst = (head * total + row) * 128 + lane * 4;
        if (row < uint(prefix)) {
            uint src = (head * uint(prefix) + row) * 128 + lane * 4;
            for (uint i = 0; i < 4; ++i) {
                ko[kv_dst + i] = pk[src + i];
                vo[kv_dst + i] = pv[src + i];
            }
            return;
        }
        uint token = row - uint(prefix);
        uint src = token * 4096 + head * 128 + lane * 4;
        uint q_dst = (head * uint(n) + token) * 128 + lane * 4;
        float qx[4], kx[4], qs = 0.0f, ks = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            qx[i] = float(q[src + i]);
            kx[i] = float(k[src + i]);
            qs += qx[i] * qx[i];
            ks += kx[i] * kx[i];
            vo[kv_dst + i] = v[src + i];
        }
        float qi = metal::precise::rsqrt(simd_sum(qs) / 128.0f + 1e-6f);
        float ki = metal::precise::rsqrt(simd_sum(ks) / 128.0f + 1e-6f);
        for (uint i = 0; i < 4; ++i) {
            uint d = lane * 4 + i;
            qx[i] = float(T(float(T(qx[i] * qi)) * float(qw[d])));
            kx[i] = float(T(float(T(kx[i] * ki)) * float(kw[d])));
        }
        {
#pragma clang fp contract(off)
            for (uint i = 0; i < 4; i += 2) {
                uint pos = token * 64 + lane * 2 + i / 2;
                float c = cosine[pos], s = sine[pos];
                qo[q_dst + i]     = T(qx[i] * c - qx[i + 1] * s);
                qo[q_dst + i + 1] = T(qx[i] * s + qx[i + 1] * c);
                ko[kv_dst + i]     = T(kx[i] * c - kx[i + 1] * s);
                ko[kv_dst + i + 1] = T(kx[i] * s + kx[i + 1] * c);
            }
        }
        )metal");
    // Empty prefill prefix uses existing buffers as unread arguments. Dynamic
    // lengths keep new text/reference geometries on the same Metal pipeline.
    const mx::Shape kv_shape{1, 32, rows + prefix, 128};
    return kernel({q, k, v, qw, kw, cosine, sine, prefix_k ? *prefix_k : k, prefix_v ? *prefix_v : v,
                   mx::array(rows), mx::array(prefix)},
                  {{1, 32, rows, 128}, kv_shape, kv_shape}, {q.dtype(), k.dtype(), v.dtype()},
                  {(rows + prefix) * 32 * 32, 1, 1}, {128, 1, 1}, {{"T", q.dtype()}}, {}, false, {});
}

// One SIMD group handles one 128-channel Q/K head. Consume the token-major
// projection directly, and emit the head-major layout required by SDPA.
// Preserve the activation-dtype rounding between RMSNorm and RoPE.
inline std::vector<mx::array> prepare_qk(const mx::array &q, const mx::array &k,
                                         const mx::array &qw, const mx::array &kw,
                                         const mx::array &cos, const mx::array &sin,
                                         float epsilon) {
    if (q.shape() != k.shape() || q.ndim() != 3 || q.shape(0) != 1 || q.shape(2) != 4096 ||
        qw.shape() != mx::Shape{128} || kw.shape() != mx::Shape{128} ||
        cos.shape() != mx::Shape{q.shape(1), 64} || sin.shape() != cos.shape() ||
        q.dtype() != k.dtype() || q.dtype() != qw.dtype() || q.dtype() != kw.dtype() ||
        q.dtype() != mx::bfloat16 || cos.dtype() != mx::float32 ||
        sin.dtype() != mx::float32 || epsilon != 1e-6f)
        throw std::invalid_argument("Qwen21 fused Q/K norm/RoPE geometry or dtype mismatch");
    static auto kernel = mx::fast::metal_kernel(
        "tc_qwen21_qk_norm_rope", {"q", "k", "qw", "kw", "cos", "sin"},
        {"q_out", "k_out"}, R"metal(
        uint lane = thread_index_in_simdgroup;
        uint task = thread_position_in_grid.x / 32;
        if (task >= N * 32) return;
        uint token = task / 32;
        uint head = task % 32;
        uint src = token * 4096 + head * 128;
        uint dst = (head * N + token) * 128;
        float qx[4], kx[4];
        float qs = 0.0f, ks = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            uint d = lane * 4 + i;
            qx[i] = float(q[src + d]);
            kx[i] = float(k[src + d]);
            qs += qx[i] * qx[i];
            ks += kx[i] * kx[i];
        }
        float qi = metal::precise::rsqrt(simd_sum(qs) / 128.0f + 1e-6f);
        float ki = metal::precise::rsqrt(simd_sum(ks) / 128.0f + 1e-6f);
        for (uint i = 0; i < 4; ++i) {
            uint d = lane * 4 + i;
            qx[i] = float(T((qx[i] * qi) * float(qw[d])));
            kx[i] = float(T((kx[i] * ki) * float(kw[d])));
        }
        for (uint i = 0; i < 4; i += 2) {
            uint d = lane * 4 + i;
            float c = float(cos[token * 64 + d / 2]);
            float s = float(sin[token * 64 + d / 2]);
            q_out[dst + d] = T(qx[i] * c - qx[i + 1] * s);
            q_out[dst + d + 1] = T(qx[i + 1] * c + qx[i] * s);
            k_out[dst + d] = T(kx[i] * c - kx[i + 1] * s);
            k_out[dst + d + 1] = T(kx[i + 1] * c + kx[i] * s);
        }
        )metal");
    const int n = q.shape(1);
    const mx::Shape shape{1, 32, n, 128};
    return kernel({q, k, qw, kw, cos, sin}, {shape, shape}, {q.dtype(), k.dtype()},
                  {n * 32 * 32, 1, 1}, {128, 1, 1},
                  {{"T", q.dtype()}, {"N", n}}, {}, false, {});
}
} // namespace tc::qwen21::metal
