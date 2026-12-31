#include "nemochonk-rl-baton.cuh"
#include "nemochonk-rl-ops.cuh"
#include "volta-rl-bwd-ops.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

static __global__ void k_nb_f32_to_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        const float4 v = *reinterpret_cast<const float4 *>(src + i4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t *>(&b0);
        out.y = *reinterpret_cast<const uint32_t *>(&b1);
        *reinterpret_cast<uint2 *>(dst + i4) = out;
#else
        dst[i4 + 0] = __float2bfloat16_rn(v.x);
        dst[i4 + 1] = __float2bfloat16_rn(v.y);
        dst[i4 + 2] = __float2bfloat16_rn(v.z);
        dst[i4 + 3] = __float2bfloat16_rn(v.w);
#endif
    } else {
        for (int64_t i = i4; i < N; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

static __global__ void k_nb_bf16_to_f32(const __nv_bfloat16 * __restrict__ src, float * __restrict__ dst, int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(src + i4);
        float4 out;
        out.x = __uint_as_float(raw.x << 16);
        out.y = __uint_as_float(raw.x & 0xFFFF0000u);
        out.z = __uint_as_float(raw.y << 16);
        out.w = __uint_as_float(raw.y & 0xFFFF0000u);
        *reinterpret_cast<float4 *>(dst + i4) = out;
    } else {
        for (int64_t i = i4; i < N; ++i) dst[i] = __bfloat162float(src[i]);
    }
}

static __global__ void k_nb_f32_to_bf16_split_pair(
        const float * __restrict__ src,
        __nv_bfloat16 * __restrict__ dst_pair,
        int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        const float4 v = *reinterpret_cast<const float4 *>(src + i4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        const float2 f0 = __bfloat1622float2(h0);
        const float2 f1 = __bfloat1622float2(h1);
        const __nv_bfloat162 l0 = __floats2bfloat162_rn(v.x - f0.x, v.y - f0.y);
        const __nv_bfloat162 l1 = __floats2bfloat162_rn(v.z - f1.x, v.w - f1.y);
        uint2 out_hi, out_lo;
        out_hi.x = *reinterpret_cast<const uint32_t *>(&h0);
        out_hi.y = *reinterpret_cast<const uint32_t *>(&h1);
        out_lo.x = *reinterpret_cast<const uint32_t *>(&l0);
        out_lo.y = *reinterpret_cast<const uint32_t *>(&l1);
        *reinterpret_cast<uint2 *>(dst_pair + i4)     = out_hi;
        *reinterpret_cast<uint2 *>(dst_pair + N + i4) = out_lo;
#else
        const __nv_bfloat16 h0 = __float2bfloat16_rn(v.x), h1 = __float2bfloat16_rn(v.y);
        const __nv_bfloat16 h2 = __float2bfloat16_rn(v.z), h3 = __float2bfloat16_rn(v.w);
        dst_pair[i4 + 0] = h0; dst_pair[N + i4 + 0] = __float2bfloat16_rn(v.x - __bfloat162float(h0));
        dst_pair[i4 + 1] = h1; dst_pair[N + i4 + 1] = __float2bfloat16_rn(v.y - __bfloat162float(h1));
        dst_pair[i4 + 2] = h2; dst_pair[N + i4 + 2] = __float2bfloat16_rn(v.z - __bfloat162float(h2));
        dst_pair[i4 + 3] = h3; dst_pair[N + i4 + 3] = __float2bfloat16_rn(v.w - __bfloat162float(h3));
#endif
    } else {
        for (int64_t i = i4; i < N; ++i) {
            const float v = src[i];
            const __nv_bfloat16 hi = __float2bfloat16_rn(v);
            dst_pair[i]     = hi;
            dst_pair[N + i] = __float2bfloat16_rn(v - __bfloat162float(hi));
        }
    }
}

static __global__ void k_nb_sum_split_pair_vec4(
        const float * src_pair,
        float       * dst,
        int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        const float4 a = *reinterpret_cast<const float4 *>(src_pair + i4);
        const float4 b = *reinterpret_cast<const float4 *>(src_pair + N + i4);
        *reinterpret_cast<float4 *>(dst + i4) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else {
        for (int64_t i = i4; i < N; ++i) dst[i] = src_pair[i] + src_pair[N + i];
    }
}

static __global__ void k_nb_sum_split_pair_add_vec4(
        const float * src_pair,
        float       * dst,
        float         beta,
        int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        const float4 a = *reinterpret_cast<const float4 *>(src_pair + i4);
        const float4 b = *reinterpret_cast<const float4 *>(src_pair + N + i4);
        const float4 d = *reinterpret_cast<const float4 *>(dst + i4);
        *reinterpret_cast<float4 *>(dst + i4) = make_float4(
            fmaf(beta, d.x, a.x + b.x), fmaf(beta, d.y, a.y + b.y),
            fmaf(beta, d.z, a.z + b.z), fmaf(beta, d.w, a.w + b.w));
    } else {
        for (int64_t i = i4; i < N; ++i) dst[i] = fmaf(beta, dst[i], src_pair[i] + src_pair[N + i]);
    }
}

static inline void nb_launch_f32_to_bf16_split_pair(const float * src, __nv_bfloat16 * dst_pair, int64_t N, cudaStream_t stream) {
    const int64_t n4 = (N + 3) >> 2;
    k_nb_f32_to_bf16_split_pair<<<int((n4 + 255) / 256), 256, 0, stream>>>(src, dst_pair, N);
}

static __global__ void k_nb_round_f8_e4m3_inplace(float * __restrict__ dst, int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        float4 v = *reinterpret_cast<const float4 *>(dst + i4);
        v.x = ggml_cuda_f8_e4m3_to_fp32(ggml_cuda_fp32_to_f8_e4m3(v.x));
        v.y = ggml_cuda_f8_e4m3_to_fp32(ggml_cuda_fp32_to_f8_e4m3(v.y));
        v.z = ggml_cuda_f8_e4m3_to_fp32(ggml_cuda_fp32_to_f8_e4m3(v.z));
        v.w = ggml_cuda_f8_e4m3_to_fp32(ggml_cuda_fp32_to_f8_e4m3(v.w));
        *reinterpret_cast<float4 *>(dst + i4) = v;
    } else {
        for (int64_t i = i4; i < N; ++i) {
            dst[i] = ggml_cuda_f8_e4m3_to_fp32(ggml_cuda_fp32_to_f8_e4m3(dst[i]));
        }
    }
}

static inline void nb_launch_round_f8_e4m3_inplace(float * dst, int64_t N, cudaStream_t stream) {
    if (N <= 0) return;
    const int64_t n4 = (N + 3) >> 2;
    k_nb_round_f8_e4m3_inplace<<<int((n4 + 255) / 256), 256, 0, stream>>>(dst, N);
}

static __global__ void k_nb_round_f16_inplace(float * __restrict__ dst, int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        float4 v = *reinterpret_cast<const float4 *>(dst + i4);
        v.x = __half2float(__float2half_rn(v.x));
        v.y = __half2float(__float2half_rn(v.y));
        v.z = __half2float(__float2half_rn(v.z));
        v.w = __half2float(__float2half_rn(v.w));
        *reinterpret_cast<float4 *>(dst + i4) = v;
    } else {
        for (int64_t i = i4; i < N; ++i) {
            dst[i] = __half2float(__float2half_rn(dst[i]));
        }
    }
}

static inline void nb_launch_round_f16_inplace(float * dst, int64_t N, cudaStream_t stream) {
    if (N <= 0) return;
    const int64_t n4 = (N + 3) >> 2;
    k_nb_round_f16_inplace<<<int((n4 + 255) / 256), 256, 0, stream>>>(dst, N);
}

static inline void nb_launch_sum_split_pair(const float * src_pair, float * dst, int64_t N, cudaStream_t stream) {
    const int64_t n4 = (N + 3) >> 2;
    k_nb_sum_split_pair_vec4<<<int((n4 + 255) / 256), 256, 0, stream>>>(src_pair, dst, N);
}

static inline void nb_launch_sum_split_pair_add(const float * src_pair, float * dst, float beta, int64_t N, cudaStream_t stream) {
    const int64_t n4 = (N + 3) >> 2;
    k_nb_sum_split_pair_add_vec4<<<int((n4 + 255) / 256), 256, 0, stream>>>(src_pair, dst, beta, N);
}

static inline void nb_launch_f32_to_bf16(const float * src, __nv_bfloat16 * dst, int64_t N, cudaStream_t stream) {
    const int64_t n4 = (N + 3) >> 2;
    k_nb_f32_to_bf16<<<int((n4 + 255) / 256), 256, 0, stream>>>(src, dst, N);
}

static __device__ __forceinline__ float nb_fast_tanhf_b(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

static __global__ void k_nb_bf16_to_f32_relu2_clamp_fwd(
        const __nv_bfloat16 * __restrict__ src_bf16,
        float               * __restrict__ u_out,
        float               * __restrict__ a_out,
        int64_t N, float limit) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    auto fn = [limit] __device__ (float xv) -> float {
        if (xv <= 0.0f) return 0.0f;
        if (limit > 0.0f) { const float z = limit * nb_fast_tanhf_b(xv / limit); return z * z; }
        return xv * xv;
    };
    if (i4 + 3 < N) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(src_bf16 + i4);
        const float4 u = make_float4(
            __uint_as_float(raw.x << 16),
            __uint_as_float(raw.x & 0xFFFF0000u),
            __uint_as_float(raw.y << 16),
            __uint_as_float(raw.y & 0xFFFF0000u));
        *reinterpret_cast<float4 *>(u_out + i4) = u;
        *reinterpret_cast<float4 *>(a_out + i4) = make_float4(fn(u.x), fn(u.y), fn(u.z), fn(u.w));
    } else {
        for (int64_t i = i4; i < N; ++i) {
            const float u = __bfloat162float(src_bf16[i]);
            u_out[i] = u;
            a_out[i] = fn(u);
        }
    }
}

static inline void nb_launch_bf16_to_f32(const __nv_bfloat16 * src, float * dst, int64_t N, cudaStream_t stream) {
    const int64_t n4 = (N + 3) >> 2;
    k_nb_bf16_to_f32<<<int((n4 + 255) / 256), 256, 0, stream>>>(src, dst, N);
}

static inline void nb_launch_bf16_to_f32_relu2_clamp(const __nv_bfloat16 * src, float * u_out, float * a_out, int64_t N, float limit, cudaStream_t stream) {
    const int64_t n4 = (N + 3) >> 2;
    k_nb_bf16_to_f32_relu2_clamp_fwd<<<int((n4 + 255) / 256), 256, 0, stream>>>(src, u_out, a_out, N, limit);
}

static __device__ __forceinline__ float nb_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float nb_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// ===========================================================================
// 1. Embeddings, mHC 3-Stream Hyper-Connections, RMSNorm, LayerNorm, ReLU^2
// ===========================================================================

static __global__ void k_nb_embed_bf16_init_streams(
        const uint16_t * __restrict__ tok_embd,
        const int32_t  * __restrict__ ids,
        float          * __restrict__ S, // [T, 3, D]
        int T, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const int tok = ids[t];
    const float v = __uint_as_float(uint32_t(tok_embd[size_t(tok) * D + d]) << 16);
    S[(size_t(t) * 3 + 0) * D + d] = v;
    S[(size_t(t) * 3 + 1) * D + d] = v;
    S[(size_t(t) * 3 + 2) * D + d] = v;
}

static __global__ void k_nb_mm_overwrite_streams(
        const float * __restrict__ embd_f32,
        const half  * __restrict__ embd_f16,
        float       * __restrict__ S,
        int pos0, int n_tok, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tok || d >= D) return;
    const float v = embd_f32 ? embd_f32[size_t(t) * D + d] : __half2float(embd_f16[size_t(t) * D + d]);
    const int dst_t = pos0 + t;
    S[(size_t(dst_t) * 3 + 0) * D + d] = v;
    S[(size_t(dst_t) * 3 + 1) * D + d] = v;
    S[(size_t(dst_t) * 3 + 2) * D + d] = v;
}

static __global__ void k_nb_mhc_read_fwd(
        const float * __restrict__ S, // [T, 3, D]
        const float * __restrict__ w, // [3]
        float       * __restrict__ out, // [T, D]
        int T, int D) {
    const int d4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int t  = blockIdx.y;
    if (t >= T || d4 >= D) return;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const size_t base = size_t(t) * 3 * D + d4;
    if (d4 + 3 < D) {
        const float4 s0 = *reinterpret_cast<const float4 *>(S + base);
        const float4 s1 = *reinterpret_cast<const float4 *>(S + base + D);
        const float4 s2 = *reinterpret_cast<const float4 *>(S + base + 2 * D);
        *reinterpret_cast<float4 *>(out + size_t(t) * D + d4) = make_float4(
            w0 * s0.x + w1 * s1.x + w2 * s2.x,
            w0 * s0.y + w1 * s1.y + w2 * s2.y,
            w0 * s0.z + w1 * s1.z + w2 * s2.z,
            w0 * s0.w + w1 * s1.w + w2 * s2.w);
    } else {
        for (int i = 0; d4 + i < D; ++i) {
            out[size_t(t) * D + d4 + i] = w0 * S[base + i] + w1 * S[base + D + i] + w2 * S[base + 2 * D + i];
        }
    }
}

static __global__ void k_nb_mhc_read_bwd_add(
        const float * __restrict__ d_out, // [T, D]
        const float * __restrict__ w,     // [3]
        float       * __restrict__ dS,    // [T, 3, D] (accumulated in-place!)
        int T, int D, bool overwrite) {
    const int d4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int t  = blockIdx.y;
    if (t >= T || d4 >= D) return;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const size_t base = size_t(t) * 3 * D + d4;
    if (d4 + 3 < D) {
        const float4 g = *reinterpret_cast<const float4 *>(d_out + size_t(t) * D + d4);
        if (overwrite) {
            *reinterpret_cast<float4 *>(dS + base)         = make_float4(w0 * g.x, w0 * g.y, w0 * g.z, w0 * g.w);
            *reinterpret_cast<float4 *>(dS + base + D)     = make_float4(w1 * g.x, w1 * g.y, w1 * g.z, w1 * g.w);
            *reinterpret_cast<float4 *>(dS + base + 2 * D) = make_float4(w2 * g.x, w2 * g.y, w2 * g.z, w2 * g.w);
        } else {
            float4 s0 = *reinterpret_cast<const float4 *>(dS + base);
            float4 s1 = *reinterpret_cast<const float4 *>(dS + base + D);
            float4 s2 = *reinterpret_cast<const float4 *>(dS + base + 2 * D);
            *reinterpret_cast<float4 *>(dS + base)         = make_float4(fmaf(w0, g.x, s0.x), fmaf(w0, g.y, s0.y), fmaf(w0, g.z, s0.z), fmaf(w0, g.w, s0.w));
            *reinterpret_cast<float4 *>(dS + base + D)     = make_float4(fmaf(w1, g.x, s1.x), fmaf(w1, g.y, s1.y), fmaf(w1, g.z, s1.z), fmaf(w1, g.w, s1.w));
            *reinterpret_cast<float4 *>(dS + base + 2 * D) = make_float4(fmaf(w2, g.x, s2.x), fmaf(w2, g.y, s2.y), fmaf(w2, g.z, s2.z), fmaf(w2, g.w, s2.w));
        }
    } else {
        for (int i = 0; d4 + i < D; ++i) {
            const float g = d_out[size_t(t) * D + d4 + i];
            if (overwrite) { dS[base + i] = w0 * g; dS[base + D + i] = w1 * g; dS[base + 2 * D + i] = w2 * g; }
            else           { dS[base + i] += w0 * g; dS[base + D + i] += w1 * g; dS[base + 2 * D + i] += w2 * g; }
        }
    }
}

static __global__ void k_nb_mhc_write_fwd(
        const float * __restrict__ S_in,  // [T, 3, D]
        const float * __restrict__ mix,   // [3, 3] (s_out * 3 + s_in)
        const float * __restrict__ w,     // [3]
        const float * __restrict__ u,     // [T, D]
        float       * __restrict__ S_out, // [T, 3, D]
        int T, int D) {
    const int d4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int t  = blockIdx.y;
    if (t >= T || d4 >= D) return;
    const size_t base = size_t(t) * 3 * D + d4;
    if (d4 + 3 < D) {
        const float4 s0 = *reinterpret_cast<const float4 *>(S_in + base);
        const float4 s1 = *reinterpret_cast<const float4 *>(S_in + base + D);
        const float4 s2 = *reinterpret_cast<const float4 *>(S_in + base + 2 * D);
        const float4 uv = *reinterpret_cast<const float4 *>(u + size_t(t) * D + d4);
#pragma unroll
        for (int so = 0; so < 3; ++so) {
            const float m0 = mix[so * 3 + 0], m1 = mix[so * 3 + 1], m2 = mix[so * 3 + 2], ws = w[so];
            *reinterpret_cast<float4 *>(S_out + base + size_t(so) * D) = make_float4(
                m0 * s0.x + m1 * s1.x + m2 * s2.x + ws * uv.x,
                m0 * s0.y + m1 * s1.y + m2 * s2.y + ws * uv.y,
                m0 * s0.z + m1 * s1.z + m2 * s2.z + ws * uv.z,
                m0 * s0.w + m1 * s1.w + m2 * s2.w + ws * uv.w);
        }
    } else {
        for (int i = 0; d4 + i < D; ++i) {
            const float s0 = S_in[base + i], s1 = S_in[base + D + i], s2 = S_in[base + 2 * D + i], uv = u[size_t(t) * D + d4 + i];
#pragma unroll
            for (int so = 0; so < 3; ++so)
                S_out[base + size_t(so) * D + i] = mix[so * 3 + 0] * s0 + mix[so * 3 + 1] * s1 + mix[so * 3 + 2] * s2 + w[so] * uv;
        }
    }
}

static __global__ void k_nb_mhc_write_bwd(
        const float * __restrict__ dS_out, // [T, 3, D]
        const float * __restrict__ mix,    // [3, 3]
        const float * __restrict__ w,      // [3]
        float       * __restrict__ dS_in,  // [T, 3, D]
        float       * __restrict__ du,     // [T, D]
        int T, int D) {
    const int d4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int t  = blockIdx.y;
    if (t >= T || d4 >= D) return;
    const size_t base = size_t(t) * 3 * D + d4;
    if (d4 + 3 < D) {
        const float4 g0 = *reinterpret_cast<const float4 *>(dS_out + base);
        const float4 g1 = *reinterpret_cast<const float4 *>(dS_out + base + D);
        const float4 g2 = *reinterpret_cast<const float4 *>(dS_out + base + 2 * D);
#pragma unroll
        for (int si = 0; si < 3; ++si) {
            const float m0 = mix[0 * 3 + si], m1 = mix[1 * 3 + si], m2 = mix[2 * 3 + si];
            *reinterpret_cast<float4 *>(dS_in + base + size_t(si) * D) = make_float4(
                m0 * g0.x + m1 * g1.x + m2 * g2.x,
                m0 * g0.y + m1 * g1.y + m2 * g2.y,
                m0 * g0.z + m1 * g1.z + m2 * g2.z,
                m0 * g0.w + m1 * g1.w + m2 * g2.w);
        }
        const float w0 = w[0], w1 = w[1], w2 = w[2];
        *reinterpret_cast<float4 *>(du + size_t(t) * D + d4) = make_float4(
            w0 * g0.x + w1 * g1.x + w2 * g2.x,
            w0 * g0.y + w1 * g1.y + w2 * g2.y,
            w0 * g0.z + w1 * g1.z + w2 * g2.z,
            w0 * g0.w + w1 * g1.w + w2 * g2.w);
    } else {
        for (int i = 0; d4 + i < D; ++i) {
            const float g0 = dS_out[base + i], g1 = dS_out[base + D + i], g2 = dS_out[base + 2 * D + i];
#pragma unroll
            for (int si = 0; si < 3; ++si)
                dS_in[base + size_t(si) * D + i] = mix[0 * 3 + si] * g0 + mix[1 * 3 + si] * g1 + mix[2 * 3 + si] * g2;
            du[size_t(t) * D + d4 + i] = w[0] * g0 + w[1] * g1 + w[2] * g2;
        }
    }
}

static __global__ void k_nb_rmsnorm_fwd(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float       * __restrict__ y,
        int T, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * xr = x + size_t(t) * D;
    float s2 = 0.0f;
    const int D4 = D >> 2;
    const float4 * xr4 = reinterpret_cast<const float4 *>(xr);
    for (int i = tid; i < D4; i += blockDim.x) {
        const float4 v = xr4[i];
        s2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s2))));
    }
    s2 = nb_warp_sum(s2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float r = sm[0];
    float4 * yr4 = reinterpret_cast<float4 *>(y + size_t(t) * D);
    if (w) {
        const float4 * wr4 = reinterpret_cast<const float4 *>(w);
        for (int i = tid; i < D4; i += blockDim.x) {
            const float4 v = xr4[i];
            const float4 g = wr4[i];
            yr4[i] = make_float4(v.x * r * g.x, v.y * r * g.y, v.z * r * g.z, v.w * r * g.w);
        }
    } else {
        for (int i = tid; i < D4; i += blockDim.x) {
            const float4 v = xr4[i];
            yr4[i] = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
        }
    }
}

static __global__ void k_nb_layernorm_fwd(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ b,
        float       * __restrict__ y,
        int T, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * xr = x + size_t(t) * D;
    float s1 = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) s1 += xr[d];
    s1 = nb_warp_sum(s1);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) sm[0] = tot / float(D);
    }
    __syncthreads();
    const float mean = sm[0];
    float s2 = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float df = xr[d] - mean;
        s2 += df * df;
    }
    s2 = nb_warp_sum(s2);
    if (lane == 0) sm[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float r = sm[0];
    float * yr = y + size_t(t) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = (xr[d] - mean) * r;
        if (w) v *= w[d];
        if (b) v += b[d];
        yr[d] = v;
    }
}

// Soft-tanh-clamped ReLU^2 matching llama-graph.cpp build_relu_clamp + ggml_sqr:
//   z = limit * tanh(x / limit)
//   y = (z > 0) ? z * z : 0
static __global__ void k_nb_relu2_clamp_fwd(
        const float * __restrict__ x,
        float       * __restrict__ y,
        int64_t N, float limit) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    auto fn = [limit] __device__ (float xv) -> float {
        if (xv <= 0.0f) return 0.0f;
        if (limit > 0.0f) { const float z = limit * nb_fast_tanhf_b(xv / limit); return z * z; }
        return xv * xv;
    };
    if (i4 + 3 < N) {
        const float4 v = *reinterpret_cast<const float4 *>(x + i4);
        *reinterpret_cast<float4 *>(y + i4) = make_float4(fn(v.x), fn(v.y), fn(v.z), fn(v.w));
    } else {
        for (int64_t i = i4; i < N; ++i) y[i] = fn(x[i]);
    }
}

static __global__ void k_nb_relu2_clamp_bwd(
        const float * __restrict__ x,
        const float * __restrict__ dY,
        float       * __restrict__ dX,
        int64_t N, float limit) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    auto fn = [limit] __device__ (float xv, float dy) -> float {
        if (xv <= 0.0f) return 0.0f;
        if (limit > 0.0f) {
            const float th = nb_fast_tanhf_b(xv / limit);
            return dy * (2.0f * (limit * th) * (1.0f - th * th));
        }
        return dy * (2.0f * xv);
    };
    if (i4 + 3 < N) {
        const float4 vx = *reinterpret_cast<const float4 *>(x + i4);
        const float4 vg = *reinterpret_cast<const float4 *>(dY + i4);
        *reinterpret_cast<float4 *>(dX + i4) = make_float4(fn(vx.x, vg.x), fn(vx.y, vg.y), fn(vx.z, vg.z), fn(vx.w, vg.w));
    } else {
        for (int64_t i = i4; i < N; ++i) dX[i] = fn(x[i], dY[i]);
    }
}

static __global__ void k_nb_add_inplace(float * __restrict__ dst, const float * __restrict__ src, float scale, int64_t N) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += scale * src[i];
}

// ===========================================================================
// 2. Dense & 3D MoE FP16 LoRA Backward Helpers (Exact FP32 grad accumulators!)
// ===========================================================================

// dB[M, r] += scale * sum_t dY[t, M] * tmp[t, r]
static __global__ void k_nb_lora_db_f32(
        const float * __restrict__ dY,  // [T, M]
        const float * __restrict__ tmp, // [T, r]
        float       * __restrict__ dB,  // [M, r]
        int T, int M, int r, float scale) {
    const int m = blockIdx.x;
    const int ri = blockIdx.y;
    if (m >= M || ri >= r) return;
    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        s = fmaf(dY[size_t(t) * M + m], tmp[size_t(t) * r + ri], s);
    }
    s = nb_warp_sum(s);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) dB[size_t(m) * r + ri] += scale * tot;
    }
}

// d_tmp[T, r] = scale * dY[T, M] @ B_f16[M, r]
static __global__ void k_nb_lora_dtmp_f32(
        const float * __restrict__ dY,    // [T, M]
        const half  * __restrict__ B_f16, // [M, r]
        float       * __restrict__ d_tmp, // [T, r]
        int T, int M, int r, float scale) {
    const int t  = blockIdx.x;
    const int ri = blockIdx.y;
    if (t >= T || ri >= r) return;
    float s = 0.0f;
    const float * dyr = dY + size_t(t) * M;
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        s = fmaf(dyr[m], __half2float(B_f16[size_t(m) * r + ri]), s);
    }
    s = nb_warp_sum(s);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) d_tmp[size_t(t) * r + ri] = scale * tot;
    }
}

// dA[r, K] += sum_t d_tmp[t, r] * X[t, K]
static __global__ void k_nb_lora_da_f32(
        const float * __restrict__ d_tmp, // [T, r]
        const float * __restrict__ X,     // [T, K]
        float       * __restrict__ dA,    // [r, K]
        int T, int r, int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int ri = blockIdx.y;
    if (k >= K || ri >= r) return;
    float s = 0.0f;
    for (int t = 0; t < T; ++t) {
        s = fmaf(d_tmp[size_t(t) * r + ri], X[size_t(t) * K + k], s);
    }
    dA[size_t(ri) * K + k] += s;
}

// dX[T, K] += d_tmp[T, r] @ A_f16[r, K]
static __global__ void k_nb_lora_dx_add_f32(
        const float * __restrict__ d_tmp, // [T, r]
        const half  * __restrict__ A_f16, // [r, K]
        float       * __restrict__ dX,    // [T, K]
        int T, int r, int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (k >= K || t >= T) return;
    float s = 0.0f;
    const float * dtr = d_tmp + size_t(t) * r;
    for (int ri = 0; ri < r; ++ri) {
        s = fmaf(dtr[ri], __half2float(A_f16[size_t(ri) * K + k]), s);
    }
    dX[size_t(t) * K + k] += s;
}

// 3D MoE Expert LoRA backward kernels:
// dB[exp, M, r] += scale * dY[t, e, M] * tmp[t, e, r]
static __global__ void k_nb_moe_lora_db_f32(
        const float   * __restrict__ dY,  // [T, n_used, M]
        const float   * __restrict__ tmp, // [T, n_used, r]
        const int32_t * __restrict__ ids, // [T, n_used]
        float         * __restrict__ dB,  // [n_exp, M, r]
        int T, int n_used, int M, int r, float scale) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    const int te = blockIdx.y;
    if (m >= M || te >= T * n_used) return;
    const int exp_id = ids[te];
    const float dy = scale * dY[size_t(te) * M + m];
    if (dy == 0.0f) return;
    const float * tr = tmp + size_t(te) * r;
    float * db_row = dB + (size_t(exp_id) * M + m) * r;
    for (int ri = 0; ri < r; ++ri) {
        atomicAdd(&db_row[ri], dy * tr[ri]);
    }
}

// d_tmp[T, n_used, r] = scale * dY[T, n_used, M] @ B_f16[ids, M, r]
static __global__ void k_nb_moe_lora_dtmp_f32(
        const float   * __restrict__ dY,    // [T, n_used, M]
        const half    * __restrict__ B_f16, // [n_exp, M, r]
        const int32_t * __restrict__ ids,   // [T, n_used]
        float         * __restrict__ d_tmp, // [T, n_used, r]
        int T, int n_used, int M, int r, float scale) {
    const int te = blockIdx.x;
    const int ri = blockIdx.y;
    if (te >= T * n_used || ri >= r) return;
    const int exp_id = ids[te];
    const float * dyr = dY + size_t(te) * M;
    const half  * b_exp = B_f16 + size_t(exp_id) * M * r;
    float s = 0.0f;
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        s = fmaf(dyr[m], __half2float(b_exp[size_t(m) * r + ri]), s);
    }
    s = nb_warp_sum(s);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) d_tmp[size_t(te) * r + ri] = scale * tot;
    }
}

// dA[exp, r, K] += d_tmp[t, e, r] * X[t, in_slot, K]  AND  dX[t, out_slot, K] += d_tmp[t, e, r] @ A_f16[exp, r, K]
static __global__ void k_nb_moe_lora_da_dx_f32(
        const float   * __restrict__ d_tmp, // [T, n_used, r]
        const float   * __restrict__ X,     // [T, n_in_slots, K]
        const half    * __restrict__ A_f16, // [n_exp, r, K]
        const int32_t * __restrict__ ids,   // [T, n_used]
        float         * __restrict__ dA,    // [n_exp, r, K]
        float         * __restrict__ dX,    // [T, n_in_slots, K]
        int T, int n_used, int n_in_slots, int r, int K) {
    const int k  = blockIdx.x * blockDim.x + threadIdx.x;
    const int te = blockIdx.y;
    if (k >= K || te >= T * n_used) return;
    const int t      = te / n_used;
    const int e_idx  = te % n_used;
    const int exp_id = ids[te];
    const int slot   = (n_in_slots == 1) ? 0 : e_idx;

    const float xv = X[(size_t(t) * n_in_slots + slot) * K + k];
    const float * dtr = d_tmp + size_t(te) * r;
    const half  * a_exp = A_f16 + size_t(exp_id) * r * K;
    float       * da_exp = dA   + size_t(exp_id) * r * K;

    float dx_acc = 0.0f;
    for (int ri = 0; ri < r; ++ri) {
        const float dt = dtr[ri];
        atomicAdd(&da_exp[size_t(ri) * K + k], dt * xv);
        dx_acc = fmaf(dt, __half2float(a_exp[size_t(ri) * K + k]), dx_acc);
    }
    if (n_in_slots == 1) {
        atomicAdd(&dX[size_t(t) * K + k], dx_acc);
    } else {
        dX[(size_t(t) * n_used + e_idx) * K + k] += dx_acc;
    }
}

// ===========================================================================
// 3. GDP (r=3 Householder Gated Delta Product) Forward & Exact Backward
// ===========================================================================

// Fused Q/K/V gather + causal depthwise conv1d (k_conv=4) + SiLU forward (ZERO qkv_buf DRAM traffic!)
static __global__ void k_nb_conv1d_silu_fused_fwd(
        const float * __restrict__ q,         // [T, Dq]
        const float * __restrict__ k,         // [T, Dk]
        const float * __restrict__ v,         // [T, Dv]
        const float * __restrict__ conv_in,   // [3, C]
        const float * __restrict__ conv_w,    // [C, 4]
        float       * __restrict__ conv_pre,  // [T, C] pre-SiLU
        float       * __restrict__ mixed,     // [T, C] post-SiLU
        float       * __restrict__ conv_out,  // [3, C] updated state for next leg
        int T, int Dq, int Dk, int Dv) {
    const int C = Dq + Dk + Dv;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    float h0 = conv_in[size_t(0) * C + c];
    float h1 = conv_in[size_t(1) * C + c];
    float h2 = conv_in[size_t(2) * C + c];

    const float * src_base = (c < Dq) ? (q + c) : ((c < Dq + Dk) ? (k + (c - Dq)) : (v + (c - Dq - Dk)));
    const int64_t src_stride = (c < Dq) ? Dq : ((c < Dq + Dk) ? Dk : Dv);

    for (int t = 0; t < T; ++t) {
        const float x = src_base[size_t(t) * src_stride];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        conv_pre[size_t(t) * C + c] = y;
        const float sig = 1.0f / (1.0f + expf(-y));
        mixed[size_t(t) * C + c] = y * sig;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (conv_out) {
        conv_out[size_t(0) * C + c] = h0;
        conv_out[size_t(1) * C + c] = h1;
        conv_out[size_t(2) * C + c] = h2;
    }
}

// Fused exact backward of causal conv1d + SiLU writing directly to dq/dk/dv (ZERO dqkv_buf DRAM traffic!)
static __global__ void k_nb_conv1d_silu_fused_bwd(
        const float * __restrict__ conv_pre,      // [T, C]
        const float * __restrict__ d_mixed,       // [T, C]
        const float * __restrict__ conv_w,        // [C, 4]
        const float *              d_conv_next,   // [3, C] from next leg (may alias d_conv_prev!)
        float       * __restrict__ dq,            // [T, Dq]
        float       * __restrict__ dk,            // [T, Dk]
        float       * __restrict__ dv,            // [T, Dv]
        float       *              d_conv_prev,   // [3, C] to previous leg
        int T, int Dq, int Dk, int Dv) {
    const int C = Dq + Dk + Dv;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    float dh0 = d_conv_next[size_t(0) * C + c];
    float dh1 = d_conv_next[size_t(1) * C + c];
    float dh2 = d_conv_next[size_t(2) * C + c];

    float * dst_base = (c < Dq) ? (dq + c) : ((c < Dq + Dk) ? (dk + (c - Dq)) : (dv + (c - Dq - Dk)));
    const int64_t dst_stride = (c < Dq) ? Dq : ((c < Dq + Dk) ? Dk : Dv);

    for (int t = T - 1; t >= 0; --t) {
        const float y   = conv_pre[size_t(t) * C + c];
        const float sig = 1.0f / (1.0f + expf(-y));
        const float dy  = d_mixed[size_t(t) * C + c] * (sig * (1.0f + y * (1.0f - sig)));
        dst_base[size_t(t) * dst_stride] = dh2 + w3 * dy;
        const float new_dh2 = dh1 + w2 * dy;
        const float new_dh1 = dh0 + w1 * dy;
        const float new_dh0 = w0 * dy;
        dh0 = new_dh0;
        dh1 = new_dh1;
        dh2 = new_dh2;
    }
    d_conv_prev[size_t(0) * C + c] = dh0;
    d_conv_prev[size_t(1) * C + c] = dh1;
    d_conv_prev[size_t(2) * C + c] = dh2;
}

// Batched suffix fused Q/K/V gather + conv1d + SiLU forward (g packed suffixes starting from shared conv_in!)
static __global__ void k_nb_conv1d_silu_fused_fwd_batch(
        const float   * __restrict__ q,
        const float   * __restrict__ k,
        const float   * __restrict__ v,
        const float   * __restrict__ conv_in,   // [3, C] shared prefix end state
        const float   * __restrict__ conv_w,    // [C, 4]
        const int32_t * __restrict__ suf_off,   // [g + 1]
        float         * __restrict__ conv_pre,  // [T_tot, C]
        float         * __restrict__ mixed,     // [T_tot, C]
        int Dq, int Dk, int Dv) {
    const int C = Dq + Dk + Dv;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;
    const int t0 = suf_off[b];
    const int t1 = suf_off[b + 1];
    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    float h0 = conv_in[size_t(0) * C + c];
    float h1 = conv_in[size_t(1) * C + c];
    float h2 = conv_in[size_t(2) * C + c];

    const float * src_base = (c < Dq) ? (q + c) : ((c < Dq + Dk) ? (k + (c - Dq)) : (v + (c - Dq - Dk)));
    const int64_t src_stride = (c < Dq) ? Dq : ((c < Dq + Dk) ? Dk : Dv);

    for (int t = t0; t < t1; ++t) {
        const float x = src_base[size_t(t) * src_stride];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        conv_pre[size_t(t) * C + c] = y;
        const float sig = 1.0f / (1.0f + expf(-y));
        mixed[size_t(t) * C + c] = y * sig;
        h0 = h1; h1 = h2; h2 = x;
    }
}

// Batched suffix exact conv1d + SiLU backward (accumulates d_conv_prev across all g suffixes into shared prefix!)
static __global__ void k_nb_conv1d_silu_fused_bwd_batch(
        const float   * __restrict__ conv_pre,
        const float   * __restrict__ d_mixed,
        const float   * __restrict__ conv_w,
        const int32_t * __restrict__ suf_off,
        float         * __restrict__ dq,
        float         * __restrict__ dk,
        float         * __restrict__ dv,
        float         * __restrict__ d_conv_prefix_acc, // [3, C] (atomicAdd!)
        int Dq, int Dk, int Dv) {
    const int C = Dq + Dk + Dv;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;
    const int t0 = suf_off[b];
    const int t1 = suf_off[b + 1];
    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f;
    float * dst_base = (c < Dq) ? (dq + c) : ((c < Dq + Dk) ? (dk + (c - Dq)) : (dv + (c - Dq - Dk)));
    const int64_t dst_stride = (c < Dq) ? Dq : ((c < Dq + Dk) ? Dk : Dv);

    for (int t = t1 - 1; t >= t0; --t) {
        const float y   = conv_pre[size_t(t) * C + c];
        const float sig = 1.0f / (1.0f + expf(-y));
        const float dy  = d_mixed[size_t(t) * C + c] * (sig * (1.0f + y * (1.0f - sig)));
        dst_base[size_t(t) * dst_stride] = dh2 + w3 * dy;
        const float new_dh2 = dh1 + w2 * dy;
        const float new_dh1 = dh0 + w1 * dy;
        const float new_dh0 = w0 * dy;
        dh0 = new_dh0; dh1 = new_dh1; dh2 = new_dh2;
    }
    atomicAdd(&d_conv_prefix_acc[size_t(0) * C + c], dh0);
    atomicAdd(&d_conv_prefix_acc[size_t(1) * C + c], dh1);
    atomicAdd(&d_conv_prefix_acc[size_t(2) * C + c], dh2);
}

// Per-head L2 norm (d=128, eps=1e-6) fwd & bwd on mixed[T, C] -> q[T, H, 128], k[T, 3, H, 128]
static __global__ void k_nb_gdp_prep_qk_gb_fwd(
        const float * __restrict__ mixed,     // [T, 16896]
        const float * __restrict__ alpha_raw, // [T, 24]
        const float * __restrict__ beta_raw,  // [T, 72]
        const float * __restrict__ ssm_a,     // [24]
        const float * __restrict__ ssm_dt_b,  // [24]
        float       * __restrict__ q_norm,    // [T, 24, 128]
        float       * __restrict__ k_norm,    // [T, 3, 24, 128]
        float       * __restrict__ v_pack,    // [T, 3, 24, 64]
        float       * __restrict__ g_log,     // [T, 24]
        float       * __restrict__ beta_sig,  // [T, 3, 24]
        int T, int H, float decay_min) {
    // 1 warp per (t, h)
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T || h >= H) return;

    const int D = 128, V = 64, C = 16896;
    const float * m_row = mixed + size_t(t) * C;

    // 1) L2-norm q (d=128)
    {
        const float * src = m_row + h * D;
        float s2 = 0.0f;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = src[lane + i * 32];
            s2 += v[i] * v[i];
        }
        s2 = nb_warp_sum(s2);
        const float inv = rsqrtf(s2 * (1.0f / 128.0f) + (1e-6f / 128.0f)) * 0.08838834764831845f;
        float * dst = q_norm + (size_t(t) * H + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = v[i] * inv;
    }

    // 2) L2-norm k for p=0,1,2 and copy v for p=0,1,2
    for (int p = 0; p < 3; ++p) {
        const float * ks = m_row + 3072 + (p * H + h) * D;
        float s2 = 0.0f;
        float kv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] = ks[lane + i * 32];
            s2 += kv[i] * kv[i];
        }
        s2 = nb_warp_sum(s2);
        const float inv = rsqrtf(s2 * (1.0f / 128.0f) + (1e-6f / 128.0f)) * 0.08838834764831845f;
        float * kd = k_norm + ((size_t(t) * 3 + p) * H + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) kd[lane + i * 32] = kv[i] * inv;

        const float * vs = m_row + 12288 + (p * H + h) * V;
        float * vd = v_pack + ((size_t(t) * 3 + p) * H + h) * V;
        vd[lane]      = vs[lane];
        vd[lane + 32] = vs[lane + 32];
    }

    // 3) g_log and beta_sig
    if (lane == 0) {
        const float a = alpha_raw[size_t(t) * H + h] + ssm_dt_b[h];
        const float sp = (a > 20.0f) ? a : log1pf(expf(a));
        float g = sp * ssm_a[h];
        if (decay_min < 0.0f) {
            g = fminf(fmaxf(g, decay_min), 0.0f);
        }
        g_log[size_t(t) * H + h] = g;
        for (int p = 0; p < 3; ++p) {
            const float br = beta_raw[(size_t(t) * 3 + p) * H + h];
            beta_sig[(size_t(t) * 3 + p) * H + h] = 1.0f / (1.0f + expf(-br));
        }
    }
}

static __global__ void k_nb_gdp_prep_qk_gb_bwd(
        const float * __restrict__ mixed,      // [T, 16896]
        const float * __restrict__ alpha_raw,  // [T, 24]
        const float * __restrict__ beta_sig,   // [T, 3, 24]
        const float * __restrict__ ssm_a,      // [24]
        const float * __restrict__ ssm_dt_b,   // [24]
        const float * __restrict__ d_q_norm,   // [T, 24, 128]
        const float * __restrict__ d_k_norm,   // [T, 3, 24, 128]
        const float * __restrict__ d_v_pack,   // [T, 3, 24, 64]
        const float * __restrict__ d_g_log,    // [T, 24]
        const float * __restrict__ d_beta_sig, // [T, 3, 24]
        float       * __restrict__ d_mixed,    // [T, 16896]
        float       * __restrict__ d_alpha_raw,// [T, 24]
        float       * __restrict__ d_beta_raw, // [T, 72]
        int T, int H, float decay_min) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T || h >= H) return;

    const int D = 128, V = 64, C = 16896;
    const float * m_row  = mixed   + size_t(t) * C;
    float       * dm_row = d_mixed + size_t(t) * C;

    // 1) L2-norm bwd for q: y = x * inv -> dx = inv * (dy - y * dot(dy, y))
    {
        const float * xs = m_row + h * D;
        const float * dy = d_q_norm + (size_t(t) * H + h) * D;
        float s2 = 0.0f, dot = 0.0f;
        float xv[4], dyv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[i]  = xs[lane + i * 32];
            dyv[i] = dy[lane + i * 32];
            s2  += xv[i] * xv[i];
            dot += xv[i] * dyv[i];
        }
        s2  = nb_warp_sum(s2);
        dot = nb_warp_sum(dot);
        const float inv = rsqrtf(s2 + 1e-6f);
        const float c_proj = dot * (inv * inv);
        float * dx = dm_row + h * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dx[lane + i * 32] = inv * (dyv[i] - xv[i] * c_proj);
        }
    }

    // 2) L2-norm bwd for k (p=0,1,2) and copy d_v
    for (int p = 0; p < 3; ++p) {
        const float * xs = m_row + 3072 + (p * H + h) * D;
        const float * dy = d_k_norm + ((size_t(t) * 3 + p) * H + h) * D;
        float s2 = 0.0f, dot = 0.0f;
        float xv[4], dyv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[i]  = xs[lane + i * 32];
            dyv[i] = dy[lane + i * 32];
            s2  += xv[i] * xv[i];
            dot += xv[i] * dyv[i];
        }
        s2  = nb_warp_sum(s2);
        dot = nb_warp_sum(dot);
        const float inv = rsqrtf(s2 + 1e-6f);
        const float c_proj = dot * (inv * inv);
        float * dx = dm_row + 3072 + (p * H + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dx[lane + i * 32] = inv * (dyv[i] - xv[i] * c_proj);
        }

        const float * dv = d_v_pack + ((size_t(t) * 3 + p) * H + h) * V;
        float * dmv = dm_row + 12288 + (p * H + h) * V;
        dmv[lane]      = dv[lane];
        dmv[lane + 32] = dv[lane + 32];
    }

    // 3) d_alpha_raw and d_beta_raw
    if (lane == 0) {
        const float a = alpha_raw[size_t(t) * H + h] + ssm_dt_b[h];
        const float sp = (a > 20.0f) ? a : log1pf(expf(a));
        const float g_unclamped = sp * ssm_a[h];
        float dg = d_g_log[size_t(t) * H + h];
        if (decay_min < 0.0f && (g_unclamped < decay_min || g_unclamped > 0.0f)) {
            dg = 0.0f;
        }
        const float sig_a = 1.0f / (1.0f + expf(-a));
        d_alpha_raw[size_t(t) * H + h] = dg * ssm_a[h] * sig_a;

        for (int p = 0; p < 3; ++p) {
            const float bs = beta_sig[(size_t(t) * 3 + p) * H + h];
            d_beta_raw[(size_t(t) * 3 + p) * H + h] =
                d_beta_sig[(size_t(t) * 3 + p) * H + h] * bs * (1.0f - bs);
        }
    }
}

// GDP r=3 Householder Forward Recurrence (1 block = 256 threads per head h=0..23):
//   State layout: H_state[h, 64 cols, 128 rows] (row-major along d=128 for coalescing!)
//   Thread tid in 0..255 -> col = tid & 63 (0..63), rg = tid >> 6 (0..3), owns 32 rows: i = rg*32 .. rg*32+31?
//   Better for warp-reduce over 128 rows: warp of 32 lanes handles 4 columns (8 lanes/col, 16 rows/lane)!
//   blockDim = (32, 16) = 512 threads? 16 warps × 4 cols = 64 cols -> 1 block per head owns ALL 64 cols!
//   Let's use blockDim = (32, 16) = 512 threads:
//     lane = threadIdx.x (0..31): col_in_warp = lane >> 3 (0..3), lane_in_col = lane & 7 (0..7)
//     col = threadIdx.y * 4 + col_in_warp (0..63)
//     Each thread holds 16 rows: i = r*8 + lane_in_col (r = 0..15)!
//   Saves H_seg[seg, H, 64, 128] every SEG=4 tokens so S_dec_buf (24*12*64*128*4B = 9.4 MB) fits 100% in L2 cache!
static constexpr int NB_GDP_SEG = 2;

__launch_bounds__(256)
static __global__ void k_nb_gdp_recurrence_fwd(
        const float * __restrict__ q,        // [T, H, 128]
        const float * __restrict__ k,        // [T, 3, H, 128]
        const float * __restrict__ v,        // [T, 3, H, 64]
        const float * __restrict__ g_log,    // [T, H]
        const float * __restrict__ beta_sig, // [T, 3, H]
        const float * __restrict__ H_in,     // [H, 64, 128]
        float       * __restrict__ H_out,    // [H, 64, 128]
        float       * __restrict__ H_seg,    // nullable: [n_seg, H, 64, 128]
        float       * __restrict__ o_rec,    // [T, H, 64]
        int T, int H) {
    const int h        = blockIdx.x;
    const int col_half = blockIdx.y; // 0 (cols 0..31) or 1 (cols 32..63) -> 48 blocks = 100% GB10 SMs!
    if (h >= H) return;

    const int lane = threadIdx.x;       // 0..31
    const int col_in_w = lane >> 3;     // 0..3
    const int lic = lane & 7;           // 0..7
    const int col = col_half * 32 + threadIdx.y * 4 + col_in_w; // 0..63

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const size_t h_stride = size_t(64) * 128;

    float s[16];
    const float * hi_col = H_in + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = hi_col[r * 8 + lic];
    }

    for (int t = 0; t < T; ++t) {
        if (H_seg && (t % NB_GDP_SEG == 0)) {
            const int seg = t / NB_GDP_SEG;
            float * hs = H_seg + (size_t(seg) * H + h) * h_stride + size_t(col) * 128;
#pragma unroll
            for (int r = 0; r < 16; ++r) hs[r * 8 + lic] = s[r];
        }

        const float g0 = expf(g_log[size_t(t) * H + h]);
        for (int p = 0; p < 3; ++p) {
            const float g_val = (p == 0) ? g0 : 1.0f;
            const float b_val = beta_sig[(size_t(t) * 3 + p) * H + h];
            const float * kt  = k + ((size_t(t) * 3 + p) * H + h) * 128;
            const float   vc  = v[((size_t(t) * 3 + p) * H + h) * 64 + col];

            float kv = 0.0f;
            float kr[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                kr[r] = kt[r * 8 + lic];
                kv = fmaf(s[r], kr[r], kv);
            }
            // Sub-warp reduce over 8 lanes (lic 0..7)
            kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4, 8);
            kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 2, 8);
            kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1, 8);

            const float delta = (vc - g_val * kv) * b_val;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                s[r] = fmaf(g_val, s[r], kr[r] * delta);
            }

            if (p == 2) {
                const float * qt = q + (size_t(t) * H + h) * 128;
                float ov = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    ov = fmaf(s[r], qt[r * 8 + lic], ov);
                }
                ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 4, 8);
                ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 2, 8);
                ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 1, 8);
                if (lic == 0) {
                    o_rec[(size_t(t) * H + h) * 64 + col] = ov * scale;
                }
            }
        }
    }

    if (H_out) {
        float * ho_col = H_out + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            ho_col[r * 8 + lic] = s[r];
        }
    }
}

// Exact Reverse-Mode Backward of GDP r=3 Householder Recurrence (2 blocks x 256 threads per head -> 48 blocks = 100% GB10 SMs!):
//   Uses segment checkpoints H_seg[n_seg, H, 64, 128] + STRICT FP32 coalesced float4 S_dec_buf (L2-resident!)
//   Propagates dH_next -> dH_prev strictly in FP32 (Red Line #2: zero horizon rounding drift!)
__launch_bounds__(256)
static __global__ void k_nb_gdp_recurrence_bwd(
        const float * __restrict__ q,          // [T, H, 128]
        const float * __restrict__ k,          // [T, 3, H, 128]
        const float * __restrict__ v,          // [T, 3, H, 64]
        const float * __restrict__ g_log,      // [T, H]
        const float * __restrict__ beta_sig,   // [T, 3, H]
        const float * __restrict__ H_seg,      // [n_seg, H, 64, 128]
        const float * __restrict__ d_o_rec,    // [T, H, 64]
        const float *              dH_next,    // [H, 64, 128] (may alias dH_prev!)
        float       *              dH_prev,    // [H, 64, 128]
        float4      * __restrict__ S_dec_buf,  // [H, NB_GDP_SEG*3, 4, 512] STRICT FP32 coalesced float4!
        float       * __restrict__ delta_buf,  // [H, NB_GDP_SEG*3, 64] scratch
        float       * __restrict__ err_buf,    // [H, NB_GDP_SEG*3, 64] scratch
        float       * __restrict__ d_q,        // [T, H, 128] (zeroed before launch, 2-block atomicAdd!)
        float       * __restrict__ d_k,        // [T, 3, H, 128] (zeroed before launch, 2-block atomicAdd!)
        float       * __restrict__ d_v,        // [T, 3, H, 64] (disjoint direct write!)
        float       * __restrict__ d_g_log,    // [T, H] (zeroed before launch, 2-block atomicAdd!)
        float       * __restrict__ d_beta_sig, // [T, 3, H] (zeroed before launch, 2-block atomicAdd!)
        int T, int H) {
    const int h        = blockIdx.x;
    const int col_half = blockIdx.y; // 0 (cols 0..31) or 1 (cols 32..63)
    if (h >= H) return;

    const int lane     = threadIdx.x; // 0..31
    const int col_in_w = lane >> 3;   // 0..3
    const int lic      = lane & 7;    // 0..7
    const int col      = col_half * 32 + threadIdx.y * 4 + col_in_w; // 0..63
    const int tid      = threadIdx.y * 32 + lane;    // 0..255
    const int tid_glob = col_half * 256 + tid;       // 0..511 (for S_dec_buf!)

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const size_t h_stride = size_t(64) * 128;

    // Double-buffered lock-free warp-tree reduction across 8 warps (8 KB SMEM, 4 barriers/token!)
    __shared__ float sm_red[2][8][128];
    __shared__ float sm_sc[2][8][2]; // [buf][warp][0=dbeta, 1=dg_log]
    int rb = 0;

    float dH[16];
    {
        const float * dhn = dH_next + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
        for (int r = 0; r < 16; ++r) dH[r] = dhn[r * 8 + lic];
    }

    const int n_seg = (T + NB_GDP_SEG - 1) / NB_GDP_SEG;

    for (int seg = n_seg - 1; seg >= 0; --seg) {
        const int t0 = seg * NB_GDP_SEG;
        const int t1 = min(t0 + NB_GDP_SEG, T);

        // 1) Replay segment forward from H_seg[seg], saving strict FP32 S_dec (4x coalesced float4!), delta, err
        float s[16];
        {
            const float * hs = H_seg + (size_t(seg) * H + h) * h_stride + size_t(col) * 128;
#pragma unroll
            for (int r = 0; r < 16; ++r) s[r] = hs[r * 8 + lic];
        }

        for (int t = t0; t < t1; ++t) {
            const float g0 = expf(g_log[size_t(t) * H + h]);
            for (int p = 0; p < 3; ++p) {
                const int step_loc = (t - t0) * 3 + p;
                const float g_val = (p == 0) ? g0 : 1.0f;
                const float b_val = beta_sig[(size_t(t) * 3 + p) * H + h];
                const float * kt  = k + ((size_t(t) * 3 + p) * H + h) * 128;
                const float   vc  = v[((size_t(t) * 3 + p) * H + h) * 64 + col];

                float sd[16], kr[16];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    sd[r] = g_val * s[r];
                    kr[r] = kt[r * 8 + lic];
                    kv = fmaf(sd[r], kr[r], kv);
                }
                const size_t sdec_base = (size_t(h) * (NB_GDP_SEG * 3) + step_loc) * 2048;
                S_dec_buf[sdec_base + 0 * 512 + tid_glob] = make_float4(sd[0],  sd[1],  sd[2],  sd[3]);
                S_dec_buf[sdec_base + 1 * 512 + tid_glob] = make_float4(sd[4],  sd[5],  sd[6],  sd[7]);
                S_dec_buf[sdec_base + 2 * 512 + tid_glob] = make_float4(sd[8],  sd[9],  sd[10], sd[11]);
                S_dec_buf[sdec_base + 3 * 512 + tid_glob] = make_float4(sd[12], sd[13], sd[14], sd[15]);

                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4, 8);
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 2, 8);
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1, 8);

                const float err   = vc - kv;
                const float delta = err * b_val;
                if (lic == 0) {
                    delta_buf[(size_t(h) * (NB_GDP_SEG * 3) + step_loc) * 64 + col] = delta;
                    err_buf  [(size_t(h) * (NB_GDP_SEG * 3) + step_loc) * 64 + col] = err;
                }
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s[r] = fmaf(kr[r], delta, sd[r]);
                }
            }
        }

        // 2) Reverse-mode sweep over segment steps
        for (int t = t1 - 1; t >= t0; --t) {
            const float g0 = expf(g_log[size_t(t) * H + h]);
            for (int p = 2; p >= 0; --p) {
                const int step_loc = (t - t0) * 3 + p;
                const float g_val = (p == 0) ? g0 : 1.0f;
                const float b_val = beta_sig[(size_t(t) * 3 + p) * H + h];
                const float * kt  = k + ((size_t(t) * 3 + p) * H + h) * 128;
                const size_t sdec_base = (size_t(h) * (NB_GDP_SEG * 3) + step_loc) * 2048;
                const float4 f0 = S_dec_buf[sdec_base + 0 * 512 + tid_glob];
                const float4 f1 = S_dec_buf[sdec_base + 1 * 512 + tid_glob];
                const float4 f2 = S_dec_buf[sdec_base + 2 * 512 + tid_glob];
                const float4 f3 = S_dec_buf[sdec_base + 3 * 512 + tid_glob];
                const float delta = delta_buf[(size_t(h) * (NB_GDP_SEG * 3) + step_loc) * 64 + col];
                const float err   = err_buf  [(size_t(h) * (NB_GDP_SEG * 3) + step_loc) * 64 + col];

                float sdec[16] = {
                    f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                    f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w
                };
                float kr[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    kr[r] = kt[r * 8 + lic];
                }

                // Step A (p==2 only): output o = scale * S_new^T @ q
                if (p == 2) {
                    const float * qt = q + (size_t(t) * H + h) * 128;
                    const float doc  = d_o_rec[(size_t(t) * H + h) * 64 + col] * scale;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const float snew = fmaf(kr[r], delta, sdec[r]);
                        float dq_v = snew * doc;
                        dq_v += __shfl_xor_sync(0xFFFFFFFFu, dq_v, 8);
                        dq_v += __shfl_xor_sync(0xFFFFFFFFu, dq_v, 16);
                        if (col_in_w == 0) sm_red[rb][threadIdx.y][r * 8 + lic] = dq_v;
                        dH[r] = fmaf(qt[r * 8 + lic], doc, dH[r]);
                    }
                    __syncthreads();
                    if (tid < 128) {
                        float tot = 0.0f;
#pragma unroll
                        for (int w = 0; w < 8; ++w) tot += sm_red[rb][w][tid];
                        atomicAdd(&d_q[(size_t(t) * H + h) * 128 + tid], tot);
                    }
                    rb ^= 1;
                }

                // Step B: S_new = S_dec + k * delta^T -> d_delta = dH^T @ k
                float d_delta = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    d_delta = fmaf(dH[r], kr[r], d_delta);
                }
                d_delta += __shfl_xor_sync(0xFFFFFFFFu, d_delta, 4, 8);
                d_delta += __shfl_xor_sync(0xFFFFFFFFu, d_delta, 2, 8);
                d_delta += __shfl_xor_sync(0xFFFFFFFFu, d_delta, 1, 8);

                // Step C: delta = beta * (v - kv)
                const float d_vc = b_val * d_delta;
                const float d_kv = -d_vc;
                if (lic == 0) {
                    d_v[((size_t(t) * 3 + p) * H + h) * 64 + col] = d_vc;
                }

                float dbeta_w = (lic == 0) ? (d_delta * err) : 0.0f;
                dbeta_w += __shfl_xor_sync(0xFFFFFFFFu, dbeta_w, 8);
                dbeta_w += __shfl_xor_sync(0xFFFFFFFFu, dbeta_w, 16);
                if (lane == 0) sm_sc[rb][threadIdx.y][0] = dbeta_w;

                // Step D: dk = dH @ delta + S_dec @ d_kv ; dS_dec_tot = dH + k * d_kv^T
                float dg_part = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float dk_v = fmaf(dH[r], delta, sdec[r] * d_kv);
                    dk_v += __shfl_xor_sync(0xFFFFFFFFu, dk_v, 8);
                    dk_v += __shfl_xor_sync(0xFFFFFFFFu, dk_v, 16);
                    if (col_in_w == 0) sm_red[rb][threadIdx.y][r * 8 + lic] = dk_v;
                    const float dS_dec_tot = fmaf(kr[r], d_kv, dH[r]);
                    if (p == 0) {
                        dg_part = fmaf(dS_dec_tot, sdec[r], dg_part);
                        dH[r]   = g_val * dS_dec_tot;
                    } else {
                        dH[r]   = dS_dec_tot;
                    }
                }
                if (p == 0) {
                    dg_part += __shfl_xor_sync(0xFFFFFFFFu, dg_part, 4, 8);
                    dg_part += __shfl_xor_sync(0xFFFFFFFFu, dg_part, 2, 8);
                    dg_part += __shfl_xor_sync(0xFFFFFFFFu, dg_part, 1, 8);
                    float dg_w = (lic == 0) ? dg_part : 0.0f;
                    dg_w += __shfl_xor_sync(0xFFFFFFFFu, dg_w, 8);
                    dg_w += __shfl_xor_sync(0xFFFFFFFFu, dg_w, 16);
                    if (lane == 0) sm_sc[rb][threadIdx.y][1] = dg_w;
                }
                __syncthreads();

                if (tid < 128) {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tot += sm_red[rb][w][tid];
                    atomicAdd(&d_k[((size_t(t) * 3 + p) * H + h) * 128 + tid], tot);
                }
                if (tid == 0) {
                    float tb = 0.0f, tg = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        tb += sm_sc[rb][w][0];
                        if (p == 0) tg += sm_sc[rb][w][1];
                    }
                    atomicAdd(&d_beta_sig[(size_t(t) * 3 + p) * H + h], tb);
                    if (p == 0) atomicAdd(&d_g_log[size_t(t) * H + h], tg);
                }
                rb ^= 1;
            }
        }
    }

    if (dH_prev) {
        float * dhp = dH_prev + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
        for (int r = 0; r < 16; ++r) dhp[r * 8 + lic] = dH[r];
    }
}

// Batched Suffix GDP Forward (grid = (H_gdp, g) -> 4x SM occupancy on GB10, strict FP32!)
__launch_bounds__(512)
static __global__ void k_nb_gdp_recurrence_fwd_batch(
        const float   * __restrict__ q,
        const float   * __restrict__ k,
        const float   * __restrict__ v,
        const float   * __restrict__ g_log,
        const float   * __restrict__ beta_sig,
        const float   * __restrict__ H_in,    // [H, 64, 128] shared prefix end state
        const int32_t * __restrict__ suf_off, // [g + 1]
        const int32_t * __restrict__ seg_off, // [g + 1]
        float         * __restrict__ H_seg,   // nullable: [tot_segs, H, 64, 128]
        float         * __restrict__ o_rec,
        int H) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= H) return;

    const int t0 = suf_off[b];
    const int t1 = suf_off[b + 1];
    const int s0 = seg_off[b];

    const int lane     = threadIdx.x;
    const int col_in_w = lane >> 3;
    const int lic      = lane & 7;
    const int col      = threadIdx.y * 4 + col_in_w;

    const float scale = 0.08838834764831845f;
    const size_t h_stride = size_t(64) * 128;

    float s[16];
    const float * hi_col = H_in + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
    for (int r = 0; r < 16; ++r) s[r] = hi_col[r * 8 + lic];

    for (int t = t0; t < t1; ++t) {
        const int t_loc = t - t0;
        if (H_seg && (t_loc % NB_GDP_SEG == 0)) {
            const int seg = s0 + (t_loc / NB_GDP_SEG);
            float * hs = H_seg + (size_t(seg) * H + h) * h_stride + size_t(col) * 128;
#pragma unroll
            for (int r = 0; r < 16; ++r) hs[r * 8 + lic] = s[r];
        }

        const float g0 = expf(g_log[size_t(t) * H + h]);
        for (int p = 0; p < 3; ++p) {
            const float g_val = (p == 0) ? g0 : 1.0f;
            const float b_val = beta_sig[(size_t(t) * 3 + p) * H + h];
            const float * kt  = k + ((size_t(t) * 3 + p) * H + h) * 128;
            const float   vc  = v[((size_t(t) * 3 + p) * H + h) * 64 + col];

            float kv = 0.0f;
            float kr[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                kr[r] = kt[r * 8 + lic];
                kv = fmaf(s[r], kr[r], kv);
            }
            kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4, 8);
            kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 2, 8);
            kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1, 8);

            const float delta = (vc - g_val * kv) * b_val;
#pragma unroll
            for (int r = 0; r < 16; ++r) s[r] = fmaf(g_val, s[r], kr[r] * delta);

            if (p == 2) {
                const float * qt = q + (size_t(t) * H + h) * 128;
                float ov = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) ov = fmaf(s[r], qt[r * 8 + lic], ov);
                ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 4, 8);
                ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 2, 8);
                ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 1, 8);
                if (lic == 0) o_rec[(size_t(t) * H + h) * 64 + col] = ov * scale;
            }
        }
    }
}

// Batched Suffix GDP Backward (grid = (H_gdp, g), 512 thr/blk, ZERO atomics on d_q/d_k/d_beta/d_g_log, strict FP32!)
__launch_bounds__(512)
static __global__ void k_nb_gdp_recurrence_bwd_batch(
        const float   * __restrict__ q,
        const float   * __restrict__ k,
        const float   * __restrict__ v,
        const float   * __restrict__ g_log,
        const float   * __restrict__ beta_sig,
        const float   * __restrict__ H_seg,
        const float   * __restrict__ d_o_rec,
        const int32_t * __restrict__ suf_off,
        const int32_t * __restrict__ seg_off,
        float         * __restrict__ dH_prefix_acc, // [H, 64, 128] (atomicAdd!)
        float4        * __restrict__ S_dec_buf,     // [g * H, NB_GDP_SEG*3, 4, 512] STRICT FP32!
        float         * __restrict__ delta_buf,     // [g * H, NB_GDP_SEG*3, 64]
        float         * __restrict__ err_buf,       // [g * H, NB_GDP_SEG*3, 64]
        float         * __restrict__ d_q,
        float         * __restrict__ d_k,
        float         * __restrict__ d_v,
        float         * __restrict__ d_g_log,
        float         * __restrict__ d_beta_sig,
        int H) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= H) return;

    const int t_start = suf_off[b];
    const int T_b     = suf_off[b + 1] - t_start;
    const int s0      = seg_off[b];
    const int bh      = b * H + h;

    const int lane     = threadIdx.x;
    const int col_in_w = lane >> 3;
    const int lic      = lane & 7;
    const int col      = threadIdx.y * 4 + col_in_w;
    const int tid      = threadIdx.y * 32 + lane;

    const float scale = 0.08838834764831845f;
    const size_t h_stride = size_t(64) * 128;

    __shared__ float sm_red[2][16][128];
    __shared__ float sm_sc[2][16][2];
    int rb = 0;

    float dH[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) dH[r] = 0.0f;

    const int n_seg = (T_b + NB_GDP_SEG - 1) / NB_GDP_SEG;

    for (int seg = n_seg - 1; seg >= 0; --seg) {
        const int tl0 = seg * NB_GDP_SEG;
        const int tl1 = min(tl0 + NB_GDP_SEG, T_b);

        float s[16];
        {
            const float * hs = H_seg + (size_t(s0 + seg) * H + h) * h_stride + size_t(col) * 128;
#pragma unroll
            for (int r = 0; r < 16; ++r) s[r] = hs[r * 8 + lic];
        }

        for (int tl = tl0; tl < tl1; ++tl) {
            const int t = t_start + tl;
            const float g0 = expf(g_log[size_t(t) * H + h]);
            for (int p = 0; p < 3; ++p) {
                const int step_loc = (tl - tl0) * 3 + p;
                const float g_val = (p == 0) ? g0 : 1.0f;
                const float b_val = beta_sig[(size_t(t) * 3 + p) * H + h];
                const float * kt  = k + ((size_t(t) * 3 + p) * H + h) * 128;
                const float   vc  = v[((size_t(t) * 3 + p) * H + h) * 64 + col];

                float sd[16], kr[16];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    sd[r] = g_val * s[r];
                    kr[r] = kt[r * 8 + lic];
                    kv = fmaf(sd[r], kr[r], kv);
                }
                const size_t sdec_base = (size_t(bh) * (NB_GDP_SEG * 3) + step_loc) * 2048;
                S_dec_buf[sdec_base + 0 * 512 + tid] = make_float4(sd[0],  sd[1],  sd[2],  sd[3]);
                S_dec_buf[sdec_base + 1 * 512 + tid] = make_float4(sd[4],  sd[5],  sd[6],  sd[7]);
                S_dec_buf[sdec_base + 2 * 512 + tid] = make_float4(sd[8],  sd[9],  sd[10], sd[11]);
                S_dec_buf[sdec_base + 3 * 512 + tid] = make_float4(sd[12], sd[13], sd[14], sd[15]);

                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4, 8);
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 2, 8);
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1, 8);

                const float err   = vc - kv;
                const float delta = err * b_val;
                if (lic == 0) {
                    delta_buf[(size_t(bh) * (NB_GDP_SEG * 3) + step_loc) * 64 + col] = delta;
                    err_buf  [(size_t(bh) * (NB_GDP_SEG * 3) + step_loc) * 64 + col] = err;
                }
#pragma unroll
                for (int r = 0; r < 16; ++r) s[r] = fmaf(kr[r], delta, sd[r]);
            }
        }

        for (int tl = tl1 - 1; tl >= tl0; --tl) {
            const int t = t_start + tl;
            const float g0 = expf(g_log[size_t(t) * H + h]);
            for (int p = 2; p >= 0; --p) {
                const int step_loc = (tl - tl0) * 3 + p;
                const float g_val = (p == 0) ? g0 : 1.0f;
                const float b_val = beta_sig[(size_t(t) * 3 + p) * H + h];
                const float * kt  = k + ((size_t(t) * 3 + p) * H + h) * 128;
                const size_t sdec_base = (size_t(bh) * (NB_GDP_SEG * 3) + step_loc) * 2048;
                const float4 f0 = S_dec_buf[sdec_base + 0 * 512 + tid];
                const float4 f1 = S_dec_buf[sdec_base + 1 * 512 + tid];
                const float4 f2 = S_dec_buf[sdec_base + 2 * 512 + tid];
                const float4 f3 = S_dec_buf[sdec_base + 3 * 512 + tid];
                const float delta = delta_buf[(size_t(bh) * (NB_GDP_SEG * 3) + step_loc) * 64 + col];
                const float err   = err_buf  [(size_t(bh) * (NB_GDP_SEG * 3) + step_loc) * 64 + col];

                float sdec[16] = {
                    f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                    f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w
                };
                float kr[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) kr[r] = kt[r * 8 + lic];

                if (p == 2) {
                    const float * qt = q + (size_t(t) * H + h) * 128;
                    const float doc  = d_o_rec[(size_t(t) * H + h) * 64 + col] * scale;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const float snew = fmaf(kr[r], delta, sdec[r]);
                        float dq_v = snew * doc;
                        dq_v += __shfl_xor_sync(0xFFFFFFFFu, dq_v, 8);
                        dq_v += __shfl_xor_sync(0xFFFFFFFFu, dq_v, 16);
                        if (col_in_w == 0) sm_red[rb][threadIdx.y][r * 8 + lic] = dq_v;
                        dH[r] = fmaf(qt[r * 8 + lic], doc, dH[r]);
                    }
                    __syncthreads();
                    if (tid < 128) {
                        float tot = 0.0f;
#pragma unroll
                        for (int w = 0; w < 16; ++w) tot += sm_red[rb][w][tid];
                        d_q[(size_t(t) * H + h) * 128 + tid] = tot;
                    }
                    rb ^= 1;
                }

                float d_delta = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) d_delta = fmaf(dH[r], kr[r], d_delta);
                d_delta += __shfl_xor_sync(0xFFFFFFFFu, d_delta, 4, 8);
                d_delta += __shfl_xor_sync(0xFFFFFFFFu, d_delta, 2, 8);
                d_delta += __shfl_xor_sync(0xFFFFFFFFu, d_delta, 1, 8);

                const float d_vc = b_val * d_delta;
                const float d_kv = -d_vc;
                if (lic == 0) d_v[((size_t(t) * 3 + p) * H + h) * 64 + col] = d_vc;

                float dbeta_w = (lic == 0) ? (d_delta * err) : 0.0f;
                dbeta_w += __shfl_xor_sync(0xFFFFFFFFu, dbeta_w, 8);
                dbeta_w += __shfl_xor_sync(0xFFFFFFFFu, dbeta_w, 16);
                if (lane == 0) sm_sc[rb][threadIdx.y][0] = dbeta_w;

                float dg_part = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float dk_v = fmaf(dH[r], delta, sdec[r] * d_kv);
                    dk_v += __shfl_xor_sync(0xFFFFFFFFu, dk_v, 8);
                    dk_v += __shfl_xor_sync(0xFFFFFFFFu, dk_v, 16);
                    if (col_in_w == 0) sm_red[rb][threadIdx.y][r * 8 + lic] = dk_v;
                    const float dS_dec_tot = fmaf(kr[r], d_kv, dH[r]);
                    if (p == 0) {
                        dg_part = fmaf(dS_dec_tot, sdec[r], dg_part);
                        dH[r]   = g_val * dS_dec_tot;
                    } else {
                        dH[r]   = dS_dec_tot;
                    }
                }
                if (p == 0) {
                    dg_part += __shfl_xor_sync(0xFFFFFFFFu, dg_part, 4, 8);
                    dg_part += __shfl_xor_sync(0xFFFFFFFFu, dg_part, 2, 8);
                    dg_part += __shfl_xor_sync(0xFFFFFFFFu, dg_part, 1, 8);
                    float dg_w = (lic == 0) ? dg_part : 0.0f;
                    dg_w += __shfl_xor_sync(0xFFFFFFFFu, dg_w, 8);
                    dg_w += __shfl_xor_sync(0xFFFFFFFFu, dg_w, 16);
                    if (lane == 0) sm_sc[rb][threadIdx.y][1] = dg_w;
                }
                __syncthreads();

                if (tid < 128) {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 16; ++w) tot += sm_red[rb][w][tid];
                    d_k[((size_t(t) * 3 + p) * H + h) * 128 + tid] = tot;
                }
                if (tid == 0) {
                    float tb = 0.0f, tg = 0.0f;
#pragma unroll
                    for (int w = 0; w < 16; ++w) {
                        tb += sm_sc[rb][w][0];
                        if (p == 0) tg += sm_sc[rb][w][1];
                    }
                    d_beta_sig[(size_t(t) * 3 + p) * H + h] = tb;
                    if (p == 0) d_g_log[size_t(t) * H + h] = tg;
                }
                rb ^= 1;
            }
        }
    }

    float * dhp = dH_prefix_acc + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
    for (int r = 0; r < 16; ++r) atomicAdd(&dhp[r * 8 + lic], dH[r]);
}

// GDP Output Gate + Per-Head RMSNorm(v=64, eps=1e-5) * ssm_norm forward & exact backward:
//   u[t, h, j] = o_rec[t, h, j] * silu(g_raw[t, h, j])
//   y[t, h, j] = (u[t, h, j] * rsqrt(mean_j(u^2) + eps)) * ssm_norm[h*64 + j]
static __global__ void k_nb_gdp_gate_norm_fwd(
        const float * __restrict__ o_rec,    // [T, 24, 64]
        const float * __restrict__ g_raw,    // [T, 24, 64]
        const float * __restrict__ ssm_norm, // [24, 64]
        float       * __restrict__ y_out,    // [T, 24, 64]
        int T, int H, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> handles j=lane and j=lane+32
    if (t >= T || h >= H) return;

    const size_t off = (size_t(t) * H + h) * 64;
    const float o0 = o_rec[off + lane],      o1 = o_rec[off + lane + 32];
    const float g0 = g_raw[off + lane],      g1 = g_raw[off + lane + 32];
    const float s0 = g0 / (1.0f + expf(-g0)), s1 = g1 / (1.0f + expf(-g1));
    const float u0 = o0 * s0,                u1 = o1 * s1;
    const float sum2 = nb_warp_sum(u0 * u0 + u1 * u1);
    const float inv  = rsqrtf(sum2 * (1.0f / 64.0f) + eps);
    y_out[off + lane]      = u0 * inv * ssm_norm[h * 64 + lane];
    y_out[off + lane + 32] = u1 * inv * ssm_norm[h * 64 + lane + 32];
}

static __global__ void k_nb_gdp_gate_norm_bwd(
        const float * __restrict__ o_rec,    // [T, 24, 64]
        const float * __restrict__ g_raw,    // [T, 24, 64]
        const float * __restrict__ ssm_norm, // [24, 64]
        const float * __restrict__ d_y,      // [T, 24, 64]
        float       * __restrict__ d_o_rec,  // [T, 24, 64]
        float       * __restrict__ d_g_raw,  // [T, 24, 64]
        int T, int H, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T || h >= H) return;

    const size_t off = (size_t(t) * H + h) * 64;
    const float o0 = o_rec[off + lane],      o1 = o_rec[off + lane + 32];
    const float g0 = g_raw[off + lane],      g1 = g_raw[off + lane + 32];
    const float sig0 = 1.0f / (1.0f + expf(-g0)), sig1 = 1.0f / (1.0f + expf(-g1));
    const float silu0 = g0 * sig0,           silu1 = g1 * sig1;
    const float u0 = o0 * silu0,             u1 = o1 * silu1;
    const float dy0 = d_y[off + lane]      * ssm_norm[h * 64 + lane];
    const float dy1 = d_y[off + lane + 32] * ssm_norm[h * 64 + lane + 32];

    const float sum2 = nb_warp_sum(u0 * u0 + u1 * u1);
    const float inv  = rsqrtf(sum2 * (1.0f / 64.0f) + eps);
    const float dot  = nb_warp_sum(dy0 * u0 + dy1 * u1);
    const float c    = dot * (inv * inv) * (1.0f / 64.0f);

    const float du0 = inv * (dy0 - u0 * c);
    const float du1 = inv * (dy1 - u1 * c);

    d_o_rec[off + lane]      = du0 * silu0;
    d_o_rec[off + lane + 32] = du1 * silu1;
    d_g_raw[off + lane]      = du0 * o0 * (sig0 * (1.0f + g0 * (1.0f - sig0)));
    d_g_raw[off + lane + 32] = du1 * o1 * (sig1 * (1.0f + g1 * (1.0f - sig1)));
}

// ===========================================================================
// 4. DSA Sparse-MQA (H=16, H_kv=1, Hd=256, NoPE, top_k=2048) Forward & Backward
// ===========================================================================

// Lightning Indexer scores (tiled 8-warp x 8-key = 64 keys/block; loads q_idx[t, 4, 128] ONCE into SMEM)
__launch_bounds__(256)
static __global__ void k_nb_indexer_scores(
        const float * __restrict__ q_idx, // [T, 4, 128]
        const float * __restrict__ k_idx, // [N_kv, 128]
        const float * __restrict__ w_idx, // [T, 4] (already scaled by 1/sqrt(512))
        float       * __restrict__ scores,// [T, N_kv]
        int T, int N_kv, int pos0) {
    const int j_base = blockIdx.x * 64;
    const int t      = blockIdx.y;
    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..7
    const int tid    = warp * 32 + lane; // 0..255
    if (t >= T || j_base > pos0 + t) return;

    __shared__ float sm_q[4 * 128];
    __shared__ float sm_w[4];
    const float * qt = q_idx + size_t(t) * 4 * 128;
    sm_q[tid]       = qt[tid];
    sm_q[tid + 256] = qt[tid + 256];
    if (tid < 4) sm_w[tid] = w_idx[size_t(t) * 4 + tid];
    __syncthreads();

    const int qpos = pos0 + t;
    const int j0 = j_base + warp * 8;
    for (int u = 0; u < 8; ++u) {
        const int j = j0 + u;
        if (j >= N_kv) break;
        if (j > qpos) {
            if (lane == 0) scores[size_t(t) * N_kv + j] = -INFINITY;
            continue;
        }
        const float * kj = k_idx + size_t(j) * 128;
        float k0 = kj[lane];
        float k1 = kj[lane + 32];
        float k2 = kj[lane + 64];
        float k3 = kj[lane + 96];
        float total = 0.0f;
#pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            const float * qh = sm_q + ih * 128;
            float dot = fmaf(qh[lane],      k0, 0.0f);
            dot       = fmaf(qh[lane + 32], k1, dot);
            dot       = fmaf(qh[lane + 64], k2, dot);
            dot       = fmaf(qh[lane + 96], k3, dot);
            dot = nb_warp_sum(dot);
            if (lane == 0) {
                total = fmaf(sm_w[ih], fmaxf(dot, 0.0f), total);
            }
        }
        if (lane == 0) scores[size_t(t) * N_kv + j] = total;
    }
}

__device__ __forceinline__ uint32_t nb_float_to_ordered_u32(float x) {
    if (x == 0.0f) x = 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Pure-GPU 4-pass 8-bit Radix-Select Top-K per query token (ZERO DtoH, ZERO host sync!).
// Matches exact std::nth_element descending score with smallest-index j tie-breaking.
__launch_bounds__(256)
static __global__ void k_nb_sparse_topk_radix(
        const float * __restrict__ scores, // [T, N_kv]
        int32_t     * __restrict__ dst_tk, // [T, K_sp]
        int T, int N_kv, int pos0, int K_sp) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;

    const int qpos = pos0 + t;
    const int qlen = (qpos + 1 < N_kv) ? (qpos + 1) : N_kv;
    int32_t * out = dst_tk + size_t(t) * K_sp;

    if (qlen <= K_sp) {
        for (int j = tid; j < K_sp; j += 256) {
            out[j] = (j < qlen) ? j : -1;
        }
        return;
    }

    const float * sr = scores + size_t(t) * N_kv;
    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_prefix;
    __shared__ uint32_t sm_mask;
    __shared__ int32_t  sm_rem_k;
    __shared__ uint32_t sm_out_cnt;
    __shared__ int32_t  sm_eq_taken;
    __shared__ uint32_t sm_warp_cnt[8];
    __shared__ uint32_t sm_warp_off[8];

    if (tid == 0) {
        sm_prefix   = 0u;
        sm_mask     = 0u;
        sm_rem_k    = K_sp;
        sm_out_cnt  = 0u;
        sm_eq_taken = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sm_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = sm_prefix;
        const uint32_t msk  = sm_mask;
        for (int j = tid; j < qlen; j += 256) {
            const uint32_t key = nb_float_to_ordered_u32(sr[j]);
            if ((key & msk) == pref) {
                atomicAdd(&sm_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = sm_rem_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = int32_t(sm_hist[b]);
                if (c >= rem) {
                    chosen = uint32_t(b);
                    break;
                }
                rem -= c;
            }
            sm_rem_k  = rem;
            sm_prefix = pref | (chosen << shift);
            sm_mask   = msk  | (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = sm_prefix;
    const int32_t eq_need = sm_rem_k; // exact number of ties (key == thresh) to take with smallest j

    // Pass A: scatter all strictly greater keys (key > thresh)
    for (int j = tid; j < qlen; j += 256) {
        if (nb_float_to_ordered_u32(sr[j]) > thresh) {
            const uint32_t p = atomicAdd(&sm_out_cnt, 1u);
            if (int32_t(p) < K_sp) out[p] = j;
        }
    }
    __syncthreads();

    const int32_t gt_total = int32_t(sm_out_cnt);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Pass B: deterministic ascending-j scan for exact smallest-j tie-breaking on key == thresh
    for (int base = 0; base < qlen; base += 256) {
        const int32_t cur_taken = sm_eq_taken;
        if (cur_taken >= eq_need) break;
        const int j = base + tid;
        const bool is_eq = (j < qlen) && (nb_float_to_ordered_u32(sr[j]) == thresh);
        const uint32_t mask_w = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t rank_w = __popc(mask_w & ((1u << lane) - 1u));
        if (lane == 0) sm_warp_cnt[warp] = __popc(mask_w);
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int w = 0; w < 8; ++w) {
                sm_warp_off[w] = acc;
                acc += sm_warp_cnt[w];
            }
            sm_eq_taken = cur_taken + int32_t(acc);
        }
        __syncthreads();
        if (is_eq) {
            const int32_t r = cur_taken + int32_t(sm_warp_off[warp] + rank_w);
            if (r < eq_need && gt_total + r < K_sp) {
                out[gt_total + r] = j;
            }
        }
        __syncthreads();
    }
}

// 16-Head-Shared MQA Forward (H=16, H_kv=1, Hd=256, NoPE):
// 1 block of 16 warps (512 threads) per query token t: stages 8 keys per barrier with coalesced float4 loads
// (8x fewer barriers, identical sequential FP32 softmax accumulation order!).
__launch_bounds__(512)
static __global__ void k_nb_mqa_fwd(
        const float   * __restrict__ Q,        // [T, 16, 256]
        const float   * __restrict__ K_all,    // [N_kv, 256]
        const float   * __restrict__ V_all,    // [N_kv, 256]
        const int32_t * __restrict__ topk_idx, // nullable [T, K_sp]
        float         * __restrict__ O,        // [T, 16, 256]
        float         * __restrict__ LSE,      // [T, 16]
        int T, int H, int pos0, int K_sp, float scale) {
    const int t    = blockIdx.x;
    const int h    = threadIdx.y; // 0..15
    const int lane = threadIdx.x; // 0..31
    const int tid  = h * 32 + lane; // 0..511
    if (t >= T) return;

    __shared__ float   sm_k[8][256];
    __shared__ float   sm_v[8][256];
    __shared__ uint8_t sm_valid[8];

    const int qpos = pos0 + t;
    const int n_act = topk_idx ? K_sp : (qpos + 1);
    const float * qh = Q + (size_t(t) * H + h) * 256;
    float qv[8], ov[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = (h < H) ? qh[lane + i * 32] : 0.0f;
        ov[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int c_ld  = tid >> 6;          // 0..7 (64 threads per key)
    const int d4_ld = (tid & 63) << 2;   // 0, 4, ..., 252

    for (int a0 = 0; a0 < n_act; a0 += 8) {
        const int a = a0 + c_ld;
        const int j = (a < n_act) ? (topk_idx ? topk_idx[size_t(t) * K_sp + a] : a) : -1;
        const bool ok = (j >= 0 && j <= qpos);
        if ((tid & 63) == 0) {
            sm_valid[c_ld] = ok ? 1 : 0;
        }
        const float4 fk = ok ? *reinterpret_cast<const float4 *>(&K_all[size_t(ok ? j : 0) * 256 + d4_ld]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 fv = ok ? *reinterpret_cast<const float4 *>(&V_all[size_t(ok ? j : 0) * 256 + d4_ld]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4 *>(&sm_k[c_ld][d4_ld]) = fk;
        *reinterpret_cast<float4 *>(&sm_v[c_ld][d4_ld]) = fv;
        __syncthreads();

        if (h < H) {
            const int c_lim = (n_act - a0 < 8) ? (n_act - a0) : 8;
            for (int c = 0; c < c_lim; ++c) {
                if (!sm_valid[c]) continue;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], sm_k[c][lane + i * 32], dot);
                dot = nb_warp_sum(dot) * scale;

                const float m_new = fmaxf(m_max, dot);
                const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                const float exp_cur = expf(dot - m_new);
                l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ov[i] = ov[i] * exp_old + exp_cur * sm_v[c][lane + i * 32];
                }
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (h < H) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float * oh = O + (size_t(t) * H + h) * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[lane + i * 32] = ov[i] * inv_l;
        if (lane == 0) {
            LSE[size_t(t) * H + h] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;
        }
    }
}

// 16-Head-Shared MQA Backward (H=16, H_kv=1, Hd=256, NoPE):
// Stages Q[16,256] + dO[16,256] ONCE in SMEM (39.5 KB < 48 KB static SMEM) and tiles 4 keys per barrier:
// cuts barriers 4x and slashes per-key SMEM write traffic 256x (64 KB -> 256 B) while keeping exact FP32!
__launch_bounds__(512)
static __global__ void k_nb_mqa_bwd(
        const float   * __restrict__ Q,        // [T, 16, 256]
        const float   * __restrict__ K_all,    // [N_kv, 256]
        const float   * __restrict__ V_all,    // [N_kv, 256]
        const float   * __restrict__ O,        // [T, 16, 256]
        const float   * __restrict__ LSE,      // [T, 16]
        const float   * __restrict__ dO,       // [T, 16, 256]
        const int32_t * __restrict__ topk_idx, // nullable [T, K_sp]
        float         * __restrict__ dQ,       // [T, 16, 256]
        float         * __restrict__ dK_all,   // [N_kv, 256]
        float         * __restrict__ dV_all,   // [N_kv, 256]
        int T, int H, int pos0, int K_sp, float scale) {
    const int t    = blockIdx.x;
    const int h    = threadIdx.y; // 0..15
    const int lane = threadIdx.x; // 0..31
    const int tid  = h * 32 + lane; // 0..511
    if (t >= T) return;

    __shared__ float   sm_q[16][256];
    __shared__ float   sm_do[16][256];
    __shared__ float   sm_k[4][256];
    __shared__ float   sm_v[4][256];
    __shared__ float   sm_p[4][16];
    __shared__ float   sm_ds[4][16];
    __shared__ int32_t sm_j[4];

    const int qpos = pos0 + t;
    const int n_act = topk_idx ? K_sp : (qpos + 1);
    const size_t qoff = (size_t(t) * H + h) * 256;
    const float lse = (h < H) ? LSE[size_t(t) * H + h] : 0.0f;

    float qv[8], dov[8], dqv[8];
    float D_i = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        qv[i]  = (h < H) ? Q[qoff + d]  : 0.0f;
        dov[i] = (h < H) ? dO[qoff + d] : 0.0f;
        dqv[i] = 0.0f;
        sm_q[h][d]  = qv[i];
        sm_do[h][d] = dov[i];
        D_i = fmaf(dov[i], (h < H) ? O[qoff + d] : 0.0f, D_i);
    }
    D_i = nb_warp_sum(D_i);
    __syncthreads();

    const int c_ld   = tid >> 7;         // 0..3 (128 threads per key)
    const int sub_ld = tid & 127;        // 0..63 -> K float4, 64..127 -> V float4
    const bool is_v  = (sub_ld >= 64);
    const int d4_ld  = (sub_ld & 63) << 2;

    for (int a0 = 0; a0 < n_act; a0 += 4) {
        const int a = a0 + c_ld;
        const int j = (a < n_act) ? (topk_idx ? topk_idx[size_t(t) * K_sp + a] : a) : -1;
        const bool ok = (j >= 0 && j <= qpos);
        if (sub_ld == 0) {
            sm_j[c_ld] = ok ? j : -1;
        }
        const float * gsrc = is_v ? &V_all[size_t(ok ? j : 0) * 256 + d4_ld] : &K_all[size_t(ok ? j : 0) * 256 + d4_ld];
        const float4 fv = ok ? *reinterpret_cast<const float4 *>(gsrc) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float * sdst = is_v ? &sm_v[c_ld][d4_ld] : &sm_k[c_ld][d4_ld];
        *reinterpret_cast<float4 *>(sdst) = fv;
        __syncthreads();

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (sm_j[c] >= 0 && h < H) {
                float qk = 0.0f, dp = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qk = fmaf(qv[i],  sm_k[c][lane + i * 32], qk);
                    dp = fmaf(dov[i], sm_v[c][lane + i * 32], dp);
                }
                qk = nb_warp_sum(qk) * scale;
                dp = nb_warp_sum(dp);
                const float p_ij  = expf(qk - lse);
                const float ds_ij = p_ij * (dp - D_i) * scale;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dqv[i] = fmaf(ds_ij, sm_k[c][lane + i * 32], dqv[i]);
                }
                if (lane == 0) {
                    sm_p[c][h]  = p_ij;
                    sm_ds[c][h] = ds_ij;
                }
            } else if (lane == 0) {
                sm_p[c][h]  = 0.0f;
                sm_ds[c][h] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < 256) {
            const int d = tid;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int jc = sm_j[c];
                if (jc >= 0) {
                    float dk_sum = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < 16; ++hh) dk_sum = fmaf(sm_ds[c][hh], sm_q[hh][d], dk_sum);
                    atomicAdd(&dK_all[size_t(jc) * 256 + d], dk_sum);
                }
            }
        } else {
            const int d = tid - 256;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int jc = sm_j[c];
                if (jc >= 0) {
                    float dv_sum = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < 16; ++hh) dv_sum = fmaf(sm_p[c][hh], sm_do[hh][d], dv_sum);
                    atomicAdd(&dV_all[size_t(jc) * 256 + d], dv_sum);
                }
            }
        }
        __syncthreads();
    }

    if (h < H) {
        float * dqh = dQ + qoff;
#pragma unroll
        for (int i = 0; i < 8; ++i) dqh[lane + i * 32] = dqv[i];
    }
}

// Batched Prefix-Shared 16-Head-Shared MQA Forward (STRICT FP32, Red Line #1!)
// K_all/V_all layout: [0..P-1] = shared prefix, [P + suf_off[b] .. P + suf_off[b+1]-1] = suffix b!
__launch_bounds__(512)
static __global__ void k_nb_mqa_fwd_batch(
        const float   * __restrict__ Q,         // [T_tot, 16, 256]
        const float   * __restrict__ K_all,     // [P + T_tot, 256]
        const float   * __restrict__ V_all,     // [P + T_tot, 256]
        const int32_t * __restrict__ suf_off,   // [g + 1]
        const int32_t * __restrict__ tok_ep,    // [T_tot]
        const int32_t * __restrict__ tok_tloc,  // [T_tot]
        float         * __restrict__ O,         // [T_tot, 16, 256]
        float         * __restrict__ LSE,       // [T_tot, 16]
        int T_tot, int H, int P, float scale) {
    const int idx  = blockIdx.x;
    const int h    = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = h * 32 + lane;
    if (idx >= T_tot) return;

    __shared__ float sm_k[256];
    __shared__ float sm_v[256];

    const int b     = tok_ep[idx];
    const int t_loc = tok_tloc[idx];
    const int b0    = P + suf_off[b];
    const int n_act = P + t_loc + 1;

    const float * qh = Q + (size_t(idx) * H + h) * 256;
    float qv[8], ov[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = (h < H) ? qh[lane + i * 32] : 0.0f;
        ov[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int a = 0; a < n_act; ++a) {
        const int j = (a < P) ? a : (b0 + (a - P));
        if (tid < 256) sm_k[tid]       = __ldg(&K_all[size_t(j) * 256 + tid]);
        else           sm_v[tid - 256] = __ldg(&V_all[size_t(j) * 256 + (tid - 256)]);
        __syncthreads();

        if (h < H) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], sm_k[lane + i * 32], dot);
            dot = nb_warp_sum(dot) * scale;

            const float m_new   = fmaxf(m_max, dot);
            const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float exp_cur = expf(dot - m_new);
            l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
            for (int i = 0; i < 8; ++i) ov[i] = ov[i] * exp_old + exp_cur * sm_v[lane + i * 32];
            m_max = m_new;
        }
        __syncthreads();
    }

    if (h < H) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float * oh = O + (size_t(idx) * H + h) * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[lane + i * 32] = ov[i] * inv_l;
        if (lane == 0) LSE[size_t(idx) * H + h] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;
    }
}

// Batched Prefix-Shared 16-Head-Shared MQA Backward (STRICT FP32, Red Line #1!)
__launch_bounds__(512)
static __global__ void k_nb_mqa_bwd_batch(
        const float   * __restrict__ Q,
        const float   * __restrict__ K_all,
        const float   * __restrict__ V_all,
        const float   * __restrict__ O,
        const float   * __restrict__ LSE,
        const float   * __restrict__ dO,
        const int32_t * __restrict__ suf_off,
        const int32_t * __restrict__ tok_ep,
        const int32_t * __restrict__ tok_tloc,
        float         * __restrict__ dQ,
        float         * __restrict__ dK_all,
        float         * __restrict__ dV_all,
        int T_tot, int H, int P, float scale) {
    const int idx  = blockIdx.x;
    const int h    = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = h * 32 + lane;
    if (idx >= T_tot) return;

    __shared__ float sm_k[256];
    __shared__ float sm_v[256];
    __shared__ float sm_dk[16][256]; // 16 KB (dual dK/dV SMEM -> 5 -> 2 barriers/key + parallel 512-thread reduce!)
    __shared__ float sm_dv[16][256]; // 16 KB

    const int b     = tok_ep[idx];
    const int t_loc = tok_tloc[idx];
    const int b0    = P + suf_off[b];
    const int n_act = P + t_loc + 1;

    const size_t qoff = (size_t(idx) * H + h) * 256;
    const float lse   = (h < H) ? LSE[size_t(idx) * H + h] : 0.0f;

    float qv[8], dov[8], dqv[8];
    float D_i = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i]  = (h < H) ? Q[qoff + lane + i * 32] : 0.0f;
        dov[i] = (h < H) ? dO[qoff + lane + i * 32] : 0.0f;
        dqv[i] = 0.0f;
        D_i = fmaf(dov[i], (h < H) ? O[qoff + lane + i * 32] : 0.0f, D_i);
    }
    D_i = nb_warp_sum(D_i);

    for (int a = 0; a < n_act; ++a) {
        const int j = (a < P) ? a : (b0 + (a - P));
        if (tid < 256) sm_k[tid]       = __ldg(&K_all[size_t(j) * 256 + tid]);
        else           sm_v[tid - 256] = __ldg(&V_all[size_t(j) * 256 + (tid - 256)]);
        __syncthreads();

        if (h < H) {
            float qk = 0.0f, dp = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qk = fmaf(qv[i],  sm_k[lane + i * 32], qk);
                dp = fmaf(dov[i], sm_v[lane + i * 32], dp);
            }
            qk = nb_warp_sum(qk) * scale;
            dp = nb_warp_sum(dp);
            const float p_ij  = expf(qk - lse);
            const float ds_ij = p_ij * (dp - D_i) * scale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                dqv[i]      = fmaf(ds_ij, sm_k[d], dqv[i]);
                sm_dk[h][d] = ds_ij * qv[i];
                sm_dv[h][d] = p_ij  * dov[i];
            }
        }
        __syncthreads();
        if (tid < 256) {
            float dk_sum = 0.0f;
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) dk_sum += sm_dk[hh][tid];
            atomicAdd(&dK_all[size_t(j) * 256 + tid], dk_sum);
        } else {
            const int d = tid - 256;
            float dv_sum = 0.0f;
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) dv_sum += sm_dv[hh][d];
            atomicAdd(&dV_all[size_t(j) * 256 + d], dv_sum);
        }
        __syncthreads();
    }

    if (h < H) {
        float * dqh = dQ + qoff;
#pragma unroll
        for (int i = 0; i < 8; ++i) dqh[lane + i * 32] = dqv[i];
    }
}

// ===========================================================================
// 5. MoE Sigmoid Top-K Router Forward & Exact Backward + Weighted Reduction
// ===========================================================================

static __global__ void k_nb_moe_router_fwd(
        const float   * __restrict__ logits,     // [T, n_exp]
        const float   * __restrict__ bias,       // [n_exp] (nullable)
        int32_t       * __restrict__ ids,        // [T, n_used] (input if use_fixed_ids, output otherwise)
        float         * __restrict__ weights,    // [T, n_used]
        float         * __restrict__ w_raw,      // [T, n_used] (unnormalized sigmoid scores)
        float         * __restrict__ w_sum,      // [T]
        int T, int n_exp, int n_used, float w_scale, int norm_w, int bias_on_logits, bool use_fixed_ids) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;
    const float * lr = logits + size_t(t) * n_exp;

    __shared__ float sm_prob[512];
    __shared__ float sm_sel[512];

    for (int e = lane; e < n_exp; e += 32) {
        const float lv = lr[e];
        const float pv = 1.0f / (1.0f + expf(-lv));
        const float bv = bias ? bias[e] : 0.0f;
        sm_prob[e] = pv;
        sm_sel[e]  = (bias_on_logits ? lv : pv) + bv;
    }
    __syncwarp();

    if (lane == 0) {
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            int best_e = 0;
            if (use_fixed_ids) {
                best_e = ids[size_t(t) * n_used + k];
            } else {
                float best_s = -INFINITY;
                for (int e = 0; e < n_exp; ++e) {
                    if (sm_sel[e] > best_s) {
                        best_s = sm_sel[e];
                        best_e = e;
                    }
                }
                sm_sel[best_e] = -INFINITY;
                ids[size_t(t) * n_used + k] = best_e;
            }
            const float pr = sm_prob[best_e];
            w_raw[size_t(t) * n_used + k] = pr;
            sum += pr;
        }
        w_sum[t] = sum;
        const float denom = norm_w ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        for (int k = 0; k < n_used; ++k) {
            weights[size_t(t) * n_used + k] = (w_raw[size_t(t) * n_used + k] / denom) * w_scale;
        }
    }
}

static __global__ void k_nb_moe_reduce_fwd(
        const float * __restrict__ o_exp,   // [T, n_used, D_lat]
        const float * __restrict__ weights, // [T, n_used]
        float       * __restrict__ lat_out, // [T, D_lat]
        int T, int n_used, int D_lat) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D_lat) return;
    float s = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        s = fmaf(weights[size_t(t) * n_used + e], o_exp[(size_t(t) * n_used + e) * D_lat + d], s);
    }
    lat_out[size_t(t) * D_lat + d] = s;
}

static __global__ void k_nb_moe_reduce_bwd(
        const float * __restrict__ d_lat_out, // [T, D_lat]
        const float * __restrict__ o_exp,     // [T, n_used, D_lat]
        const float * __restrict__ weights,   // [T, n_used]
        float       * __restrict__ d_o_exp,   // [T, n_used, D_lat]
        float       * __restrict__ d_weights, // [T, n_used]
        int T, int n_used, int D_lat) {
    const int e = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || e >= n_used) return;
    const float w = weights[size_t(t) * n_used + e];
    const float * dl = d_lat_out + size_t(t) * D_lat;
    const float * oe = o_exp + (size_t(t) * n_used + e) * D_lat;
    float       * de = d_o_exp + (size_t(t) * n_used + e) * D_lat;

    float dw = 0.0f;
    for (int d = threadIdx.x; d < D_lat; d += blockDim.x) {
        const float g = dl[d];
        de[d] = g * w;
        dw = fmaf(g, oe[d], dw);
    }
    dw = nb_warp_sum(dw);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = dw;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0) d_weights[size_t(t) * n_used + e] = tot;
    }
}

// Exact router backward into d_x_routed[T, D] through ffn_gate_inp[n_exp, D]
static __global__ void k_nb_moe_router_bwd_dx(
        const float   * __restrict__ d_weights,    // [T, n_used]
        const float   * __restrict__ w_raw,        // [T, n_used]
        const float   * __restrict__ w_sum,        // [T]
        const int32_t * __restrict__ ids,          // [T, n_used]
        const float   * __restrict__ ffn_gate_inp, // [n_exp, D]
        float         * __restrict__ d_x_routed,   // [T, D] (added in-place!)
        int T, int n_used, int D, float w_scale, int norm_w) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;

    const float sum = w_sum[t];
    const bool active_norm = (norm_w != 0) && (sum > 6.103515625e-5f);
    const float denom = norm_w ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    float dot = 0.0f;
    if (active_norm) {
        for (int k = 0; k < n_used; ++k) {
            dot = fmaf(d_weights[size_t(t) * n_used + k], w_raw[size_t(t) * n_used + k], dot);
        }
        dot /= denom;
    }

    float dx = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const float wr = w_raw[size_t(t) * n_used + k];
        const float d_wr = (w_scale / denom) * (d_weights[size_t(t) * n_used + k] - (active_norm ? dot : 0.0f));
        const float d_lv = d_wr * wr * (1.0f - wr);
        const int exp_id = ids[size_t(t) * n_used + k];
        dx = fmaf(d_lv, ffn_gate_inp[size_t(exp_id) * D + d], dx);
    }
    d_x_routed[size_t(t) * D + d] += dx;
}

// ===========================================================================
// 6. Chunked 262,144-vocab FP32 TIS/OPD LM-Head Loss & Analytical d_logits
// ===========================================================================

static __global__ void k_nb_lm_head_lse_and_grad(
        const float   * __restrict__ logits,  // [C, V]
        const int32_t * __restrict__ tgt_ids, // [C]
        const uint8_t * __restrict__ mask,    // [C]
        const float   * __restrict__ d_lp,    // [C] (per-token d(loss)/d(lp), 0 if masked)
        float         * __restrict__ out_lp,  // [C]
        float         * __restrict__ d_logits,// [C, V] (nullable if !compute_grad)
        int C, int V, bool compute_grad) {
    const int t = blockIdx.x;
    if (t >= C) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if (!mask[t]) {
        if (tid == 0) out_lp[t] = 0.0f;
        if (compute_grad) {
            float * dr = d_logits + size_t(t) * V;
            for (int v = tid; v < V; v += blockDim.x) dr[v] = 0.0f;
        }
        return;
    }

    const float * lr = logits + size_t(t) * V;
    float mx = -INFINITY;
    for (int v = tid; v < V; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    mx = nb_warp_max(mx);
    __shared__ float sm[32];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nwarps) ? sm[lane] : -INFINITY;
        m = nb_warp_max(m);
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    const float max_val = sm[0];

    float se = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) se += expf(lr[v] - max_val);
    se = nb_warp_sum(se);
    if (lane == 0) sm[warp] = se;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < nwarps) ? sm[lane] : 0.0f;
        s = nb_warp_sum(s);
        if (lane == 0) sm[0] = s;
    }
    __syncthreads();
    const float sum_exp = sm[0];
    const float lse = max_val + logf(sum_exp);
    const int tgt = tgt_ids[t];
    if (tid == 0) {
        out_lp[t] = lr[tgt] - lse;
    }

    if (compute_grad) {
        const float dl = d_lp[t];
        const float inv_s = 1.0f / sum_exp;
        float * dr = d_logits + size_t(t) * V;
        for (int v = tid; v < V; v += blockDim.x) {
            const float prob = expf(lr[v] - max_val) * inv_s;
            const float ind  = (v == tgt) ? 1.0f : 0.0f;
            dr[v] = dl * (ind - prob);
        }
    }
}

// Fused 1-pass chunked 262K TIS/OPD LM-head kernel writing BF16 d_logits directly!
// Eliminates the duplicate LM-head forward pass and halves gradient DRAM traffic.
static __global__ void k_nb_lm_head_fused_tis_bwd_bf16(
        const float   * __restrict__ logits,       // [C, V]
        const int32_t * __restrict__ tgt_ids,      // [C]
        const uint8_t * __restrict__ mask,         // [C]
        const float   * __restrict__ lp_smp,       // [C]
        const float   * __restrict__ adv,          // [C]
        float         * __restrict__ out_lp,       // [C]
        __nv_bfloat16 * __restrict__ d_logits_bf16,// [C, V]
        int C, int V, float tis, int use_is, float inv_ntok_ls) {
    const int t = blockIdx.x;
    if (t >= C) return;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if (!mask[t]) {
        if (tid == 0) out_lp[t] = 0.0f;
        __nv_bfloat16 * dr = d_logits_bf16 + size_t(t) * V;
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int v = tid; v < V; v += blockDim.x) dr[v] = z;
        return;
    }

    const float * lr = logits + size_t(t) * V;
    float mx = -INFINITY;
    for (int v = tid; v < V; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    mx = nb_warp_max(mx);
    __shared__ float sm[32];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nwarps) ? sm[lane] : -INFINITY;
        m = nb_warp_max(m);
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    const float max_val = sm[0];

    float se = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) se += expf(lr[v] - max_val);
    se = nb_warp_sum(se);
    if (lane == 0) sm[warp] = se;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < nwarps) ? sm[lane] : 0.0f;
        s = nb_warp_sum(s);
        if (lane == 0) sm[0] = s;
    }
    __syncthreads();
    const float sum_exp = sm[0];
    const int tgt = tgt_ids[t];

    if (tid == 0) {
        const float lp = lr[tgt] - (max_val + logf(sum_exp));
        out_lp[t] = lp;
        float rho = 1.0f;
        if (use_is) {
            rho = expf(lp - lp_smp[t]);
            if (tis > 0.0f && rho > tis) rho = tis;
        }
        sm[1] = -rho * adv[t] * inv_ntok_ls;
    }
    __syncthreads();

    const float dl = sm[1];
    const float inv_s = 1.0f / sum_exp;
    __nv_bfloat16 * dr = d_logits_bf16 + size_t(t) * V;
    for (int v = tid; v < V; v += blockDim.x) {
        const float prob = expf(lr[v] - max_val) * inv_s;
        const float ind  = (v == tgt) ? 1.0f : 0.0f;
        dr[v] = __float2bfloat16_rn(dl * (ind - prob));
    }
}

// ===========================================================================
// 7. Persistent Optimizer & Scratch State Manager for NemoChonk Baton RL
// ===========================================================================

struct nb_param_slot {
    half  * f16_ptr = nullptr; // owned by llama_adapter_lora
    int64_t numel   = 0;
    float * f32_master = nullptr;
    float * grad       = nullptr;
    float * exp_avg    = nullptr;
    float * exp_avg_sq = nullptr;
    int     layer      = -1;
    int     proj       = -1; // 0..NB_PROJ_COUNT-1 or 100(exp_up_a/b), 101(exp_down_a/b)
    bool    is_b       = false;
    bool    is_3d      = false;
};

static __global__ void k_nb_f16_to_f32(const half * __restrict__ src, float * __restrict__ dst, int64_t N) {
    const int64_t i4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
    if (i4 + 3 < N) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(src + i4);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
        *reinterpret_cast<float4 *>(dst + i4) = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        for (int64_t i = i4; i < N; ++i) dst[i] = __half2float(src[i]);
    }
}

static __global__ void k_nb_add_dir_f16(const half * base, const float * dir, half * dst, float eps, int64_t N) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2half_rn(__half2float(base[i]) + eps * dir[i]);
}

// Vectorized float4 global grad-norm-sq + inf/nan detector (4x DRAM bandwidth vs scalar!)
static __global__ void k_nb_grad_norm_sq_vec4(
        const float * __restrict__ grad,
        int64_t N,
        float inv_scale,
        float * __restrict__ d_norm_sq,
        int32_t * __restrict__ d_found_inf) {
    const int64_t n4 = N >> 2;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    float sum = 0.0f;
    int bad = 0;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4; idx += stride) {
        const float4 g = reinterpret_cast<const float4 *>(grad)[idx];
        const float x = g.x * inv_scale, y = g.y * inv_scale, z = g.z * inv_scale, w = g.w * inv_scale;
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(w)) bad = 1;
        sum = fmaf(x, x, sum);
        sum = fmaf(y, y, sum);
        sum = fmaf(z, z, sum);
        sum = fmaf(w, w, sum);
    }
    if (blockIdx.x == 0 && threadIdx.x < (N & 3)) {
        const float x = grad[(n4 << 2) + threadIdx.x] * inv_scale;
        if (!isfinite(x)) bad = 1;
        sum = fmaf(x, x, sum);
    }
    sum = nb_warp_sum(sum);
    if (__any_sync(0xFFFFFFFFu, bad)) {
        if ((threadIdx.x & 31) == 0) atomicExch(d_found_inf, 1);
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0 && tot > 0.0f) atomicAdd(d_norm_sq, tot);
    }
}

// Vectorized float4 FP32 AdamW -> FP16 sync + zero_grad (scalar eff_scale, grid-stride for peak GB/s!)
static __global__ void k_nb_adamw_f32_to_f16_vec4(
        float * __restrict__ master,
        half  * __restrict__ w_f16,
        float * __restrict__ grad,
        float * __restrict__ exp_avg,
        float * __restrict__ exp_avg_sq,
        int64_t N,
        float lr, float beta1, float beta2, float eps, float decay,
        float bc1_inv, float bc2_inv, float eff_scale) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const int64_t n4 = N >> 2;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4; idx += stride) {
        float4 w  = reinterpret_cast<float4 *>(master)[idx];
        float4 g  = reinterpret_cast<float4 *>(grad)[idx];
        float4 m  = reinterpret_cast<float4 *>(exp_avg)[idx];
        float4 v  = reinterpret_cast<float4 *>(exp_avg_sq)[idx];

        auto upd = [&](float & wi, float gi, float & mi, float & vi) {
            gi *= eff_scale;
            mi = fmaf(beta1, mi, one_m_b1 * gi);
            vi = fmaf(beta2, vi, one_m_b2 * gi * gi);
            const float m_hat = mi * bc1_inv;
            const float v_hat = vi * bc2_inv;
            wi = wi * decay - lr * (m_hat / (sqrtf(v_hat) + eps));
        };
        upd(w.x, g.x, m.x, v.x);
        upd(w.y, g.y, m.y, v.y);
        upd(w.z, g.z, m.z, v.z);
        upd(w.w, g.w, m.w, v.w);

        reinterpret_cast<float4 *>(master)[idx]     = w;
        reinterpret_cast<float4 *>(exp_avg)[idx]    = m;
        reinterpret_cast<float4 *>(exp_avg_sq)[idx] = v;
        reinterpret_cast<float4 *>(grad)[idx]       = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        half2 h0 = __floats2half2_rn(w.x, w.y);
        half2 h1 = __floats2half2_rn(w.z, w.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&h0);
        packed.y = *reinterpret_cast<const uint32_t *>(&h1);
        reinterpret_cast<uint2 *>(w_f16)[idx] = packed;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && (N & 3) != 0) {
        for (int64_t i = n4 << 2; i < N; ++i) {
            float gi = grad[i] * eff_scale;
            float mi = fmaf(beta1, exp_avg[i], one_m_b1 * gi);
            float vi = fmaf(beta2, exp_avg_sq[i], one_m_b2 * gi * gi);
            float wi = master[i] * decay - lr * ((mi * bc1_inv) / (sqrtf(vi * bc2_inv) + eps));
            master[i]     = wi;
            exp_avg[i]    = mi;
            exp_avg_sq[i] = vi;
            grad[i]       = 0.0f;
            w_f16[i]      = __float2half_rn(wi);
        }
    }
}

struct nb_param_chunk {
    float * master;
    half  * f16_ptr;
    float * grad;
    float * exp_avg;
    float * exp_avg_sq;
    int64_t q4_start;
    int64_t q4_end;
    int64_t numel;
};

// Single-launch multi-tensor float4 grad-norm-sq + inf/nan detector (864 launches -> 1 launch!)
static __global__ void k_nb_grad_norm_sq_multi(
        const nb_param_chunk * __restrict__ chunks,
        int n_chunks,
        float inv_scale,
        float * __restrict__ d_norm_sq,
        int32_t * __restrict__ d_found_inf) {
    const int ci = blockIdx.x;
    if (ci >= n_chunks) return;
    const nb_param_chunk c = chunks[ci];
    float sum = 0.0f;
    int bad = 0;
    const float4 * g4 = reinterpret_cast<const float4 *>(c.grad);
    for (int64_t idx = c.q4_start + threadIdx.x; idx < c.q4_end; idx += blockDim.x) {
        const float4 g = g4[idx];
        const float x = g.x * inv_scale, y = g.y * inv_scale, z = g.z * inv_scale, w = g.w * inv_scale;
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(w)) bad = 1;
        sum = fmaf(x, x, fmaf(y, y, fmaf(z, z, fmaf(w, w, sum))));
    }
    if (c.q4_start == 0 && (c.numel & 3) != 0 && threadIdx.x < (c.numel & 3)) {
        const float x = c.grad[(c.numel & ~3LL) + threadIdx.x] * inv_scale;
        if (!isfinite(x)) bad = 1;
        sum = fmaf(x, x, sum);
    }
    sum = nb_warp_sum(sum);
    if (__any_sync(0xFFFFFFFFu, bad)) {
        if ((threadIdx.x & 31) == 0) atomicExch(d_found_inf, 1);
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = nb_warp_sum(tot);
        if (lane == 0 && tot > 0.0f) atomicAdd(d_norm_sq, tot);
    }
}

// Single-launch multi-tensor float4 FP32 AdamW -> FP16 sync + zero_grad (864 launches -> 1 launch!)
static __global__ void k_nb_adamw_f32_to_f16_multi(
        const nb_param_chunk * __restrict__ chunks,
        int n_chunks,
        float lr, float beta1, float beta2, float eps, float decay,
        float bc1_inv, float bc2_inv, float eff_scale) {
    const int ci = blockIdx.x;
    if (ci >= n_chunks) return;
    const nb_param_chunk c = chunks[ci];
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    float4 * w4 = reinterpret_cast<float4 *>(c.master);
    float4 * g4 = reinterpret_cast<float4 *>(c.grad);
    float4 * m4 = reinterpret_cast<float4 *>(c.exp_avg);
    float4 * v4 = reinterpret_cast<float4 *>(c.exp_avg_sq);
    uint2  * h4 = reinterpret_cast<uint2  *>(c.f16_ptr);
    for (int64_t idx = c.q4_start + threadIdx.x; idx < c.q4_end; idx += blockDim.x) {
        float4 w = w4[idx];
        float4 g = g4[idx];
        float4 m = m4[idx];
        float4 v = v4[idx];
        auto upd = [&](float & wi, float gi, float & mi, float & vi) {
            gi *= eff_scale;
            mi = fmaf(beta1, mi, one_m_b1 * gi);
            vi = fmaf(beta2, vi, one_m_b2 * gi * gi);
            wi = wi * decay - lr * ((mi * bc1_inv) / (sqrtf(vi * bc2_inv) + eps));
        };
        upd(w.x, g.x, m.x, v.x);
        upd(w.y, g.y, m.y, v.y);
        upd(w.z, g.z, m.z, v.z);
        upd(w.w, g.w, m.w, v.w);
        w4[idx] = w;
        m4[idx] = m;
        v4[idx] = v;
        g4[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        half2 h0 = __floats2half2_rn(w.x, w.y);
        half2 h1 = __floats2half2_rn(w.z, w.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&h0);
        packed.y = *reinterpret_cast<const uint32_t *>(&h1);
        h4[idx] = packed;
    }
    if (c.q4_start == 0 && threadIdx.x == 0 && (c.numel & 3) != 0) {
        for (int64_t i = (c.numel & ~3LL); i < c.numel; ++i) {
            float gi = c.grad[i] * eff_scale;
            float mi = fmaf(beta1, c.exp_avg[i], one_m_b1 * gi);
            float vi = fmaf(beta2, c.exp_avg_sq[i], one_m_b2 * gi * gi);
            float wi = c.master[i] * decay - lr * ((mi * bc1_inv) / (sqrtf(vi * bc2_inv) + eps));
            c.master[i] = wi; c.exp_avg[i] = mi; c.exp_avg_sq[i] = vi; c.grad[i] = 0.0f;
            c.f16_ptr[i] = __float2half_rn(wi);
        }
    }
}

struct nb_buf {
    void * ptr = nullptr;
    size_t cap = 0;
    ~nb_buf() { if (ptr) cudaFree(ptr); }
    void release() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        cap = 0;
    }
    template <typename T>
    T * as() const {
        return reinterpret_cast<T *>(ptr);
    }
    template <typename T>
    T * ensure(size_t count) {
        const size_t need = count * sizeof(T);
        if (need > cap) {
            if (ptr) cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
            if (cudaMalloc(&ptr, need) != cudaSuccess) return nullptr;
            cap = need;
        }
        return reinterpret_cast<T *>(ptr);
    }
};

struct nemochonk_baton_state {
    std::mutex mu;
    std::vector<nb_param_slot> params;
    // Fast lookup: [il][proj][is_b] -> slot index (-1 if absent)
    std::vector<int> dense_slot; // [n_layer * NB_PROJ_COUNT * 2]
    std::vector<int> exp_slot;   // [n_layer * 4] (up_a, up_b, down_a, down_b)

    uint64_t cached_lora_ver = 0;
    uint64_t opt_step        = 0;
    float    loss_scale      = 1.0f;
    bool     grads_are_zero  = false;

    float   * d_norm_sq   = nullptr;
    int32_t * d_found_inf = nullptr;
    nb_buf    b_param_chunks;
    int       n_param_chunks = 0;

    // Reusable scratch buffers
    nb_buf b_ids, b_tgt, b_mask, b_dlp, b_lp, b_lp_smp, b_adv;
    nb_buf b_S_in_layers;   // [cached_legs, n_layer, T_leg, 3, D]
    nb_buf b_S_final_legs;  // [cached_legs, T_leg, 3, D]
    nb_buf b_S_cur, b_S_nxt, b_dS_cur, b_dS_nxt;
    nb_buf b_h_in, b_x_att, b_h_moe_in, b_x_routed, b_h_ffn_in, b_x_ffn;
    nb_buf b_d_h, b_d_x_att, b_d_x_routed, b_d_x_ffn, b_att_out, b_d_att_out, b_ffn_out, b_d_ffn_out;
    // GDP scratch
    nb_buf b_q, b_k, b_v, b_conv_pre, b_mixed, b_qn, b_kn, b_vp, b_graw, b_braw, b_glog, b_bsig;
    nb_buf b_orec, b_wg, b_unorm, b_Hseg, b_Sdec, b_delta, b_err;
    nb_buf b_dq, b_dk, b_dv, b_dmixed, b_dqn, b_dkn, b_dvp, b_dgraw, b_dbraw, b_dglog, b_dbsig, b_dorec, b_dwg, b_dunorm;
    // Cross-leg GDP carries: [n_gdp_layers, ...]
    nb_buf b_H_legs;    // [h_stride+1 (or n_legs+1), 32, 24, 64, 128]
    nb_buf b_conv_legs; // [h_stride+1 (or n_legs+1), 32, 3, 16896]
    nb_buf b_H_ckpt;    // [n_ckpt, 32, 24, 64, 128] when h_stride > 1
    nb_buf b_conv_ckpt; // [n_ckpt, 32, 3, 16896] when h_stride > 1
    nb_buf b_dH_carry;  // [32, 24, 64, 128]
    nb_buf b_dconv_carry; // [32, 3, 16896]
    // Cross-leg MQA carries: [8, N_total, 256]
    nb_buf b_K_all, b_V_all, b_dK_all, b_dV_all, b_mqa_O, b_mqa_LSE;
    nb_buf b_idx_k_all, b_idx_q, b_idx_w, b_idx_ln, b_idx_scores, b_idx_topk, b_idx_topk_all;
    // MoE / Dense FFN scratch
    nb_buf b_ffn_u, b_ffn_a, b_ffn_du, b_ffn_da;
    nb_buf b_sh_u, b_sh_a, b_sh_out, b_sh_du, b_sh_da;
    nb_buf b_r_logits, b_r_ids, b_r_w, b_r_wraw, b_r_wsum, b_r_dw, b_fixed_r_ids;
    nb_buf b_moe_counts, b_moe_offsets, b_moe_cursor, b_moe_sorted_te, b_moe_inv_perm, b_moe_tiles, b_moe_n_tiles;
    nb_buf b_mc_mqa_q, b_mc_mqa_O, b_mc_mqa_LSE, b_mc_mqa_att, b_mc_mqa_tk;
    nb_buf b_lat, b_uexp, b_aexp, b_oexp, b_latout, b_latnorm, b_rout;
    nb_buf b_dlat, b_duexp, b_daexp, b_doexp, b_dlatout, b_dlatnorm;
    // Zero-recompute MoE activation cache (PASS 1 -> PASS 2c, dynamic UMA budget!)
    nb_buf b_mc_uexp, b_mc_oexp, b_mc_sh_u, b_mc_lat, b_mc_latout;
    nb_buf b_mc_rids, b_mc_rw, b_mc_rwraw, b_mc_rwsum;
    nb_buf b_mc_offsets, b_mc_sorted_te, b_mc_tiles, b_mc_n_tiles;
    nb_buf b_mc_lora_tmp_up, b_mc_lora_tmp_dn;
    // Batched prefix-shared group metadata
    nb_buf b_pg_suf_off, b_pg_seg_off, b_pg_tok_ep, b_pg_tok_tloc;
    // LoRA & cuBLAS Tensor Core temporary buffers
    nb_buf b_bf16_tmp, b_split_y, b_lora_w_f32;
    nb_buf b_lora_tmp, b_lora_dtmp, b_moe_lora_tmp, b_moe_lora_dtmp, b_moe_lora_y;
    // LM-head chunk buffers
    nb_buf b_lm_logits, b_lm_dlogits, b_lm_dlogits_bf16;

    // Cross-episode / cross-window shared-prefix PASS 1 forward state cache (up to 65,536 mask==0 tokens, partial LCP + mm_spans!)
    bool                  pfx_valid      = false;
    bool                  pfx_has_h_last = false;
    uint64_t              pfx_lora_ver   = 0;
    uint64_t              pfx_opt_step   = 0;
    int                   pfx_leg_len    = 0;
    int                   pfx_n_legs     = 0;
    std::vector<int32_t>  pfx_ids;
    std::vector<uint64_t> pfx_leg_mm_hash;
    nb_buf b_pfx_H, b_pfx_conv, b_pfx_K, b_pfx_V, b_pfx_idx_k, b_pfx_idx_topk, b_pfx_h_last;

    // Detached blk.40 MTP drafter rider transient buffers
    nb_buf b_h_last_ep;
    nb_buf b_mtp_eh_cat, b_mtp_deh_cat, b_mtp_e_raw, b_mtp_h_raw, b_mtp_e_norm, b_mtp_h_norm;
    nb_buf b_mtp_x, b_mtp_dx, b_mtp_res, b_mtp_dres, b_mtp_y, b_mtp_dy;
    nb_buf b_mtp_K_all, b_mtp_V_all, b_mtp_dK_all, b_mtp_dV_all, b_mtp_idx_k_all, b_mtp_ones;

    void release_prefix_cache() {
        pfx_valid      = false;
        pfx_has_h_last = false;
        pfx_n_legs     = 0;
        pfx_ids.clear();
        pfx_leg_mm_hash.clear();
        b_pfx_H.release(); b_pfx_conv.release();
        b_pfx_K.release(); b_pfx_V.release();
        b_pfx_idx_k.release(); b_pfx_idx_topk.release();
        b_pfx_h_last.release();
    }

    // Release ALL transient per-leg / wide-window / MTP Baton scratch buffers before
    // ~rl_baton_kv_suspend_guard() re-reserves the 19.7 GiB 8 x 262,144 KV/sched pool.
    // Preserves persistent LoRA params/grads/AdamW state (and optionally b_pfx_* across
    // multi-segment do_step=0 chunked accumulation until /rl/baton_grads_export).
    void release_step_scratch(bool keep_prefix_cache = false) {
        b_ids.release(); b_tgt.release(); b_mask.release(); b_dlp.release(); b_lp.release(); b_lp_smp.release(); b_adv.release();
        b_S_in_layers.release(); b_S_final_legs.release();
        b_S_cur.release(); b_S_nxt.release(); b_dS_cur.release(); b_dS_nxt.release();
        b_h_in.release(); b_x_att.release(); b_h_moe_in.release(); b_x_routed.release(); b_h_ffn_in.release(); b_x_ffn.release();
        b_d_h.release(); b_d_x_att.release(); b_d_x_routed.release(); b_d_x_ffn.release();
        b_att_out.release(); b_d_att_out.release(); b_ffn_out.release(); b_d_ffn_out.release();
        b_q.release(); b_k.release(); b_v.release(); b_conv_pre.release(); b_mixed.release();
        b_qn.release(); b_kn.release(); b_vp.release(); b_graw.release(); b_braw.release(); b_glog.release(); b_bsig.release();
        b_orec.release(); b_wg.release(); b_unorm.release(); b_Hseg.release(); b_Sdec.release(); b_delta.release(); b_err.release();
        b_dq.release(); b_dk.release(); b_dv.release(); b_dmixed.release(); b_dqn.release(); b_dkn.release(); b_dvp.release();
        b_dgraw.release(); b_dbraw.release(); b_dglog.release(); b_dbsig.release(); b_dorec.release(); b_dwg.release(); b_dunorm.release();
        b_H_legs.release(); b_conv_legs.release(); b_H_ckpt.release(); b_conv_ckpt.release(); b_dH_carry.release(); b_dconv_carry.release();
        b_K_all.release(); b_V_all.release(); b_dK_all.release(); b_dV_all.release(); b_mqa_O.release(); b_mqa_LSE.release();
        b_idx_k_all.release(); b_idx_q.release(); b_idx_w.release(); b_idx_ln.release(); b_idx_scores.release(); b_idx_topk.release(); b_idx_topk_all.release();
        b_ffn_u.release(); b_ffn_a.release(); b_ffn_du.release(); b_ffn_da.release();
        b_sh_u.release(); b_sh_a.release(); b_sh_out.release(); b_sh_du.release(); b_sh_da.release();
        b_r_logits.release(); b_r_ids.release(); b_r_w.release(); b_r_wraw.release(); b_r_wsum.release(); b_r_dw.release(); b_fixed_r_ids.release();
        b_moe_counts.release(); b_moe_offsets.release(); b_moe_cursor.release(); b_moe_sorted_te.release(); b_moe_inv_perm.release(); b_moe_tiles.release(); b_moe_n_tiles.release();
        b_mc_mqa_q.release(); b_mc_mqa_O.release(); b_mc_mqa_LSE.release(); b_mc_mqa_att.release(); b_mc_mqa_tk.release();
        b_lat.release(); b_uexp.release(); b_aexp.release(); b_oexp.release(); b_latout.release(); b_latnorm.release(); b_rout.release();
        b_dlat.release(); b_duexp.release(); b_daexp.release(); b_doexp.release(); b_dlatout.release(); b_dlatnorm.release();
        b_mc_uexp.release(); b_mc_oexp.release(); b_mc_sh_u.release(); b_mc_lat.release(); b_mc_latout.release();
        b_mc_rids.release(); b_mc_rw.release(); b_mc_rwraw.release(); b_mc_rwsum.release();
        b_mc_offsets.release(); b_mc_sorted_te.release(); b_mc_tiles.release(); b_mc_n_tiles.release();
        b_mc_lora_tmp_up.release(); b_mc_lora_tmp_dn.release();
        b_pg_suf_off.release(); b_pg_seg_off.release(); b_pg_tok_ep.release(); b_pg_tok_tloc.release();
        b_bf16_tmp.release(); b_split_y.release(); b_lora_w_f32.release();
        b_lora_tmp.release(); b_lora_dtmp.release(); b_moe_lora_tmp.release(); b_moe_lora_dtmp.release(); b_moe_lora_y.release();
        b_lm_logits.release(); b_lm_dlogits.release(); b_lm_dlogits_bf16.release();
        b_h_last_ep.release();
        b_mtp_eh_cat.release(); b_mtp_deh_cat.release(); b_mtp_e_raw.release(); b_mtp_h_raw.release(); b_mtp_e_norm.release(); b_mtp_h_norm.release();
        b_mtp_x.release(); b_mtp_dx.release(); b_mtp_res.release(); b_mtp_dres.release(); b_mtp_y.release(); b_mtp_dy.release();
        b_mtp_K_all.release(); b_mtp_V_all.release(); b_mtp_dK_all.release(); b_mtp_dV_all.release(); b_mtp_idx_k_all.release(); b_mtp_ones.release();
        if (!keep_prefix_cache) {
            release_prefix_cache();
        }
    }

    void free_params() {
        for (auto & s : params) {
            if (s.f32_master) cudaFree(s.f32_master);
            if (s.grad)       cudaFree(s.grad);
            if (s.exp_avg)    cudaFree(s.exp_avg);
            if (s.exp_avg_sq) cudaFree(s.exp_avg_sq);
        }
        params.clear();
        dense_slot.clear();
        exp_slot.clear();
        cached_lora_ver = 0;
    }

    ~nemochonk_baton_state() {
        free_params();
        if (d_norm_sq)   cudaFree(d_norm_sq);
        if (d_found_inf) cudaFree(d_found_inf);
    }

    bool has_opt_state = false;

    bool sync_params(const nemochonk_baton_model_desc & m, bool reset_opt, bool need_opt_state, cudaStream_t stream) {
        if (!d_norm_sq)   cudaMalloc(&d_norm_sq,   sizeof(float));
        if (!d_found_inf) cudaMalloc(&d_found_inf, sizeof(int32_t));

        // Check if parameter pointer table matches
        bool same = !params.empty() && dense_slot.size() == size_t(m.n_layer) * NB_PROJ_COUNT * 2;
        if (same) {
            for (int il = 0; il < m.n_layer && same; ++il) {
                const auto & L = m.layers[il];
                for (int p = 0; p < NB_PROJ_COUNT && same; ++p) {
                    int ia = dense_slot[(il * NB_PROJ_COUNT + p) * 2 + 0];
                    int ib = dense_slot[(il * NB_PROJ_COUNT + p) * 2 + 1];
                    if ((ia >= 0 ? params[ia].f16_ptr : nullptr) != L.lora_a[p] ||
                        (ib >= 0 ? params[ib].f16_ptr : nullptr) != L.lora_b[p]) same = false;
                }
                if ((exp_slot[il * 4 + 0] >= 0 ? params[exp_slot[il * 4 + 0]].f16_ptr : nullptr) != L.exp_up_lora_a ||
                    (exp_slot[il * 4 + 1] >= 0 ? params[exp_slot[il * 4 + 1]].f16_ptr : nullptr) != L.exp_up_lora_b ||
                    (exp_slot[il * 4 + 2] >= 0 ? params[exp_slot[il * 4 + 2]].f16_ptr : nullptr) != L.exp_down_lora_a ||
                    (exp_slot[il * 4 + 3] >= 0 ? params[exp_slot[il * 4 + 3]].f16_ptr : nullptr) != L.exp_down_lora_b) {
                    same = false;
                }
            }
        }

        auto rebuild_chunks = [&]() {
            std::vector<nb_param_chunk> h_chunks;
            constexpr int64_t CHUNK_Q4 = 32768; // 131K floats/block -> ~4,500 blocks across 593.6M params!
            for (const auto & s : params) {
                const int64_t n4 = s.numel >> 2;
                if (n4 == 0) {
                    h_chunks.push_back({s.f32_master, s.f16_ptr, s.grad, s.exp_avg, s.exp_avg_sq, 0, 0, s.numel});
                } else {
                    for (int64_t q = 0; q < n4; q += CHUNK_Q4) {
                        h_chunks.push_back({s.f32_master, s.f16_ptr, s.grad, s.exp_avg, s.exp_avg_sq, q, std::min(n4, q + CHUNK_Q4), s.numel});
                    }
                }
            }
            n_param_chunks = (int) h_chunks.size();
            auto * d_ch = b_param_chunks.ensure<nb_param_chunk>(std::max(1, n_param_chunks));
            if (d_ch && n_param_chunks > 0) {
                cudaMemcpyAsync(d_ch, h_chunks.data(), size_t(n_param_chunks) * sizeof(nb_param_chunk), cudaMemcpyHostToDevice, stream);
            }
        };

        if (!same) {
            pfx_valid = false;
            free_params();
            has_opt_state = false;
            dense_slot.assign(size_t(m.n_layer) * NB_PROJ_COUNT * 2, -1);
            exp_slot.assign(size_t(m.n_layer) * 4, -1);

            auto add_slot = [&](void * ptr, int64_t numel, int il, int proj, bool is_b, bool is_3d) -> int {
                if (!ptr || numel <= 0) return -1;
                nb_param_slot s;
                s.f16_ptr = reinterpret_cast<half *>(ptr);
                s.numel   = numel;
                s.layer   = il;
                s.proj    = proj;
                s.is_b    = is_b;
                s.is_3d   = is_3d;
                if (cudaMalloc(&s.grad, size_t(numel) * sizeof(float)) != cudaSuccess) {
                    return -2;
                }
                cudaMemsetAsync(s.grad, 0, size_t(numel) * sizeof(float), stream);
                if (need_opt_state) {
                    if (cudaMalloc(&s.f32_master, size_t(numel) * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&s.exp_avg,    size_t(numel) * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&s.exp_avg_sq, size_t(numel) * sizeof(float)) != cudaSuccess) {
                        if (s.f32_master) cudaFree(s.f32_master);
                        if (s.grad)       cudaFree(s.grad);
                        if (s.exp_avg)    cudaFree(s.exp_avg);
                        if (s.exp_avg_sq) cudaFree(s.exp_avg_sq);
                        return -2;
                    }
                    const int blk = 256;
                    const int grd = int((numel + blk - 1) / blk);
                    k_nb_f16_to_f32<<<grd, blk, 0, stream>>>(s.f16_ptr, s.f32_master, numel);
                    cudaMemsetAsync(s.exp_avg,    0, size_t(numel) * sizeof(float), stream);
                    cudaMemsetAsync(s.exp_avg_sq, 0, size_t(numel) * sizeof(float), stream);
                }
                int idx = (int) params.size();
                params.push_back(s);
                return idx;
            };

            for (int il = 0; il < m.n_layer; ++il) {
                const auto & L = m.layers[il];
                for (int p = 0; p < NB_PROJ_COUNT; ++p) {
                    if (L.lora_a[p] && L.lora_b[p] && L.lora_r[p] > 0) {
                        int ia = add_slot(L.lora_a[p], int64_t(L.lora_r[p]) * L.w_K[p], il, p, false, false);
                        int ib = add_slot(L.lora_b[p], int64_t(L.w_M[p]) * L.lora_r[p], il, p, true,  false);
                        if (ia == -2 || ib == -2) { free_params(); return false; }
                        dense_slot[(il * NB_PROJ_COUNT + p) * 2 + 0] = ia;
                        dense_slot[(il * NB_PROJ_COUNT + p) * 2 + 1] = ib;
                    }
                }
                if (L.ffn_kind == 2) {
                    if (L.exp_up_lora_a && L.exp_up_lora_b && L.exp_up_lora_r > 0) {
                        int ia = add_slot(L.exp_up_lora_a, int64_t(m.n_expert) * L.exp_up_lora_r * m.moe_latent, il, 100, false, true);
                        int ib = add_slot(L.exp_up_lora_b, int64_t(m.n_expert) * m.moe_ff * L.exp_up_lora_r,     il, 100, true,  true);
                        if (ia == -2 || ib == -2) { free_params(); return false; }
                        exp_slot[il * 4 + 0] = ia;
                        exp_slot[il * 4 + 1] = ib;
                    }
                    if (L.exp_down_lora_a && L.exp_down_lora_b && L.exp_down_lora_r > 0) {
                        int ia = add_slot(L.exp_down_lora_a, int64_t(m.n_expert) * L.exp_down_lora_r * m.moe_ff,     il, 101, false, true);
                        int ib = add_slot(L.exp_down_lora_b, int64_t(m.n_expert) * m.moe_latent * L.exp_down_lora_r, il, 101, true,  true);
                        if (ia == -2 || ib == -2) { free_params(); return false; }
                        exp_slot[il * 4 + 2] = ia;
                        exp_slot[il * 4 + 3] = ib;
                    }
                }
            }
            has_opt_state = need_opt_state;
            rebuild_chunks();
            cached_lora_ver = m.lora_version;
            opt_step = 0;
            grads_are_zero = true;
        } else {
            if (need_opt_state && !has_opt_state) {
                for (auto & s : params) {
                    if (cudaMalloc(&s.f32_master, size_t(s.numel) * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&s.exp_avg,    size_t(s.numel) * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&s.exp_avg_sq, size_t(s.numel) * sizeof(float)) != cudaSuccess) {
                        free_params();
                        return false;
                    }
                    const int blk = 256;
                    const int grd = int((s.numel + blk - 1) / blk);
                    k_nb_f16_to_f32<<<grd, blk, 0, stream>>>(s.f16_ptr, s.f32_master, s.numel);
                    cudaMemsetAsync(s.exp_avg,    0, size_t(s.numel) * sizeof(float), stream);
                    cudaMemsetAsync(s.exp_avg_sq, 0, size_t(s.numel) * sizeof(float), stream);
                }
                has_opt_state = true;
                rebuild_chunks();
                opt_step = 0;
                cached_lora_ver = m.lora_version;
            } else if (reset_opt || m.lora_version != cached_lora_ver) {
                pfx_valid = false;
                if (has_opt_state) {
                    for (auto & s : params) {
                        const int blk = 256;
                        const int grd = int((s.numel + blk - 1) / blk);
                        k_nb_f16_to_f32<<<grd, blk, 0, stream>>>(s.f16_ptr, s.f32_master, s.numel);
                        if (reset_opt) {
                            cudaMemsetAsync(s.exp_avg,    0, size_t(s.numel) * sizeof(float), stream);
                            cudaMemsetAsync(s.exp_avg_sq, 0, size_t(s.numel) * sizeof(float), stream);
                        }
                    }
                }
                if (reset_opt) opt_step = 0;
                cached_lora_ver = m.lora_version;
            }
        }
        return true;
    }

    void zero_grads(cudaStream_t stream) {
        if (grads_are_zero) return;
        for (auto & s : params) {
            cudaMemsetAsync(s.grad, 0, size_t(s.numel) * sizeof(float), stream);
        }
        grads_are_zero = true;
    }
};

static nemochonk_baton_state & get_nb_state() {
    static nemochonk_baton_state st;
    return st;
}

static nemochonk_baton_state & get_nb_mtp_state() {
    static nemochonk_baton_state mtp_st;
    return mtp_st;
}

// ===========================================================================
// 8. Dense & MoE Linear Helpers (cuBLAS BF16 Tensor Core + Grouped MXFP4 WMMA)
// ===========================================================================

static void nb_dense_fwd(
        cublasHandle_t cb, bool fast_tc, bool use_split_bf16,
        const nemochonk_baton_layer_desc & L, int proj,
        const float * X, float * Y, float * lora_tmp,
        __nv_bfloat16 * bf16_pair, float * split_y, float * lora_w_f32,
        int T, cudaStream_t stream, bool x_bf16_ready = false) {
    const int M = L.w_M[proj];
    const int K = L.w_K[proj];
    if (fast_tc && cb) {
        const int64_t nx = int64_t(T) * K;
        const int64_t ny = int64_t(T) * M;
        const float one = 1.0f, zero = 0.0f;
        if (use_split_bf16) {
            if (!x_bf16_ready) nb_launch_f32_to_bf16_split_pair(X, bf16_pair, nx, stream);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, 2 * T, K,
                &one, L.w_bf16[proj], CUDA_R_16BF, K,
                bf16_pair, CUDA_R_16BF, K,
                &zero, split_y, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            nb_launch_sum_split_pair(split_y, Y, ny, stream);
        } else {
            if (!x_bf16_ready) nb_launch_f32_to_bf16(X, bf16_pair, nx, stream);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K,
                &one, L.w_bf16[proj], CUDA_R_16BF, K,
                bf16_pair, CUDA_R_16BF, K,
                &zero, Y, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        if (L.lora_a[proj] && L.lora_b[proj] && L.lora_r[proj] > 0 && L.lora_scale[proj] != 0.0f) {
            const int r = L.lora_r[proj];
            const float sc = L.lora_scale[proj];
            const int64_t na = int64_t(r) * K;
            const int64_t nb = int64_t(M) * r;
            static const bool use_tf32_lora = (std::getenv("NB_TF32_LORA") && std::getenv("NB_TF32_LORA")[0] == '1');
            k_nb_f16_to_f32<<<int((((na + 3) >> 2) + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const half *>(L.lora_a[proj]), lora_w_f32, na);
            if (use_tf32_lora) {
                cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, r, T, K, &one, lora_w_f32, CUDA_R_32F, K, X, CUDA_R_32F, K, &zero, lora_tmp, CUDA_R_32F, r, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, r, T, K, &one, lora_w_f32, K, X, K, &zero, lora_tmp, r);
            }
            k_nb_f16_to_f32<<<int((((nb + 3) >> 2) + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const half *>(L.lora_b[proj]), lora_w_f32, nb);
            if (use_tf32_lora) {
                cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, r, &sc, lora_w_f32, CUDA_R_32F, r, lora_tmp, CUDA_R_32F, r, &one, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, r, &sc, lora_w_f32, r, lora_tmp, r, &one, Y, M);
            }
        }
        return;
    }
    nemochonk_rl_exact_bf16_mm(L.w_bf16[proj], X, Y, M, T, K, K, K, M, 1.0f, 0.0f, stream);
    if (L.lora_a[proj] && L.lora_b[proj] && L.lora_r[proj] > 0 && L.lora_scale[proj] != 0.0f) {
        const int r = L.lora_r[proj];
        volta_rl_exact_f16_mm(reinterpret_cast<const half *>(L.lora_a[proj]), X, false, lora_tmp, r, T, K, 1.0f, 0.0f, stream);
        volta_rl_exact_f16_mm(reinterpret_cast<const half *>(L.lora_b[proj]), lora_tmp, false, Y, M, T, r, L.lora_scale[proj], 1.0f, stream);
    }
}

static void nb_dense_bwd(
        cublasHandle_t cb, bool fast_tc, bool use_split_dy,
        nemochonk_baton_state & st,
        const nemochonk_baton_layer_desc & L, int il, int proj,
        const float * X, const float * dY, float * dX, float beta_dx,
        float * lora_tmp, float * lora_dtmp,
        __nv_bfloat16 * bf16_tmp, float * split_y, float * lora_w_f32,
        int T, cudaStream_t stream) {
    const int M = L.w_M[proj];
    const int K = L.w_K[proj];
    if (fast_tc && cb) {
        const int64_t ny = int64_t(T) * M;
        const int64_t nx = int64_t(T) * K;
        const float one = 1.0f, zero = 0.0f;
        if (use_split_dy) {
            nb_launch_f32_to_bf16_split_pair(dY, bf16_tmp, ny, stream);
            cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, K, 2 * T, M,
                &one, L.w_bf16[proj], CUDA_R_16BF, K,
                bf16_tmp, CUDA_R_16BF, M,
                &zero, split_y, CUDA_R_32F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (beta_dx == 0.0f) nb_launch_sum_split_pair(split_y, dX, nx, stream);
            else                 nb_launch_sum_split_pair_add(split_y, dX, beta_dx, nx, stream);
        } else {
            nb_launch_f32_to_bf16(dY, bf16_tmp, ny, stream);
            cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, K, T, M,
                &one, L.w_bf16[proj], CUDA_R_16BF, K,
                bf16_tmp, CUDA_R_16BF, M,
                &beta_dx, dX, CUDA_R_32F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        if (L.lora_a[proj] && L.lora_b[proj] && L.lora_r[proj] > 0 && L.lora_scale[proj] != 0.0f) {
            const int r = L.lora_r[proj];
            const float sc = L.lora_scale[proj];
            const half * A = reinterpret_cast<const half *>(L.lora_a[proj]);
            const half * B = reinterpret_cast<const half *>(L.lora_b[proj]);
            const int ia = st.dense_slot[(il * NB_PROJ_COUNT + proj) * 2 + 0];
            const int ib = st.dense_slot[(il * NB_PROJ_COUNT + proj) * 2 + 1];
            const int64_t na = int64_t(r) * K;
            const int64_t nb = int64_t(M) * r;
            float * a_f32 = lora_w_f32;
            float * b_f32 = lora_w_f32 + na;
            static const bool use_tf32_lora = (std::getenv("NB_TF32_LORA") && std::getenv("NB_TF32_LORA")[0] == '1');
            auto lora_gemm = [&](cublasOperation_t ta, cublasOperation_t tb, int m_, int n_, int k_, const float * al, const float * A_, int lda, const float * B_, int ldb, const float * be, float * C_, int ldc) {
                if (use_tf32_lora) {
                    cublasGemmEx(cb, ta, tb, m_, n_, k_, al, A_, CUDA_R_32F, lda, B_, CUDA_R_32F, ldb, be, C_, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                } else {
                    cublasSgemm(cb, ta, tb, m_, n_, k_, al, A_, lda, B_, ldb, be, C_, ldc);
                }
            };

            // 1) A -> F32 (reused in step 5!), lora_tmp[r, T] = A[K, r]^T @ X[K, T]
            k_nb_f16_to_f32<<<int((((na + 3) >> 2) + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
            lora_gemm(CUBLAS_OP_T, CUBLAS_OP_N, r, T, K, &one, a_f32, K, X, K, &zero, lora_tmp, r);
            // 2) dB[r, M] += sc * lora_tmp[r, T] @ dY[M, T]^T
            if (ib >= 0) {
                lora_gemm(CUBLAS_OP_N, CUBLAS_OP_T, r, M, T, &sc, lora_tmp, r, dY, M, &one, st.params[ib].grad, r);
            }
            // 3) B -> F32, lora_dtmp[r, T] = sc * B[r, M] @ dY[M, T]
            k_nb_f16_to_f32<<<int((((nb + 3) >> 2) + 255) / 256), 256, 0, stream>>>(B, b_f32, nb);
            lora_gemm(CUBLAS_OP_N, CUBLAS_OP_N, r, T, M, &sc, b_f32, r, dY, M, &zero, lora_dtmp, r);
            // 4) dA[K, r] += X[K, T] @ lora_dtmp[r, T]^T
            if (ia >= 0) {
                lora_gemm(CUBLAS_OP_N, CUBLAS_OP_T, K, r, T, &one, X, K, lora_dtmp, r, &one, st.params[ia].grad, K);
            }
            // 5) dX[K, T] += A[K, r] @ lora_dtmp[r, T] (reusing a_f32!)
            lora_gemm(CUBLAS_OP_N, CUBLAS_OP_N, K, T, r, &one, a_f32, K, lora_dtmp, r, &one, dX, K);
        }
        return;
    }

    nemochonk_bwd_bf16_dx(L.w_bf16[proj], dY, dX, M, T, K, 1.0f, beta_dx, stream);

    if (L.lora_a[proj] && L.lora_b[proj] && L.lora_r[proj] > 0 && L.lora_scale[proj] != 0.0f) {
        const int r = L.lora_r[proj];
        const float sc = L.lora_scale[proj];
        const half * A = reinterpret_cast<const half *>(L.lora_a[proj]);
        const half * B = reinterpret_cast<const half *>(L.lora_b[proj]);
        const int ia = st.dense_slot[(il * NB_PROJ_COUNT + proj) * 2 + 0];
        const int ib = st.dense_slot[(il * NB_PROJ_COUNT + proj) * 2 + 1];

        volta_rl_exact_f16_mm(A, X, false, lora_tmp, r, T, K, 1.0f, 0.0f, stream);
        if (ib >= 0) {
            k_nb_lora_db_f32<<<dim3(M, r), 128, 0, stream>>>(dY, lora_tmp, st.params[ib].grad, T, M, r, sc);
        }
        k_nb_lora_dtmp_f32<<<dim3(T, r), 128, 0, stream>>>(dY, B, lora_dtmp, T, M, r, sc);
        if (ia >= 0) {
            k_nb_lora_da_f32<<<dim3((K + 255) / 256, r), 256, 0, stream>>>(lora_dtmp, X, st.params[ia].grad, T, r, K);
        }
        k_nb_lora_dx_add_f32<<<dim3((K + 255) / 256, T), 256, 0, stream>>>(lora_dtmp, A, dX, T, r, K);
    }
}

static void nb_moe_exp_fwd(
        bool fast_tc,
        const void * w_mxfp4, size_t nb1, size_t nb2,
        const void * lora_a, const void * lora_b, int r_exp, float sc,
        const float * X, const int32_t * ids,
        const int32_t * exp_offsets, const int32_t * sorted_te,
        const nb_moe_tile_desc * tiles, const int32_t * d_n_tiles, int max_tiles,
        float * Y, float * lora_tmp, float * lora_y,
        int K, int M, int n_exp, int n_in_slots, int n_used, int T,
        bool X_is_permuted, bool Y_is_permuted,
        cudaStream_t stream,
        bool allow_q8_act = true) {
    if (fast_tc) {
        nemochonk_moe_mxfp4_grouped_fwd(
            w_mxfp4, X, sorted_te, tiles, d_n_tiles, max_tiles,
            Y, K, M, n_in_slots, n_used, nb1, nb2, X_is_permuted, Y_is_permuted, stream, allow_q8_act);
        if (lora_a && lora_b && r_exp > 0 && sc != 0.0f) {
            nemochonk_moe_lora_grouped_fwd_add(
                reinterpret_cast<const half *>(lora_a), reinterpret_cast<const half *>(lora_b),
                X, exp_offsets, sorted_te, lora_tmp, Y,
                K, M, r_exp, n_exp, n_in_slots, n_used, T * n_used, sc, X_is_permuted, Y_is_permuted, stream);
        }
        return;
    }
    nemochonk_rl_exact_mxfp4_mm_id(
        w_mxfp4, X, ids, Y, K, M, n_exp, n_in_slots, n_used, T,
        nb1, nb2, K, int64_t(n_in_slots) * K, n_used, M, int64_t(n_used) * M, stream);
    if (lora_a && lora_b && r_exp > 0 && sc != 0.0f) {
        nemochonk_rl_exact_f16_mm_id(
            reinterpret_cast<const half *>(lora_a), X, ids, lora_tmp,
            K, r_exp, n_exp, n_in_slots, n_used, T,
            K, int64_t(r_exp) * K, K, int64_t(n_in_slots) * K, n_used, r_exp, int64_t(n_used) * r_exp, stream);
        nemochonk_rl_exact_f16_mm_id(
            reinterpret_cast<const half *>(lora_b), lora_tmp, ids, lora_y,
            r_exp, M, n_exp, n_used, n_used, T,
            r_exp, int64_t(M) * r_exp, r_exp, int64_t(n_used) * r_exp, n_used, M, int64_t(n_used) * M, stream);
        const int64_t tot = int64_t(T) * n_used * M;
        k_nb_add_inplace<<<int((tot + 255) / 256), 256, 0, stream>>>(Y, lora_y, sc, tot);
    }
}

// ===========================================================================
// 9. Core 40-Layer Forward & Baton Reverse-Mode Backward Pass for 1 Episode
// ===========================================================================

struct nb_ep_stats {
    double loss_sum   = 0.0;
    double kl_k1_sum  = 0.0;
    double kl_k3_sum  = 0.0;
    double max_abs    = 0.0;
    int64_t ntok      = 0;
    int64_t clipped   = 0;
    int32_t legs_grad   = 0;
    int32_t legs_nograd = 0;
    int32_t prefix_hits = 0;
};

struct nb_prof {
    bool enabled = false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    double pass1_fwd      = 0.0;
    double pass2a_ckpt    = 0.0;
    double pass2b_lm      = 0.0;
    double bwd_recomp     = 0.0;
    double bwd_dense_ffn  = 0.0;
    double bwd_moe_exps   = 0.0;
    double bwd_moe_dense  = 0.0;
    double bwd_gdp_rec    = 0.0;
    double bwd_gdp_proj   = 0.0;
    double bwd_mqa        = 0.0;
    double bwd_mhc_norm   = 0.0;
    // Detailed sub-timers (NB_PROFILE=1)
    double p1_dense_proj  = 0.0;
    double p1_mxfp4_fwd   = 0.0;
    double p1_moe_lora    = 0.0;
    double p1_gdp_rec     = 0.0;
    double p1_mqa_kern    = 0.0;
    double p1_mc_save     = 0.0;
    double bwd_mxfp4_dn   = 0.0;
    double bwd_mxfp4_up   = 0.0;
    double bwd_moe_lora   = 0.0;
    double recomp_moe_rst = 0.0;
    double recomp_gdp_att = 0.0;

    nb_prof() {
        const char * e = std::getenv("NB_PROFILE");
        enabled = (e && e[0] == '1');
        if (enabled) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
        }
    }
    ~nb_prof() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
    void tic(cudaStream_t s) { if (enabled) cudaEventRecord(ev0, s); }
    void toc(cudaStream_t s, double & acc) {
        if (!enabled) return;
        cudaEventRecord(ev1, s);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        acc += double(ms);
    }
    void dump(int N, int leg_len) const {
        if (!enabled) return;
        const double tot = pass1_fwd + pass2a_ckpt + pass2b_lm + bwd_recomp +
            bwd_dense_ffn + bwd_moe_exps + bwd_moe_dense + bwd_gdp_rec +
            bwd_gdp_proj + bwd_mqa + bwd_mhc_norm;
        fprintf(stderr,
            "[nb-prof] N=%d leg=%d sum=%.1f ms | pass1=%.1f (%.1f%%) pass2a=%.1f (%.1f%%) lm=%.1f (%.1f%%) "
            "recomp=%.1f (%.1f%%) bwd_moe_exps=%.1f (%.1f%%) bwd_moe_dense=%.1f (%.1f%%) "
            "bwd_dense_ffn=%.1f (%.1f%%) bwd_gdp_rec=%.1f (%.1f%%) bwd_gdp_proj=%.1f (%.1f%%) "
            "bwd_mqa=%.1f (%.1f%%) bwd_mhc=%.1f (%.1f%%)\n",
            N, leg_len, tot,
            pass1_fwd,     100.0 * pass1_fwd     / std::max(tot, 1e-6),
            pass2a_ckpt,   100.0 * pass2a_ckpt   / std::max(tot, 1e-6),
            pass2b_lm,     100.0 * pass2b_lm     / std::max(tot, 1e-6),
            bwd_recomp,    100.0 * bwd_recomp    / std::max(tot, 1e-6),
            bwd_moe_exps,  100.0 * bwd_moe_exps  / std::max(tot, 1e-6),
            bwd_moe_dense, 100.0 * bwd_moe_dense / std::max(tot, 1e-6),
            bwd_dense_ffn, 100.0 * bwd_dense_ffn / std::max(tot, 1e-6),
            bwd_gdp_rec,   100.0 * bwd_gdp_rec   / std::max(tot, 1e-6),
            bwd_gdp_proj,  100.0 * bwd_gdp_proj  / std::max(tot, 1e-6),
            bwd_mqa,       100.0 * bwd_mqa       / std::max(tot, 1e-6),
            bwd_mhc_norm,  100.0 * bwd_mhc_norm  / std::max(tot, 1e-6));
        fprintf(stderr,
            "[nb-prof-det] p1(mxfp4=%.1f moe_lora=%.1f gdp_rec=%.1f mqa=%.1f mc_save=%.1f other=%.1f) | "
            "bwd_moe(mxfp4_dn=%.1f mxfp4_up=%.1f moe_lora=%.1f) | recomp(gdp_att=%.1f moe_rst=%.1f)\n",
            p1_mxfp4_fwd, p1_moe_lora, p1_gdp_rec, p1_mqa_kern, p1_mc_save,
            pass1_fwd - (p1_mxfp4_fwd + p1_moe_lora + p1_gdp_rec + p1_mqa_kern + p1_mc_save),
            bwd_mxfp4_dn, bwd_mxfp4_up, bwd_moe_lora, recomp_gdp_att, recomp_moe_rst);
    }
};

struct nb_batch_ctx {
    int g = 1;
    int P = 0;                 // shared prefix length (legs 0 .. n_pre_legs - 1)
    int T_suf = 0;             // sum of suffix lengths (final leg = n_pre_legs)
    int tot_segs = 0;          // sum of ceil(S_b / NB_GDP_SEG) across b=0..g-1
    const int32_t * h_tgt_packed = nullptr; // [P + T_suf] exact per-token next-token targets!
    const int32_t * d_suf_off    = nullptr; // [g + 1]
    const int32_t * d_seg_off    = nullptr; // [g + 1]
    const int32_t * d_tok_ep     = nullptr; // [T_suf]
    const int32_t * d_tok_tloc   = nullptr; // [T_suf]
};

static __global__ void k_nb_embed_bf16_flat(
        const uint16_t * __restrict__ tok_embd_bf16,
        const int32_t  * __restrict__ ids,
        float          * __restrict__ dst,
        int T, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const uint32_t raw = tok_embd_bf16[size_t(ids[t]) * D + d];
    dst[size_t(t) * D + d] = __uint_as_float(raw << 16);
}

static __global__ void k_nb_concat_2d_cols(
        const float * __restrict__ a,
        const float * __restrict__ b,
        float       * __restrict__ dst,
        int T, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    dst[size_t(t) * (2 * D) + d]     = a[size_t(t) * D + d];
    dst[size_t(t) * (2 * D) + D + d] = b[size_t(t) * D + d];
}

static __global__ void k_nb_fill_f32(float * __restrict__ dst, float val, int64_t N) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = val;
}

// Query live unified CPU+GPU MemAvailable on Grace-Blackwell GB10 UMA and size
// transient end-of-wave Baton activation caches dynamically while keeping a hard
// >= 13.0 GiB MemAvailable safety floor during KV-suspended backward (100% freed when baton_step exits!).
static size_t nb_dynamic_uma_cache_budget_bytes() {
    if (const char * e_dis = std::getenv("NB_DISABLE_AUTO_CACHE"); e_dis && e_dis[0] == '1') {
        const size_t mb = std::getenv("NB_CACHE_MB") ? size_t(std::max(512, std::atoi(std::getenv("NB_CACHE_MB")))) : size_t(4096);
        return mb << 20;
    }
    const size_t floor_bytes = (std::getenv("NB_CACHE_MB") ? size_t(std::max(512, std::atoi(std::getenv("NB_CACHE_MB")))) : size_t(4096)) << 20;
    const size_t max_bytes   = (std::getenv("NB_MAX_CACHE_MB") ? size_t(std::max(1024, std::atoi(std::getenv("NB_MAX_CACHE_MB")))) : size_t(36864)) << 20;
    const bool force_res     = (std::getenv("NB_FORCE_UMA_RESERVE") && std::getenv("NB_FORCE_UMA_RESERVE")[0] == '1');
    const size_t env_res_mb  = std::getenv("NB_UMA_RESERVE_MB") ? size_t(std::max(8192, std::atoi(std::getenv("NB_UMA_RESERVE_MB")))) : size_t(16384);
    const size_t susp_res_mb = std::getenv("NB_SUSPENDED_RESERVE_MB") ? size_t(std::max(10240, std::atoi(std::getenv("NB_SUSPENDED_RESERVE_MB")))) : size_t(15360);

    size_t avail_kb = 0;
    if (FILE * fp = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), fp)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail_kb = (size_t) kb;
                break;
            }
        }
        std::fclose(fp);
    }
    if (avail_kb == 0) {
        return floor_bytes;
    }
    const size_t avail_bytes = avail_kb * 1024ULL;
    // When 8x262K KV pool is suspended for Baton backward (avail >= 32 GiB), use the 13 GiB hard safety floor
    // even if the outer worker shell still carries legacy NB_UMA_RESERVE_MB=18432 (unless NB_FORCE_UMA_RESERVE=1).
    const size_t reserve_bytes = ((!force_res && avail_bytes >= (size_t(32) << 30)) ? std::min(env_res_mb, susp_res_mb) : env_res_mb) << 20;
    if (avail_bytes <= reserve_bytes + floor_bytes) {
        return floor_bytes;
    }
    return std::min<size_t>(max_bytes, std::max<size_t>(floor_bytes, avail_bytes - reserve_bytes));
}

static bool nb_run_episode(
        cublasHandle_t cb,
        bool fast_tc,
        nemochonk_baton_state & st,
        const nemochonk_baton_model_desc & m,
        const volta_baton_episode_desc & ep,
        int leg_len,
        float ntok_denom,
        float tis,
        int use_is,
        bool do_backward,
        int router_id_mode, // 0=normal, 1=record into b_fixed_r_ids, 2=replay fixed ids from b_fixed_r_ids (FD check!)
        nb_ep_stats & stats,
        std::vector<float> * out_all_lp,
        cudaStream_t stream,
        char * err_buf, size_t err_cap,
        const nb_batch_ctx * bctx = nullptr) {
    if (cb) cublasSetStream(cb, stream);
    const int N = bctx ? (bctx->P + bctx->T_suf) : (ep.seq_len - 1);
    if (N <= 0) return true;
    if (leg_len <= 0) leg_len = 256;
    if (!bctx && leg_len > N) leg_len = N;

    // Build explicit leg ranges [leg_p0[lg], leg_p0[lg] + leg_T[lg]):
    // For bctx != nullptr: prefix 0..P-1 in legs of pre_leg_len (up to max(leg_len, 1024)), then 1 batched suffix leg of T_suf!
    std::vector<int> leg_p0, leg_T;
    std::vector<bool> leg_is_batch;
    if (bctx) {
        const int pre_ll = std::min(bctx->P, std::max(leg_len, 1024));
        for (int p = 0; p < bctx->P; p += pre_ll) {
            leg_p0.push_back(p);
            leg_T.push_back(std::min(pre_ll, bctx->P - p));
            leg_is_batch.push_back(false);
        }
        leg_p0.push_back(bctx->P);
        leg_T.push_back(bctx->T_suf);
        leg_is_batch.push_back(true);
    } else {
        for (int p = 0; p < N; p += leg_len) {
            leg_p0.push_back(p);
            leg_T.push_back(std::min(leg_len, N - p));
            leg_is_batch.push_back(false);
        }
    }
    const int n_legs = (int) leg_p0.size();
    int Tmax = 1;
    for (int t : leg_T) if (t > Tmax) Tmax = t;
    const int D = m.D;
    const int H_gdp = m.ssm_h;   // 24
    const int C_gdp = H_gdp * (m.ssm_d + m.ssm_r * (m.ssm_d + m.ssm_v)); // 16896
    const int H_mqa = m.H_mqa;   // 16
    const int Hd    = m.Hd_mqa;  // 256
    const int K_sp  = m.idx_top_k; // 2048

    // Map layer index -> gdp index (0..31), mqa index (0..7), moe index (0..27)
    int gdp_idx[64], mqa_idx[64], moe_idx[64];
    int n_gdp = 0, n_mqa = 0, n_moe = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        if (m.layers[il].is_recr) { gdp_idx[il] = n_gdp++; mqa_idx[il] = -1; }
        else                      { gdp_idx[il] = -1; mqa_idx[il] = n_mqa++; }
        moe_idx[il] = (m.layers[il].ffn_kind == 2) ? (n_moe++) : -1;
    }

    // Check which legs have any active masked token
    std::vector<bool> leg_has_active(n_legs, false);
    int last_active_leg = -1;
    for (int lg = 0; lg < n_legs; ++lg) {
        const int p0 = leg_p0[lg];
        const int p1 = p0 + leg_T[lg];
        for (int t = p0; t < p1; ++t) {
            if (ep.train_mask[t]) {
                leg_has_active[lg] = true;
                last_active_leg = lg;
                break;
            }
        }
    }
    if (do_backward && last_active_leg < 0) return true;

    const bool want_mtp  = (m.mtp != nullptr && m.mtp->enable != 0 && do_backward && !bctx);
    const bool trunk_bwd = do_backward && !(m.mtp != nullptr && m.mtp->enable != 0 && m.mtp->mtp_only != 0);

    // Unpack lp_pol / lp_smp / adv to length-N host vectors
    std::vector<float> h_lp_pol(N, 0.0f), h_lp_smp(N, 0.0f), h_adv(N, 0.0f);
    if (ep.n_asst_packed > 0) {
        int a = 0;
        for (int t = 0; t < N; ++t) {
            if (ep.train_mask[t] && a < ep.n_asst_packed) {
                if (ep.lp_pol) h_lp_pol[t] = ep.lp_pol[a];
                if (ep.lp_smp) h_lp_smp[t] = ep.lp_smp[a];
                if (ep.adv)    h_adv[t]    = ep.adv[a];
                ++a;
            }
        }
    } else {
        for (int t = 0; t < N; ++t) {
            if (ep.train_mask[t]) {
                if (ep.lp_pol) h_lp_pol[t] = ep.lp_pol[t];
                if (ep.lp_smp) h_lp_smp[t] = ep.lp_smp[t];
                if (ep.adv)    h_adv[t]    = ep.adv[t];
            }
        }
    }

    // Allocate reusable scratch buffers
    const int max_r_dense = 64;
    const int max_r_exp   = 32;
    const int LM_CHUNK    = fast_tc ? 128 : 16;
    const int E_max = Tmax * m.n_expert_used;
    const int max_tiles_alloc = std::min(E_max, m.n_expert) + E_max / 32 + 4;

    // Dynamic Free-UMA Multi-Leg Zero-Recompute (S_in + S_final + MoE + MQA) Tail-Window Cache:
    // During end-of-wave /rl/baton_step, rollout slots are 100% idle and dgx2..4 have ~29-33 GiB free UMA.
    // Auto-sizes n_s_cache_legs tail slots (keeping >=16 GiB safety reserve) so cached tail legs skip PASS 2a
    // AND PASS 2c MoE/MQA recompute completely, then frees 100% of cache buffers on baton_step exit!
    const size_t one_leg_S_elems    = size_t(m.n_layer) * Tmax * 3 * D;
    const size_t one_leg_S_bytes    = one_leg_S_elems * sizeof(float);
    const size_t one_leg_Sfin_bytes = size_t(Tmax) * 3 * D * sizeof(float);

    const size_t mc_uexp_1    = size_t(Tmax) * m.n_expert_used * m.moe_ff;
    const size_t mc_oexp_1    = size_t(Tmax) * m.n_expert_used * m.moe_latent;
    const size_t mc_shu_1     = size_t(Tmax) * m.moe_ff;
    const size_t mc_lat_1     = size_t(Tmax) * m.moe_latent;
    const size_t mc_rids_1    = size_t(Tmax) * m.n_expert_used;
    const size_t mc_off_1     = size_t(m.n_expert + 1);
    const size_t mc_tiles_1   = size_t(max_tiles_alloc);
    int r_exp_max = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        r_exp_max = std::max(r_exp_max, std::max(m.layers[il].exp_up_lora_r, m.layers[il].exp_down_lora_r));
    }
    const size_t mc_ltmp_1    = size_t(Tmax) * m.n_expert_used * std::max(r_exp_max, 1);
    const size_t mc_mqa_q_1   = size_t(Tmax) * H_mqa * Hd;
    const size_t mc_mqa_lse_1 = size_t(Tmax) * H_mqa;
    const size_t mc_mqa_att_1 = size_t(Tmax) * D;
    const size_t mc_mqa_tk_1  = size_t(Tmax) * size_t(K_sp);
    const bool need_sparse_pre = (!bctx) && (N > K_sp);
    const size_t per_leg_mc_bytes = size_t(std::max(n_moe, 1)) * (
        (mc_uexp_1 + mc_oexp_1 + mc_shu_1 + mc_lat_1) * sizeof(__nv_bfloat16) +
        (mc_lat_1 + 2 * mc_rids_1 + size_t(Tmax) + 2 * mc_ltmp_1) * sizeof(float) +
        (2 * mc_rids_1 + mc_off_1 + 1) * sizeof(int32_t) +
        mc_tiles_1 * sizeof(nb_moe_tile_desc))
        + size_t(std::max(n_mqa, 1)) * (2 * mc_mqa_q_1 + mc_mqa_lse_1 + mc_mqa_att_1) * sizeof(float)
        + (need_sparse_pre ? size_t(std::max(n_mqa, 1)) * mc_mqa_tk_1 * sizeof(int32_t) : 0ULL);

    const bool want_mc = (trunk_bwd && fast_tc && n_moe > 0 && router_id_mode == 0 && per_leg_mc_bytes > 0);
    const size_t cur_mc_cap = st.b_mc_uexp.cap + st.b_mc_oexp.cap + st.b_mc_sh_u.cap + st.b_mc_lat.cap +
        st.b_mc_latout.cap + st.b_mc_rids.cap + st.b_mc_rw.cap + st.b_mc_rwraw.cap + st.b_mc_rwsum.cap +
        st.b_mc_offsets.cap + st.b_mc_sorted_te.cap + st.b_mc_tiles.cap + st.b_mc_n_tiles.cap +
        st.b_mc_lora_tmp_up.cap + st.b_mc_lora_tmp_dn.cap +
        st.b_mc_mqa_q.cap + st.b_mc_mqa_O.cap + st.b_mc_mqa_LSE.cap + st.b_mc_mqa_att.cap + st.b_mc_mqa_tk.cap;
    const size_t already_cached_bytes = st.b_S_in_layers.cap + st.b_S_final_legs.cap + cur_mc_cap;
    const size_t already_mand_bytes   = st.b_H_legs.cap + st.b_conv_legs.cap + st.b_H_ckpt.cap + st.b_conv_ckpt.cap +
        st.b_K_all.cap + st.b_V_all.cap + st.b_dK_all.cap + st.b_dV_all.cap +
        st.b_idx_k_all.cap + st.b_idx_scores.cap + st.b_idx_topk_all.cap + st.b_h_last_ep.cap;
    const size_t H_one_sz_pre    = size_t(H_gdp) * 64 * 128;
    const size_t conv_one_sz_pre = size_t(3) * C_gdp;
    const int idx_score_chunk_pre = std::min(Tmax, std::getenv("NB_IDX_SCORE_CHUNK") ? std::max(16, std::atoi(std::getenv("NB_IDX_SCORE_CHUNK"))) : 128);
    const size_t full_slot_bytes = one_leg_S_bytes + one_leg_Sfin_bytes + (want_mc ? per_leg_mc_bytes : 0);
    const size_t one_tk_leg_bytes = (need_sparse_pre && trunk_bwd) ? (size_t(std::max(1, n_mqa)) * mc_mqa_tk_1 * sizeof(int32_t)) : 0ULL;
    const size_t mandatory_base_bytes =
        size_t(n_mqa) * N * Hd * 4ULL * sizeof(float) +
        (need_sparse_pre ? (size_t(n_mqa) * N * m.idx_head_dim + size_t(idx_score_chunk_pre) * N) * sizeof(float) : 0ULL) +
        (want_mtp ? size_t(N) * D * sizeof(float) : 0ULL) +
        (size_t(3) << 30);
    const size_t raw_cache_budget = nb_dynamic_uma_cache_budget_bytes();
    const size_t total_uma_pool   = raw_cache_budget + already_cached_bytes + already_mand_bytes;

    // Auto-upgrade h_stride -> 1 whenever full unstrided H_legs(n_legs + 1) (~2.74 GiB at 188K) + 1 full slot fits in free UMA
    // (eliminates the entire 88-leg 40-layer PASS 2 h_stride block replay even if outer env still carries NB_H_STRIDE=8!).
    const bool force_h_stride = (std::getenv("NB_FORCE_H_STRIDE") && std::getenv("NB_FORCE_H_STRIDE")[0] == '1');
    const int h_stride_env_pre = std::getenv("NB_H_STRIDE") ? std::max(1, std::atoi(std::getenv("NB_H_STRIDE"))) : 0;
    const int h_stride_cfg = (!bctx && n_legs > 64) ? (h_stride_env_pre > 0 ? h_stride_env_pre : 8) : ((h_stride_env_pre > 1 && !bctx) ? h_stride_env_pre : 1);
    const size_t h1_bytes = size_t(n_legs + 1) * n_gdp * (H_one_sz_pre + conv_one_sz_pre) * sizeof(float);
    const bool can_fit_h1 = (!bctx && !force_h_stride && n_legs <= 160 &&
        (mandatory_base_bytes + h1_bytes + one_tk_leg_bytes + full_slot_bytes <= total_uma_pool));
    const int h_stride_pre = can_fit_h1 ? 1 : h_stride_cfg;
    const int n_h_slots_pre = (h_stride_pre > 1) ? (h_stride_pre + 1) : (n_legs + 1);
    const int n_h_ckpts_pre = (h_stride_pre > 1) ? ((n_legs + h_stride_pre - 1) / h_stride_pre + 1) : 0;
    const int n_active_legs = trunk_bwd ? std::max(1, last_active_leg + 1) : 1;

    // Priority 1: expand blk_mqa_tk LIFO ring from h_stride_pre up to n_active_legs (128 MiB/leg) so PASS 2a skips O(N^2) top-K too!
    const size_t mand_no_tk_bytes = mandatory_base_bytes +
        size_t(n_h_slots_pre + n_h_ckpts_pre) * n_gdp * (H_one_sz_pre + conv_one_sz_pre) * sizeof(float);
    const int min_tk_legs = std::max(1, h_stride_pre);
    int eff_tk_stride_pre = min_tk_legs;
    if (one_tk_leg_bytes > 0 && total_uma_pool > mand_no_tk_bytes + full_slot_bytes + size_t(min_tk_legs) * one_tk_leg_bytes) {
        const size_t tk_avail = total_uma_pool - (mand_no_tk_bytes + full_slot_bytes);
        eff_tk_stride_pre = std::min<int>(n_active_legs, std::max<int>(min_tk_legs, int(tk_avail / one_tk_leg_bytes)));
    }
    const size_t mandatory_n_bytes = mand_no_tk_bytes + size_t(eff_tk_stride_pre) * one_tk_leg_bytes;
    const size_t unified_cache_cap = (total_uma_pool > mandatory_n_bytes) ? (total_uma_pool - mandatory_n_bytes) : 0ULL;
    const int n_s_cache_legs = trunk_bwd
        ? std::min<int>(n_active_legs, std::max<int>(1, int(unified_cache_cap / std::max<size_t>(full_slot_bytes, 1))))
        : 1;
    const int s_win_start = trunk_bwd ? ((last_active_leg + 1) - n_s_cache_legs) : (n_legs + 1);
    const size_t S_in_alloc_legs = size_t(n_s_cache_legs);
    const size_t S_in_need_bytes = S_in_alloc_legs * one_leg_S_bytes;
    auto release_all_mc = [&]() {
        st.b_mc_uexp.release(); st.b_mc_oexp.release(); st.b_mc_sh_u.release(); st.b_mc_lat.release();
        st.b_mc_latout.release(); st.b_mc_rids.release(); st.b_mc_rw.release(); st.b_mc_rwraw.release();
        st.b_mc_rwsum.release(); st.b_mc_offsets.release(); st.b_mc_sorted_te.release(); st.b_mc_tiles.release();
        st.b_mc_n_tiles.release(); st.b_mc_lora_tmp_up.release(); st.b_mc_lora_tmp_dn.release();
        st.b_mc_mqa_q.release(); st.b_mc_mqa_O.release(); st.b_mc_mqa_LSE.release(); st.b_mc_mqa_att.release(); st.b_mc_mqa_tk.release();
    };
    if (st.b_S_in_layers.cap > S_in_need_bytes + (size_t(512) << 20)) {
        st.b_S_in_layers.release();
        st.b_S_final_legs.release();
    }
    if (std::max(st.b_S_in_layers.cap, S_in_need_bytes) + cur_mc_cap > unified_cache_cap + (size_t(256) << 20)) {
        release_all_mc();
    }

    auto * d_ids    = st.b_ids.ensure<int32_t>(N);
    auto * d_tgt    = st.b_tgt.ensure<int32_t>(N);
    auto * d_mask   = st.b_mask.ensure<uint8_t>(N);
    auto * d_dlp    = st.b_dlp.ensure<float>(Tmax);
    auto * d_lp     = st.b_lp.ensure<float>(Tmax);
    auto * d_lp_smp = st.b_lp_smp.ensure<float>(Tmax);
    auto * d_adv    = st.b_adv.ensure<float>(Tmax);

    auto * S_in_layers  = st.b_S_in_layers.ensure<float>(S_in_alloc_legs * one_leg_S_elems);
    auto * S_final_legs = (trunk_bwd && n_s_cache_legs > 1) ? st.b_S_final_legs.ensure<float>(size_t(n_s_cache_legs) * Tmax * 3 * D) : nullptr;
    auto * S_cur  = st.b_S_cur.ensure<float>(size_t(Tmax) * 3 * D);
    auto * S_nxt  = st.b_S_nxt.ensure<float>(size_t(Tmax) * 3 * D);
    auto * dS_cur = st.b_dS_cur.ensure<float>(size_t(Tmax) * 3 * D);
    auto * dS_nxt = st.b_dS_nxt.ensure<float>(size_t(Tmax) * 3 * D);

    auto * h_in       = st.b_h_in.ensure<float>(size_t(Tmax) * D);
    auto * x_att      = st.b_x_att.ensure<float>(size_t(Tmax) * D);
    auto * h_moe_in   = st.b_h_moe_in.ensure<float>(size_t(Tmax) * D);
    auto * x_routed   = st.b_x_routed.ensure<float>(size_t(Tmax) * D);
    auto * h_ffn_in   = st.b_h_ffn_in.ensure<float>(size_t(Tmax) * D);
    auto * x_ffn      = st.b_x_ffn.ensure<float>(size_t(Tmax) * D);
    auto * d_h        = st.b_d_h.ensure<float>(size_t(Tmax) * D);
    auto * d_x_att    = st.b_d_x_att.ensure<float>(size_t(Tmax) * D);
    auto * d_x_routed = st.b_d_x_routed.ensure<float>(size_t(Tmax) * D);
    auto * d_x_ffn    = st.b_d_x_ffn.ensure<float>(size_t(Tmax) * D);
    auto * att_out    = st.b_att_out.ensure<float>(size_t(Tmax) * D);
    auto * d_att_out  = st.b_d_att_out.ensure<float>(size_t(Tmax) * D);
    auto * ffn_out    = st.b_ffn_out.ensure<float>(size_t(Tmax) * D);
    auto * d_ffn_out  = st.b_d_ffn_out.ensure<float>(size_t(Tmax) * D);

    const int n_seg_max = std::max((Tmax + NB_GDP_SEG - 1) / NB_GDP_SEG, bctx ? bctx->tot_segs : 0);
    const int g_max_gdp = bctx ? bctx->g : 1;
    auto * q_buf    = st.b_q.ensure<float>(size_t(Tmax) * std::max(3072, H_mqa * Hd));
    auto * k_buf    = st.b_k.ensure<float>(size_t(Tmax) * 9216);
    auto * v_buf    = st.b_v.ensure<float>(size_t(Tmax) * 4608);
    auto * cpre_buf = st.b_conv_pre.ensure<float>(size_t(Tmax) * C_gdp);
    auto * mix_buf  = st.b_mixed.ensure<float>(size_t(Tmax) * C_gdp);
    auto * qn_buf   = st.b_qn.ensure<float>(size_t(Tmax) * H_gdp * 128);
    auto * kn_buf   = st.b_kn.ensure<float>(size_t(Tmax) * 3 * H_gdp * 128);
    auto * vp_buf   = st.b_vp.ensure<float>(size_t(Tmax) * 3 * H_gdp * 64);
    auto * graw_buf = st.b_graw.ensure<float>(size_t(Tmax) * H_gdp);
    auto * braw_buf = st.b_braw.ensure<float>(size_t(Tmax) * 3 * H_gdp);
    auto * glog_buf = st.b_glog.ensure<float>(size_t(Tmax) * H_gdp);
    auto * bsig_buf = st.b_bsig.ensure<float>(size_t(Tmax) * 3 * H_gdp);
    auto * orec_buf = st.b_orec.ensure<float>(size_t(Tmax) * H_gdp * 64);
    auto * wg_buf   = st.b_wg.ensure<float>(size_t(Tmax) * H_gdp * 64);
    auto * unorm_b  = st.b_unorm.ensure<float>(size_t(Tmax) * H_gdp * 64);
    auto * Hseg_buf = st.b_Hseg.ensure<float>(size_t(n_seg_max) * H_gdp * 64 * 128);
    auto * Sdec_buf = st.b_Sdec.ensure<float4>(size_t(g_max_gdp) * H_gdp * (NB_GDP_SEG * 3) * 2048);
    auto * delt_buf = st.b_delta.ensure<float>(size_t(g_max_gdp) * H_gdp * (NB_GDP_SEG * 3) * 64);
    auto * err_buf_d= st.b_err.ensure<float>(size_t(g_max_gdp) * H_gdp * (NB_GDP_SEG * 3) * 64);

    auto * dq_buf   = st.b_dq.ensure<float>(size_t(Tmax) * std::max(3072, H_mqa * Hd));
    auto * dk_buf   = st.b_dk.ensure<float>(size_t(Tmax) * 9216);
    auto * dv_buf   = st.b_dv.ensure<float>(size_t(Tmax) * 4608);
    auto * dmix_buf = st.b_dmixed.ensure<float>(size_t(Tmax) * C_gdp);
    auto * dqn_buf  = st.b_dqn.ensure<float>(size_t(Tmax) * H_gdp * 128);
    auto * dkn_buf  = st.b_dkn.ensure<float>(size_t(Tmax) * 3 * H_gdp * 128);
    auto * dvp_buf  = st.b_dvp.ensure<float>(size_t(Tmax) * 3 * H_gdp * 64);
    auto * dgraw_b  = st.b_dgraw.ensure<float>(size_t(Tmax) * H_gdp);
    auto * dbraw_b  = st.b_dbraw.ensure<float>(size_t(Tmax) * 3 * H_gdp);
    auto * dglog_b  = st.b_dglog.ensure<float>(size_t(Tmax) * H_gdp);
    auto * dbsig_b  = st.b_dbsig.ensure<float>(size_t(Tmax) * 3 * H_gdp);
    auto * dorec_b  = st.b_dorec.ensure<float>(size_t(Tmax) * H_gdp * 64);
    auto * dwg_b    = st.b_dwg.ensure<float>(size_t(Tmax) * H_gdp * 64);
    auto * dunorm_b = st.b_dunorm.ensure<float>(size_t(Tmax) * H_gdp * 64);

    const size_t H_one_sz    = size_t(H_gdp) * 64 * 128;
    const size_t conv_one_sz = size_t(3) * C_gdp;
    // Strided GDP state checkpointing for long trajectories (>64 legs, e.g. 524k -> 256 legs):
    // saves ~6.3 GiB at 524k with 100% bit-exact block replay in PASS 2!
    const int h_stride = h_stride_pre;
    const int n_h_slots = n_h_slots_pre;
    const int n_h_ckpts = n_h_ckpts_pre;
    const size_t h_legs_need_bytes = size_t(n_h_slots) * n_gdp * H_one_sz * sizeof(float);
    if (st.b_H_legs.cap > h_legs_need_bytes + (size_t(512) << 20)) { st.b_H_legs.release(); st.b_conv_legs.release(); }
    auto * H_legs      = st.b_H_legs.ensure<float>(size_t(n_h_slots) * n_gdp * H_one_sz);
    auto * conv_legs   = st.b_conv_legs.ensure<float>(size_t(n_h_slots) * n_gdp * conv_one_sz);
    auto * H_ckpt      = (n_h_ckpts > 0) ? st.b_H_ckpt.ensure<float>(size_t(n_h_ckpts) * n_gdp * H_one_sz) : nullptr;
    auto * conv_ckpt   = (n_h_ckpts > 0) ? st.b_conv_ckpt.ensure<float>(size_t(n_h_ckpts) * n_gdp * conv_one_sz) : nullptr;
    if (h_stride <= 1 && st.b_H_ckpt.cap > 0) { st.b_H_ckpt.release(); st.b_conv_ckpt.release(); }
    auto * dH_carry    = st.b_dH_carry.ensure<float>(size_t(n_gdp) * H_one_sz);
    auto * dconv_carry = st.b_dconv_carry.ensure<float>(size_t(n_gdp) * conv_one_sz);

    auto * K_all   = st.b_K_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * V_all   = st.b_V_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * dK_all  = st.b_dK_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * dV_all  = st.b_dV_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * mqa_O   = st.b_mqa_O.ensure<float>(size_t(Tmax) * H_mqa * Hd);
    auto * mqa_LSE = st.b_mqa_LSE.ensure<float>(size_t(Tmax) * H_mqa);

    const bool need_sparse = (!bctx) && (N > K_sp);
    if (!need_sparse && st.b_idx_k_all.cap > 0) {
        st.b_idx_k_all.release(); st.b_idx_q.release(); st.b_idx_w.release();
        st.b_idx_ln.release(); st.b_idx_scores.release(); st.b_idx_topk.release(); st.b_idx_topk_all.release();
    }
    // Bounded LIFO ring / h_stride-block sparse top-K cache [eff_tk_stride, n_mqa, Tmax, K_sp] (128 MiB/leg, dynamically sized up to n_active_legs!)
    // + tail-window mc_mqa_tk [n_s_cache_legs, n_mqa, Tmax, K_sp]: eliminates PASS 2 h_stride replay AND PASS 2a/2c O(N^2) indexer/radix recomputes!
    const int eff_tk_stride = eff_tk_stride_pre;
    const size_t blk_tk_need_bytes = (need_sparse && trunk_bwd) ? (size_t(eff_tk_stride) * size_t(std::max(1, n_mqa)) * mc_mqa_tk_1 * sizeof(int32_t)) : 0ULL;
    if ((!need_sparse || !trunk_bwd || st.b_idx_topk_all.cap > blk_tk_need_bytes + (size_t(512) << 20)) && st.b_idx_topk_all.cap > 0) {
        st.b_idx_topk_all.release();
    }
    const int idx_score_chunk = std::min(Tmax, std::getenv("NB_IDX_SCORE_CHUNK") ? std::max(16, std::atoi(std::getenv("NB_IDX_SCORE_CHUNK"))) : 128);
    float   * idx_k_all     = need_sparse ? st.b_idx_k_all.ensure<float>(size_t(n_mqa) * N * m.idx_head_dim) : nullptr;
    float   * idx_q         = need_sparse ? st.b_idx_q.ensure<float>(size_t(Tmax) * m.idx_n_head * m.idx_head_dim) : nullptr;
    float   * idx_w         = need_sparse ? st.b_idx_w.ensure<float>(size_t(Tmax) * m.idx_n_head) : nullptr;
    float   * idx_ln        = need_sparse ? st.b_idx_ln.ensure<float>(size_t(Tmax) * D) : nullptr;
    float   * idx_scores    = need_sparse ? st.b_idx_scores.ensure<float>(size_t(idx_score_chunk) * N) : nullptr;
    int32_t * idx_topk      = need_sparse ? st.b_idx_topk.ensure<int32_t>(size_t(Tmax) * K_sp) : nullptr;
    int32_t * blk_mqa_tk    = (need_sparse && trunk_bwd) ? st.b_idx_topk_all.ensure<int32_t>(size_t(eff_tk_stride) * size_t(std::max(1, n_mqa)) * mc_mqa_tk_1) : nullptr;
    int32_t * idx_topk_all  = nullptr;

    auto * ffn_u   = st.b_ffn_u.ensure<float>(size_t(Tmax) * m.dense_ff);
    auto * ffn_a   = st.b_ffn_a.ensure<float>(size_t(Tmax) * m.dense_ff);
    auto * ffn_du  = st.b_ffn_du.ensure<float>(size_t(Tmax) * m.dense_ff);
    auto * ffn_da  = st.b_ffn_da.ensure<float>(size_t(Tmax) * m.dense_ff);
    auto * sh_u    = st.b_sh_u.ensure<float>(size_t(Tmax) * m.moe_ff);
    auto * sh_a    = st.b_sh_a.ensure<float>(size_t(Tmax) * m.moe_ff);
    auto * sh_out  = st.b_sh_out.ensure<float>(size_t(Tmax) * D);
    auto * sh_du   = st.b_sh_du.ensure<float>(size_t(Tmax) * m.moe_ff);
    auto * sh_da   = st.b_sh_da.ensure<float>(size_t(Tmax) * m.moe_ff);

    auto * r_logits = st.b_r_logits.ensure<float>(size_t(Tmax) * m.n_expert);
    auto * r_ids    = st.b_r_ids.ensure<int32_t>(size_t(Tmax) * m.n_expert_used);
    auto * r_w      = st.b_r_w.ensure<float>(size_t(Tmax) * m.n_expert_used);
    auto * r_wraw   = st.b_r_wraw.ensure<float>(size_t(Tmax) * m.n_expert_used);
    auto * r_wsum   = st.b_r_wsum.ensure<float>(size_t(Tmax));
    auto * r_dw     = st.b_r_dw.ensure<float>(size_t(Tmax) * m.n_expert_used);
    int32_t * fixed_r_ids = (router_id_mode != 0)
        ? st.b_fixed_r_ids.ensure<int32_t>(size_t(m.n_layer) * N * m.n_expert_used)
        : nullptr;

    auto * moe_counts    = st.b_moe_counts.ensure<int32_t>(m.n_expert);
    auto * moe_offsets   = st.b_moe_offsets.ensure<int32_t>(m.n_expert + 1);
    auto * moe_cursor    = st.b_moe_cursor.ensure<int32_t>(m.n_expert);
    auto * moe_sorted_te = st.b_moe_sorted_te.ensure<int32_t>(E_max);
    auto * moe_inv_perm  = st.b_moe_inv_perm.ensure<int32_t>(E_max);
    auto * moe_tiles     = st.b_moe_tiles.ensure<nb_moe_tile_desc>(max_tiles_alloc);
    auto * moe_n_tiles   = st.b_moe_n_tiles.ensure<int32_t>(1);

    auto * lat_b     = st.b_lat.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * uexp_b    = st.b_uexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * aexp_b    = st.b_aexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * oexp_b    = st.b_oexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_latent);
    auto * latout_b  = st.b_latout.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * latnorm_b = st.b_latnorm.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * rout_b    = st.b_rout.ensure<float>(size_t(Tmax) * D);
    auto * dlat_b    = st.b_dlat.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * duexp_b   = st.b_duexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * daexp_b   = st.b_daexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * doexp_b   = st.b_doexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_latent);
    auto * dlatout_b = st.b_dlatout.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * dlatnorm_b= st.b_dlatnorm.ensure<float>(size_t(Tmax) * m.moe_latent);

    const int max_proj_dim = std::max({16896, m.dense_ff, m.moe_ff, D});
    auto * bf16_tmp      = st.b_bf16_tmp.ensure<__nv_bfloat16>(size_t(2) * Tmax * max_proj_dim);
    auto * split_y       = st.b_split_y.ensure<float>(size_t(2) * Tmax * max_proj_dim);
    auto * lora_w_f32    = st.b_lora_w_f32.ensure<float>(size_t(2) * max_proj_dim * max_r_dense);

    // Paired 1:1 with n_s_cache_legs tail window (and reused at slot 0 by PASS 2a for any earlier uncached legs < s_win_start!)
    const bool use_cur_leg_mc_1slot = want_mc;
    const int n_moe_cache_legs = want_mc ? n_s_cache_legs : 0;
    const size_t mc_need_bytes = size_t(n_moe_cache_legs) * per_leg_mc_bytes;
    if (st.b_mc_uexp.cap > 0 && (n_moe_cache_legs == 0 || mc_need_bytes + (size_t(512) << 20) < cur_mc_cap)) {
        release_all_mc();
    }
    const int mc_leg_start = want_mc ? s_win_start : (n_legs + 1);
    const size_t mc_slots  = size_t(n_moe_cache_legs) * size_t(n_moe);
    const size_t mc_mqa_slots = size_t(n_moe_cache_legs) * size_t(n_mqa);
    __nv_bfloat16    * mc_uexp        = (mc_slots > 0) ? st.b_mc_uexp.ensure<__nv_bfloat16>(mc_slots * mc_uexp_1) : nullptr;
    __nv_bfloat16    * mc_oexp        = (mc_slots > 0) ? st.b_mc_oexp.ensure<__nv_bfloat16>(mc_slots * mc_oexp_1) : nullptr;
    __nv_bfloat16    * mc_sh_u        = (mc_slots > 0) ? st.b_mc_sh_u.ensure<__nv_bfloat16>(mc_slots * mc_shu_1)  : nullptr;
    __nv_bfloat16    * mc_lat         = (mc_slots > 0) ? st.b_mc_lat.ensure<__nv_bfloat16>(mc_slots * mc_lat_1)   : nullptr;
    float            * mc_latout      = (mc_slots > 0) ? st.b_mc_latout.ensure<float>(mc_slots * mc_lat_1)        : nullptr;
    int32_t          * mc_rids        = (mc_slots > 0) ? st.b_mc_rids.ensure<int32_t>(mc_slots * mc_rids_1)       : nullptr;
    float            * mc_rw          = (mc_slots > 0) ? st.b_mc_rw.ensure<float>(mc_slots * mc_rids_1)           : nullptr;
    float            * mc_rwraw       = (mc_slots > 0) ? st.b_mc_rwraw.ensure<float>(mc_slots * mc_rids_1)        : nullptr;
    float            * mc_rwsum       = (mc_slots > 0) ? st.b_mc_rwsum.ensure<float>(mc_slots * Tmax)             : nullptr;
    int32_t          * mc_offsets     = (mc_slots > 0) ? st.b_mc_offsets.ensure<int32_t>(mc_slots * mc_off_1)     : nullptr;
    int32_t          * mc_sorted_te   = (mc_slots > 0) ? st.b_mc_sorted_te.ensure<int32_t>(mc_slots * mc_rids_1)  : nullptr;
    nb_moe_tile_desc * mc_tiles       = (mc_slots > 0) ? st.b_mc_tiles.ensure<nb_moe_tile_desc>(mc_slots * mc_tiles_1) : nullptr;
    int32_t          * mc_n_tiles     = (mc_slots > 0) ? st.b_mc_n_tiles.ensure<int32_t>(mc_slots)                : nullptr;
    float            * mc_lora_tmp_up = (mc_slots > 0) ? st.b_mc_lora_tmp_up.ensure<float>(mc_slots * mc_ltmp_1)  : nullptr;
    float            * mc_lora_tmp_dn = (mc_slots > 0) ? st.b_mc_lora_tmp_dn.ensure<float>(mc_slots * mc_ltmp_1)  : nullptr;
    float            * mc_mqa_q       = (mc_mqa_slots > 0) ? st.b_mc_mqa_q.ensure<float>(mc_mqa_slots * mc_mqa_q_1)     : nullptr;
    float            * mc_mqa_O       = (mc_mqa_slots > 0) ? st.b_mc_mqa_O.ensure<float>(mc_mqa_slots * mc_mqa_q_1)     : nullptr;
    float            * mc_mqa_LSE     = (mc_mqa_slots > 0) ? st.b_mc_mqa_LSE.ensure<float>(mc_mqa_slots * mc_mqa_lse_1) : nullptr;
    float            * mc_mqa_att     = (mc_mqa_slots > 0) ? st.b_mc_mqa_att.ensure<float>(mc_mqa_slots * mc_mqa_att_1) : nullptr;
    if ((!need_sparse || mc_mqa_slots == 0) && st.b_mc_mqa_tk.cap > 0) st.b_mc_mqa_tk.release();
    int32_t          * mc_mqa_tk      = (need_sparse && mc_mqa_slots > 0) ? st.b_mc_mqa_tk.ensure<int32_t>(mc_mqa_slots * mc_mqa_tk_1) : nullptr;
    std::vector<int>   mc_max_tiles(mc_slots, 0);
    std::vector<int>   blk_tk_tag(size_t(eff_tk_stride) * size_t(std::max(1, n_mqa)), -1);
    std::vector<int>   mc_tk_leg(mc_mqa_slots, -1);
    const bool moe_cache_ok = (n_moe_cache_legs > 0 && mc_uexp && mc_oexp && mc_sh_u && mc_lat && mc_latout &&
                               mc_rids && mc_rw && mc_rwraw && mc_rwsum && mc_offsets && mc_sorted_te && mc_tiles && mc_n_tiles &&
                               mc_lora_tmp_up && mc_lora_tmp_dn);
    const bool mqa_cache_ok = (moe_cache_ok && mc_mqa_q && mc_mqa_O && mc_mqa_LSE && mc_mqa_att && (!need_sparse || mc_mqa_tk));
    auto * lora_tmp     = st.b_lora_tmp.ensure<float>(size_t(Tmax) * max_r_dense);
    auto * lora_dtmp    = st.b_lora_dtmp.ensure<float>(size_t(Tmax) * max_r_dense);
    auto * moe_lora_tmp = st.b_moe_lora_tmp.ensure<float>(size_t(Tmax) * m.n_expert_used * max_r_exp);
    auto * moe_lora_dt  = st.b_moe_lora_dtmp.ensure<float>(size_t(Tmax) * m.n_expert_used * max_r_exp);
    auto * moe_lora_y   = st.b_moe_lora_y.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);

    auto * lm_logits       = st.b_lm_logits.ensure<float>(size_t(fast_tc ? 2 * LM_CHUNK : LM_CHUNK) * m.V);
    auto * lm_dlogits      = fast_tc ? nullptr : st.b_lm_dlogits.ensure<float>(size_t(LM_CHUNK) * m.V);
    auto * lm_dlogits_bf16 = fast_tc ? st.b_lm_dlogits_bf16.ensure<__nv_bfloat16>(size_t(LM_CHUNK) * m.V) : nullptr;

    float * h_last_ep = want_mtp ? st.b_h_last_ep.ensure<float>(size_t(N) * D) : nullptr;
    if (!S_in_layers || !H_legs || !conv_legs || (h_stride > 1 && (!H_ckpt || !conv_ckpt)) || (need_sparse && (!idx_k_all || !idx_scores || !idx_topk || (trunk_bwd && !blk_mqa_tk))) || !uexp_b || !lm_logits || (!fast_tc && !lm_dlogits) || (fast_tc && !lm_dlogits_bf16) || (want_mtp && !h_last_ep)) {
        snprintf(err_buf, err_cap, "OOM allocating NemoChonk Baton scratch buffers");
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_ids,  ep.ids,                                       size_t(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_tgt,  bctx ? bctx->h_tgt_packed : (ep.ids + 1),     size_t(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, ep.train_mask,                                size_t(N) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));

    // Zero initial leg-0 GDP recurrent & conv states
    CUDA_CHECK(cudaMemsetAsync(H_legs,    0, size_t(n_gdp) * H_one_sz    * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_legs, 0, size_t(n_gdp) * conv_one_sz * sizeof(float), stream));

    // Helper: load leg embeddings into S_cur [T, 3, D]
    auto load_leg_embd = [&](int p0, int T) {
        k_nb_embed_bf16_init_streams<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t *>(m.tok_embd_bf16), d_ids + p0, S_cur, T, D);
        // Apply any overlapping vision mm_spans
        for (int ms = 0; ms < ep.n_mm_spans; ++ms) {
            const auto & sp = ep.mm_spans[ms];
            const int s0 = std::max(p0, sp.pos);
            const int s1 = std::min(p0 + T, sp.pos + sp.n_tok);
            if (s0 < s1) {
                const int cnt = s1 - s0;
                const int src_off = s0 - sp.pos;
                if (sp.embd_f32) {
                    CUDA_CHECK(cudaMemcpyAsync(h_in, sp.embd_f32 + size_t(src_off) * D, size_t(cnt) * D * sizeof(float), cudaMemcpyHostToDevice, stream));
                    k_nb_mm_overwrite_streams<<<dim3((D + 255) / 256, cnt), 256, 0, stream>>>(h_in, nullptr, S_cur, s0 - p0, cnt, D);
                } else if (sp.embd_f16) {
                    CUDA_CHECK(cudaMemcpyAsync(h_in, reinterpret_cast<const half *>(sp.embd_f16) + size_t(src_off) * D, size_t(cnt) * D * sizeof(half), cudaMemcpyHostToDevice, stream));
                    k_nb_mm_overwrite_streams<<<dim3((D + 255) / 256, cnt), 256, 0, stream>>>(nullptr, reinterpret_cast<const half *>(h_in), S_cur, s0 - p0, cnt, D);
                }
            }
        }
    };

    // Helper: compute sparse top-K indices on device for N > 2048, cached in mc_mqa_tk (tail legs) + blk_mqa_tk (h_stride block)!
    auto compute_sparse_topk = [&](const nemochonk_baton_layer_desc & L, int mi, const float * x_a, int lg, int p0, int T, int mc_slot_hint) -> const int32_t * {
        if (!need_sparse) return nullptr;
        const int N_kv_cur = p0 + T;
        if (N_kv_cur <= K_sp) return nullptr;
        if (mqa_cache_ok && mc_mqa_tk && mc_slot_hint >= 0) {
            const size_t mslot = size_t(mc_slot_hint) * size_t(n_mqa) + size_t(mi);
            if (mslot < mc_tk_leg.size() && mc_tk_leg[mslot] == lg) {
                return mc_mqa_tk + mslot * mc_mqa_tk_1;
            }
        }
        if (mqa_cache_ok && mc_mqa_tk && lg >= mc_leg_start && lg <= last_active_leg) {
            const size_t mslot_tail = size_t(lg - mc_leg_start) * size_t(n_mqa) + size_t(mi);
            if (mslot_tail < mc_tk_leg.size() && mc_tk_leg[mslot_tail] == lg) {
                return mc_mqa_tk + mslot_tail * mc_mqa_tk_1;
            }
        }
        if (blk_mqa_tk && lg >= 0) {
            const size_t bslot = size_t(lg % eff_tk_stride) * size_t(n_mqa) + size_t(mi);
            if (bslot < blk_tk_tag.size() && blk_tk_tag[bslot] == lg) {
                return blk_mqa_tk + bslot * mc_mqa_tk_1;
            }
        }

        int32_t * dst_tk = idx_topk;
        int write_kind = 0; // 0: scratch, 1: mc_mqa_tk, 2: blk_mqa_tk
        size_t write_slot = 0;
        if (mqa_cache_ok && mc_mqa_tk && mc_slot_hint >= 0) {
            write_slot = size_t(mc_slot_hint) * size_t(n_mqa) + size_t(mi);
            if (write_slot < mc_tk_leg.size()) {
                dst_tk = mc_mqa_tk + write_slot * mc_mqa_tk_1;
                write_kind = 1;
            }
        } else if (blk_mqa_tk && lg >= 0) {
            write_slot = size_t(lg % eff_tk_stride) * size_t(n_mqa) + size_t(mi);
            if (write_slot < blk_tk_tag.size()) {
                dst_tk = blk_mqa_tk + write_slot * mc_mqa_tk_1;
                write_kind = 2;
            }
        }

        const int ih = m.idx_n_head, id = m.idx_head_dim;
        k_nb_layernorm_fwd<<<T, 256, 0, stream>>>(x_a, L.idx_q_norm, L.idx_q_norm_b, idx_ln, T, D, m.ln_eps);
        if (fast_tc && cb) {
            const int64_t nx = int64_t(T) * D;
            const int64_t nq_idx = int64_t(T) * ih * id;
            const float one = 1.0f, zero = 0.0f, wsc = 1.0f / std::sqrt(float(ih * id));
            nb_launch_f32_to_bf16_split_pair(idx_ln, bf16_tmp, nx, stream);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, ih * id, 2 * T, D, &one, L.idx_wq_b, CUDA_R_16BF, D, bf16_tmp, CUDA_R_16BF, D, &zero, split_y, CUDA_R_32F, ih * id, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            nb_launch_sum_split_pair(split_y, idx_q, nq_idx, stream);
            // blk.{il}.indexer.proj.weight is GGML_TYPE_F32 (not BF16!)
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, ih, T, D, &wsc, L.idx_proj, CUDA_R_32F, D, x_a, CUDA_R_32F, D, &zero, idx_w, CUDA_R_32F, ih, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        } else {
            nemochonk_rl_exact_bf16_mm(L.idx_wq_b, idx_ln, idx_q, ih * id, T, D, D, D, ih * id, 1.0f, 0.0f, stream);
            nemochonk_rl_exact_f32_mm(reinterpret_cast<const float *>(L.idx_proj), x_a, idx_w, ih, T, D, D, D, ih, 1.0f / std::sqrt(float(ih * id)), 0.0f, stream);
        }
        const float * k_all_mi = idx_k_all + size_t(mi) * N * id;
        // Keep [eff_score_chunk, N_kv_cur] <= ~16 MiB so all 6 radix/scatter passes hit GB10's 24 MiB L2 cache!
        const int l2_rows = int((16ULL << 20) / std::max<size_t>(size_t(N_kv_cur) * sizeof(float), 1));
        const int eff_score_chunk = std::min(idx_score_chunk, std::max(std::min(24, idx_score_chunk), l2_rows));
        for (int t0 = 0; t0 < T; t0 += eff_score_chunk) {
            const int Tc = std::min(eff_score_chunk, T - t0);
            k_nb_indexer_scores<<<dim3((N_kv_cur + 63) / 64, Tc), dim3(32, 8), 0, stream>>>(
                idx_q + size_t(t0) * ih * id, k_all_mi, idx_w + size_t(t0) * ih,
                idx_scores, Tc, N_kv_cur, p0 + t0);
            k_nb_sparse_topk_radix<<<Tc, 256, 0, stream>>>(
                idx_scores, dst_tk + size_t(t0) * K_sp, Tc, N_kv_cur, p0 + t0, K_sp);
        }
        if (write_kind == 1) mc_tk_leg[write_slot] = lg;
        else if (write_kind == 2) blk_tk_tag[write_slot] = lg;
        return dst_tk;
    };

    const bool p1_split_bf16 = !(std::getenv("NB_SPLIT_P1") && std::getenv("NB_SPLIT_P1")[0] == '0') || (router_id_mode != 0);
    const bool recomp_split_bf16 = (std::getenv("NB_SPLIT_RECOMP") && std::getenv("NB_SPLIT_RECOMP")[0] == '1') || (router_id_mode != 0);
    const bool bwd_split_dy_all = (std::getenv("NB_SPLIT_DY") && std::getenv("NB_SPLIT_DY")[0] == '1');
    const bool mqa_ste_f8 = (m.mqa_kv_f8_e4m3 != 0 && router_id_mode == 0);
    const bool moe_q8_act = (router_id_mode == 0);
    auto dense_fwd = [&](const nemochonk_baton_layer_desc & L, int proj, const float * X, float * Y, int T, bool x_ready = false) {
        nb_dense_fwd(cb, fast_tc, p1_split_bf16, L, proj, X, Y, lora_tmp, bf16_tmp, split_y, lora_w_f32, T, stream, x_ready);
    };
    auto dense_fwd_recomp = [&](const nemochonk_baton_layer_desc & L, int proj, const float * X, float * Y, int T, bool x_ready = false) {
        nb_dense_fwd(cb, fast_tc, recomp_split_bf16, L, proj, X, Y, lora_tmp, bf16_tmp, split_y, lora_w_f32, T, stream, x_ready);
    };
    auto dense_bwd = [&](const nemochonk_baton_layer_desc & L, int il, int proj, const float * X, const float * dY, float * dX, float beta_dx, int T) {
        // Use 15-bit Split-BF16 dY on mHC-output projections (O, LAT_UP, SHEXP_DOWN, FFN_DOWN) -> <0.25% 40L grad precision at +40ms!
        const bool sp_dy = bwd_split_dy_all ||
            (proj == NB_PROJ_O || proj == NB_PROJ_LAT_UP || proj == NB_PROJ_SHEXP_DOWN || proj == NB_PROJ_FFN_DOWN);
        nb_dense_bwd(cb, fast_tc, sp_dy, st, L, il, proj, X, dY, dX, beta_dx, lora_tmp, lora_dtmp, bf16_tmp, split_y, lora_w_f32, T, stream);
    };
    // Strict IEEE-754 FP32 router projection (NO 10-bit TF32!) -> prevents top-10 discrete expert flips vs /rl/rollout!
    auto router_mm_fwd = [&](const float * gate_inp, const float * xr, float * logits, int T) {
        if (fast_tc && cb) {
            const float one = 1.0f, zero = 0.0f;
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.n_expert, T, D,
                &one, gate_inp, CUDA_R_32F, D, xr, CUDA_R_32F, D,
                &zero, logits, CUDA_R_32F, m.n_expert,
                CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        } else {
            nemochonk_rl_exact_f32_mm(gate_inp, xr, logits, m.n_expert, T, D, D, D, m.n_expert, 1.0f, 0.0f, stream);
        }
    };

    nb_prof prof;
    auto p1_tic = [&]() { if (prof.enabled) cudaEventRecord(prof.ev0, stream); };
    auto p1_toc = [&](double & acc) {
        if (!prof.enabled) return;
        cudaEventRecord(prof.ev1, stream);
        cudaEventSynchronize(prof.ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, prof.ev0, prof.ev1);
        acc += double(ms);
    };

    // Helper: run 1 layer forward (S_cur -> S_nxt), optionally writing H/conv next-leg state, K_all/V_all, and mc slot
    auto layer_fwd = [&](int il, int lg, int p0, int T, bool save_next_leg_state, bool save_H_seg, bool write_kv_cache, int mc_leg_slot = -1) {
        const auto & L = m.layers[il];
        const bool is_batched = leg_is_batch[lg];
        // 1) mHC attention read + attn_norm
        k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_attn_read, h_in, T, D);
        k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, L.attn_norm, x_att, T, D, m.rms_eps);

        // 2) Shortcut MoE read (BEFORE attention modifies S!)
        if (L.ffn_kind == 2) {
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_moe_read, h_moe_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_moe_in, L.ffn_pre_exp_norm, x_routed, T, D, m.rms_eps);
        }

        // 3) Mixer: GDP or DSA Sparse-MQA
        if (L.is_recr) {
            const int gi = gdp_idx[il];
            dense_fwd(L, NB_PROJ_Q, x_att, q_buf, T, false);
            dense_fwd(L, NB_PROJ_K, x_att, k_buf, T, true);
            dense_fwd(L, NB_PROJ_V, x_att, v_buf, T, true);

            const int h_slot_f = (h_stride > 1) ? (lg % h_stride) : lg;
            const float * c_in  = conv_legs + (size_t(h_slot_f) * n_gdp + gi) * conv_one_sz;
            float       * c_out = (save_next_leg_state && !is_batched) ? (conv_legs + (size_t(h_slot_f + 1) * n_gdp + gi) * conv_one_sz) : nullptr;
            if (is_batched) {
                k_nb_conv1d_silu_fused_fwd_batch<<<dim3((C_gdp + 255) / 256, bctx->g), 256, 0, stream>>>(
                    q_buf, k_buf, v_buf, c_in, L.ssm_conv1d, bctx->d_suf_off, cpre_buf, mix_buf, 3072, 9216, 4608);
            } else {
                k_nb_conv1d_silu_fused_fwd<<<(C_gdp + 255) / 256, 256, 0, stream>>>(
                    q_buf, k_buf, v_buf, c_in, L.ssm_conv1d, cpre_buf, mix_buf, c_out, T, 3072, 9216, 4608);
            }

            dense_fwd(L, NB_PROJ_SSM_ALPHA, x_att, graw_buf, T, true);
            dense_fwd(L, NB_PROJ_SSM_BETA,  x_att, braw_buf, T, true);
            k_nb_gdp_prep_qk_gb_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                mix_buf, graw_buf, braw_buf, L.ssm_a, L.ssm_dt_b,
                qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, T, H_gdp, m.ssm_decay_min);

            const float * h_in_ptr  = H_legs + (size_t(h_slot_f) * n_gdp + gi) * H_one_sz;
            float       * h_out_ptr = (save_next_leg_state && !is_batched) ? (H_legs + (size_t(h_slot_f + 1) * n_gdp + gi) * H_one_sz) : nullptr;
            if (write_kv_cache) p1_tic();
            if (is_batched) {
                k_nb_gdp_recurrence_fwd_batch<<<dim3(H_gdp, bctx->g), dim3(32, 16), 0, stream>>>(
                    qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf,
                    h_in_ptr, bctx->d_suf_off, bctx->d_seg_off, save_H_seg ? Hseg_buf : nullptr, orec_buf, H_gdp);
            } else {
                k_nb_gdp_recurrence_fwd<<<dim3(H_gdp, 2), dim3(32, 8), 0, stream>>>(
                    qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf,
                    h_in_ptr, h_out_ptr, save_H_seg ? Hseg_buf : nullptr, orec_buf, T, H_gdp);
            }
            if (write_kv_cache) p1_toc(prof.p1_gdp_rec);

            dense_fwd(L, NB_PROJ_GATE, x_att, wg_buf, T, true);
            k_nb_gdp_gate_norm_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(orec_buf, wg_buf, L.ssm_norm, unorm_b, T, H_gdp, m.rms_eps);
            dense_fwd(L, NB_PROJ_O, unorm_b, att_out, T);
        } else {
            const int mi = mqa_idx[il];
            dense_fwd(L, NB_PROJ_Q, x_att, q_buf, T, false);
            if (mqa_ste_f8) {
                nb_launch_round_f16_inplace(q_buf, int64_t(T) * H_mqa * Hd, stream);
            }
            float * k_dst = K_all + (size_t(mi) * N + p0) * Hd;
            float * v_dst = V_all + (size_t(mi) * N + p0) * Hd;
            if (write_kv_cache) {
                dense_fwd(L, NB_PROJ_K, x_att, k_dst, T, true);
                dense_fwd(L, NB_PROJ_V, x_att, v_dst, T, true);
                if (mqa_ste_f8) {
                    nb_launch_round_f8_e4m3_inplace(k_dst, int64_t(T) * Hd, stream);
                    nb_launch_round_f8_e4m3_inplace(v_dst, int64_t(T) * Hd, stream);
                }
                if (need_sparse) {
                    const int id = m.idx_head_dim;
                    float * ik_dst = idx_k_all + (size_t(mi) * N + p0) * id;
                    nemochonk_rl_exact_bf16_mm(L.idx_wk, x_att, k_buf, id, T, D, D, D, id, 1.0f, 0.0f, stream);
                    k_nb_layernorm_fwd<<<T, 256, 0, stream>>>(k_buf, L.idx_k_norm, L.idx_k_norm_b, ik_dst, T, id, m.ln_eps);
                    if (mqa_ste_f8) {
                        nb_launch_round_f8_e4m3_inplace(ik_dst, int64_t(T) * id, stream);
                    }
                }
            }
            if (write_kv_cache) p1_tic();
            if (is_batched) {
                k_nb_mqa_fwd_batch<<<T, dim3(32, 16), 0, stream>>>(
                    q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                    bctx->d_suf_off, bctx->d_tok_ep, bctx->d_tok_tloc,
                    mqa_O, mqa_LSE, T, H_mqa, bctx->P, 1.0f / std::sqrt(float(Hd)));
            } else {
                const int32_t * tk = compute_sparse_topk(L, mi, x_att, lg, p0, T, mc_leg_slot);
                k_nb_mqa_fwd<<<T, dim3(32, 16), 0, stream>>>(
                    q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                    tk, mqa_O, mqa_LSE, T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
            }
            if (write_kv_cache) p1_toc(prof.p1_mqa_kern);
            dense_fwd(L, NB_PROJ_O, mqa_O, att_out, T);
            if (mqa_cache_ok && mc_leg_slot >= 0) {
                const size_t mslot = size_t(mc_leg_slot) * size_t(n_mqa) + size_t(mi);
                CUDA_CHECK(cudaMemcpyAsync(mc_mqa_q   + mslot * mc_mqa_q_1,   q_buf,   size_t(T) * H_mqa * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_mqa_O   + mslot * mc_mqa_q_1,   mqa_O,   size_t(T) * H_mqa * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_mqa_LSE + mslot * mc_mqa_lse_1, mqa_LSE, size_t(T) * H_mqa      * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                if (L.ffn_kind != 0) {
                    CUDA_CHECK(cudaMemcpyAsync(mc_mqa_att + mslot * mc_mqa_att_1, att_out, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        // 4) mHC Attention Write -> S_nxt
        k_nb_mhc_write_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(
            S_cur, L.hc_attn_mix, L.hc_attn_write, att_out, S_nxt, T, D);

        // 5) FFN (skip if ffn_kind == 0)
        if (L.ffn_kind == 1) {
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
            dense_fwd(L, NB_PROJ_FFN_UP, x_ffn, ffn_u, T);
            k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.dense_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(ffn_u, ffn_a, int64_t(T) * m.dense_ff, m.relu_clamp);
            dense_fwd(L, NB_PROJ_FFN_DOWN, ffn_a, ffn_out, T);
            k_nb_mhc_write_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(
                S_nxt, L.hc_ffn_mix, L.hc_ffn_write, ffn_out, S_cur, T, D);
        } else if (L.ffn_kind == 2) {
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
            // Shared expert
            dense_fwd(L, NB_PROJ_SHEXP_UP, x_ffn, sh_u, T);
            k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(sh_u, sh_a, int64_t(T) * m.moe_ff, m.relu_clamp);
            dense_fwd(L, NB_PROJ_SHEXP_DOWN, sh_a, sh_out, T);
            // Router + Latent + Routed MXFP4 experts
            router_mm_fwd(L.ffn_gate_inp, x_routed, r_logits, T);
            int32_t * ids_slot = (fixed_r_ids != nullptr)
                ? (fixed_r_ids + (size_t(il) * N + p0) * m.n_expert_used)
                : r_ids;
            const bool use_fixed = (router_id_mode == 2);
            k_nb_moe_router_fwd<<<T, 32, 0, stream>>>(
                r_logits, L.ffn_exp_probs_b, ids_slot, r_w, r_wraw, r_wsum,
                T, m.n_expert, m.n_expert_used, m.expert_w_scale, m.expert_w_norm, m.router_bias_on_logits, use_fixed);
            if (ids_slot != r_ids) {
                CUDA_CHECK(cudaMemcpyAsync(r_ids, ids_slot, size_t(T) * m.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            }
            const int max_tiles = fast_tc
                ? nemochonk_moe_sort_and_tile(r_ids, moe_counts, moe_offsets, moe_cursor, moe_sorted_te, moe_inv_perm, moe_tiles, moe_n_tiles, m.n_expert, m.n_expert_used, T, stream)
                : 0;
            dense_fwd(L, NB_PROJ_LAT_DOWN, x_routed, lat_b, T);
            const bool save_mc_now = (moe_cache_ok && mc_leg_slot >= 0);
            const size_t mc_slot_now = save_mc_now ? (size_t(mc_leg_slot) * size_t(n_moe) + size_t(moe_idx[il])) : 0;
            bool saved_uexp_fused = false, saved_oexp_fused = false;
            if (fast_tc) {
                const bool has_up_lora = (L.exp_up_lora_a && L.exp_up_lora_b && L.exp_up_lora_r > 0 && L.exp_up_lora_scale != 0.0f);
                const bool has_dn_lora = (L.exp_down_lora_a && L.exp_down_lora_b && L.exp_down_lora_r > 0 && L.exp_down_lora_scale != 0.0f);
                float * dn_ltmp = save_mc_now ? (mc_lora_tmp_dn + mc_slot_now * mc_ltmp_1) : moe_lora_dt;
                bool fused_dn_a_done = false;
                if (write_kv_cache) p1_tic();
                nemochonk_moe_mxfp4_grouped_fwd(L.ffn_up_exps, lat_b, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                    uexp_b, m.moe_latent, m.moe_ff, 1, m.n_expert_used, L.ffn_up_exps_nb1, L.ffn_up_exps_nb2,
                    /*X_is_permuted=*/false, /*Y_is_permuted=*/true, stream, moe_q8_act);
                if (write_kv_cache) p1_toc(prof.p1_mxfp4_fwd);
                if (write_kv_cache) p1_tic();
                if (has_up_lora) {
                    float * up_ltmp = save_mc_now ? (mc_lora_tmp_up + mc_slot_now * mc_ltmp_1) : moe_lora_tmp;
                    void  * up_cache = save_mc_now ? (void *)(mc_uexp + mc_slot_now * mc_uexp_1) : nullptr;
                    const half * next_a = has_dn_lora ? reinterpret_cast<const half *>(L.exp_down_lora_a) : nullptr;
                    nemochonk_moe_lora_grouped_fwd_add(reinterpret_cast<const half *>(L.exp_up_lora_a), reinterpret_cast<const half *>(L.exp_up_lora_b),
                        lat_b, moe_offsets, moe_sorted_te, up_ltmp, uexp_b,
                        m.moe_latent, m.moe_ff, L.exp_up_lora_r, m.n_expert, 1, m.n_expert_used, T * m.n_expert_used, L.exp_up_lora_scale,
                        /*X_is_permuted=*/false, /*Y_is_permuted=*/true, stream,
                        /*A_relu2_out=*/aexp_b, /*relu_clamp=*/m.relu_clamp, /*Y_bf16_cache=*/up_cache,
                        /*reuse_lora_tmp=*/false, /*next_A_f16=*/next_a, /*next_lora_tmp=*/has_dn_lora ? dn_ltmp : nullptr,
                        /*next_r=*/has_dn_lora ? L.exp_down_lora_r : 0);
                    saved_uexp_fused = save_mc_now;
                    fused_dn_a_done  = has_dn_lora;
                } else {
                    k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(
                        uexp_b, aexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                }
                if (write_kv_cache) p1_toc(prof.p1_moe_lora);
                if (write_kv_cache) p1_tic();
                nemochonk_moe_mxfp4_grouped_fwd(L.ffn_down_exps, aexp_b, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                    oexp_b, m.moe_ff, m.moe_latent, m.n_expert_used, m.n_expert_used, L.ffn_down_exps_nb1, L.ffn_down_exps_nb2,
                    /*X_is_permuted=*/true, /*Y_is_permuted=*/true, stream, moe_q8_act);
                if (write_kv_cache) p1_toc(prof.p1_mxfp4_fwd);
                if (write_kv_cache) p1_tic();
                if (has_dn_lora) {
                    void * dn_cache = save_mc_now ? (void *)(mc_oexp + mc_slot_now * mc_oexp_1) : nullptr;
                    nemochonk_moe_lora_grouped_fwd_add(reinterpret_cast<const half *>(L.exp_down_lora_a), reinterpret_cast<const half *>(L.exp_down_lora_b),
                        aexp_b, moe_offsets, moe_sorted_te, dn_ltmp, oexp_b,
                        m.moe_ff, m.moe_latent, L.exp_down_lora_r, m.n_expert, m.n_expert_used, m.n_expert_used, T * m.n_expert_used, L.exp_down_lora_scale,
                        /*X_is_permuted=*/true, /*Y_is_permuted=*/true, stream,
                        /*A_relu2_out=*/nullptr, /*relu_clamp=*/0.0f, /*Y_bf16_cache=*/dn_cache,
                        /*reuse_lora_tmp=*/fused_dn_a_done);
                    saved_oexp_fused = save_mc_now;
                }
                if (write_kv_cache) p1_toc(prof.p1_moe_lora);
                nemochonk_moe_unperm_reduce_fwd(oexp_b, moe_inv_perm, r_w, latout_b, T, m.n_expert_used, m.moe_latent, stream);
            } else {
                nb_moe_exp_fwd(false, L.ffn_up_exps, L.ffn_up_exps_nb1, L.ffn_up_exps_nb2,
                    L.exp_up_lora_a, L.exp_up_lora_b, L.exp_up_lora_r, L.exp_up_lora_scale,
                    lat_b, r_ids, moe_offsets, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                    uexp_b, moe_lora_tmp, moe_lora_y,
                    m.moe_latent, m.moe_ff, m.n_expert, 1, m.n_expert_used, T, false, false, stream);
                k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(
                    uexp_b, aexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                nb_moe_exp_fwd(false, L.ffn_down_exps, L.ffn_down_exps_nb1, L.ffn_down_exps_nb2,
                    L.exp_down_lora_a, L.exp_down_lora_b, L.exp_down_lora_r, L.exp_down_lora_scale,
                    aexp_b, r_ids, moe_offsets, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                    oexp_b, moe_lora_tmp, moe_lora_y,
                    m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, m.n_expert_used, T, false, false, stream);
                k_nb_moe_reduce_fwd<<<dim3((m.moe_latent + 255) / 256, T), 256, 0, stream>>>(oexp_b, r_w, latout_b, T, m.n_expert_used, m.moe_latent);
            }
            // Save MoE activations + sort metadata (uexp/oexp ALREADY in contiguous perm order!) during PASS 1 or PASS 2a
            if (save_mc_now) {
                if (write_kv_cache) p1_tic();
                const int mi_e = moe_idx[il];
                const size_t slot = size_t(mc_leg_slot) * size_t(n_moe) + size_t(mi_e);
                const int64_t nu = int64_t(T) * m.n_expert_used * m.moe_ff;
                const int64_t no = int64_t(T) * m.n_expert_used * m.moe_latent;
                const int64_t ns = int64_t(T) * m.moe_ff;
                const int64_t nl = int64_t(T) * m.moe_latent;
                if (!saved_uexp_fused) nb_launch_f32_to_bf16(uexp_b, mc_uexp + slot * mc_uexp_1, nu, stream);
                if (!saved_oexp_fused) nb_launch_f32_to_bf16(oexp_b, mc_oexp + slot * mc_oexp_1, no, stream);
                nb_launch_f32_to_bf16(sh_u,   mc_sh_u + slot * mc_shu_1,  ns, stream);
                nb_launch_f32_to_bf16(lat_b,  mc_lat  + slot * mc_lat_1,  nl, stream);
                CUDA_CHECK(cudaMemcpyAsync(mc_latout    + slot * mc_lat_1,  latout_b,      size_t(nl) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_rids      + slot * mc_rids_1, r_ids,         size_t(T) * m.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_rw        + slot * mc_rids_1, r_w,           size_t(T) * m.n_expert_used * sizeof(float),   cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_rwraw     + slot * mc_rids_1, r_wraw,        size_t(T) * m.n_expert_used * sizeof(float),   cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_rwsum     + slot * Tmax,      r_wsum,        size_t(T) * sizeof(float),                     cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_offsets   + slot * mc_off_1,  moe_offsets,   mc_off_1 * sizeof(int32_t),                    cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_sorted_te + slot * mc_rids_1, moe_sorted_te, size_t(T) * m.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_tiles     + slot * mc_tiles_1, moe_tiles,    size_t(max_tiles) * sizeof(nb_moe_tile_desc),  cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mc_n_tiles   + slot,             moe_n_tiles,   sizeof(int32_t),                               cudaMemcpyDeviceToDevice, stream));
                mc_max_tiles[slot] = max_tiles;
                if (write_kv_cache) p1_toc(prof.p1_mc_save);
            }
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(latout_b, L.ffn_routed_norm, latnorm_b, T, m.moe_latent, m.rms_eps);
            dense_fwd(L, NB_PROJ_LAT_UP, latnorm_b, rout_b, T);
            // ffn_out = shared + routed
            CUDA_CHECK(cudaMemcpyAsync(ffn_out, sh_out, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(ffn_out, rout_b, 1.0f, int64_t(T) * D);
            k_nb_mhc_write_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(
                S_nxt, L.hc_ffn_mix, L.hc_ffn_write, ffn_out, S_cur, T, D);
        } else {
            // No-FFN layer: copy S_nxt -> S_cur
            CUDA_CHECK(cudaMemcpyAsync(S_cur, S_nxt, size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    };

    // =======================================================================
    // PASS 1: Forward Sweep over all legs 0 .. n_legs-1
    // Saves cross-leg GDP states (H_legs, conv_legs) & full MQA KV cache (K_all, V_all)
    // and caches S_in_layers for all legs (when <= 6.5 GiB) or last_active_leg!
    // =======================================================================
    if (out_all_lp) out_all_lp->assign(N, 0.0f);

    const int fwd_end_leg = do_backward ? last_active_leg : (n_legs - 1);
    const auto p1_wall_0 = std::chrono::steady_clock::now();

    // Cross-episode & cross-continuation-window shared-prefix PASS 1 cache (#1470):
    // Supports partial LCP leg reuse + exact mm_spans embedding content hashing up to 65,536 tokens (32 legs = ~1.72 GiB)!
    int p1_start_leg = 0;
    int p1_save_pfx_legs = 0;
    std::vector<uint64_t> cur_pfx_mm_hashes;
    const bool allow_ep_pfx = (trunk_bwd && fast_tc && !bctx && router_id_mode == 0 && leg_len >= 256 && h_stride == 1);
    if (allow_ep_pfx) {
        const int default_max_pfx_toks = want_mtp ? 24576 : 49152;
        const int env_max_pfx_toks = std::getenv("NB_PFX_MAX_TOKENS")
            ? std::clamp<int>(std::atoi(std::getenv("NB_PFX_MAX_TOKENS")), 0, 131072)
            : default_max_pfx_toks;
        auto compute_leg_mm_hash = [&](int p0, int T) -> uint64_t {
            uint64_t h = 0ULL;
            bool any = false;
            auto mix64 = [&](uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            for (int ms = 0; ms < ep.n_mm_spans; ++ms) {
                const auto & sp = ep.mm_spans[ms];
                const int s0 = std::max(p0, sp.pos);
                const int s1 = std::min(p0 + T, sp.pos + sp.n_tok);
                if (s0 < s1) {
                    if (!any) { h = 14695981039346656037ULL; any = true; }
                    const int cnt = s1 - s0;
                    const int src_off = s0 - sp.pos;
                    mix64((uint64_t)(uint32_t)(s0 - p0));
                    mix64((uint64_t)(uint32_t)cnt);
                    if (sp.embd_f32) {
                        mix64(1ULL);
                        const uint8_t * bytes = reinterpret_cast<const uint8_t *>(sp.embd_f32 + size_t(src_off) * D);
                        const size_t nbytes = size_t(cnt) * size_t(D) * sizeof(float);
                        size_t bi = 0;
                        for (; bi + 8 <= nbytes; bi += 8) {
                            uint64_t w64 = 0;
                            std::memcpy(&w64, bytes + bi, sizeof(uint64_t));
                            mix64(w64);
                        }
                        for (; bi < nbytes; ++bi) mix64(bytes[bi]);
                    } else if (sp.embd_f16) {
                        mix64(2ULL);
                        const uint8_t * bytes = reinterpret_cast<const uint8_t *>(reinterpret_cast<const half *>(sp.embd_f16) + size_t(src_off) * D);
                        const size_t nbytes = size_t(cnt) * size_t(D) * sizeof(half);
                        size_t bi = 0;
                        for (; bi + 8 <= nbytes; bi += 8) {
                            uint64_t w64 = 0;
                            std::memcpy(&w64, bytes + bi, sizeof(uint64_t));
                            mix64(w64);
                        }
                        for (; bi < nbytes; ++bi) mix64(bytes[bi]);
                    }
                }
            }
            return any ? (h ? h : 1ULL) : 0ULL;
        };

        int max_clean_legs = 0;
        while (max_clean_legs < last_active_leg &&
               !leg_has_active[max_clean_legs] &&
               (leg_p0[max_clean_legs] + leg_T[max_clean_legs]) <= env_max_pfx_toks &&
               leg_T[max_clean_legs] == leg_len) {
            cur_pfx_mm_hashes.push_back(compute_leg_mm_hash(leg_p0[max_clean_legs], leg_T[max_clean_legs]));
            ++max_clean_legs;
        }
        int Lh_hit = 0;
        if (st.pfx_valid &&
            (!want_mtp || (st.pfx_has_h_last && st.b_pfx_h_last.ptr != nullptr)) &&
            st.pfx_lora_ver == st.cached_lora_ver &&
            st.pfx_opt_step == st.opt_step &&
            st.pfx_leg_len == leg_len &&
            st.pfx_n_legs > 0 &&
            (int) st.pfx_ids.size() == st.pfx_n_legs * leg_len &&
            (int) st.pfx_leg_mm_hash.size() == st.pfx_n_legs) {
            const int cand_legs = std::min(st.pfx_n_legs, max_clean_legs);
            while (Lh_hit < cand_legs &&
                   cur_pfx_mm_hashes[Lh_hit] == st.pfx_leg_mm_hash[Lh_hit] &&
                   std::memcmp(st.pfx_ids.data() + size_t(Lh_hit) * leg_len,
                               ep.ids + size_t(Lh_hit) * leg_len,
                               size_t(leg_len) * sizeof(int32_t)) == 0) {
                ++Lh_hit;
            }
        }
        if (Lh_hit > 0) {
            const int Ph_hit   = Lh_hit * leg_len;
            const int Ph_saved = st.pfx_n_legs * leg_len;
            CUDA_CHECK(cudaMemcpyAsync(H_legs,    st.b_pfx_H.ptr,    size_t(Lh_hit + 1) * n_gdp * H_one_sz    * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(conv_legs, st.b_pfx_conv.ptr, size_t(Lh_hit + 1) * n_gdp * conv_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (want_mtp && h_last_ep) {
                CUDA_CHECK(cudaMemcpyAsync(h_last_ep, st.b_pfx_h_last.ptr, size_t(Ph_hit) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            for (int mi = 0; mi < n_mqa; ++mi) {
                CUDA_CHECK(cudaMemcpyAsync(K_all + size_t(mi) * N * Hd, st.b_pfx_K.as<float>() + size_t(mi) * Ph_saved * Hd, size_t(Ph_hit) * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(V_all + size_t(mi) * N * Hd, st.b_pfx_V.as<float>() + size_t(mi) * Ph_saved * Hd, size_t(Ph_hit) * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                if (need_sparse && idx_k_all && st.b_pfx_idx_k.ptr) {
                    CUDA_CHECK(cudaMemcpyAsync(idx_k_all + size_t(mi) * N * m.idx_head_dim, st.b_pfx_idx_k.as<float>() + size_t(mi) * Ph_saved * m.idx_head_dim, size_t(Ph_hit) * m.idx_head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
                if (need_sparse && idx_topk_all && st.b_pfx_idx_topk.ptr) {
                    CUDA_CHECK(cudaMemcpyAsync(idx_topk_all + size_t(mi) * N * K_sp, st.b_pfx_idx_topk.as<int32_t>() + size_t(mi) * Ph_saved * K_sp, size_t(Ph_hit) * K_sp * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                }
            }
            p1_start_leg = Lh_hit;
            stats.prefix_hits += Lh_hit;
            if (max_clean_legs > st.pfx_n_legs) {
                p1_save_pfx_legs = max_clean_legs;
            }
        } else if (max_clean_legs > 0) {
            p1_save_pfx_legs = max_clean_legs;
        }
    }

    if (trunk_bwd) {
        fprintf(stderr, "[nb-baton] N=%d legs=%d active=%d h_stride=%d tk_ring=%d s_win=%d pfx_hit=%d save_pfx=%d uma_pool=%.2fG\n",
                N, n_legs, n_active_legs, h_stride, eff_tk_stride, n_s_cache_legs, p1_start_leg, p1_save_pfx_legs,
                double(total_uma_pool) / double(size_t(1) << 30));
    }

    const int eff_win_start = std::max(s_win_start, p1_start_leg);

    for (int lg = p1_start_leg; lg <= fwd_end_leg; ++lg) {
        const int p0 = leg_p0[lg];
        const int T  = leg_T[lg];
        if (h_stride > 1 && (lg % h_stride) == 0) {
            const int blk = lg / h_stride;
            if (lg > 0) {
                CUDA_CHECK(cudaMemcpyAsync(H_legs, H_legs + size_t(h_stride) * n_gdp * H_one_sz, size_t(n_gdp) * H_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(conv_legs, conv_legs + size_t(h_stride) * n_gdp * conv_one_sz, size_t(n_gdp) * conv_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(H_ckpt + size_t(blk) * n_gdp * H_one_sz, H_legs, size_t(n_gdp) * H_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(conv_ckpt + size_t(blk) * n_gdp * conv_one_sz, conv_legs, size_t(n_gdp) * conv_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        const bool cache_this_leg = trunk_bwd && (lg >= eff_win_start && lg <= last_active_leg);
        const int s_slot = cache_this_leg ? (lg - s_win_start) : 0;
        const int p1_mc_slot = (moe_cache_ok && cache_this_leg) ? (lg - mc_leg_start) : -1;
        float * S_in_base = S_in_layers + size_t(s_slot) * one_leg_S_elems;
        load_leg_embd(p0, T);
        for (int il = 0; il < m.n_layer; ++il) {
            if (cache_this_leg) {
                CUDA_CHECK(cudaMemcpyAsync(
                    S_in_base + size_t(il) * T * 3 * D, S_cur,
                    size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            layer_fwd(il, lg, p0, T, /*save_next_leg_state=*/true, /*save_H_seg=*/false, /*write_kv_cache=*/true, p1_mc_slot);
        }
        if (want_mtp && h_last_ep) {
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, m.hc_head_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, m.output_norm, h_last_ep + size_t(p0) * D, T, D, m.rms_eps);
        }
        if (p1_save_pfx_legs > 0 && lg == p1_save_pfx_legs - 1) {
            if (p1_start_leg > 0) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            const int Lh = p1_save_pfx_legs;
            const int Ph = Lh * leg_len;
            auto * pH  = st.b_pfx_H.ensure<float>(size_t(Lh + 1) * n_gdp * H_one_sz);
            auto * pC  = st.b_pfx_conv.ensure<float>(size_t(Lh + 1) * n_gdp * conv_one_sz);
            auto * pK  = st.b_pfx_K.ensure<float>(size_t(n_mqa) * Ph * Hd);
            auto * pV  = st.b_pfx_V.ensure<float>(size_t(n_mqa) * Ph * Hd);
            auto * pIK = need_sparse ? st.b_pfx_idx_k.ensure<float>(size_t(n_mqa) * Ph * m.idx_head_dim) : nullptr;
            auto * pIT = (need_sparse && idx_topk_all) ? st.b_pfx_idx_topk.ensure<int32_t>(size_t(n_mqa) * Ph * K_sp) : nullptr;
            auto * pHL = (want_mtp && h_last_ep) ? st.b_pfx_h_last.ensure<float>(size_t(Ph) * D) : nullptr;
            if (pH && pC && pK && pV && (!need_sparse || (pIK && (!idx_topk_all || pIT))) && (!(want_mtp && h_last_ep) || pHL)) {
                CUDA_CHECK(cudaMemcpyAsync(pH, H_legs,    size_t(Lh + 1) * n_gdp * H_one_sz    * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(pC, conv_legs, size_t(Lh + 1) * n_gdp * conv_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                if (pHL && h_last_ep) {
                    CUDA_CHECK(cudaMemcpyAsync(pHL, h_last_ep, size_t(Ph) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
                for (int mi = 0; mi < n_mqa; ++mi) {
                    CUDA_CHECK(cudaMemcpyAsync(pK + size_t(mi) * Ph * Hd, K_all + size_t(mi) * N * Hd, size_t(Ph) * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(pV + size_t(mi) * Ph * Hd, V_all + size_t(mi) * N * Hd, size_t(Ph) * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    if (need_sparse && pIK && idx_k_all) {
                        CUDA_CHECK(cudaMemcpyAsync(pIK + size_t(mi) * Ph * m.idx_head_dim, idx_k_all + size_t(mi) * N * m.idx_head_dim, size_t(Ph) * m.idx_head_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    }
                    if (need_sparse && pIT && idx_topk_all) {
                        CUDA_CHECK(cudaMemcpyAsync(pIT + size_t(mi) * Ph * K_sp, idx_topk_all + size_t(mi) * N * K_sp, size_t(Ph) * K_sp * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                    }
                }
                st.pfx_ids.assign(ep.ids, ep.ids + Ph);
                st.pfx_leg_mm_hash.assign(cur_pfx_mm_hashes.begin(), cur_pfx_mm_hashes.begin() + Lh);
                st.pfx_lora_ver   = st.cached_lora_ver;
                st.pfx_opt_step   = st.opt_step;
                st.pfx_leg_len    = leg_len;
                st.pfx_n_legs     = Lh;
                st.pfx_has_h_last = (pHL != nullptr);
                st.pfx_valid      = true;
            } else {
                st.release_prefix_cache();
            }
        }
        if (cache_this_leg && S_final_legs) {
            CUDA_CHECK(cudaMemcpyAsync(
                S_final_legs + size_t(s_slot) * Tmax * 3 * D, S_cur,
                size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        if (!do_backward && leg_has_active[lg]) {
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, m.hc_head_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, m.output_norm, x_att, T, D, m.rms_eps);
            std::vector<float> h_lp_chunk(T, 0.0f);
            for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                const int C = std::min(LM_CHUNK, T - c0);
                bool chunk_has_mask = false;
                for (int tc = 0; tc < C; ++tc) if (ep.train_mask[p0 + c0 + tc]) { chunk_has_mask = true; break; }
                if (!chunk_has_mask) continue;
                if (fast_tc && cb) {
                    const int64_t nx = int64_t(C) * D;
                    const int64_t nv = int64_t(C) * m.V;
                    nb_launch_f32_to_bf16_split_pair(x_att + size_t(c0) * D, bf16_tmp, nx, stream);
                    const float one = 1.0f, zero = 0.0f;
                    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.V, 2 * C, D,
                        &one, m.output_w_bf16, CUDA_R_16BF, D,
                        bf16_tmp, CUDA_R_16BF, D,
                        &zero, lm_logits, CUDA_R_32F, m.V,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    nb_launch_sum_split_pair(lm_logits, lm_logits, nv, stream);
                } else {
                    nemochonk_rl_exact_bf16_mm(m.output_w_bf16, x_att + size_t(c0) * D, lm_logits, m.V, C, D, D, D, m.V, 1.0f, 0.0f, stream);
                }
                k_nb_lm_head_lse_and_grad<<<C, 256, 0, stream>>>(
                    lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, nullptr, d_lp + c0, nullptr, C, m.V, false);
            }
            CUDA_CHECK(cudaMemcpyAsync(h_lp_chunk.data(), d_lp, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int t = 0; t < T; ++t) {
                if (ep.train_mask[p0 + t]) {
                    const float lp = h_lp_chunk[t];
                    if (out_all_lp) (*out_all_lp)[p0 + t] = lp;
                    double rho = 1.0;
                    if (use_is) {
                        rho = std::exp(double(lp) - double(h_lp_smp[p0 + t]));
                        if (tis > 0.0f && rho > double(tis)) rho = double(tis);
                    }
                    stats.loss_sum += -rho * double(h_adv[p0 + t]) * double(lp) / double(ntok_denom);
                    stats.ntok += 1;
                }
            }
        }
    }
    if (prof.enabled) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        prof.pass1_fwd += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p1_wall_0).count();
    }

    if (!do_backward || !trunk_bwd) return true;

    // =======================================================================
    // PASS 2: Reverse-Mode Baton Backward over legs last_active_leg .. 0
    // =======================================================================
    CUDA_CHECK(cudaMemsetAsync(dH_carry,    0, size_t(n_gdp) * H_one_sz    * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dconv_carry, 0, size_t(n_gdp) * conv_one_sz * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dK_all,      0, size_t(n_mqa) * N * Hd      * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dV_all,      0, size_t(n_mqa) * N * Hd      * sizeof(float), stream));

    int h_blk_loaded = (h_stride > 1) ? (last_active_leg / h_stride) : -1;
    for (int lg = last_active_leg; lg >= 0; --lg) {
        const int p0 = leg_p0[lg];
        const int T  = leg_T[lg];
        if (h_stride > 1) {
            const int blk = lg / h_stride;
            if (blk != h_blk_loaded) {
                const int rb0 = blk * h_stride;
                const int rb1 = std::min(last_active_leg + 1, rb0 + h_stride);
                CUDA_CHECK(cudaMemcpyAsync(H_legs, H_ckpt + size_t(blk) * n_gdp * H_one_sz, size_t(n_gdp) * H_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(conv_legs, conv_ckpt + size_t(blk) * n_gdp * conv_one_sz, size_t(n_gdp) * conv_one_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                for (int r = rb0; r < rb1; ++r) {
                    const int rp0 = leg_p0[r];
                    const int rT  = leg_T[r];
                    load_leg_embd(rp0, rT);
                    for (int ril = 0; ril < m.n_layer; ++ril) {
                        layer_fwd(ril, r, rp0, rT, /*save_next_leg_state=*/true, /*save_H_seg=*/false, /*write_kv_cache=*/false, /*mc_leg_slot=*/-1);
                    }
                }
                h_blk_loaded = blk;
            }
        }
        const bool is_batched = leg_is_batch[lg];
        if (leg_has_active[lg]) stats.legs_grad += 1;
        else                    stats.legs_nograd += 1;

        const bool s_win_hit = (lg >= eff_win_start && lg <= last_active_leg);
        const int  s_slot    = s_win_hit ? (lg - s_win_start) : 0;
        float * S_in_leg = S_in_layers + size_t(s_slot) * one_leg_S_elems;

        // 2a) If this leg is in our dynamic PASS 1 tail window (s_win_hit), restore S_cur in 1 D2D memcpy (0 PASS 2a re-forward!);
        //     otherwise (earlier uncached leg < eff_win_start), all tail slots have already been consumed so reuse slot 0!
        int cur_leg_mc_slot = -1;
        if (s_win_hit) {
            if (lg != last_active_leg) {
                GGML_ASSERT(S_final_legs != nullptr);
                CUDA_CHECK(cudaMemcpyAsync(S_cur, S_final_legs + size_t(s_slot) * Tmax * 3 * D,
                    size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            if (moe_cache_ok && lg >= mc_leg_start && lg <= last_active_leg) {
                cur_leg_mc_slot = lg - mc_leg_start;
            }
        } else {
            prof.tic(stream);
            cur_leg_mc_slot = (moe_cache_ok && use_cur_leg_mc_1slot) ? 0 : -1;
            load_leg_embd(p0, T);
            for (int il = 0; il < m.n_layer; ++il) {
                CUDA_CHECK(cudaMemcpyAsync(
                    S_in_leg + size_t(il) * T * 3 * D, S_cur,
                    size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                layer_fwd(il, lg, p0, T, /*save_next_leg_state=*/false, /*save_H_seg=*/false, /*write_kv_cache=*/false, cur_leg_mc_slot);
            }
            prof.toc(stream, prof.pass2a_ckpt);
        }

        // 2b) Head readout + fused 1-pass chunked 262K TIS/OPD LM-head backward -> dS_cur [T, 3, D]
        if (leg_has_active[lg]) {
            prof.tic(stream);
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, m.hc_head_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, m.output_norm, x_att, T, D, m.rms_eps);

            std::vector<float> h_lp_leg(T, 0.0f);
            if (fast_tc && cb) {
                CUDA_CHECK(cudaMemcpyAsync(d_lp_smp, h_lp_smp.data() + p0, size_t(T) * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_adv,    h_adv.data()    + p0, size_t(T) * sizeof(float), cudaMemcpyHostToDevice, stream));
                const float inv_ntok_ls = st.loss_scale / ntok_denom;
                const float one = 1.0f, zero = 0.0f;
                for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                    const int C = std::min(LM_CHUNK, T - c0);
                    bool chunk_has_mask = false;
                    for (int tc = 0; tc < C; ++tc) if (ep.train_mask[p0 + c0 + tc]) { chunk_has_mask = true; break; }
                    if (!chunk_has_mask) {
                        CUDA_CHECK(cudaMemsetAsync(d_x_att + size_t(c0) * D, 0, size_t(C) * D * sizeof(float), stream));
                        continue;
                    }
                    const int64_t nx = int64_t(C) * D;
                    const int64_t nv = int64_t(C) * m.V;
                    nb_launch_f32_to_bf16_split_pair(x_att + size_t(c0) * D, bf16_tmp, nx, stream);
                    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.V, 2 * C, D,
                        &one, m.output_w_bf16, CUDA_R_16BF, D,
                        bf16_tmp, CUDA_R_16BF, D,
                        &zero, lm_logits, CUDA_R_32F, m.V,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    nb_launch_sum_split_pair(lm_logits, lm_logits, nv, stream);
                    k_nb_lm_head_fused_tis_bwd_bf16<<<C, 256, 0, stream>>>(
                        lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, d_lp_smp + c0, d_adv + c0,
                        d_lp + c0, lm_dlogits_bf16, C, m.V, tis, use_is, inv_ntok_ls);
                    cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, D, C, m.V,
                        &one, m.output_w_bf16, CUDA_R_16BF, D,
                        lm_dlogits_bf16, CUDA_R_16BF, m.V,
                        &zero, d_x_att + size_t(c0) * D, CUDA_R_32F, D,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                CUDA_CHECK(cudaMemcpyAsync(h_lp_leg.data(), d_lp, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                volta_rmsnorm_bwd_f32(h_in, m.output_norm, d_x_att, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(d_h, m.hc_head_read, dS_cur, T, D, /*overwrite=*/true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const bool dbg_lp = (std::getenv("NB_DEBUG_LP") && std::getenv("NB_DEBUG_LP")[0] == '1');
                for (int t = 0; t < T; ++t) {
                    if (!ep.train_mask[p0 + t]) continue;
                    const float lp_cur = h_lp_leg[t];
                    if (out_all_lp) (*out_all_lp)[p0 + t] = lp_cur;
                    const float lp_ref = ep.ref_exact_lp ? ep.ref_exact_lp[p0 + t] : lp_cur;
                    const double diff  = double(lp_ref) - double(h_lp_pol[p0 + t]);
                    const double absd  = std::abs(diff);
                    if (dbg_lp) {
                        fprintf(stderr, "[nb-lp] pos=%d tok=%d lp_pol=%.6f lp_baton=%.6f diff=%+.6e\n",
                                p0 + t, ep.ids[p0 + t + 1], h_lp_pol[p0 + t], lp_cur, diff);
                    }
                    if (absd > stats.max_abs) stats.max_abs = absd;
                    stats.kl_k1_sum += diff;
                    const double r_k3 = std::exp(-diff);
                    stats.kl_k3_sum += (r_k3 - 1.0 + diff);
                    double rho = 1.0;
                    if (use_is) {
                        rho = std::exp(double(lp_ref) - double(h_lp_smp[p0 + t]));
                        if (tis > 0.0f && rho > double(tis)) {
                            rho = double(tis);
                            stats.clipped += 1;
                        }
                    }
                    stats.loss_sum += -rho * double(h_adv[p0 + t]) * double(lp_cur) / double(ntok_denom);
                    stats.ntok += 1;
                }
            } else {
                // Exact-K slow reference path
                for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                    const int C = std::min(LM_CHUNK, T - c0);
                    nemochonk_rl_exact_bf16_mm(m.output_w_bf16, x_att + size_t(c0) * D, lm_logits, m.V, C, D, D, D, m.V, 1.0f, 0.0f, stream);
                    k_nb_lm_head_lse_and_grad<<<C, 256, 0, stream>>>(
                        lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, nullptr, d_lp + c0, nullptr, C, m.V, false);
                }
                std::vector<float> h_dlp_leg(T, 0.0f);
                CUDA_CHECK(cudaMemcpyAsync(h_lp_leg.data(), d_lp, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                const bool dbg_lp = (std::getenv("NB_DEBUG_LP") && std::getenv("NB_DEBUG_LP")[0] == '1');
                for (int t = 0; t < T; ++t) {
                    if (!ep.train_mask[p0 + t]) continue;
                    const float lp_cur = h_lp_leg[t];
                    if (out_all_lp) (*out_all_lp)[p0 + t] = lp_cur;
                    const float lp_ref = ep.ref_exact_lp ? ep.ref_exact_lp[p0 + t] : lp_cur;
                    const double diff  = double(lp_ref) - double(h_lp_pol[p0 + t]);
                    const double absd  = std::abs(diff);
                    if (dbg_lp) {
                        fprintf(stderr, "[nb-lp] pos=%d tok=%d lp_pol=%.6f lp_baton=%.6f diff=%+.6e\n",
                                p0 + t, ep.ids[p0 + t + 1], h_lp_pol[p0 + t], lp_cur, diff);
                    }
                    if (absd > stats.max_abs) stats.max_abs = absd;
                    stats.kl_k1_sum += diff;
                    const double r_k3 = std::exp(-diff);
                    stats.kl_k3_sum += (r_k3 - 1.0 + diff);

                    double rho = 1.0;
                    if (use_is) {
                        rho = std::exp(double(lp_ref) - double(h_lp_smp[p0 + t]));
                        if (tis > 0.0f && rho > double(tis)) {
                            rho = double(tis);
                            stats.clipped += 1;
                        }
                    }
                    const double coeff = -rho * double(h_adv[p0 + t]) / double(ntok_denom);
                    stats.loss_sum += coeff * double(lp_cur);
                    h_dlp_leg[t] = float(coeff * double(st.loss_scale));
                    stats.ntok += 1;
                }

                CUDA_CHECK(cudaMemcpyAsync(d_dlp, h_dlp_leg.data(), size_t(T) * sizeof(float), cudaMemcpyHostToDevice, stream));
                for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                    const int C = std::min(LM_CHUNK, T - c0);
                    nemochonk_rl_exact_bf16_mm(m.output_w_bf16, x_att + size_t(c0) * D, lm_logits, m.V, C, D, D, D, m.V, 1.0f, 0.0f, stream);
                    k_nb_lm_head_lse_and_grad<<<C, 256, 0, stream>>>(
                        lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, d_dlp + c0, d_lp + c0, lm_dlogits, C, m.V, true);
                    nemochonk_bwd_bf16_dx(m.output_w_bf16, lm_dlogits, d_x_att + size_t(c0) * D, m.V, C, D, 1.0f, 0.0f, stream);
                }
                volta_rmsnorm_bwd_f32(h_in, m.output_norm, d_x_att, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(d_h, m.hc_head_read, dS_cur, T, D, /*overwrite=*/true);
            }
            prof.toc(stream, prof.pass2b_lm);
        } else {
            CUDA_CHECK(cudaMemsetAsync(dS_cur, 0, size_t(T) * 3 * D * sizeof(float), stream));
        }

        // 2c) Reverse through layers il = n_layer - 1 .. 0
        for (int il = m.n_layer - 1; il >= 0; --il) {
            const auto & L = m.layers[il];
            const float * S_layer_in = S_in_leg + size_t(il) * T * 3 * D;

            // Recompute this layer's activations from S_layer_in (with H_seg saved for GDP!)
            prof.tic(stream);
            CUDA_CHECK(cudaMemcpyAsync(S_cur, S_layer_in, size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            // Step 1: Attention / Mixer forward
            k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_attn_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, L.attn_norm, x_att, T, D, m.rms_eps);
            if (L.ffn_kind == 2) {
                k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_moe_read, h_moe_in, T, D);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_moe_in, L.ffn_pre_exp_norm, x_routed, T, D, m.rms_eps);
            }

            const int32_t * mqa_tk = nullptr;
            if (L.is_recr) {
                const int gi = gdp_idx[il];
                dense_fwd_recomp(L, NB_PROJ_Q, x_att, q_buf, T, false);
                dense_fwd_recomp(L, NB_PROJ_K, x_att, k_buf, T, true);
                dense_fwd_recomp(L, NB_PROJ_V, x_att, v_buf, T, true);
                const int h_slot_b = (h_stride > 1) ? (lg % h_stride) : lg;
                const float * c_in = conv_legs + (size_t(h_slot_b) * n_gdp + gi) * conv_one_sz;
                if (is_batched) {
                    k_nb_conv1d_silu_fused_fwd_batch<<<dim3((C_gdp + 255) / 256, bctx->g), 256, 0, stream>>>(
                        q_buf, k_buf, v_buf, c_in, L.ssm_conv1d, bctx->d_suf_off, cpre_buf, mix_buf, 3072, 9216, 4608);
                } else {
                    k_nb_conv1d_silu_fused_fwd<<<(C_gdp + 255) / 256, 256, 0, stream>>>(
                        q_buf, k_buf, v_buf, c_in, L.ssm_conv1d, cpre_buf, mix_buf, nullptr, T, 3072, 9216, 4608);
                }
                dense_fwd_recomp(L, NB_PROJ_SSM_ALPHA, x_att, graw_buf, T, true);
                dense_fwd_recomp(L, NB_PROJ_SSM_BETA,  x_att, braw_buf, T, true);
                k_nb_gdp_prep_qk_gb_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                    mix_buf, graw_buf, braw_buf, L.ssm_a, L.ssm_dt_b,
                    qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, T, H_gdp, m.ssm_decay_min);
                const float * h_in_ptr = H_legs + (size_t(h_slot_b) * n_gdp + gi) * H_one_sz;
                if (is_batched) {
                    k_nb_gdp_recurrence_fwd_batch<<<dim3(H_gdp, bctx->g), dim3(32, 16), 0, stream>>>(
                        qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf,
                        h_in_ptr, bctx->d_suf_off, bctx->d_seg_off, Hseg_buf, orec_buf, H_gdp);
                } else {
                    k_nb_gdp_recurrence_fwd<<<dim3(H_gdp, 2), dim3(32, 8), 0, stream>>>(
                        qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, h_in_ptr, nullptr, Hseg_buf, orec_buf, T, H_gdp);
                }
                dense_fwd_recomp(L, NB_PROJ_GATE, x_att, wg_buf, T, true);
                k_nb_gdp_gate_norm_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(orec_buf, wg_buf, L.ssm_norm, unorm_b, T, H_gdp, m.rms_eps);
                if (L.ffn_kind != 0) dense_fwd_recomp(L, NB_PROJ_O, unorm_b, att_out, T);
            } else {
                const int mi = mqa_idx[il];
                if (mqa_cache_ok && cur_leg_mc_slot >= 0) {
                    const size_t mslot = size_t(cur_leg_mc_slot) * size_t(n_mqa) + size_t(mi);
                    CUDA_CHECK(cudaMemcpyAsync(q_buf,   mc_mqa_q   + mslot * mc_mqa_q_1,   size_t(T) * H_mqa * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(mqa_O,   mc_mqa_O   + mslot * mc_mqa_q_1,   size_t(T) * H_mqa * Hd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(mqa_LSE, mc_mqa_LSE + mslot * mc_mqa_lse_1, size_t(T) * H_mqa      * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    if (L.ffn_kind != 0) {
                        CUDA_CHECK(cudaMemcpyAsync(att_out, mc_mqa_att + mslot * mc_mqa_att_1, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    }
                    if (!is_batched) mqa_tk = compute_sparse_topk(L, mi, x_att, lg, p0, T, cur_leg_mc_slot);
                } else {
                    dense_fwd_recomp(L, NB_PROJ_Q, x_att, q_buf, T);
                    if (mqa_ste_f8) {
                        nb_launch_round_f16_inplace(q_buf, int64_t(T) * H_mqa * Hd, stream);
                    }
                    if (is_batched) {
                        k_nb_mqa_fwd_batch<<<T, dim3(32, 16), 0, stream>>>(
                            q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                            bctx->d_suf_off, bctx->d_tok_ep, bctx->d_tok_tloc,
                            mqa_O, mqa_LSE, T, H_mqa, bctx->P, 1.0f / std::sqrt(float(Hd)));
                    } else {
                        mqa_tk = compute_sparse_topk(L, mi, x_att, lg, p0, T, cur_leg_mc_slot);
                        k_nb_mqa_fwd<<<T, dim3(32, 16), 0, stream>>>(
                            q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                            mqa_tk, mqa_O, mqa_LSE, T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
                    }
                    if (L.ffn_kind != 0) dense_fwd_recomp(L, NB_PROJ_O, mqa_O, att_out, T);
                }
            }
            // S_nxt = post-attention 3-stream state (only needed when FFN exists!)
            if (L.ffn_kind != 0) {
                k_nb_mhc_write_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(
                    S_cur, L.hc_attn_mix, L.hc_attn_write, att_out, S_nxt, T, D);
            }
            prof.toc(stream, prof.recomp_gdp_att);
            prof.bwd_recomp = prof.recomp_gdp_att + prof.recomp_moe_rst;

            // ---- Backward through FFN (dS_cur -> dS_nxt, plus d_x_routed for MoE) ----
            if (L.ffn_kind == 1) {
                prof.tic(stream);
                k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
                dense_fwd(L, NB_PROJ_FFN_UP, x_ffn, ffn_u, T);
                k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.dense_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(ffn_u, ffn_a, int64_t(T) * m.dense_ff, m.relu_clamp);
                prof.toc(stream, prof.bwd_recomp);

                prof.tic(stream);
                k_nb_mhc_write_bwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(dS_cur, L.hc_ffn_mix, L.hc_ffn_write, dS_nxt, d_ffn_out, T, D);
                dense_bwd(L, il, NB_PROJ_FFN_DOWN, ffn_a, d_ffn_out, ffn_da, 0.0f, T);
                k_nb_relu2_clamp_bwd<<<int((((size_t(T) * m.dense_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(ffn_u, ffn_da, ffn_du, int64_t(T) * m.dense_ff, m.relu_clamp);
                dense_bwd(L, il, NB_PROJ_FFN_UP, x_ffn, ffn_du, d_x_ffn, 0.0f, T);
                volta_rmsnorm_bwd_f32(h_ffn_in, L.ffn_norm, d_x_ffn, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_ffn_read, dS_nxt, T, D, false);
                prof.toc(stream, prof.bwd_dense_ffn);
            } else if (L.ffn_kind == 2) {
                prof.tic(stream);
                k_nb_mhc_read_fwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);

                int max_tiles = 0;
                const int32_t          * bwd_offsets    = moe_offsets;
                const int32_t          * bwd_sorted_te  = moe_sorted_te;
                const nb_moe_tile_desc * bwd_tiles      = moe_tiles;
                const int32_t          * bwd_n_tiles    = moe_n_tiles;
                float                  * bwd_ltmp_up    = moe_lora_tmp;
                float                  * bwd_ltmp_dn    = moe_lora_tmp;
                const float            * bwd_latout     = latout_b;
                const int32_t          * bwd_rids       = r_ids;
                const float            * bwd_rw         = r_w;
                const float            * bwd_rwraw      = r_wraw;
                const float            * bwd_rwsum      = r_wsum;
                const __nv_bfloat16    * bwd_mc_uexp    = nullptr;
                const __nv_bfloat16    * bwd_mc_oexp    = nullptr;
                bool                     mc_hit         = false;
                const bool no_fused_moe = (std::getenv("NB_NO_FUSED_MOE") && std::getenv("NB_NO_FUSED_MOE")[0] == '1');
                const bool has_both_exp_lora = (L.exp_down_lora_a && L.exp_down_lora_b && L.exp_down_lora_r > 0 && L.exp_down_lora_scale != 0.0f &&
                                                L.exp_up_lora_a   && L.exp_up_lora_b   && L.exp_up_lora_r   > 0 && L.exp_up_lora_scale   != 0.0f);
                bool use_fused_mc_moe_bwd = false;
                if (moe_cache_ok && cur_leg_mc_slot >= 0) {
                    mc_hit = true;
                    use_fused_mc_moe_bwd = (!no_fused_moe && fast_tc && has_both_exp_lora);
                    // ZERO-RECOMPUTE MoE RESTORE from PASS 1 / PASS 2a cache (zero uexp/aexp/oexp restore when fused!)
                    const int mi_e = moe_idx[il];
                    const size_t slot = size_t(cur_leg_mc_slot) * size_t(n_moe) + size_t(mi_e);
                    const int64_t nu = int64_t(T) * m.n_expert_used * m.moe_ff;
                    const int64_t no = int64_t(T) * m.n_expert_used * m.moe_latent;
                    const int64_t ns = int64_t(T) * m.moe_ff;
                    const int64_t nl = int64_t(T) * m.moe_latent;
                    bwd_mc_uexp = mc_uexp + slot * mc_uexp_1;
                    bwd_mc_oexp = mc_oexp + slot * mc_oexp_1;
                    if (!use_fused_mc_moe_bwd) {
                        nb_launch_bf16_to_f32_relu2_clamp(bwd_mc_uexp, uexp_b, aexp_b, nu, m.relu_clamp, stream);
                        nb_launch_bf16_to_f32(bwd_mc_oexp, oexp_b, no, stream);
                    }
                    nb_launch_bf16_to_f32_relu2_clamp(mc_sh_u + slot * mc_shu_1, sh_u, sh_a, ns, m.relu_clamp, stream);
                    nb_launch_bf16_to_f32(mc_lat + slot * mc_lat_1, lat_b, nl, stream);
                    bwd_latout    = mc_latout    + slot * mc_lat_1;
                    bwd_rids      = mc_rids      + slot * mc_rids_1;
                    bwd_rw        = mc_rw        + slot * mc_rids_1;
                    bwd_rwraw     = mc_rwraw     + slot * mc_rids_1;
                    bwd_rwsum     = mc_rwsum     + slot * Tmax;
                    bwd_offsets   = mc_offsets   + slot * mc_off_1;
                    bwd_sorted_te = mc_sorted_te + slot * mc_rids_1;
                    bwd_tiles     = mc_tiles     + slot * mc_tiles_1;
                    bwd_n_tiles   = mc_n_tiles   + slot;
                    bwd_ltmp_up   = mc_lora_tmp_up + slot * mc_ltmp_1;
                    bwd_ltmp_dn   = mc_lora_tmp_dn + slot * mc_ltmp_1;
                    max_tiles     = mc_max_tiles[slot];
                    k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(bwd_latout, L.ffn_routed_norm, latnorm_b, T, m.moe_latent, m.rms_eps);
                } else {
                    // Recompute shared + routed intermediates
                    dense_fwd(L, NB_PROJ_SHEXP_UP, x_ffn, sh_u, T);
                    k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(sh_u, sh_a, int64_t(T) * m.moe_ff, m.relu_clamp);

                    router_mm_fwd(L.ffn_gate_inp, x_routed, r_logits, T);
                    const bool use_fixed_bwd = (router_id_mode == 2);
                    if (use_fixed_bwd && fixed_r_ids) {
                        CUDA_CHECK(cudaMemcpyAsync(r_ids, fixed_r_ids + (size_t(il) * N + p0) * m.n_expert_used,
                            size_t(T) * m.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                    }
                    k_nb_moe_router_fwd<<<T, 32, 0, stream>>>(
                        r_logits, L.ffn_exp_probs_b, r_ids, r_w, r_wraw, r_wsum,
                        T, m.n_expert, m.n_expert_used, m.expert_w_scale, m.expert_w_norm, m.router_bias_on_logits, use_fixed_bwd);
                    max_tiles = fast_tc
                        ? nemochonk_moe_sort_and_tile(r_ids, moe_counts, moe_offsets, moe_cursor, moe_sorted_te, moe_inv_perm, moe_tiles, moe_n_tiles, m.n_expert, m.n_expert_used, T, stream)
                        : 0;
                    dense_fwd(L, NB_PROJ_LAT_DOWN, x_routed, lat_b, T);
                    nb_moe_exp_fwd(fast_tc, L.ffn_up_exps, L.ffn_up_exps_nb1, L.ffn_up_exps_nb2,
                        L.exp_up_lora_a, L.exp_up_lora_b, L.exp_up_lora_r, L.exp_up_lora_scale,
                        lat_b, r_ids, moe_offsets, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                        uexp_b, moe_lora_tmp, moe_lora_y,
                        m.moe_latent, m.moe_ff, m.n_expert, 1, m.n_expert_used, T,
                        /*X_is_permuted=*/false, /*Y_is_permuted=*/fast_tc, stream, moe_q8_act);
                    k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(
                        uexp_b, aexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                    nb_moe_exp_fwd(fast_tc, L.ffn_down_exps, L.ffn_down_exps_nb1, L.ffn_down_exps_nb2,
                        L.exp_down_lora_a, L.exp_down_lora_b, L.exp_down_lora_r, L.exp_down_lora_scale,
                        aexp_b, r_ids, moe_offsets, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                        oexp_b, moe_lora_tmp, moe_lora_y,
                        m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, m.n_expert_used, T,
                        /*X_is_permuted=*/fast_tc, /*Y_is_permuted=*/fast_tc, stream, moe_q8_act);
                    if (fast_tc) {
                        nemochonk_moe_unperm_reduce_fwd(oexp_b, moe_inv_perm, r_w, latout_b, T, m.n_expert_used, m.moe_latent, stream);
                    } else {
                        k_nb_moe_reduce_fwd<<<dim3((m.moe_latent + 255) / 256, T), 256, 0, stream>>>(oexp_b, r_w, latout_b, T, m.n_expert_used, m.moe_latent);
                    }
                    k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(latout_b, L.ffn_routed_norm, latnorm_b, T, m.moe_latent, m.rms_eps);
                }
                prof.toc(stream, prof.recomp_moe_rst);
                prof.bwd_recomp = prof.recomp_gdp_att + prof.recomp_moe_rst;

                prof.tic(stream);
                // FFN write bwd -> dS_nxt, d_ffn_out
                k_nb_mhc_write_bwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(dS_cur, L.hc_ffn_mix, L.hc_ffn_write, dS_nxt, d_ffn_out, T, D);

                // Shared expert bwd -> d_x_ffn -> add into dS_nxt
                dense_bwd(L, il, NB_PROJ_SHEXP_DOWN, sh_a, d_ffn_out, sh_da, 0.0f, T);
                k_nb_relu2_clamp_bwd<<<int((((size_t(T) * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(sh_u, sh_da, sh_du, int64_t(T) * m.moe_ff, m.relu_clamp);
                dense_bwd(L, il, NB_PROJ_SHEXP_UP, x_ffn, sh_du, d_x_ffn, 0.0f, T);
                volta_rmsnorm_bwd_f32(h_ffn_in, L.ffn_norm, d_x_ffn, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_ffn_read, dS_nxt, T, D, false);

                // Routed branch bwd -> d_x_routed (will be added into dS_cur AFTER attn write bwd!)
                dense_bwd(L, il, NB_PROJ_LAT_UP, latnorm_b, d_ffn_out, dlatnorm_b, 0.0f, T);
                volta_rmsnorm_bwd_f32(bwd_latout, L.ffn_routed_norm, dlatnorm_b, nullptr, dlatout_b, nullptr, T, m.moe_latent, m.rms_eps, stream);
                if (fast_tc) {
                    nemochonk_moe_reduce_bwd_perm(dlatout_b, oexp_b, bwd_sorted_te, bwd_rw, doexp_b, r_dw, T, m.n_expert_used, m.moe_latent, stream,
                        use_fused_mc_moe_bwd ? (const void *)bwd_mc_oexp : nullptr);
                } else {
                    k_nb_moe_reduce_bwd<<<dim3(m.n_expert_used, T), 128, 0, stream>>>(dlatout_b, oexp_b, bwd_rw, doexp_b, r_dw, T, m.n_expert_used, m.moe_latent);
                }
                prof.toc(stream, prof.bwd_moe_dense);

                // ffn_down_exps bwd (Grouped MXFP4 WMMA + Ultra-Fused Direct-BF16 3D LoRA + ReLU^2 bwd -> duexp_b!)
                bool fused_relu2_bwd_done = false;
                bool fused_up_db_done     = false;
                if (fast_tc) {
                    p1_tic();
                    nemochonk_moe_mxfp4_grouped_bwd_dx(L.ffn_down_exps, doexp_b, bwd_sorted_te, bwd_tiles, bwd_n_tiles, max_tiles,
                        daexp_b, m.moe_ff, m.moe_latent, m.n_expert_used, L.ffn_down_exps_nb1, L.ffn_down_exps_nb2,
                        /*accumulate_to_shared_slot=*/false, /*dY_is_permuted=*/true, /*dX_is_permuted=*/true, stream);
                    p1_toc(prof.bwd_mxfp4_dn);
                    p1_tic();
                    if (use_fused_mc_moe_bwd) {
                        const int ia_dn = st.exp_slot[il * 4 + 2], ib_dn = st.exp_slot[il * 4 + 3];
                        const int ib_up = st.exp_slot[il * 4 + 1];
                        nemochonk_moe_lora_grouped_bwd_db_dtmp(
                            reinterpret_cast<const half *>(L.exp_down_lora_b), doexp_b, bwd_ltmp_dn,
                            bwd_offsets, bwd_sorted_te, ib_dn >= 0 ? st.params[ib_dn].grad : nullptr, moe_lora_dt,
                            m.moe_latent, L.exp_down_lora_r, m.n_expert, T * m.n_expert_used, L.exp_down_lora_scale, true, stream);
                        nemochonk_moe_lora_fused_dn_da_relu2_up_db(
                            bwd_mc_uexp, daexp_b, duexp_b,
                            moe_lora_dt, reinterpret_cast<const half *>(L.exp_down_lora_a), ia_dn >= 0 ? st.params[ia_dn].grad : nullptr,
                            bwd_ltmp_up, reinterpret_cast<const half *>(L.exp_up_lora_b), ib_up >= 0 ? st.params[ib_up].grad : nullptr,
                            moe_lora_tmp, bwd_offsets,
                            m.moe_ff, L.exp_down_lora_r, L.exp_up_lora_r, m.n_expert, T * m.n_expert_used,
                            L.exp_up_lora_scale, m.relu_clamp, stream);
                        fused_relu2_bwd_done = true;
                        fused_up_db_done     = true;
                    } else if (L.exp_down_lora_a && L.exp_down_lora_b && L.exp_down_lora_r > 0 && L.exp_down_lora_scale != 0.0f) {
                        const int ia = st.exp_slot[il * 4 + 2], ib = st.exp_slot[il * 4 + 3];
                        nemochonk_moe_lora_grouped_bwd(
                            reinterpret_cast<const half *>(L.exp_down_lora_a), reinterpret_cast<const half *>(L.exp_down_lora_b),
                            aexp_b, doexp_b, bwd_offsets, bwd_sorted_te, bwd_ltmp_dn, moe_lora_dt,
                            ia >= 0 ? st.params[ia].grad : nullptr, ib >= 0 ? st.params[ib].grad : nullptr, daexp_b,
                            m.moe_ff, m.moe_latent, L.exp_down_lora_r, m.n_expert, m.n_expert_used, m.n_expert_used, T * m.n_expert_used, L.exp_down_lora_scale,
                            /*X_is_permuted=*/true, /*dY_is_permuted=*/true, /*dX_is_permuted=*/true, /*reuse_lora_tmp=*/mc_hit, stream,
                            /*u_relu2_in=*/uexp_b, /*du_relu2_out=*/duexp_b, /*relu_clamp=*/m.relu_clamp);
                        fused_relu2_bwd_done = true;
                    }
                    p1_toc(prof.bwd_moe_lora);
                } else {
                    nemochonk_bwd_mxfp4_dx_id(L.ffn_down_exps, doexp_b, r_ids, daexp_b,
                        m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, T,
                        L.ffn_down_exps_nb1, L.ffn_down_exps_nb2, false, stream);
                    if (L.exp_down_lora_a && L.exp_down_lora_b && L.exp_down_lora_r > 0 && L.exp_down_lora_scale != 0.0f) {
                        const int re = L.exp_down_lora_r;
                        const float sc = L.exp_down_lora_scale;
                        const half * A = reinterpret_cast<const half *>(L.exp_down_lora_a);
                        const half * B = reinterpret_cast<const half *>(L.exp_down_lora_b);
                        const int ia = st.exp_slot[il * 4 + 2], ib = st.exp_slot[il * 4 + 3];
                        nemochonk_rl_exact_f16_mm_id(A, aexp_b, r_ids, moe_lora_tmp,
                            m.moe_ff, re, m.n_expert, m.n_expert_used, m.n_expert_used, T,
                            m.moe_ff, int64_t(re) * m.moe_ff, m.moe_ff, int64_t(m.n_expert_used) * m.moe_ff,
                            m.n_expert_used, re, int64_t(m.n_expert_used) * re, stream);
                        if (ib >= 0) {
                            k_nb_moe_lora_db_f32<<<dim3((m.moe_latent + 255) / 256, T * m.n_expert_used), 256, 0, stream>>>(
                                doexp_b, moe_lora_tmp, r_ids, st.params[ib].grad, T, m.n_expert_used, m.moe_latent, re, sc);
                        }
                        k_nb_moe_lora_dtmp_f32<<<dim3(T * m.n_expert_used, re), 128, 0, stream>>>(
                            doexp_b, B, r_ids, moe_lora_dt, T, m.n_expert_used, m.moe_latent, re, sc);
                        if (ia >= 0) {
                            k_nb_moe_lora_da_dx_f32<<<dim3((m.moe_ff + 255) / 256, T * m.n_expert_used), 256, 0, stream>>>(
                                moe_lora_dt, aexp_b, A, r_ids, st.params[ia].grad, daexp_b, T, m.n_expert_used, m.n_expert_used, re, m.moe_ff);
                        }
                    }
                }

                // ReLU^2 bwd -> duexp_b (skipped when fused directly into down_exps LoRA bwd!)
                if (!fused_relu2_bwd_done) {
                    k_nb_relu2_clamp_bwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(
                        uexp_b, daexp_b, duexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                }

                // ffn_up_exps bwd (Grouped MXFP4 WMMA + Atomic-Free 3D LoRA, perm dY -> shared dlat_b!) -> dlat_b
                CUDA_CHECK(cudaMemsetAsync(dlat_b, 0, size_t(T) * m.moe_latent * sizeof(float), stream));
                if (fast_tc) {
                    p1_tic();
                    nemochonk_moe_mxfp4_grouped_bwd_dx(L.ffn_up_exps, duexp_b, bwd_sorted_te, bwd_tiles, bwd_n_tiles, max_tiles,
                        dlat_b, m.moe_latent, m.moe_ff, m.n_expert_used, L.ffn_up_exps_nb1, L.ffn_up_exps_nb2,
                        /*accumulate_to_shared_slot=*/true, /*dY_is_permuted=*/true, /*dX_is_permuted=*/false, stream);
                    p1_toc(prof.bwd_mxfp4_up);
                    p1_tic();
                    if (fused_up_db_done) {
                        const int ia = st.exp_slot[il * 4 + 0];
                        nemochonk_moe_lora_grouped_bwd_da_dx(
                            reinterpret_cast<const half *>(L.exp_up_lora_a), lat_b, moe_lora_tmp,
                            bwd_offsets, bwd_sorted_te, ia >= 0 ? st.params[ia].grad : nullptr, dlat_b,
                            m.moe_latent, L.exp_up_lora_r, m.n_expert, 1, m.n_expert_used, false, false, stream);
                    } else if (L.exp_up_lora_a && L.exp_up_lora_b && L.exp_up_lora_r > 0 && L.exp_up_lora_scale != 0.0f) {
                        const int ia = st.exp_slot[il * 4 + 0], ib = st.exp_slot[il * 4 + 1];
                        nemochonk_moe_lora_grouped_bwd(
                            reinterpret_cast<const half *>(L.exp_up_lora_a), reinterpret_cast<const half *>(L.exp_up_lora_b),
                            lat_b, duexp_b, bwd_offsets, bwd_sorted_te, bwd_ltmp_up, moe_lora_dt,
                            ia >= 0 ? st.params[ia].grad : nullptr, ib >= 0 ? st.params[ib].grad : nullptr, dlat_b,
                            m.moe_latent, m.moe_ff, L.exp_up_lora_r, m.n_expert, 1, m.n_expert_used, T * m.n_expert_used, L.exp_up_lora_scale,
                            /*X_is_permuted=*/false, /*dY_is_permuted=*/true, /*dX_is_permuted=*/false, /*reuse_lora_tmp=*/mc_hit, stream);
                    }
                    p1_toc(prof.bwd_moe_lora);
                    prof.bwd_moe_exps = prof.bwd_mxfp4_dn + prof.bwd_mxfp4_up + prof.bwd_moe_lora;
                } else {
                    nemochonk_bwd_mxfp4_dx_id(L.ffn_up_exps, duexp_b, r_ids, dlat_b,
                        m.moe_latent, m.moe_ff, m.n_expert, m.n_expert_used, T,
                        L.ffn_up_exps_nb1, L.ffn_up_exps_nb2, true, stream);
                    if (L.exp_up_lora_a && L.exp_up_lora_b && L.exp_up_lora_r > 0 && L.exp_up_lora_scale != 0.0f) {
                        const int re = L.exp_up_lora_r;
                        const float sc = L.exp_up_lora_scale;
                        const half * A = reinterpret_cast<const half *>(L.exp_up_lora_a);
                        const half * B = reinterpret_cast<const half *>(L.exp_up_lora_b);
                        const int ia = st.exp_slot[il * 4 + 0], ib = st.exp_slot[il * 4 + 1];
                        nemochonk_rl_exact_f16_mm_id(A, lat_b, r_ids, moe_lora_tmp,
                            m.moe_latent, re, m.n_expert, 1, m.n_expert_used, T,
                            m.moe_latent, int64_t(re) * m.moe_latent, m.moe_latent, m.moe_latent,
                            m.n_expert_used, re, int64_t(m.n_expert_used) * re, stream);
                        if (ib >= 0) {
                            k_nb_moe_lora_db_f32<<<dim3((m.moe_ff + 255) / 256, T * m.n_expert_used), 256, 0, stream>>>(
                                duexp_b, moe_lora_tmp, r_ids, st.params[ib].grad, T, m.n_expert_used, m.moe_ff, re, sc);
                        }
                        k_nb_moe_lora_dtmp_f32<<<dim3(T * m.n_expert_used, re), 128, 0, stream>>>(
                            duexp_b, B, r_ids, moe_lora_dt, T, m.n_expert_used, m.moe_ff, re, sc);
                        if (ia >= 0) {
                            k_nb_moe_lora_da_dx_f32<<<dim3((m.moe_latent + 255) / 256, T * m.n_expert_used), 256, 0, stream>>>(
                                moe_lora_dt, lat_b, A, r_ids, st.params[ia].grad, dlat_b, T, m.n_expert_used, 1, re, m.moe_latent);
                        }
                    }
                }

                if (!fast_tc) prof.toc(stream, prof.bwd_moe_exps);
                prof.tic(stream);
                // ffn_latent_down bwd + exact router bwd -> d_x_routed
                dense_bwd(L, il, NB_PROJ_LAT_DOWN, x_routed, dlat_b, d_x_routed, 0.0f, T);
                k_nb_moe_router_bwd_dx<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
                    r_dw, bwd_rwraw, bwd_rwsum, bwd_rids, L.ffn_gate_inp, d_x_routed,
                    T, m.n_expert_used, D, m.expert_w_scale, m.expert_w_norm);
                prof.toc(stream, prof.bwd_moe_dense);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dS_nxt, dS_cur, size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }

            // ---- Backward through Attention / Mixer (dS_nxt -> dS_cur) ----
            prof.tic(stream);
            k_nb_mhc_write_bwd<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(dS_nxt, L.hc_attn_mix, L.hc_attn_write, dS_cur, d_att_out, T, D);
            prof.toc(stream, prof.bwd_mhc_norm);

            if (L.is_recr) {
                const int gi = gdp_idx[il];
                prof.tic(stream);
                dense_bwd(L, il, NB_PROJ_O, unorm_b, d_att_out, dunorm_b, 0.0f, T);
                prof.toc(stream, prof.bwd_gdp_proj);
                prof.tic(stream);
                k_nb_gdp_gate_norm_bwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                    orec_buf, wg_buf, L.ssm_norm, dunorm_b, dorec_b, dwg_b, T, H_gdp, m.rms_eps);
                prof.toc(stream, prof.bwd_gdp_rec);
                prof.tic(stream);
                dense_bwd(L, il, NB_PROJ_GATE, x_att, dwg_b, d_x_att, 0.0f, T);
                prof.toc(stream, prof.bwd_gdp_proj);

                prof.tic(stream);
                float * dh_ptr = dH_carry + size_t(gi) * H_one_sz;
                if (is_batched) {
                    k_nb_gdp_recurrence_bwd_batch<<<dim3(H_gdp, bctx->g), dim3(32, 16), 0, stream>>>(
                        qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, Hseg_buf, dorec_b,
                        bctx->d_suf_off, bctx->d_seg_off, dh_ptr, Sdec_buf, delt_buf, err_buf_d,
                        dqn_buf, dkn_buf, dvp_buf, dglog_b, dbsig_b, H_gdp);
                } else {
                    CUDA_CHECK(cudaMemsetAsync(dqn_buf, 0, size_t(T) * H_gdp * 128     * sizeof(float), stream));
                    CUDA_CHECK(cudaMemsetAsync(dkn_buf, 0, size_t(T) * 3 * H_gdp * 128 * sizeof(float), stream));
                    CUDA_CHECK(cudaMemsetAsync(dglog_b, 0, size_t(T) * H_gdp           * sizeof(float), stream));
                    CUDA_CHECK(cudaMemsetAsync(dbsig_b, 0, size_t(T) * 3 * H_gdp       * sizeof(float), stream));
                    k_nb_gdp_recurrence_bwd<<<dim3(H_gdp, 2), dim3(32, 8), 0, stream>>>(
                        qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, Hseg_buf, dorec_b,
                        dh_ptr, dh_ptr, Sdec_buf, delt_buf, err_buf_d,
                        dqn_buf, dkn_buf, dvp_buf, dglog_b, dbsig_b, T, H_gdp);
                }

                k_nb_gdp_prep_qk_gb_bwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                    mix_buf, graw_buf, bsig_buf, L.ssm_a, L.ssm_dt_b,
                    dqn_buf, dkn_buf, dvp_buf, dglog_b, dbsig_b,
                    dmix_buf, dgraw_b, dbraw_b, T, H_gdp, m.ssm_decay_min);
                prof.toc(stream, prof.bwd_gdp_rec);

                prof.tic(stream);
                dense_bwd(L, il, NB_PROJ_SSM_ALPHA, x_att, dgraw_b, d_x_att, 1.0f, T);
                dense_bwd(L, il, NB_PROJ_SSM_BETA,  x_att, dbraw_b, d_x_att, 1.0f, T);
                prof.toc(stream, prof.bwd_gdp_proj);

                prof.tic(stream);
                float * dc_ptr = dconv_carry + size_t(gi) * conv_one_sz;
                if (is_batched) {
                    k_nb_conv1d_silu_fused_bwd_batch<<<dim3((C_gdp + 255) / 256, bctx->g), 256, 0, stream>>>(
                        cpre_buf, dmix_buf, L.ssm_conv1d, bctx->d_suf_off, dq_buf, dk_buf, dv_buf, dc_ptr, 3072, 9216, 4608);
                } else {
                    k_nb_conv1d_silu_fused_bwd<<<(C_gdp + 255) / 256, 256, 0, stream>>>(
                        cpre_buf, dmix_buf, L.ssm_conv1d, dc_ptr, dq_buf, dk_buf, dv_buf, dc_ptr, T, 3072, 9216, 4608);
                }
                prof.toc(stream, prof.bwd_gdp_rec);

                prof.tic(stream);
                dense_bwd(L, il, NB_PROJ_Q, x_att, dq_buf, d_x_att, 1.0f, T);
                dense_bwd(L, il, NB_PROJ_K, x_att, dk_buf, d_x_att, 1.0f, T);
                dense_bwd(L, il, NB_PROJ_V, x_att, dv_buf, d_x_att, 1.0f, T);
                prof.toc(stream, prof.bwd_gdp_proj);
            } else {
                const int mi = mqa_idx[il];
                prof.tic(stream);
                dense_bwd(L, il, NB_PROJ_O, mqa_O, d_att_out, dq_buf, 0.0f, T); // dq_buf temporarily holds d_mqa_O!
                if (is_batched) {
                    k_nb_mqa_bwd_batch<<<T, dim3(32, 16), 0, stream>>>(
                        q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                        mqa_O, mqa_LSE, dq_buf, bctx->d_suf_off, bctx->d_tok_ep, bctx->d_tok_tloc,
                        dk_buf, dK_all + size_t(mi) * N * Hd, dV_all + size_t(mi) * N * Hd,
                        T, H_mqa, bctx->P, 1.0f / std::sqrt(float(Hd)));
                } else {
                    k_nb_mqa_bwd<<<T, dim3(32, 16), 0, stream>>>(
                        q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                        mqa_O, mqa_LSE, dq_buf, mqa_tk,
                        dk_buf, dK_all + size_t(mi) * N * Hd, dV_all + size_t(mi) * N * Hd,
                        T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
                }
                // dk_buf holds dQ[T, H_mqa*Hd]; dK_all[mi, p0..p0+T-1] and dV_all[mi, p0..p0+T-1] hold ALL accumulated dK, dV from this & future legs!
                dense_bwd(L, il, NB_PROJ_Q, x_att, dk_buf, d_x_att, 0.0f, T);
                dense_bwd(L, il, NB_PROJ_K, x_att, dK_all + (size_t(mi) * N + p0) * Hd, d_x_att, 1.0f, T);
                dense_bwd(L, il, NB_PROJ_V, x_att, dV_all + (size_t(mi) * N + p0) * Hd, d_x_att, 1.0f, T);
                prof.toc(stream, prof.bwd_mqa);
            }

            prof.tic(stream);
            // Backprop d_x_att -> attn_norm -> hc_attn_read -> add into dS_cur!
            volta_rmsnorm_bwd_f32(h_in, L.attn_norm, d_x_att, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
            k_nb_mhc_read_bwd_add<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_attn_read, dS_cur, T, D, false);

            // Backprop MoE shortcut d_x_routed -> ffn_pre_exp_norm -> hc_moe_read -> add into dS_cur!
            if (L.ffn_kind == 2) {
                volta_rmsnorm_bwd_f32(h_moe_in, L.ffn_pre_exp_norm, d_x_routed, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3(((D + 3) / 4 + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_moe_read, dS_cur, T, D, false);
            }
            prof.toc(stream, prof.bwd_mhc_norm);
        }
    }

    prof.dump(N, leg_len);
    return true;
}

// ===========================================================================
// 9b. Detached blk.40 MTP Drafter Rider Backward Pass (Zero Policy Weight Touch)
//     Exact reverse-mode AD of llama_model_nemochonk::graph::build_mtp on
//     detached target hidden states h_last_ep[0..N-1], frozen tok_embd, and
//     frozen output_w_bf16. Accumulates LoRA grads strictly into mtp_st.
// ===========================================================================

static bool nb_run_mtp_rider_episode(
        cublasHandle_t cb,
        bool fast_tc,
        nemochonk_baton_state & st,
        nemochonk_baton_state & mtp_st,
        const nemochonk_baton_model_desc & m,
        const volta_baton_episode_desc & ep,
        int leg_len,
        float ntok_mtp_denom,
        double & out_mtp_loss,
        int64_t & out_mtp_ntok,
        cudaStream_t stream,
        char * err_buf, size_t err_cap) {
    if (!m.mtp || !m.mtp->enable) return true;
    if (cb) cublasSetStream(cb, stream);
    const int N = ep.seq_len - 1;
    if (N <= 0) return true;
    if (leg_len <= 0) leg_len = 256;
    if (leg_len > N)  leg_len = N;

    std::vector<int> leg_p0, leg_T;
    for (int p = 0; p < N; p += leg_len) {
        leg_p0.push_back(p);
        leg_T.push_back(std::min(leg_len, N - p));
    }
    const int n_legs = (int) leg_p0.size();
    std::vector<bool> leg_has_active(n_legs, false);
    int last_active_leg = -1;
    int Tmax = 1;
    for (int lg = 0; lg < n_legs; ++lg) {
        if (leg_T[lg] > Tmax) Tmax = leg_T[lg];
        const int p0 = leg_p0[lg], p1 = p0 + leg_T[lg];
        for (int t = p0; t < p1; ++t) {
            if (ep.train_mask[t]) {
                leg_has_active[lg] = true;
                last_active_leg = lg;
                break;
            }
        }
    }
    if (last_active_leg < 0) return true;

    const int N_mtp = leg_p0[last_active_leg] + leg_T[last_active_leg];
    const int D     = m.D;
    const int H_mqa = m.H_mqa;
    const int Hd    = m.Hd_mqa;
    const int K_sp  = m.idx_top_k;
    const int LM_CHUNK = fast_tc ? 128 : 16;
    const int max_r_dense = 64;
    const int max_r_exp   = 32;
    const auto & mtp = *m.mtp;
    const auto & L40 = mtp.layer40;

    float * h_last_ep = st.b_h_last_ep.as<float>();
    if (!h_last_ep) {
        snprintf(err_buf, err_cap, "MTP rider missing h_last_ep from PASS 1");
        return false;
    }

    auto * d_ids    = st.b_ids.ensure<int32_t>(N);
    auto * d_tgt    = st.b_tgt.ensure<int32_t>(N);
    auto * d_mask   = st.b_mask.ensure<uint8_t>(N);
    auto * d_lp     = st.b_lp.ensure<float>(Tmax);
    auto * d_dlp    = st.b_dlp.ensure<float>(Tmax);
    auto * d_ones   = st.b_mtp_ones.ensure<float>(Tmax);

    auto * e_raw    = st.b_mtp_e_raw.ensure<float>(size_t(Tmax) * D);
    auto * h_raw    = st.b_mtp_h_raw.ensure<float>(size_t(Tmax) * D);
    auto * e_norm   = st.b_mtp_e_norm.ensure<float>(size_t(Tmax) * D);
    auto * h_norm   = st.b_mtp_h_norm.ensure<float>(size_t(Tmax) * D);
    auto * eh_cat   = st.b_mtp_eh_cat.ensure<float>(size_t(Tmax) * 2 * D);
    auto * deh_cat  = st.b_mtp_deh_cat.ensure<float>(size_t(Tmax) * 2 * D);
    auto * mtp_x    = st.b_mtp_x.ensure<float>(size_t(Tmax) * D);
    auto * mtp_dx   = st.b_mtp_dx.ensure<float>(size_t(Tmax) * D);
    auto * mtp_res  = st.b_mtp_res.ensure<float>(size_t(Tmax) * D);
    auto * mtp_dres = st.b_mtp_dres.ensure<float>(size_t(Tmax) * D);
    auto * mtp_y    = st.b_mtp_y.ensure<float>(size_t(Tmax) * D);
    auto * mtp_dy   = st.b_mtp_dy.ensure<float>(size_t(Tmax) * D);

    auto * x_att      = st.b_x_att.ensure<float>(size_t(Tmax) * D);
    auto * d_x_att    = st.b_d_x_att.ensure<float>(size_t(Tmax) * D);
    auto * x_ffn      = st.b_x_ffn.ensure<float>(size_t(Tmax) * D);
    auto * d_x_ffn    = st.b_d_x_ffn.ensure<float>(size_t(Tmax) * D);
    auto * x_routed   = st.b_x_routed.ensure<float>(size_t(Tmax) * D);
    auto * d_x_routed = st.b_d_x_routed.ensure<float>(size_t(Tmax) * D);
    auto * d_h        = st.b_d_h.ensure<float>(size_t(Tmax) * D);
    auto * att_out    = st.b_att_out.ensure<float>(size_t(Tmax) * D);

    auto * q_buf    = st.b_q.ensure<float>(size_t(Tmax) * H_mqa * Hd);
    auto * k_buf    = st.b_k.ensure<float>(size_t(Tmax) * std::max(Hd, m.idx_head_dim));
    auto * dq_buf   = st.b_dq.ensure<float>(size_t(Tmax) * H_mqa * Hd);
    auto * dk_buf   = st.b_dk.ensure<float>(size_t(Tmax) * H_mqa * Hd);
    auto * mqa_O    = st.b_mqa_O.ensure<float>(size_t(Tmax) * H_mqa * Hd);
    auto * mqa_LSE  = st.b_mqa_LSE.ensure<float>(size_t(Tmax) * H_mqa);

    auto * K_mtp    = st.b_mtp_K_all.ensure<float>(size_t(N_mtp) * Hd);
    auto * V_mtp    = st.b_mtp_V_all.ensure<float>(size_t(N_mtp) * Hd);
    auto * dK_mtp   = st.b_mtp_dK_all.ensure<float>(size_t(N_mtp) * Hd);
    auto * dV_mtp   = st.b_mtp_dV_all.ensure<float>(size_t(N_mtp) * Hd);

    const bool need_sparse = (N_mtp > K_sp);
    float   * idx_k_mtp  = need_sparse ? st.b_mtp_idx_k_all.ensure<float>(size_t(N_mtp) * m.idx_head_dim) : nullptr;
    float   * idx_q      = need_sparse ? st.b_idx_q.ensure<float>(size_t(Tmax) * m.idx_n_head * m.idx_head_dim) : nullptr;
    float   * idx_w      = need_sparse ? st.b_idx_w.ensure<float>(size_t(Tmax) * m.idx_n_head) : nullptr;
    float   * idx_ln     = need_sparse ? st.b_idx_ln.ensure<float>(size_t(Tmax) * D) : nullptr;
    const int idx_score_chunk_mtp = std::min(Tmax, std::getenv("NB_IDX_SCORE_CHUNK") ? std::max(16, std::atoi(std::getenv("NB_IDX_SCORE_CHUNK"))) : 128);
    float   * idx_scores = need_sparse ? st.b_idx_scores.ensure<float>(size_t(idx_score_chunk_mtp) * N_mtp) : nullptr;
    int32_t * idx_topk   = need_sparse ? st.b_idx_topk.ensure<int32_t>(size_t(Tmax) * K_sp) : nullptr;

    auto * sh_u    = st.b_sh_u.ensure<float>(size_t(Tmax) * m.moe_ff);
    auto * sh_a    = st.b_sh_a.ensure<float>(size_t(Tmax) * m.moe_ff);
    auto * sh_out  = st.b_sh_out.ensure<float>(size_t(Tmax) * D);
    auto * sh_du   = st.b_sh_du.ensure<float>(size_t(Tmax) * m.moe_ff);
    auto * sh_da   = st.b_sh_da.ensure<float>(size_t(Tmax) * m.moe_ff);

    auto * r_logits = st.b_r_logits.ensure<float>(size_t(Tmax) * m.n_expert);
    auto * r_ids    = st.b_r_ids.ensure<int32_t>(size_t(Tmax) * m.n_expert_used);
    auto * r_w      = st.b_r_w.ensure<float>(size_t(Tmax) * m.n_expert_used);
    auto * r_wraw   = st.b_r_wraw.ensure<float>(size_t(Tmax) * m.n_expert_used);
    auto * r_wsum   = st.b_r_wsum.ensure<float>(size_t(Tmax));
    auto * r_dw     = st.b_r_dw.ensure<float>(size_t(Tmax) * m.n_expert_used);

    const int E_max = Tmax * m.n_expert_used;
    const int max_tiles_alloc = std::min(E_max, m.n_expert) + E_max / 32 + 4;
    auto * moe_counts    = st.b_moe_counts.ensure<int32_t>(m.n_expert);
    auto * moe_offsets   = st.b_moe_offsets.ensure<int32_t>(m.n_expert + 1);
    auto * moe_cursor    = st.b_moe_cursor.ensure<int32_t>(m.n_expert);
    auto * moe_sorted_te = st.b_moe_sorted_te.ensure<int32_t>(E_max);
    auto * moe_inv_perm  = st.b_moe_inv_perm.ensure<int32_t>(E_max);
    auto * moe_tiles     = st.b_moe_tiles.ensure<nb_moe_tile_desc>(max_tiles_alloc);
    auto * moe_n_tiles   = st.b_moe_n_tiles.ensure<int32_t>(1);

    auto * lat_b      = st.b_lat.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * uexp_b     = st.b_uexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * aexp_b     = st.b_aexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * oexp_b     = st.b_oexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_latent);
    auto * latout_b   = st.b_latout.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * latnorm_b  = st.b_latnorm.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * rout_b     = st.b_rout.ensure<float>(size_t(Tmax) * D);
    auto * dlat_b     = st.b_dlat.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * duexp_b    = st.b_duexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * daexp_b    = st.b_daexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);
    auto * doexp_b    = st.b_doexp.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_latent);
    auto * dlatout_b  = st.b_dlatout.ensure<float>(size_t(Tmax) * m.moe_latent);
    auto * dlatnorm_b = st.b_dlatnorm.ensure<float>(size_t(Tmax) * m.moe_latent);

    const int max_proj_dim = std::max({16896, m.dense_ff, m.moe_ff, 2 * D});
    auto * bf16_tmp      = st.b_bf16_tmp.ensure<__nv_bfloat16>(size_t(2) * Tmax * max_proj_dim);
    auto * split_y       = st.b_split_y.ensure<float>(size_t(2) * Tmax * max_proj_dim);
    auto * lora_w_f32    = st.b_lora_w_f32.ensure<float>(size_t(2) * max_proj_dim * max_r_dense);
    auto * lora_tmp      = st.b_lora_tmp.ensure<float>(size_t(Tmax) * max_r_dense);
    auto * lora_dtmp     = st.b_lora_dtmp.ensure<float>(size_t(Tmax) * max_r_dense);
    auto * moe_lora_tmp  = st.b_moe_lora_tmp.ensure<float>(size_t(Tmax) * m.n_expert_used * max_r_exp);
    auto * moe_lora_dt   = st.b_moe_lora_dtmp.ensure<float>(size_t(Tmax) * m.n_expert_used * max_r_exp);
    auto * moe_lora_y    = st.b_moe_lora_y.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);

    auto * lm_logits       = st.b_lm_logits.ensure<float>(size_t(fast_tc ? 2 * LM_CHUNK : LM_CHUNK) * m.V);
    auto * lm_dlogits      = fast_tc ? nullptr : st.b_lm_dlogits.ensure<float>(size_t(LM_CHUNK) * m.V);
    auto * lm_dlogits_bf16 = fast_tc ? st.b_lm_dlogits_bf16.ensure<__nv_bfloat16>(size_t(LM_CHUNK) * m.V) : nullptr;

    if (!eh_cat || !deh_cat || !K_mtp || !V_mtp || !dK_mtp || !dV_mtp || (need_sparse && !idx_k_mtp)) {
        snprintf(err_buf, err_cap, "OOM allocating MTP rider scratch buffers");
        return false;
    }

    k_nb_fill_f32<<<(Tmax + 255) / 256, 256, 0, stream>>>(d_ones, 1.0f, Tmax);

    auto dense_fwd = [&](int proj, const float * X, float * Y, int T, bool x_ready = false) {
        nb_dense_fwd(cb, fast_tc, true, L40, proj, X, Y, lora_tmp, bf16_tmp, split_y, lora_w_f32, T, stream, x_ready);
    };
    auto dense_bwd = [&](int proj, const float * X, const float * dY, float * dX, float beta_dx, int T) {
        const bool sp_dy = (proj == NB_PROJ_O || proj == NB_PROJ_LAT_UP || proj == NB_PROJ_SHEXP_DOWN || proj == NB_PROJ_GATE);
        nb_dense_bwd(cb, fast_tc, sp_dy, mtp_st, L40, /*il=*/0, proj, X, dY, dX, beta_dx, lora_tmp, lora_dtmp, bf16_tmp, split_y, lora_w_f32, T, stream);
    };
    auto router_mm_fwd = [&](const float * gate_inp, const float * xr, float * logits, int T) {
        if (fast_tc && cb) {
            const float one = 1.0f, zero = 0.0f;
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.n_expert, T, D,
                &one, gate_inp, CUDA_R_32F, D, xr, CUDA_R_32F, D,
                &zero, logits, CUDA_R_32F, m.n_expert,
                CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        } else {
            nemochonk_rl_exact_f32_mm(gate_inp, xr, logits, m.n_expert, T, D, D, D, m.n_expert, 1.0f, 0.0f, stream);
        }
    };

    // Build eh_cat [T, 2*D], mtp_x [T, D] = eh_proj(eh_cat), and x_att [T, D] = RMSNorm(mtp_x, attn_norm)
    // using strictly detached (embd[p], p==0 ? 0 : h_last_ep[p-1])!
    auto build_leg_mtp_x_and_xatt = [&](int p0, int T) {
        k_nb_embed_bf16_flat<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t *>(m.tok_embd_bf16), d_ids + p0, e_raw, T, D);
        for (int ms = 0; ms < ep.n_mm_spans; ++ms) {
            const auto & sp = ep.mm_spans[ms];
            const int s0 = std::max(p0, sp.pos);
            const int s1 = std::min(p0 + T, sp.pos + sp.n_tok);
            if (s0 < s1) {
                const int cnt = s1 - s0;
                const int src_off = s0 - sp.pos;
                float * dst_e = e_raw + size_t(s0 - p0) * D;
                if (sp.embd_f32) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_e, sp.embd_f32 + size_t(src_off) * D, size_t(cnt) * D * sizeof(float), cudaMemcpyHostToDevice, stream));
                } else if (sp.embd_f16) {
                    // Stage FP16 rows into h_raw temporarily then convert to FP32 dst_e
                    CUDA_CHECK(cudaMemcpyAsync(h_raw, reinterpret_cast<const half *>(sp.embd_f16) + size_t(src_off) * D, size_t(cnt) * D * sizeof(half), cudaMemcpyHostToDevice, stream));
                    const int64_t ne_mm = int64_t(cnt) * D;
                    k_nb_f16_to_f32<<<int((((ne_mm + 3) >> 2) + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const half *>(h_raw), dst_e, ne_mm);
                }
            }
        }
        if (p0 == 0) {
            CUDA_CHECK(cudaMemsetAsync(h_raw, 0, size_t(D) * sizeof(float), stream));
            if (T > 1) {
                CUDA_CHECK(cudaMemcpyAsync(h_raw + D, h_last_ep, size_t(T - 1) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_raw, h_last_ep + size_t(p0 - 1) * D, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(e_raw, mtp.enorm, e_norm, T, D, m.rms_eps);
        k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_raw, mtp.hnorm, h_norm, T, D, m.rms_eps);
        k_nb_concat_2d_cols<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(e_norm, h_norm, eh_cat, T, D);
        dense_fwd(NB_PROJ_GATE, eh_cat, mtp_x, T);
        k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(mtp_x, L40.attn_norm, x_att, T, D, m.rms_eps);
    };

    auto compute_mtp_sparse_topk = [&](int p0, int T) -> const int32_t * {
        if (!need_sparse) return nullptr;
        const int N_kv_cur = p0 + T;
        if (N_kv_cur <= K_sp) return nullptr;
        const int ih = m.idx_n_head, id = m.idx_head_dim;
        k_nb_layernorm_fwd<<<T, 256, 0, stream>>>(x_att, L40.idx_q_norm, L40.idx_q_norm_b, idx_ln, T, D, m.ln_eps);
        if (fast_tc && cb) {
            const int64_t nx = int64_t(T) * D;
            const float one = 1.0f, zero = 0.0f, wsc = 1.0f / std::sqrt(float(ih * id));
            nb_launch_f32_to_bf16(idx_ln, bf16_tmp, nx, stream);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, ih * id, T, D, &one, L40.idx_wq_b, CUDA_R_16BF, D, bf16_tmp, CUDA_R_16BF, D, &zero, idx_q, CUDA_R_32F, ih * id, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, ih, T, D, &wsc, L40.idx_proj, CUDA_R_32F, D, x_att, CUDA_R_32F, D, &zero, idx_w, CUDA_R_32F, ih, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        } else {
            nemochonk_rl_exact_bf16_mm(L40.idx_wq_b, idx_ln, idx_q, ih * id, T, D, D, D, ih * id, 1.0f, 0.0f, stream);
            nemochonk_rl_exact_f32_mm(reinterpret_cast<const float *>(L40.idx_proj), x_att, idx_w, ih, T, D, D, D, ih, 1.0f / std::sqrt(float(ih * id)), 0.0f, stream);
        }
        for (int t0 = 0; t0 < T; t0 += idx_score_chunk_mtp) {
            const int Tc = std::min(idx_score_chunk_mtp, T - t0);
            k_nb_indexer_scores<<<dim3((N_kv_cur + 63) / 64, Tc), dim3(32, 8), 0, stream>>>(
                idx_q + size_t(t0) * ih * id, idx_k_mtp, idx_w + size_t(t0) * ih,
                idx_scores, Tc, N_kv_cur, p0 + t0);
            k_nb_sparse_topk_radix<<<Tc, 256, 0, stream>>>(
                idx_scores, idx_topk + size_t(t0) * K_sp, Tc, N_kv_cur, p0 + t0, K_sp);
        }
        return idx_topk;
    };

    // Pass M1: Populate causal MTP K/V (+ Lightning Indexer K) across 0 .. N_mtp - 1 (no MoE/LM-head needed!)
    for (int lg = 0; lg <= last_active_leg; ++lg) {
        const int p0 = leg_p0[lg], T = leg_T[lg];
        build_leg_mtp_x_and_xatt(p0, T);
        dense_fwd(NB_PROJ_K, x_att, K_mtp + size_t(p0) * Hd, T, false);
        dense_fwd(NB_PROJ_V, x_att, V_mtp + size_t(p0) * Hd, T, true);
        if (need_sparse) {
            const int id = m.idx_head_dim;
            nemochonk_rl_exact_bf16_mm(L40.idx_wk, x_att, k_buf, id, T, D, D, D, id, 1.0f, 0.0f, stream);
            k_nb_layernorm_fwd<<<T, 256, 0, stream>>>(k_buf, L40.idx_k_norm, L40.idx_k_norm_b, idx_k_mtp + size_t(p0) * id, T, id, m.ln_eps);
        }
    }

    // Pass M2: Reverse leg sweep last_active_leg .. 0 accumulating exact blk.40 LoRA gradients into mtp_st
    CUDA_CHECK(cudaMemsetAsync(dK_mtp, 0, size_t(N_mtp) * Hd * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dV_mtp, 0, size_t(N_mtp) * Hd * sizeof(float), stream));

    for (int lg = last_active_leg; lg >= 0; --lg) {
        const int p0 = leg_p0[lg], T = leg_T[lg];
        build_leg_mtp_x_and_xatt(p0, T);
        CUDA_CHECK(cudaMemsetAsync(mtp_dx, 0, size_t(T) * D * sizeof(float), stream));

        if (leg_has_active[lg]) {
            // 1) MQA forward
            dense_fwd(NB_PROJ_Q, x_att, q_buf, T);
            const int32_t * mqa_tk = compute_mtp_sparse_topk(p0, T);
            k_nb_mqa_fwd<<<T, dim3(32, 16), 0, stream>>>(
                q_buf, K_mtp, V_mtp, mqa_tk, mqa_O, mqa_LSE, T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
            dense_fwd(NB_PROJ_O, mqa_O, att_out, T);

            // 2) residual = mtp_x + att_out
            CUDA_CHECK(cudaMemcpyAsync(mtp_res, mtp_x, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_res, att_out, 1.0f, int64_t(T) * D);

            // 3) MoE + Shared Expert forward (routed = ffn_pre_exp_norm ? RMSNorm(mtp_x, ffn_pre_exp_norm) : x_ffn)
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(mtp_res, L40.ffn_norm, x_ffn, T, D, m.rms_eps);
            if (L40.ffn_pre_exp_norm) {
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(mtp_x, L40.ffn_pre_exp_norm, x_routed, T, D, m.rms_eps);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(x_routed, x_ffn, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            dense_fwd(NB_PROJ_SHEXP_UP, x_ffn, sh_u, T);
            k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(sh_u, sh_a, int64_t(T) * m.moe_ff, m.relu_clamp);
            dense_fwd(NB_PROJ_SHEXP_DOWN, sh_a, sh_out, T);

            router_mm_fwd(L40.ffn_gate_inp, x_routed, r_logits, T);
            k_nb_moe_router_fwd<<<T, 32, 0, stream>>>(
                r_logits, L40.ffn_exp_probs_b, r_ids, r_w, r_wraw, r_wsum,
                T, m.n_expert, m.n_expert_used, m.expert_w_scale, m.expert_w_norm, m.router_bias_on_logits, /*use_fixed=*/false);
            const int max_tiles = fast_tc
                ? nemochonk_moe_sort_and_tile(r_ids, moe_counts, moe_offsets, moe_cursor, moe_sorted_te, moe_inv_perm, moe_tiles, moe_n_tiles, m.n_expert, m.n_expert_used, T, stream)
                : 0;
            dense_fwd(NB_PROJ_LAT_DOWN, x_routed, lat_b, T);
            nb_moe_exp_fwd(fast_tc, L40.ffn_up_exps, L40.ffn_up_exps_nb1, L40.ffn_up_exps_nb2,
                L40.exp_up_lora_a, L40.exp_up_lora_b, L40.exp_up_lora_r, L40.exp_up_lora_scale,
                lat_b, r_ids, moe_offsets, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                uexp_b, moe_lora_tmp, moe_lora_y,
                m.moe_latent, m.moe_ff, m.n_expert, 1, m.n_expert_used, T,
                /*X_is_permuted=*/false, /*Y_is_permuted=*/fast_tc, stream);
            k_nb_relu2_clamp_fwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(
                uexp_b, aexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
            nb_moe_exp_fwd(fast_tc, L40.ffn_down_exps, L40.ffn_down_exps_nb1, L40.ffn_down_exps_nb2,
                L40.exp_down_lora_a, L40.exp_down_lora_b, L40.exp_down_lora_r, L40.exp_down_lora_scale,
                aexp_b, r_ids, moe_offsets, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                oexp_b, moe_lora_tmp, moe_lora_y,
                m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, m.n_expert_used, T,
                /*X_is_permuted=*/fast_tc, /*Y_is_permuted=*/fast_tc, stream);
            if (fast_tc) {
                nemochonk_moe_unperm_reduce_fwd(oexp_b, moe_inv_perm, r_w, latout_b, T, m.n_expert_used, m.moe_latent, stream);
            } else {
                k_nb_moe_reduce_fwd<<<dim3((m.moe_latent + 255) / 256, T), 256, 0, stream>>>(oexp_b, r_w, latout_b, T, m.n_expert_used, m.moe_latent);
            }
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(latout_b, L40.ffn_routed_norm, latnorm_b, T, m.moe_latent, m.rms_eps);
            dense_fwd(NB_PROJ_LAT_UP, latnorm_b, rout_b, T);

            // 4) mtp_y = mtp_res + sh_out + rout_b; att_out = RMSNorm(mtp_y, shared_head_norm)
            CUDA_CHECK(cudaMemcpyAsync(mtp_y, mtp_res, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_y, sh_out, 1.0f, int64_t(T) * D);
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_y, rout_b, 1.0f, int64_t(T) * D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(mtp_y, mtp.shared_head_norm, att_out, T, D, m.rms_eps);

            // 5) Chunked frozen-output_w_bf16 Cross-Entropy Loss & d_head_out (ZERO grad into output_w_bf16!)
            std::vector<float> h_lp_leg(T, 0.0f);
            const float inv_ntok_ls = mtp_st.loss_scale / ntok_mtp_denom;
            if (fast_tc && cb) {
                const float one = 1.0f, zero = 0.0f;
                for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                    const int C = std::min(LM_CHUNK, T - c0);
                    bool chunk_has_mask = false;
                    for (int tc = 0; tc < C; ++tc) if (ep.train_mask[p0 + c0 + tc]) { chunk_has_mask = true; break; }
                    if (!chunk_has_mask) {
                        CUDA_CHECK(cudaMemsetAsync(d_h + size_t(c0) * D, 0, size_t(C) * D * sizeof(float), stream));
                        continue;
                    }
                    const int64_t nx = int64_t(C) * D;
                    const int64_t nv = int64_t(C) * m.V;
                    nb_launch_f32_to_bf16_split_pair(att_out + size_t(c0) * D, bf16_tmp, nx, stream);
                    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.V, 2 * C, D,
                        &one, m.output_w_bf16, CUDA_R_16BF, D,
                        bf16_tmp, CUDA_R_16BF, D,
                        &zero, lm_logits, CUDA_R_32F, m.V,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    nb_launch_sum_split_pair(lm_logits, lm_logits, nv, stream);
                    k_nb_lm_head_fused_tis_bwd_bf16<<<C, 256, 0, stream>>>(
                        lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, d_ones, d_ones,
                        d_lp + c0, lm_dlogits_bf16, C, m.V, /*tis=*/0.0f, /*use_is=*/0, inv_ntok_ls);
                    cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, D, C, m.V,
                        &one, m.output_w_bf16, CUDA_R_16BF, D,
                        lm_dlogits_bf16, CUDA_R_16BF, m.V,
                        &zero, d_h + size_t(c0) * D, CUDA_R_32F, D,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
            } else {
                const float dlp_val = -inv_ntok_ls;
                k_nb_fill_f32<<<(T + 255) / 256, 256, 0, stream>>>(d_dlp, dlp_val, T);
                for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                    const int C = std::min(LM_CHUNK, T - c0);
                    nemochonk_rl_exact_bf16_mm(m.output_w_bf16, att_out + size_t(c0) * D, lm_logits, m.V, C, D, D, D, m.V, 1.0f, 0.0f, stream);
                    k_nb_lm_head_lse_and_grad<<<C, 256, 0, stream>>>(
                        lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, d_dlp + c0, d_lp + c0, lm_dlogits, C, m.V, true);
                    nemochonk_bwd_bf16_dx(m.output_w_bf16, lm_dlogits, d_h + size_t(c0) * D, m.V, C, D, 1.0f, 0.0f, stream);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(h_lp_leg.data(), d_lp, size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            volta_rmsnorm_bwd_f32(mtp_y, mtp.shared_head_norm, d_h, nullptr, mtp_dy, nullptr, T, D, m.rms_eps, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int t = 0; t < T; ++t) {
                if (!ep.train_mask[p0 + t]) continue;
                out_mtp_loss += -double(h_lp_leg[t]) / double(ntok_mtp_denom);
                out_mtp_ntok += 1;
            }

            // 6) MoE + Shared Expert backward (d_mtp_y -> d_mtp_res + d_mtp_x)
            CUDA_CHECK(cudaMemcpyAsync(mtp_dres, mtp_dy, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            dense_bwd(NB_PROJ_SHEXP_DOWN, sh_a, mtp_dy, sh_da, 0.0f, T);
            k_nb_relu2_clamp_bwd<<<int((((size_t(T) * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(sh_u, sh_da, sh_du, int64_t(T) * m.moe_ff, m.relu_clamp);
            dense_bwd(NB_PROJ_SHEXP_UP, x_ffn, sh_du, d_x_ffn, 0.0f, T);

            dense_bwd(NB_PROJ_LAT_UP, latnorm_b, mtp_dy, dlatnorm_b, 0.0f, T);
            volta_rmsnorm_bwd_f32(latout_b, L40.ffn_routed_norm, dlatnorm_b, nullptr, dlatout_b, nullptr, T, m.moe_latent, m.rms_eps, stream);
            if (fast_tc) {
                nemochonk_moe_reduce_bwd_perm(dlatout_b, oexp_b, moe_sorted_te, r_w, doexp_b, r_dw, T, m.n_expert_used, m.moe_latent, stream, nullptr);
                nemochonk_moe_mxfp4_grouped_bwd_dx(L40.ffn_down_exps, doexp_b, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                    daexp_b, m.moe_ff, m.moe_latent, m.n_expert_used, L40.ffn_down_exps_nb1, L40.ffn_down_exps_nb2,
                    /*accumulate_to_shared_slot=*/false, /*dY_is_permuted=*/true, /*dX_is_permuted=*/true, stream);
                if (L40.exp_down_lora_a && L40.exp_down_lora_b && L40.exp_down_lora_r > 0 && L40.exp_down_lora_scale != 0.0f) {
                    const int ia = mtp_st.exp_slot[2], ib = mtp_st.exp_slot[3];
                    nemochonk_moe_lora_grouped_bwd(
                        reinterpret_cast<const half *>(L40.exp_down_lora_a), reinterpret_cast<const half *>(L40.exp_down_lora_b),
                        aexp_b, doexp_b, moe_offsets, moe_sorted_te, moe_lora_tmp, moe_lora_dt,
                        ia >= 0 ? mtp_st.params[ia].grad : nullptr, ib >= 0 ? mtp_st.params[ib].grad : nullptr, daexp_b,
                        m.moe_ff, m.moe_latent, L40.exp_down_lora_r, m.n_expert, m.n_expert_used, m.n_expert_used, T * m.n_expert_used, L40.exp_down_lora_scale,
                        /*X_is_permuted=*/true, /*dY_is_permuted=*/true, /*dX_is_permuted=*/true, /*reuse_lora_tmp=*/false, stream);
                }
                k_nb_relu2_clamp_bwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 256 - 1) / 256), 256, 0, stream>>>(
                    uexp_b, daexp_b, duexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                CUDA_CHECK(cudaMemsetAsync(dlat_b, 0, size_t(T) * m.moe_latent * sizeof(float), stream));
                nemochonk_moe_mxfp4_grouped_bwd_dx(L40.ffn_up_exps, duexp_b, moe_sorted_te, moe_tiles, moe_n_tiles, max_tiles,
                    dlat_b, m.moe_latent, m.moe_ff, m.n_expert_used, L40.ffn_up_exps_nb1, L40.ffn_up_exps_nb2,
                    /*accumulate_to_shared_slot=*/true, /*dY_is_permuted=*/true, /*dX_is_permuted=*/false, stream);
                if (L40.exp_up_lora_a && L40.exp_up_lora_b && L40.exp_up_lora_r > 0 && L40.exp_up_lora_scale != 0.0f) {
                    const int ia = mtp_st.exp_slot[0], ib = mtp_st.exp_slot[1];
                    nemochonk_moe_lora_grouped_bwd(
                        reinterpret_cast<const half *>(L40.exp_up_lora_a), reinterpret_cast<const half *>(L40.exp_up_lora_b),
                        lat_b, duexp_b, moe_offsets, moe_sorted_te, moe_lora_tmp, moe_lora_dt,
                        ia >= 0 ? mtp_st.params[ia].grad : nullptr, ib >= 0 ? mtp_st.params[ib].grad : nullptr, dlat_b,
                        m.moe_latent, m.moe_ff, L40.exp_up_lora_r, m.n_expert, 1, m.n_expert_used, T * m.n_expert_used, L40.exp_up_lora_scale,
                        /*X_is_permuted=*/false, /*dY_is_permuted=*/true, /*dX_is_permuted=*/false, /*reuse_lora_tmp=*/false, stream);
                }
            } else {
                k_nb_moe_reduce_bwd<<<dim3(m.n_expert_used, T), 128, 0, stream>>>(dlatout_b, oexp_b, r_w, doexp_b, r_dw, T, m.n_expert_used, m.moe_latent);
                nemochonk_bwd_mxfp4_dx_id(L40.ffn_down_exps, doexp_b, r_ids, daexp_b, m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, T, L40.ffn_down_exps_nb1, L40.ffn_down_exps_nb2, false, stream);
                k_nb_relu2_clamp_bwd<<<int((((size_t(T) * m.n_expert_used * m.moe_ff + 3) >> 2) + 255) / 256), 256, 0, stream>>>(uexp_b, daexp_b, duexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                CUDA_CHECK(cudaMemsetAsync(dlat_b, 0, size_t(T) * m.moe_latent * sizeof(float), stream));
                nemochonk_bwd_mxfp4_dx_id(L40.ffn_up_exps, duexp_b, r_ids, dlat_b, m.moe_latent, m.moe_ff, m.n_expert, m.n_expert_used, T, L40.ffn_up_exps_nb1, L40.ffn_up_exps_nb2, true, stream);
            }
            dense_bwd(NB_PROJ_LAT_DOWN, x_routed, dlat_b, d_x_routed, 0.0f, T);
            k_nb_moe_router_bwd_dx<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
                r_dw, r_wraw, r_wsum, r_ids, L40.ffn_gate_inp, d_x_routed,
                T, m.n_expert_used, D, m.expert_w_scale, m.expert_w_norm);

            if (L40.ffn_pre_exp_norm) {
                volta_rmsnorm_bwd_f32(mtp_x, L40.ffn_pre_exp_norm, d_x_routed, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_dx, d_h, 1.0f, int64_t(T) * D);
            } else {
                k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(d_x_ffn, d_x_routed, 1.0f, int64_t(T) * D);
            }
            volta_rmsnorm_bwd_f32(mtp_res, L40.ffn_norm, d_x_ffn, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_dres, d_h, 1.0f, int64_t(T) * D);

            // 7) residual = mtp_x + att_out backward
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_dx, mtp_dres, 1.0f, int64_t(T) * D);
            dense_bwd(NB_PROJ_O, mqa_O, mtp_dres, dq_buf, 0.0f, T);
            k_nb_mqa_bwd<<<T, dim3(32, 16), 0, stream>>>(
                q_buf, K_mtp, V_mtp, mqa_O, mqa_LSE, dq_buf, mqa_tk,
                dk_buf, dK_mtp, dV_mtp, T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
            dense_bwd(NB_PROJ_Q, x_att, dk_buf, d_x_att, 0.0f, T);
        }

        // 8) Backprop accumulated dK_mtp/dV_mtp -> wk/wv -> attn_norm -> eh_proj (NB_PROJ_GATE)
        dense_bwd(NB_PROJ_K, x_att, dK_mtp + size_t(p0) * Hd, d_x_att, leg_has_active[lg] ? 1.0f : 0.0f, T);
        dense_bwd(NB_PROJ_V, x_att, dV_mtp + size_t(p0) * Hd, d_x_att, 1.0f, T);
        volta_rmsnorm_bwd_f32(mtp_x, L40.attn_norm, d_x_att, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
        k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(mtp_dx, d_h, 1.0f, int64_t(T) * D);
        dense_bwd(NB_PROJ_GATE, eh_cat, mtp_dx, deh_cat, 0.0f, T);
        // Stop here: eh_cat comes from detached h_last_ep and frozen tok_embd -> ZERO gradient upstream!
    }
    return true;
}

} // namespace

// ===========================================================================
// 10. Public C ABI Entry Points: Baton Step & Live Directional FD Grad Check
// ===========================================================================

bool ggml_cuda_nemochonk_rl_baton_step(
        ggml_backend_t                     backend,
        const nemochonk_baton_model_desc * model,
        const volta_baton_episode_desc   * episodes,
        int32_t                            n_episodes,
        const volta_baton_step_cfg       * cfg,
        volta_baton_step_result          * out) {
    if (!backend || !model || !cfg || !out) return false;
    memset(out, 0, sizeof(*out));
    const auto t0 = std::chrono::steady_clock::now();

    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    auto & st     = get_nb_state();
    auto & mtp_st = get_nb_mtp_state();
    std::lock_guard<std::mutex> lk(st.mu);
    std::lock_guard<std::mutex> lk_mtp(mtp_st.mu);

    const bool want_mtp  = (model->mtp != nullptr && model->mtp->enable != 0);
    const bool trunk_bwd = !(want_mtp && model->mtp->mtp_only != 0);

    if (trunk_bwd) {
        if (!st.sync_params(*model, cfg->reset_opt != 0, cfg->do_step != 0, stream)) {
            snprintf(out->err, sizeof(out->err), "failed to sync/allocate NemoChonk FP32 LoRA optimizer state");
            return false;
        }
        if (cfg->zero_grad_before) {
            st.zero_grads(stream);
        }
    }

    if (want_mtp) {
        nemochonk_baton_model_desc mtp_m = *model;
        mtp_m.n_layer      = 1;
        mtp_m.layers       = &model->mtp->layer40;
        mtp_m.lora_version = model->mtp->dft_lora_version;
        if (!mtp_st.sync_params(mtp_m, model->mtp->reset_opt != 0, model->mtp->do_step != 0, stream)) {
            snprintf(out->err, sizeof(out->err), "failed to sync/allocate NemoChonk MTP drafter FP32 LoRA optimizer state");
            return false;
        }
        if (model->mtp->zero_grad_before) {
            mtp_st.zero_grads(stream);
        }
        mtp_st.grads_are_zero = false;
    }

    const int leg_len = cfg->leg_len > 0 ? cfg->leg_len : 256;
    float ntok_denom = (cfg->ntok_total > 0) ? float(cfg->ntok_total) : 0.0f;
    float ntok_mtp_raw = 0.0f;
    for (int e = 0; e < n_episodes; ++e) {
        for (int t = 0; t < episodes[e].seq_len - 1; ++t) {
            if (episodes[e].train_mask[t]) ntok_mtp_raw += 1.0f;
        }
    }
    if (ntok_denom <= 0.0f) {
        ntok_denom = ntok_mtp_raw > 0.0f ? ntok_mtp_raw : 1.0f;
    }
    const float ntok_mtp_denom = ntok_mtp_raw > 0.0f ? ntok_mtp_raw : 1.0f;

    const bool fast_tc = !(std::getenv("NB_EXACT_FWD") && std::getenv("NB_EXACT_FWD")[0] == '1') && (ggml_cuda_info().devices[ctx->device].cc >= 800);
    cublasHandle_t cb = ctx->cublas_handle();

    nb_ep_stats total{};
    int64_t total_seq_toks = 0;
    if (trunk_bwd) st.grads_are_zero = false;
    for (int e = 0; e < n_episodes; ++e) total_seq_toks += std::max(0, episodes[e].seq_len - 1);

    double  mtp_loss_sum   = 0.0;
    int64_t mtp_ntok_sum   = 0;
    double  mtp_elapsed_ms = 0.0;

    // Detect exact shared-prefix RL group (g >= 2 episodes sharing >= 64 masked-0 prompt tokens, max_len <= idx_top_k):
    // Runs shared prefix ONCE + packs all g suffixes into ONE batched pass (exact linearity, 0 approximation, 2.5-3.5x faster!).
    const bool allow_pg = fast_tc && !want_mtp && trunk_bwd && (n_episodes >= 2) && !(std::getenv("NB_NO_PREFIX_GROUP") && std::getenv("NB_NO_PREFIX_GROUP")[0] == '1');
    bool ran_prefix_group = false;
    if (allow_pg) {
        int min_len = episodes[0].seq_len - 1;
        int max_len = min_len;
        bool mm_ok  = (episodes[0].n_mm_spans == 0);
        for (int e = 1; e < n_episodes; ++e) {
            const int le = episodes[e].seq_len - 1;
            min_len = std::min(min_len, le);
            max_len = std::max(max_len, le);
            if (episodes[e].n_mm_spans != 0) mm_ok = false;
        }
        if (mm_ok && min_len > 64 && max_len <= model->idx_top_k) {
            int P = 0;
            while (P < min_len) {
                const int32_t tok0 = episodes[0].ids[P];
                bool ok = (episodes[0].train_mask[P] == 0);
                for (int e = 1; e < n_episodes && ok; ++e) {
                    if (episodes[e].ids[P] != tok0 || episodes[e].train_mask[P] != 0) ok = false;
                }
                if (!ok) break;
                ++P;
            }
            int T_suf = 0;
            for (int e = 0; e < n_episodes; ++e) T_suf += (episodes[e].seq_len - 1) - P;
            if (P >= 64 && T_suf > 0 && T_suf <= 2048) {
                std::vector<int32_t> h_ids(P + T_suf + 1, 0), h_tgt(P + T_suf);
                std::vector<uint8_t> h_mask(P + T_suf, 0);
                std::vector<float>   h_lpp(P + T_suf, 0.0f), h_lps(P + T_suf, 0.0f), h_adv(P + T_suf, 0.0f);
                std::vector<int32_t> h_suf_off(n_episodes + 1, 0), h_seg_off(n_episodes + 1, 0);
                std::vector<int32_t> h_tok_ep(T_suf, 0), h_tok_tloc(T_suf, 0);
                for (int t = 0; t < P; ++t) {
                    h_ids[t] = episodes[0].ids[t];
                    h_tgt[t] = episodes[0].ids[t + 1];
                }
                int off = 0, seg_tot = 0;
                for (int e = 0; e < n_episodes; ++e) {
                    const auto & ep = episodes[e];
                    const int Ne = ep.seq_len - 1;
                    const int Se = Ne - P;
                    h_suf_off[e] = off;
                    h_seg_off[e] = seg_tot;
                    seg_tot += (Se + NB_GDP_SEG - 1) / NB_GDP_SEG;

                    // Unpack ep's lp_pol/lp_smp/adv (supporting both packed-asst and full-seq layouts)
                    int a_idx = 0;
                    for (int t = 0; t < P; ++t) if (ep.train_mask[t]) ++a_idx;
                    for (int tl = 0; tl < Se; ++tl) {
                        const int src_t = P + tl;
                        const int dst_t = P + off + tl;
                        h_ids[dst_t]  = ep.ids[src_t];
                        h_tgt[dst_t]  = ep.ids[src_t + 1];
                        h_mask[dst_t] = ep.train_mask[src_t];
                        h_tok_ep[off + tl]   = e;
                        h_tok_tloc[off + tl] = tl;
                        if (ep.train_mask[src_t]) {
                            const int pi = (ep.n_asst_packed > 0) ? (a_idx++) : src_t;
                            if (ep.lp_pol) h_lpp[dst_t] = ep.lp_pol[pi];
                            if (ep.lp_smp) h_lps[dst_t] = ep.lp_smp[pi];
                            if (ep.adv)    h_adv[dst_t] = ep.adv[pi];
                        }
                    }
                    off += Se;
                }
                h_suf_off[n_episodes] = off;
                h_seg_off[n_episodes] = seg_tot;

                auto * d_suf_off  = st.b_pg_suf_off.ensure<int32_t>(n_episodes + 1);
                auto * d_seg_off  = st.b_pg_seg_off.ensure<int32_t>(n_episodes + 1);
                auto * d_tok_ep   = st.b_pg_tok_ep.ensure<int32_t>(T_suf);
                auto * d_tok_tloc = st.b_pg_tok_tloc.ensure<int32_t>(T_suf);
                CUDA_CHECK(cudaMemcpyAsync(d_suf_off,  h_suf_off.data(),  size_t(n_episodes + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_seg_off,  h_seg_off.data(),  size_t(n_episodes + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ep,   h_tok_ep.data(),   size_t(T_suf) * sizeof(int32_t),          cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_tok_tloc, h_tok_tloc.data(), size_t(T_suf) * sizeof(int32_t),          cudaMemcpyHostToDevice, stream));

                volta_baton_episode_desc packed_ep{};
                packed_ep.ids           = h_ids.data();
                packed_ep.train_mask    = h_mask.data();
                packed_ep.lp_pol        = h_lpp.data();
                packed_ep.lp_smp        = h_lps.data();
                packed_ep.adv           = h_adv.data();
                packed_ep.seq_len       = P + T_suf + 1;
                packed_ep.n_asst_packed = 0;

                nb_batch_ctx bctx{};
                bctx.g            = n_episodes;
                bctx.P            = P;
                bctx.T_suf        = T_suf;
                bctx.tot_segs     = seg_tot;
                bctx.h_tgt_packed = h_tgt.data();
                bctx.d_suf_off    = d_suf_off;
                bctx.d_seg_off    = d_seg_off;
                bctx.d_tok_ep     = d_tok_ep;
                bctx.d_tok_tloc   = d_tok_tloc;

                if (!nb_run_episode(cb, fast_tc, st, *model, packed_ep, leg_len, ntok_denom, cfg->tis, cfg->use_is,
                        true, 0, total, nullptr, stream, out->err, sizeof(out->err), &bctx)) {
                    return false;
                }
                ran_prefix_group = true;
            }
        }
    }

    if (!ran_prefix_group) {
        for (int e = 0; e < n_episodes; ++e) {
            if (!nb_run_episode(cb, fast_tc, st, *model, episodes[e], leg_len, ntok_denom, cfg->tis, cfg->use_is,
                    true, 0, total, nullptr, stream, out->err, sizeof(out->err))) {
                return false;
            }
            if (want_mtp) {
                const auto tm0 = std::chrono::steady_clock::now();
                if (!nb_run_mtp_rider_episode(cb, fast_tc, st, mtp_st, *model, episodes[e], leg_len, ntok_mtp_denom,
                        mtp_loss_sum, mtp_ntok_sum, stream, out->err, sizeof(out->err))) {
                    return false;
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                mtp_elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
            }
        }
    }

    // Global grad norm check (computed even when do_step==0 so external coordinators see exact local_grad_norm!)
    // + optional single-launch multi-tensor float4 FP32 AdamW step + in-place FP16 sync
    double grad_norm = 0.0;
    int32_t found_inf = 0;
    if (trunk_bwd && !st.params.empty()) {
        const auto t_opt0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemsetAsync(st.d_norm_sq,   0, sizeof(float),   stream));
        CUDA_CHECK(cudaMemsetAsync(st.d_found_inf, 0, sizeof(int32_t), stream));
        const float inv_scale = 1.0f / st.loss_scale;
        const auto * d_ch = reinterpret_cast<const nb_param_chunk *>(st.b_param_chunks.ptr);
        if (d_ch && st.n_param_chunks > 0) {
            k_nb_grad_norm_sq_multi<<<st.n_param_chunks, 256, 0, stream>>>(d_ch, st.n_param_chunks, inv_scale, st.d_norm_sq, st.d_found_inf);
        } else {
            for (const auto & s : st.params) {
                const int64_t n4 = (s.numel + 3) >> 2;
                const int grd = std::min(1024, std::max(1, int((n4 + 255) / 256)));
                k_nb_grad_norm_sq_vec4<<<grd, 256, 0, stream>>>(s.grad, s.numel, inv_scale, st.d_norm_sq, st.d_found_inf);
            }
        }
        float h_norm_sq = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_norm_sq, st.d_norm_sq,   sizeof(float),   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&found_inf, st.d_found_inf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        grad_norm = std::sqrt(double(h_norm_sq));

        if (cfg->do_step) {
            if (!found_inf) {
                st.pfx_valid = false;
                st.opt_step += 1;
                const double b1 = cfg->beta1 > 0.0f ? double(cfg->beta1) : 0.9;
                const double b2 = cfg->beta2 > 0.0f ? double(cfg->beta2) : 0.95;
                const float bc1_inv = float(1.0 / (1.0 - std::pow(b1, double(st.opt_step))));
                const float bc2_inv = float(1.0 / (1.0 - std::pow(b2, double(st.opt_step))));
                const float eps = cfg->eps > 0.0f ? cfg->eps : 1e-8f;
                float clip = 1.0f;
                if (cfg->max_grad_norm > 0.0f && grad_norm > double(cfg->max_grad_norm)) {
                    clip = float(double(cfg->max_grad_norm) / (grad_norm + 1e-12));
                }
                const float eff_scale = inv_scale * clip;
                const float decay = 1.0f - cfg->lr * cfg->weight_decay;
                if (d_ch && st.n_param_chunks > 0) {
                    k_nb_adamw_f32_to_f16_multi<<<st.n_param_chunks, 256, 0, stream>>>(
                        d_ch, st.n_param_chunks, cfg->lr, float(b1), float(b2), eps, decay,
                        bc1_inv, bc2_inv, eff_scale);
                } else {
                    for (auto & s : st.params) {
                        const int64_t n4 = (s.numel + 3) >> 2;
                        const int grd = std::min(2048, std::max(1, int((n4 + 255) / 256)));
                        k_nb_adamw_f32_to_f16_vec4<<<grd, 256, 0, stream>>>(
                            s.f32_master, s.f16_ptr, s.grad, s.exp_avg, s.exp_avg_sq, s.numel,
                            cfg->lr, float(b1), float(b2), eps, decay,
                            bc1_inv, bc2_inv, eff_scale);
                    }
                }
                st.grads_are_zero = true;
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (std::getenv("NB_PROFILE") && std::getenv("NB_PROFILE")[0] == '1') {
                    const double opt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_opt0).count();
                    fprintf(stderr, "[nb-prof-opt] grad_norm+adamw=%.1f ms (chunks=%d)\n", opt_ms, st.n_param_chunks);
                }
            } else {
                st.zero_grads(stream);
            }
        }
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Isolated MTP drafter LoRA grad norm + separate AdamW optimizer step (ZERO policy weight touch!)
    if (want_mtp && model->mtp) {
        const auto t_mopt0 = std::chrono::steady_clock::now();
        double mtp_gnorm = 0.0;
        int32_t mtp_inf  = 0;
        if (!mtp_st.params.empty()) {
            CUDA_CHECK(cudaMemsetAsync(mtp_st.d_norm_sq,   0, sizeof(float),   stream));
            CUDA_CHECK(cudaMemsetAsync(mtp_st.d_found_inf, 0, sizeof(int32_t), stream));
            const float inv_scale = 1.0f / mtp_st.loss_scale;
            const auto * d_ch = reinterpret_cast<const nb_param_chunk *>(mtp_st.b_param_chunks.ptr);
            if (d_ch && mtp_st.n_param_chunks > 0) {
                k_nb_grad_norm_sq_multi<<<mtp_st.n_param_chunks, 256, 0, stream>>>(d_ch, mtp_st.n_param_chunks, inv_scale, mtp_st.d_norm_sq, mtp_st.d_found_inf);
            } else {
                for (const auto & s : mtp_st.params) {
                    const int64_t n4 = (s.numel + 3) >> 2;
                    const int grd = std::min(1024, std::max(1, int((n4 + 255) / 256)));
                    k_nb_grad_norm_sq_vec4<<<grd, 256, 0, stream>>>(s.grad, s.numel, inv_scale, mtp_st.d_norm_sq, mtp_st.d_found_inf);
                }
            }
            float h_norm_sq = 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(&h_norm_sq, mtp_st.d_norm_sq,   sizeof(float),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&mtp_inf,   mtp_st.d_found_inf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            mtp_gnorm = std::sqrt(double(h_norm_sq));

            if (model->mtp->do_step) {
                if (!mtp_inf) {
                    mtp_st.opt_step += 1;
                    const double b1 = model->mtp->beta1 > 0.0f ? double(model->mtp->beta1) : 0.9;
                    const double b2 = model->mtp->beta2 > 0.0f ? double(model->mtp->beta2) : 0.95;
                    const float bc1_inv = float(1.0 / (1.0 - std::pow(b1, double(mtp_st.opt_step))));
                    const float bc2_inv = float(1.0 / (1.0 - std::pow(b2, double(mtp_st.opt_step))));
                    const float eps = model->mtp->eps > 0.0f ? model->mtp->eps : 1e-8f;
                    float clip = 1.0f;
                    if (model->mtp->max_grad_norm > 0.0f && mtp_gnorm > double(model->mtp->max_grad_norm)) {
                        clip = float(double(model->mtp->max_grad_norm) / (mtp_gnorm + 1e-12));
                    }
                    const float eff_scale = inv_scale * clip;
                    const float decay = 1.0f - model->mtp->lr * model->mtp->weight_decay;
                    if (d_ch && mtp_st.n_param_chunks > 0) {
                        k_nb_adamw_f32_to_f16_multi<<<mtp_st.n_param_chunks, 256, 0, stream>>>(
                            d_ch, mtp_st.n_param_chunks, model->mtp->lr, float(b1), float(b2), eps, decay,
                            bc1_inv, bc2_inv, eff_scale);
                    } else {
                        for (auto & s : mtp_st.params) {
                            const int64_t n4 = (s.numel + 3) >> 2;
                            const int grd = std::min(2048, std::max(1, int((n4 + 255) / 256)));
                            k_nb_adamw_f32_to_f16_vec4<<<grd, 256, 0, stream>>>(
                                s.f32_master, s.f16_ptr, s.grad, s.exp_avg, s.exp_avg_sq, s.numel,
                                model->mtp->lr, float(b1), float(b2), eps, decay,
                                bc1_inv, bc2_inv, eff_scale);
                        }
                    }
                    mtp_st.grads_are_zero = true;
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    mtp_st.zero_grads(stream);
                }
            }
        }
        mtp_elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mopt0).count();
        model->mtp->out_ran        = 1;
        model->mtp->out_opt_step   = mtp_st.opt_step;
        model->mtp->out_loss       = mtp_loss_sum;
        model->mtp->out_grad_norm  = mtp_gnorm;
        model->mtp->out_found_inf  = mtp_inf;
        model->mtp->out_ntok       = mtp_ntok_sum;
        model->mtp->out_elapsed_ms = mtp_elapsed_ms;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    st.release_step_scratch(/*keep_prefix_cache=*/(cfg->do_step == 0));
    if (want_mtp && model->mtp) {
        mtp_st.release_step_scratch(/*keep_prefix_cache=*/false);
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out->ok               = 1;
    out->opt_step         = st.opt_step;
    out->loss             = total.loss_sum;
    out->grad_norm        = grad_norm;
    out->loss_scale       = double(st.loss_scale);
    out->found_inf        = found_inf;
    out->mismatch_kl_k1   = total.ntok > 0 ? total.kl_k1_sum / double(total.ntok) : 0.0;
    out->kl_k3            = total.ntok > 0 ? total.kl_k3_sum / double(total.ntok) : 0.0;
    out->mismatch_max_abs = total.max_abs;
    out->tis_clip_frac    = total.ntok > 0 ? double(total.clipped) / double(total.ntok) : 0.0;
    out->ntok             = total.ntok;
    out->legs_grad         = total.legs_grad;
    out->legs_nograd       = total.legs_nograd;
    out->prefix_cache_hits = total.prefix_hits;
    out->elapsed_ms        = elapsed_ms;
    out->bwd_tok_s        = elapsed_ms > 0.0 ? double(total_seq_toks) / (elapsed_ms * 1e-3) : 0.0;
    return true;
}

bool ggml_cuda_nemochonk_rl_baton_fd_check(
        ggml_backend_t                     backend,
        const nemochonk_baton_model_desc * model,
        const volta_baton_episode_desc   * ep,
        int32_t                            leg_len,
        float                              fd_eps,
        volta_baton_fd_result            * out) {
    if (!backend || !model || !ep || !out) return false;
    memset(out, 0, sizeof(*out));
    if (fd_eps <= 0.0f) fd_eps = 2e-3f;
    if (leg_len <= 0)   leg_len = 256;

    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    auto & st = get_nb_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!st.sync_params(*model, false, false, stream)) {
        snprintf(out->err, sizeof(out->err), "sync_params failed");
        return false;
    }
    st.zero_grads(stream);
    st.grads_are_zero = false;

    float ntok = 0.0f;
    for (int t = 0; t < ep->seq_len - 1; ++t) if (ep->train_mask[t]) ntok += 1.0f;
    if (ntok <= 0.0f) {
        snprintf(out->err, sizeof(out->err), "no active masked tokens for FD check");
        return false;
    }

    const bool fast_tc = !(std::getenv("NB_EXACT_FWD") && std::getenv("NB_EXACT_FWD")[0] == '1') && (ggml_cuda_info().devices[ctx->device].cc >= 800);
    cublasHandle_t cb = ctx->cublas_handle();

    // 1) Analytical backward pass (use_is=0; record base top-K router IDs so smooth FD doesn't cross discrete top-K discontinuities!)
    nb_ep_stats base_stats{};
    if (!nb_run_episode(cb, fast_tc, st, *model, *ep, leg_len, ntok, 0.0f, 0, true, 1, base_stats, nullptr, stream, out->err, sizeof(out->err))) {
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Pick comprehensive representative layers covering EVERY architecture component:
    //   0: L0  GDP + Dense FFN       -> attn_q.lora_b
    //   1: L3  DSA Sparse-MQA        -> attn_q.lora_b
    //   2: L3  3D MXFP4 MoE up_exps  -> ffn_up_exps.lora_b
    //   3: L3  3D MXFP4 MoE dn_exps  -> ffn_down_exps.lora_b
    //   4: L3  MoE latent_down       -> ffn_latent_down.lora_b
    //   5: L20 Mid GDP ssm_alpha     -> ssm_alpha.lora_b
    //   6: L39 Final GDP + Dense FFN -> ffn_down.lora_b
    struct fd_target { int il; int slot_idx; const char * label; bool primary; };
    std::vector<fd_target> targets;
    auto push_if = [&](int il, int sidx, const char * lbl, bool primary) {
        if (sidx >= 0 && sidx < (int)st.params.size()) targets.push_back({il, sidx, lbl, primary});
    };
    push_if(0,  st.dense_slot[(0  * NB_PROJ_COUNT + NB_PROJ_Q) * 2 + 1],           "L0.gdp.wq.B",          true);
    push_if(3,  st.dense_slot[(3  * NB_PROJ_COUNT + NB_PROJ_Q) * 2 + 1],           "L3.mqa.wq.B",          st.exp_slot[3 * 4 + 1] < 0);
    if (st.exp_slot[3 * 4 + 1] >= 0) {
        push_if(3, st.exp_slot[3 * 4 + 1],                                         "L3.moe.up_exps.B",     true);
    }
    if (st.exp_slot[3 * 4 + 3] >= 0) {
        push_if(3, st.exp_slot[3 * 4 + 3],                                         "L3.moe.down_exps.B",   false);
    }
    push_if(3,  st.dense_slot[(3  * NB_PROJ_COUNT + NB_PROJ_LAT_DOWN) * 2 + 1],    "L3.moe.lat_down.B",    false);
    push_if(20, st.dense_slot[(20 * NB_PROJ_COUNT + NB_PROJ_SSM_ALPHA) * 2 + 1],   "L20.gdp.ssm_alpha.B",  false);
    push_if(model->n_layer - 1, st.dense_slot[((model->n_layer - 1) * NB_PROJ_COUNT + NB_PROJ_FFN_DOWN) * 2 + 1], "L39.dense.ffn_down.B", true);

    double max_rel = 0.0;
    int32_t out_k = 0;
    for (size_t k = 0; k < targets.size(); ++k) {
        const auto & tg = targets[k];
        auto & s = st.params[tg.slot_idx];
        const int64_t Np = s.numel;

        std::vector<float> h_grad(Np);
        CUDA_CHECK(cudaMemcpy(h_grad.data(), s.grad, size_t(Np) * sizeof(float), cudaMemcpyDeviceToHost));
        double gnorm = 0.0;
        for (int64_t i = 0; i < Np; ++i) gnorm += double(h_grad[i]) * double(h_grad[i]);
        gnorm = std::sqrt(gnorm);
        std::vector<float> h_dir(Np, 0.0f);
        double ana_dir = 0.0;
        if (gnorm > 1e-12) {
            for (int64_t i = 0; i < Np; ++i) {
                if (std::abs(h_grad[i]) > 1e-10f) {
                    h_dir[i] = (h_grad[i] >= 0.0f) ? 1.0f : -1.0f;
                    ana_dir += double(h_grad[i]) * double(h_dir[i]);
                }
            }
        }
        // Adaptive per-tensor step size keeping |dL| ~= 1.5e-3 (avoids ReLU^2 curvature on huge 8.4M-param 3D MoE tensors & decay_min kink!)
        float eps_t = fd_eps;
        if (std::abs(ana_dir) > 1e-6) {
            const float target_eps = float(1.5e-3 / std::abs(ana_dir));
            eps_t = std::max(5e-5f, std::min(fd_eps, target_eps));
        }

        // Save original FP16 weights & upload h_dir
        half  * d_orig = nullptr;
        float * d_dir  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_orig, size_t(Np) * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dir,  size_t(Np) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_orig, s.f16_ptr, size_t(Np) * sizeof(half), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_dir,  h_dir.data(), size_t(Np) * sizeof(float), cudaMemcpyHostToDevice));

        const int blk = 256, grd = int((Np + blk - 1) / blk);
        // +eps (replay fixed discrete top-K IDs while STILL computing smooth router weights & gradients!)
        k_nb_add_dir_f16<<<grd, blk, 0, stream>>>(d_orig, d_dir, s.f16_ptr, +eps_t, Np);
        std::vector<half> h_wp(Np), h_wm(Np);
        CUDA_CHECK(cudaMemcpyAsync(h_wp.data(), s.f16_ptr, size_t(Np) * sizeof(half), cudaMemcpyDeviceToHost, stream));
        nb_ep_stats st_p{};
        nb_run_episode(cb, fast_tc, st, *model, *ep, leg_len, ntok, 0.0f, 0, false, 2, st_p, nullptr, stream, out->err, sizeof(out->err));
        // -eps
        k_nb_add_dir_f16<<<grd, blk, 0, stream>>>(d_orig, d_dir, s.f16_ptr, -eps_t, Np);
        CUDA_CHECK(cudaMemcpyAsync(h_wm.data(), s.f16_ptr, size_t(Np) * sizeof(half), cudaMemcpyDeviceToHost, stream));
        nb_ep_stats st_m{};
        nb_run_episode(cb, fast_tc, st, *model, *ep, leg_len, ntok, 0.0f, 0, false, 2, st_m, nullptr, stream, out->err, sizeof(out->err));
        // Restore original FP16 weights
        CUDA_CHECK(cudaMemcpy(s.f16_ptr, d_orig, size_t(Np) * sizeof(half), cudaMemcpyDeviceToDevice));
        cudaFree(d_orig);
        cudaFree(d_dir);

        // Project exact analytical gradient onto the exact FP16 perturbation (w_plus - w_minus) / (2*eps_t)
        // actually evaluated by the GPU forward pass (eliminates FP16 ulp rounding bias on small B!=0 tensors).
        if (gnorm > 1e-12 && eps_t > 0.0f) {
            double ana_exact_f16 = 0.0;
            const double inv_2eps = 1.0 / (2.0 * double(eps_t));
            for (int64_t i = 0; i < Np; ++i) {
                const double dw = (double(__half2float(h_wp[i])) - double(__half2float(h_wm[i]))) * inv_2eps;
                ana_exact_f16 += double(h_grad[i]) * dw;
            }
            ana_dir = ana_exact_f16;
        }

        const double fd_dir = (st_p.loss_sum - st_m.loss_sum) / (2.0 * double(eps_t));
        const double rel = std::abs(ana_dir - fd_dir) / std::max(std::abs(fd_dir), 1e-8);
        if (rel > max_rel) max_rel = rel;

        if (tg.primary && out_k < 3) {
            out->layer_idx[out_k]      = tg.il;
            out->layer_ana_grad[out_k] = ana_dir;
            out->layer_fd_grad[out_k]  = fd_dir;
            out->layer_rel_err[out_k]  = rel;
            out_k += 1;
            out->n_checked = out_k;
        }
        fprintf(stderr, "[nemochonk-fd] %-20s eps=%.1e ana=%+.8e fd=%+.8e rel_err=%.6f (gnorm=%.4e)\n",
                tg.label, eps_t, ana_dir, fd_dir, rel, gnorm);
    }

    st.zero_grads(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    st.release_step_scratch(/*keep_prefix_cache=*/false);
    out->ok = 1;
    out->max_rel_err = max_rel;
    return true;
}

bool ggml_cuda_nemochonk_rl_baton_copy_grad(
        ggml_backend_t backend,
        const void   * f16_ptr,
        float        * dst_host_f32,
        int64_t        numel,
        double       * out_loss_scale) {
    if (!backend) return false;
    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    auto & st = get_nb_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!f16_ptr && !dst_host_f32 && numel == 0) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        st.release_step_scratch(/*keep_prefix_cache=*/false);
        return true;
    }
    if (!f16_ptr || !dst_host_f32 || numel <= 0) return false;
    if (st.b_pfx_K.cap > 0 || st.b_pfx_H.cap > 0) {
        st.release_prefix_cache();
    }
    for (const auto & s : st.params) {
        if (s.f16_ptr == f16_ptr && s.numel == numel && s.grad != nullptr) {
            if (cudaMemcpyAsync(dst_host_f32, s.grad, size_t(numel) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                return false;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            const float inv_ls = (st.loss_scale > 0.0f) ? (1.0f / st.loss_scale) : 1.0f;
            if (inv_ls != 1.0f) {
                for (int64_t i = 0; i < numel; ++i) dst_host_f32[i] *= inv_ls;
            }
            if (out_loss_scale) *out_loss_scale = double(st.loss_scale);
            return true;
        }
    }
    return false;
}
