#include "nemochonk-rl-baton.cuh"
#include "nemochonk-rl-ops.cuh"
#include "volta-rl-bwd-ops.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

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
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const size_t base = size_t(t) * 3 * D + d;
    out[size_t(t) * D + d] = w0 * S[base] + w1 * S[base + D] + w2 * S[base + 2 * D];
}

static __global__ void k_nb_mhc_read_bwd_add(
        const float * __restrict__ d_out, // [T, D]
        const float * __restrict__ w,     // [3]
        float       * __restrict__ dS,    // [T, 3, D] (accumulated in-place!)
        int T, int D, bool overwrite) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const float g = d_out[size_t(t) * D + d];
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const size_t base = size_t(t) * 3 * D + d;
    if (overwrite) {
        dS[base]         = w0 * g;
        dS[base + D]     = w1 * g;
        dS[base + 2 * D] = w2 * g;
    } else {
        dS[base]         += w0 * g;
        dS[base + D]     += w1 * g;
        dS[base + 2 * D] += w2 * g;
    }
}

static __global__ void k_nb_mhc_write_fwd(
        const float * __restrict__ S_in,  // [T, 3, D]
        const float * __restrict__ mix,   // [3, 3] (s_out * 3 + s_in)
        const float * __restrict__ w,     // [3]
        const float * __restrict__ u,     // [T, D]
        float       * __restrict__ S_out, // [T, 3, D]
        int T, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const size_t base = size_t(t) * 3 * D + d;
    const float s0 = S_in[base];
    const float s1 = S_in[base + D];
    const float s2 = S_in[base + 2 * D];
    const float uv = u[size_t(t) * D + d];
#pragma unroll
    for (int so = 0; so < 3; ++so) {
        S_out[base + size_t(so) * D] =
            mix[so * 3 + 0] * s0 + mix[so * 3 + 1] * s1 + mix[so * 3 + 2] * s2 + w[so] * uv;
    }
}

static __global__ void k_nb_mhc_write_bwd(
        const float * __restrict__ dS_out, // [T, 3, D]
        const float * __restrict__ mix,    // [3, 3]
        const float * __restrict__ w,      // [3]
        float       * __restrict__ dS_in,  // [T, 3, D]
        float       * __restrict__ du,     // [T, D]
        int T, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const size_t base = size_t(t) * 3 * D + d;
    const float g0 = dS_out[base];
    const float g1 = dS_out[base + D];
    const float g2 = dS_out[base + 2 * D];
#pragma unroll
    for (int si = 0; si < 3; ++si) {
        dS_in[base + size_t(si) * D] =
            mix[0 * 3 + si] * g0 + mix[1 * 3 + si] * g1 + mix[2 * 3 + si] * g2;
    }
    du[size_t(t) * D + d] = w[0] * g0 + w[1] * g1 + w[2] * g2;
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
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = xr[d];
        s2 += v * v;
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
    float * yr = y + size_t(t) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        yr[d] = xr[d] * r * (w ? w[d] : 1.0f);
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
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float xv = x[i];
    if (xv <= 0.0f) {
        y[i] = 0.0f;
    } else if (limit > 0.0f) {
        const float z = limit * tanhf(xv / limit);
        y[i] = z * z;
    } else {
        y[i] = xv * xv;
    }
}

static __global__ void k_nb_relu2_clamp_bwd(
        const float * __restrict__ x,
        const float * __restrict__ dY,
        float       * __restrict__ dX,
        int64_t N, float limit) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float xv = x[i];
    if (xv <= 0.0f) {
        dX[i] = 0.0f;
    } else if (limit > 0.0f) {
        const float th = tanhf(xv / limit);
        const float z  = limit * th;
        const float dz = 1.0f - th * th;
        dX[i] = dY[i] * (2.0f * z * dz);
    } else {
        dX[i] = dY[i] * (2.0f * xv);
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

static __global__ void k_nb_concat_qkv(
        const float * __restrict__ q, // [T, 3072]
        const float * __restrict__ k, // [T, 9216]
        const float * __restrict__ v, // [T, 4608]
        float       * __restrict__ qkv, // [T, 16896]
        int T, int Dq, int Dk, int Dv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int C = Dq + Dk + Dv;
    if (t >= T || c >= C) return;
    float val;
    if (c < Dq)           val = q[size_t(t) * Dq + c];
    else if (c < Dq + Dk) val = k[size_t(t) * Dk + (c - Dq)];
    else                  val = v[size_t(t) * Dv + (c - Dq - Dk)];
    qkv[size_t(t) * C + c] = val;
}

static __global__ void k_nb_split_dqkv(
        const float * __restrict__ dqkv, // [T, 16896]
        float       * __restrict__ dq,
        float       * __restrict__ dk,
        float       * __restrict__ dv,
        int T, int Dq, int Dk, int Dv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int C = Dq + Dk + Dv;
    if (t >= T || c >= C) return;
    const float val = dqkv[size_t(t) * C + c];
    if (c < Dq)           dq[size_t(t) * Dq + c] = val;
    else if (c < Dq + Dk) dk[size_t(t) * Dk + (c - Dq)] = val;
    else                  dv[size_t(t) * Dv + (c - Dq - Dk)] = val;
}

// Causal depthwise conv1d (k_conv=4) + SiLU forward with cross-leg conv_state [3, C]
// conv_w layout in GGUF: [4, C] -> conv_w[c * 4 + j], j=0..3 (j=3 is current token t)
static __global__ void k_nb_conv1d_silu_fwd(
        const float * __restrict__ qkv,       // [T, C]
        const float * __restrict__ conv_in,   // [3, C]
        const float * __restrict__ conv_w,    // [C, 4]
        float       * __restrict__ conv_pre,  // [T, C] pre-SiLU
        float       * __restrict__ mixed,     // [T, C] post-SiLU
        float       * __restrict__ conv_out,  // [3, C] updated state for next leg
        int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    float h0 = conv_in[size_t(0) * C + c];
    float h1 = conv_in[size_t(1) * C + c];
    float h2 = conv_in[size_t(2) * C + c];

    for (int t = 0; t < T; ++t) {
        const float x = qkv[size_t(t) * C + c];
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

// Exact backward of causal conv1d + SiLU with cross-leg d_conv_state carry [3, C]
static __global__ void k_nb_conv1d_silu_bwd(
        const float * __restrict__ conv_pre,      // [T, C]
        const float * __restrict__ d_mixed,       // [T, C]
        const float * __restrict__ conv_w,        // [C, 4]
        const float *              d_conv_next,   // [3, C] from next leg (may alias d_conv_prev!)
        float       * __restrict__ d_qkv,         // [T, C]
        float       *              d_conv_prev,   // [3, C] to previous leg
        int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    // Shift register of downstream gradients w.r.t. the 3 history slots [h0, h1, h2]
    float dh0 = d_conv_next[size_t(0) * C + c];
    float dh1 = d_conv_next[size_t(1) * C + c];
    float dh2 = d_conv_next[size_t(2) * C + c];

    for (int t = T - 1; t >= 0; --t) {
        const float y   = conv_pre[size_t(t) * C + c];
        const float sig = 1.0f / (1.0f + expf(-y));
        const float dy  = d_mixed[size_t(t) * C + c] * (sig * (1.0f + y * (1.0f - sig)));
        // Forward step was: y = w0*h0 + w1*h1 + w2*h2 + w3*x; next (h0',h1',h2') = (h1, h2, x)
        d_qkv[size_t(t) * C + c] = dh2 + w3 * dy;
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
//   Saves H_seg[seg, H, 64, 128] every SEG=16 tokens (optional if H_seg != nullptr).
static constexpr int NB_GDP_SEG = 16;

__launch_bounds__(512)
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
    const int h = blockIdx.x;
    if (h >= H) return;

    const int lane = threadIdx.x;       // 0..31
    const int col_in_w = lane >> 3;     // 0..3
    const int lic = lane & 7;           // 0..7
    const int col = threadIdx.y * 4 + col_in_w; // 0..63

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

// Exact Reverse-Mode Backward of GDP r=3 Householder Recurrence (1 block = 512 threads per head h=0..23):
//   Uses segment checkpoints H_seg[n_seg, H, 64, 128] + scratch S_dec_buf[H, 48, 64, 128] & delta_buf[H, 48, 64].
//   Propagates dH_next -> dH_prev across legs and outputs exact d_q, d_k, d_v, d_g_log, d_beta_sig!
__launch_bounds__(512)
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
        float       * __restrict__ S_dec_buf,  // [H, 48, 64, 128] scratch
        float       * __restrict__ delta_buf,  // [H, 48, 64]      scratch
        float       * __restrict__ err_buf,    // [H, 48, 64]      scratch
        float       * __restrict__ d_q,        // [T, H, 128]
        float       * __restrict__ d_k,        // [T, 3, H, 128]
        float       * __restrict__ d_v,        // [T, 3, H, 64]
        float       * __restrict__ d_g_log,    // [T, H]
        float       * __restrict__ d_beta_sig, // [T, 3, H]
        int T, int H) {
    const int h = blockIdx.x;
    if (h >= H) return;

    const int lane     = threadIdx.x; // 0..31
    const int col_in_w = lane >> 3;   // 0..3
    const int lic      = lane & 7;    // 0..7
    const int col      = threadIdx.y * 4 + col_in_w; // 0..63
    const int tid      = threadIdx.y * 32 + lane;    // 0..511

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const size_t h_stride = size_t(64) * 128;

    // Shared memory for reducing across the 64 columns into [128] (for dq, dk) and scalar (for dbeta, dg)
    __shared__ float sm_vec[128];
    __shared__ float sm_scalar[2]; // [0]=dbeta, [1]=dg_log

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

        // 1) Replay segment forward from H_seg[seg], saving S_dec, delta, err for each sub-step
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

                float * sdec_dst = S_dec_buf + ((size_t(h) * 48 + step_loc) * 64 + col) * 128;
                float kv = 0.0f;
                float kr[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float sd = g_val * s[r];
                    sdec_dst[r * 8 + lic] = sd;
                    kr[r] = kt[r * 8 + lic];
                    kv = fmaf(sd, kr[r], kv);
                }
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4, 8);
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 2, 8);
                kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1, 8);

                const float err   = vc - kv;
                const float delta = err * b_val;
                if (lic == 0) {
                    delta_buf[(size_t(h) * 48 + step_loc) * 64 + col] = delta;
                    err_buf  [(size_t(h) * 48 + step_loc) * 64 + col] = err;
                }
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s[r] = fmaf(kr[r], delta, g_val * s[r]);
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
                const float * sdec_src = S_dec_buf + ((size_t(h) * 48 + step_loc) * 64 + col) * 128;
                const float delta = delta_buf[(size_t(h) * 48 + step_loc) * 64 + col];
                const float err   = err_buf  [(size_t(h) * 48 + step_loc) * 64 + col];

                float sdec[16], kr[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    sdec[r] = sdec_src[r * 8 + lic];
                    kr[r]   = kt[r * 8 + lic];
                }

                // Step A (p==2 only): output o = scale * S_new^T @ q
                if (p == 2) {
                    const float * qt = q + (size_t(t) * H + h) * 128;
                    const float doc  = d_o_rec[(size_t(t) * H + h) * 64 + col] * scale;
                    if (tid < 128) sm_vec[tid] = 0.0f;
                    __syncthreads();
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const float snew = fmaf(kr[r], delta, sdec[r]);
                        atomicAdd(&sm_vec[r * 8 + lic], snew * doc);
                        dH[r] = fmaf(qt[r * 8 + lic], doc, dH[r]);
                    }
                    __syncthreads();
                    if (tid < 128) {
                        d_q[(size_t(t) * H + h) * 128 + tid] = sm_vec[tid];
                    }
                    __syncthreads();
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

                if (tid < 128) sm_vec[tid] = 0.0f;
                if (tid < 2)   sm_scalar[tid] = 0.0f;
                __syncthreads();

                if (lic == 0) {
                    atomicAdd(&sm_scalar[0], d_delta * err);
                }

                // Step D: dk = dH @ delta + S_dec @ d_kv ; dS_dec_tot = dH + k * d_kv^T
                float dg_part = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float dk_contrib = fmaf(dH[r], delta, sdec[r] * d_kv);
                    atomicAdd(&sm_vec[r * 8 + lic], dk_contrib);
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
                    if (lic == 0) atomicAdd(&sm_scalar[1], dg_part);
                }
                __syncthreads();

                if (tid < 128) {
                    d_k[((size_t(t) * 3 + p) * H + h) * 128 + tid] = sm_vec[tid];
                }
                if (tid == 0) {
                    d_beta_sig[(size_t(t) * 3 + p) * H + h] = sm_scalar[0];
                    if (p == 0) {
                        d_g_log[size_t(t) * H + h] = sm_scalar[1];
                    }
                }
                __syncthreads();
            }
        }
    }

    if (dH_prev) {
        float * dhp = dH_prev + size_t(h) * h_stride + size_t(col) * 128;
#pragma unroll
        for (int r = 0; r < 16; ++r) dhp[r * 8 + lic] = dH[r];
    }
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

// Lightning Indexer scores + top-K selection (only needed when N_kv > top_k=2048)
static __global__ void k_nb_indexer_scores(
        const float * __restrict__ q_idx, // [T, 4, 128]
        const float * __restrict__ k_idx, // [N_kv, 128]
        const float * __restrict__ w_idx, // [T, 4] (already scaled by 1/sqrt(512))
        float       * __restrict__ scores,// [T, N_kv]
        int T, int N_kv, int pos0) {
    const int j = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (j >= N_kv || t >= T) return;
    const int qpos = pos0 + t;
    if (j > qpos) {
        if (lane == 0) scores[size_t(t) * N_kv + j] = -INFINITY;
        return;
    }
    const float * kj = k_idx + size_t(j) * 128;
    float total = 0.0f;
    for (int ih = 0; ih < 4; ++ih) {
        const float * qh = q_idx + (size_t(t) * 4 + ih) * 128;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qh[lane + i * 32], kj[lane + i * 32], dot);
        dot = nb_warp_sum(dot);
        if (lane == 0) {
            total = fmaf(w_idx[size_t(t) * 4 + ih], fmaxf(dot, 0.0f), total);
        }
    }
    if (lane == 0) scores[size_t(t) * N_kv + j] = total;
}

// Exact MQA Forward (H=16, H_kv=1, Hd=256, NoPE):
// Supports both dense causal (topk_idx == nullptr, active keys j=0..pos0+t)
// and sparse causal (topk_idx != nullptr, [T, top_k] int32).
static __global__ void k_nb_mqa_fwd(
        const float   * __restrict__ Q,        // [T, H, 256]
        const float   * __restrict__ K_all,    // [N_kv, 256]
        const float   * __restrict__ V_all,    // [N_kv, 256]
        const int32_t * __restrict__ topk_idx, // nullable [T, K_sp]
        float         * __restrict__ O,        // [T, H, 256]
        float         * __restrict__ LSE,      // [T, H]
        int T, int H, int pos0, int K_sp, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 0..31, owns 8 dims: d = lane + i*32 (i=0..7)
    if (t >= T || h >= H) return;

    const int qpos = pos0 + t;
    const int n_act = topk_idx ? K_sp : (qpos + 1);
    const float * qh = Q + (size_t(t) * H + h) * 256;
    float qv[8], ov[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = qh[lane + i * 32];
        ov[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int a = 0; a < n_act; ++a) {
        const int j = topk_idx ? topk_idx[size_t(t) * K_sp + a] : a;
        if (j < 0 || j > qpos) continue;

        const float * kj = K_all + size_t(j) * 256;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], kj[lane + i * 32], dot);
        dot = nb_warp_sum(dot) * scale;

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        const float * vj = V_all + size_t(j) * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = ov[i] * exp_old + exp_cur * vj[lane + i * 32];
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float * oh = O + (size_t(t) * H + h) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) oh[lane + i * 32] = ov[i] * inv_l;
    if (lane == 0) {
        LSE[size_t(t) * H + h] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;
    }
}

// Exact MQA Backward (H=16, H_kv=1, Hd=256, NoPE):
// Writes dQ[T, H, 256] and atomicAdds into dK_all[N_kv, 256] & dV_all[N_kv, 256]!
static __global__ void k_nb_mqa_bwd(
        const float   * __restrict__ Q,        // [T, H, 256]
        const float   * __restrict__ K_all,    // [N_kv, 256]
        const float   * __restrict__ V_all,    // [N_kv, 256]
        const float   * __restrict__ O,        // [T, H, 256]
        const float   * __restrict__ LSE,      // [T, H]
        const float   * __restrict__ dO,       // [T, H, 256]
        const int32_t * __restrict__ topk_idx, // nullable [T, K_sp]
        float         * __restrict__ dQ,       // [T, H, 256]
        float         * __restrict__ dK_all,   // [N_kv, 256]
        float         * __restrict__ dV_all,   // [N_kv, 256]
        int T, int H, int pos0, int K_sp, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T || h >= H) return;

    const int qpos = pos0 + t;
    const int n_act = topk_idx ? K_sp : (qpos + 1);
    const size_t qoff = (size_t(t) * H + h) * 256;
    const float lse = LSE[size_t(t) * H + h];

    float qv[8], dov[8], dqv[8];
    float D_i = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i]  = Q[qoff + lane + i * 32];
        dov[i] = dO[qoff + lane + i * 32];
        dqv[i] = 0.0f;
        D_i = fmaf(dov[i], O[qoff + lane + i * 32], D_i);
    }
    D_i = nb_warp_sum(D_i);

    for (int a = 0; a < n_act; ++a) {
        const int j = topk_idx ? topk_idx[size_t(t) * K_sp + a] : a;
        if (j < 0 || j > qpos) continue;

        const float * kj = K_all + size_t(j) * 256;
        const float * vj = V_all + size_t(j) * 256;
        float qk = 0.0f, dp = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qk = fmaf(qv[i],  kj[lane + i * 32], qk);
            dp = fmaf(dov[i], vj[lane + i * 32], dp);
        }
        qk = nb_warp_sum(qk) * scale;
        dp = nb_warp_sum(dp);

        const float p_ij  = expf(qk - lse);
        const float ds_ij = p_ij * (dp - D_i) * scale;

        float * dkj = dK_all + size_t(j) * 256;
        float * dvj = dV_all + size_t(j) * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            dqv[i] = fmaf(ds_ij, kj[d], dqv[i]);
            atomicAdd(&dkj[d], ds_ij * qv[i]);
            atomicAdd(&dvj[d], p_ij  * dov[i]);
        }
    }

    float * dqh = dQ + qoff;
#pragma unroll
    for (int i = 0; i < 8; ++i) dqh[lane + i * 32] = dqv[i];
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

static __global__ void k_nb_f16_to_f32(const half * src, float * dst, int64_t N) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __half2float(src[i]);
}

static __global__ void k_nb_add_dir_f16(const half * base, const float * dir, half * dst, float eps, int64_t N) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2half_rn(__half2float(base[i]) + eps * dir[i]);
}

struct nb_buf {
    void * ptr = nullptr;
    size_t cap = 0;
    ~nb_buf() { if (ptr) cudaFree(ptr); }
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
    float    loss_scale      = 1.0f; // FP32 LM-head + FP32 grads -> loss_scale=1.0 works cleanly without FP16 overflow!

    float   * d_norm_sq   = nullptr;
    int32_t * d_found_inf = nullptr;

    // Reusable scratch buffers
    nb_buf b_ids, b_tgt, b_mask, b_dlp, b_lp;
    nb_buf b_S_in_layers;   // [n_layer, T_leg, 3, D]
    nb_buf b_S_cur, b_S_nxt, b_dS_cur, b_dS_nxt;
    nb_buf b_h_in, b_x_att, b_h_moe_in, b_x_routed, b_h_ffn_in, b_x_ffn;
    nb_buf b_d_h, b_d_x_att, b_d_x_routed, b_d_x_ffn, b_att_out, b_d_att_out, b_ffn_out, b_d_ffn_out;
    // GDP scratch
    nb_buf b_q, b_k, b_v, b_qkv, b_conv_pre, b_mixed, b_qn, b_kn, b_vp, b_graw, b_braw, b_glog, b_bsig;
    nb_buf b_orec, b_wg, b_unorm, b_Hseg, b_Sdec, b_delta, b_err;
    nb_buf b_dq, b_dk, b_dv, b_dqkv, b_dmixed, b_dqn, b_dkn, b_dvp, b_dgraw, b_dbraw, b_dglog, b_dbsig, b_dorec, b_dwg, b_dunorm;
    // Cross-leg GDP carries: [n_gdp_layers, ...]
    nb_buf b_H_legs;    // [n_legs+1, 32, 24, 64, 128]
    nb_buf b_conv_legs; // [n_legs+1, 32, 3, 16896]
    nb_buf b_dH_carry;  // [32, 24, 64, 128]
    nb_buf b_dconv_carry; // [32, 3, 16896]
    // Cross-leg MQA carries: [8, N_total, 256]
    nb_buf b_K_all, b_V_all, b_dK_all, b_dV_all, b_mqa_O, b_mqa_LSE;
    nb_buf b_idx_k_all, b_idx_q, b_idx_w, b_idx_ln, b_idx_scores, b_idx_topk;
    // MoE / Dense FFN scratch
    nb_buf b_ffn_u, b_ffn_a, b_ffn_du, b_ffn_da;
    nb_buf b_sh_u, b_sh_a, b_sh_out, b_sh_du, b_sh_da;
    nb_buf b_r_logits, b_r_ids, b_r_w, b_r_wraw, b_r_wsum, b_r_dw, b_fixed_r_ids;
    nb_buf b_lat, b_uexp, b_aexp, b_oexp, b_latout, b_latnorm, b_rout;
    nb_buf b_dlat, b_duexp, b_daexp, b_doexp, b_dlatout, b_dlatnorm;
    // LoRA temporary buffers
    nb_buf b_lora_tmp, b_lora_dtmp, b_moe_lora_tmp, b_moe_lora_dtmp, b_moe_lora_y;
    // LM-head chunk buffers
    nb_buf b_lm_logits, b_lm_dlogits;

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

    bool sync_params(const nemochonk_baton_model_desc & m, bool reset_opt, cudaStream_t stream) {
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

        if (!same) {
            free_params();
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
                if (cudaMalloc(&s.f32_master, size_t(numel) * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&s.grad,       size_t(numel) * sizeof(float)) != cudaSuccess ||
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
                cudaMemsetAsync(s.grad,       0, size_t(numel) * sizeof(float), stream);
                cudaMemsetAsync(s.exp_avg,    0, size_t(numel) * sizeof(float), stream);
                cudaMemsetAsync(s.exp_avg_sq, 0, size_t(numel) * sizeof(float), stream);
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
            cached_lora_ver = m.lora_version;
            opt_step = 0;
        } else if (reset_opt || m.lora_version != cached_lora_ver) {
            for (auto & s : params) {
                const int blk = 256;
                const int grd = int((s.numel + blk - 1) / blk);
                k_nb_f16_to_f32<<<grd, blk, 0, stream>>>(s.f16_ptr, s.f32_master, s.numel);
                if (reset_opt) {
                    cudaMemsetAsync(s.exp_avg,    0, size_t(s.numel) * sizeof(float), stream);
                    cudaMemsetAsync(s.exp_avg_sq, 0, size_t(s.numel) * sizeof(float), stream);
                }
            }
            if (reset_opt) opt_step = 0;
            cached_lora_ver = m.lora_version;
        }
        return true;
    }

    void zero_grads(cudaStream_t stream) {
        for (auto & s : params) {
            cudaMemsetAsync(s.grad, 0, size_t(s.numel) * sizeof(float), stream);
        }
    }
};

static nemochonk_baton_state & get_nb_state() {
    static nemochonk_baton_state st;
    return st;
}

// ===========================================================================
// 8. Dense & MoE Linear Helpers (Forward + Backward)
// ===========================================================================

static void nb_dense_fwd(
        const nemochonk_baton_layer_desc & L, int proj,
        const float * X, float * Y, float * lora_tmp,
        int T, cudaStream_t stream) {
    const int M = L.w_M[proj];
    const int K = L.w_K[proj];
    nemochonk_rl_exact_bf16_mm(L.w_bf16[proj], X, Y, M, T, K, K, K, M, 1.0f, 0.0f, stream);
    if (L.lora_a[proj] && L.lora_b[proj] && L.lora_r[proj] > 0 && L.lora_scale[proj] != 0.0f) {
        const int r = L.lora_r[proj];
        volta_rl_exact_f16_mm(reinterpret_cast<const half *>(L.lora_a[proj]), X, false, lora_tmp, r, T, K, 1.0f, 0.0f, stream);
        volta_rl_exact_f16_mm(reinterpret_cast<const half *>(L.lora_b[proj]), lora_tmp, false, Y, M, T, r, L.lora_scale[proj], 1.0f, stream);
    }
}

static void nb_dense_bwd(
        nemochonk_baton_state & st,
        const nemochonk_baton_layer_desc & L, int il, int proj,
        const float * X, const float * dY, float * dX, float beta_dx,
        float * lora_tmp, float * lora_dtmp,
        int T, cudaStream_t stream) {
    const int M = L.w_M[proj];
    const int K = L.w_K[proj];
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
        const void * w_mxfp4, size_t nb1, size_t nb2,
        const void * lora_a, const void * lora_b, int r_exp, float sc,
        const float * X, const int32_t * ids, float * Y,
        float * lora_tmp, float * lora_y,
        int K, int M, int n_exp, int n_in_slots, int n_used, int T,
        cudaStream_t stream) {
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
};

static bool nb_run_episode(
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
        char * err_buf, size_t err_cap) {
    const int N = ep.seq_len - 1;
    if (N <= 0) return true;
    if (leg_len <= 0) leg_len = 256;
    if (leg_len > N)  leg_len = N;

    const int n_legs = (N + leg_len - 1) / leg_len;
    const int D = m.D;
    const int H_gdp = m.ssm_h;   // 24
    const int C_gdp = H_gdp * (m.ssm_d + m.ssm_r * (m.ssm_d + m.ssm_v)); // 16896
    const int H_mqa = m.H_mqa;   // 16
    const int Hd    = m.Hd_mqa;  // 256
    const int K_sp  = m.idx_top_k; // 2048

    // Map layer index -> gdp index (0..31) or mqa index (0..7)
    int gdp_idx[64], mqa_idx[64];
    int n_gdp = 0, n_mqa = 0;
    for (int il = 0; il < m.n_layer; ++il) {
        if (m.layers[il].is_recr) { gdp_idx[il] = n_gdp++; mqa_idx[il] = -1; }
        else                      { gdp_idx[il] = -1; mqa_idx[il] = n_mqa++; }
    }

    // Check which legs have any active masked token
    std::vector<bool> leg_has_active(n_legs, false);
    int last_active_leg = -1;
    for (int lg = 0; lg < n_legs; ++lg) {
        const int p0 = lg * leg_len;
        const int p1 = std::min(p0 + leg_len, N);
        for (int t = p0; t < p1; ++t) {
            if (ep.train_mask[t]) {
                leg_has_active[lg] = true;
                last_active_leg = lg;
                break;
            }
        }
    }
    if (do_backward && last_active_leg < 0) return true;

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
    const int Tmax = leg_len;
    const int max_r_dense = 64;
    const int max_r_exp   = 32;
    const int LM_CHUNK    = 16;

    auto * d_ids  = st.b_ids.ensure<int32_t>(N);
    auto * d_tgt  = st.b_tgt.ensure<int32_t>(N);
    auto * d_mask = st.b_mask.ensure<uint8_t>(N);
    auto * d_dlp  = st.b_dlp.ensure<float>(Tmax);
    auto * d_lp   = st.b_lp.ensure<float>(Tmax);

    auto * S_in_layers = st.b_S_in_layers.ensure<float>(size_t(m.n_layer) * Tmax * 3 * D);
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

    const int n_seg_max = (Tmax + NB_GDP_SEG - 1) / NB_GDP_SEG;
    auto * q_buf    = st.b_q.ensure<float>(size_t(Tmax) * std::max(3072, H_mqa * Hd));
    auto * k_buf    = st.b_k.ensure<float>(size_t(Tmax) * 9216);
    auto * v_buf    = st.b_v.ensure<float>(size_t(Tmax) * 4608);
    auto * qkv_buf  = st.b_qkv.ensure<float>(size_t(Tmax) * C_gdp);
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
    auto * Sdec_buf = st.b_Sdec.ensure<float>(size_t(H_gdp) * 48 * 64 * 128);
    auto * delt_buf = st.b_delta.ensure<float>(size_t(H_gdp) * 48 * 64);
    auto * err_buf_d= st.b_err.ensure<float>(size_t(H_gdp) * 48 * 64);

    auto * dq_buf   = st.b_dq.ensure<float>(size_t(Tmax) * std::max(3072, H_mqa * Hd));
    auto * dk_buf   = st.b_dk.ensure<float>(size_t(Tmax) * 9216);
    auto * dv_buf   = st.b_dv.ensure<float>(size_t(Tmax) * 4608);
    auto * dqkv_buf = st.b_dqkv.ensure<float>(size_t(Tmax) * C_gdp);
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
    auto * H_legs      = st.b_H_legs.ensure<float>(size_t(n_legs + 1) * n_gdp * H_one_sz);
    auto * conv_legs   = st.b_conv_legs.ensure<float>(size_t(n_legs + 1) * n_gdp * conv_one_sz);
    auto * dH_carry    = st.b_dH_carry.ensure<float>(size_t(n_gdp) * H_one_sz);
    auto * dconv_carry = st.b_dconv_carry.ensure<float>(size_t(n_gdp) * conv_one_sz);

    auto * K_all   = st.b_K_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * V_all   = st.b_V_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * dK_all  = st.b_dK_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * dV_all  = st.b_dV_all.ensure<float>(size_t(n_mqa) * N * Hd);
    auto * mqa_O   = st.b_mqa_O.ensure<float>(size_t(Tmax) * H_mqa * Hd);
    auto * mqa_LSE = st.b_mqa_LSE.ensure<float>(size_t(Tmax) * H_mqa);

    const bool need_sparse = (N > K_sp);
    float   * idx_k_all  = need_sparse ? st.b_idx_k_all.ensure<float>(size_t(n_mqa) * N * m.idx_head_dim) : nullptr;
    float   * idx_q      = need_sparse ? st.b_idx_q.ensure<float>(size_t(Tmax) * m.idx_n_head * m.idx_head_dim) : nullptr;
    float   * idx_w      = need_sparse ? st.b_idx_w.ensure<float>(size_t(Tmax) * m.idx_n_head) : nullptr;
    float   * idx_ln     = need_sparse ? st.b_idx_ln.ensure<float>(size_t(Tmax) * D) : nullptr;
    float   * idx_scores = need_sparse ? st.b_idx_scores.ensure<float>(size_t(Tmax) * N) : nullptr;
    int32_t * idx_topk   = need_sparse ? st.b_idx_topk.ensure<int32_t>(size_t(Tmax) * K_sp) : nullptr;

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

    auto * lora_tmp     = st.b_lora_tmp.ensure<float>(size_t(Tmax) * max_r_dense);
    auto * lora_dtmp    = st.b_lora_dtmp.ensure<float>(size_t(Tmax) * max_r_dense);
    auto * moe_lora_tmp = st.b_moe_lora_tmp.ensure<float>(size_t(Tmax) * m.n_expert_used * max_r_exp);
    auto * moe_lora_dt  = st.b_moe_lora_dtmp.ensure<float>(size_t(Tmax) * m.n_expert_used * max_r_exp);
    auto * moe_lora_y   = st.b_moe_lora_y.ensure<float>(size_t(Tmax) * m.n_expert_used * m.moe_ff);

    auto * lm_logits  = st.b_lm_logits.ensure<float>(size_t(LM_CHUNK) * m.V);
    auto * lm_dlogits = st.b_lm_dlogits.ensure<float>(size_t(LM_CHUNK) * m.V);

    if (!S_in_layers || !H_legs || !conv_legs || !uexp_b || !lm_dlogits) {
        snprintf(err_buf, err_cap, "OOM allocating NemoChonk Baton scratch buffers");
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_ids,  ep.ids,        size_t(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_tgt,  ep.ids + 1,    size_t(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, ep.train_mask, size_t(N) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));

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

    // Helper: compute sparse top-K indices on host-assisted or device for N > 2048
    auto compute_sparse_topk = [&](const nemochonk_baton_layer_desc & L, int mi, const float * x_a, int p0, int T) -> const int32_t * {
        if (!need_sparse) return nullptr;
        const int N_kv_cur = p0 + T;
        if (N_kv_cur <= K_sp) return nullptr;
        const int ih = m.idx_n_head, id = m.idx_head_dim;
        k_nb_layernorm_fwd<<<T, 256, 0, stream>>>(x_a, L.idx_q_norm, L.idx_q_norm_b, idx_ln, T, D, m.ln_eps);
        nemochonk_rl_exact_bf16_mm(L.idx_wq_b, idx_ln, idx_q, ih * id, T, D, D, D, ih * id, 1.0f, 0.0f, stream);
        nemochonk_rl_exact_bf16_mm(L.idx_proj, x_a, idx_w, ih, T, D, D, D, ih, 1.0f / std::sqrt(float(ih * id)), 0.0f, stream);
        const float * k_all_mi = idx_k_all + size_t(mi) * N * id;
        k_nb_indexer_scores<<<dim3(N_kv_cur, T), 32, 0, stream>>>(idx_q, k_all_mi, idx_w, idx_scores, T, N_kv_cur, p0);
        // Select exact top-K indices per token on host (only triggered when seq_len > 2048!)
        std::vector<float> h_sc(size_t(T) * N_kv_cur);
        std::vector<int32_t> h_tk(size_t(T) * K_sp);
        CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), idx_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> ord(N_kv_cur);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N_kv_cur; ++j) ord[j] = j;
            const float * sr = h_sc.data() + size_t(t) * N_kv_cur;
            std::nth_element(ord.begin(), ord.begin() + K_sp, ord.end(), [&](int a, int b) {
                return (sr[a] != sr[b]) ? (sr[a] > sr[b]) : (a < b);
            });
            std::copy(ord.begin(), ord.begin() + K_sp, h_tk.begin() + size_t(t) * K_sp);
        }
        CUDA_CHECK(cudaMemcpyAsync(idx_topk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        return idx_topk;
    };

    // Helper: run 1 layer forward (S_cur -> S_nxt), optionally writing H/conv next-leg state and K_all/V_all
    auto layer_fwd = [&](int il, int lg, int p0, int T, bool save_next_leg_state, bool save_H_seg, bool write_kv_cache) {
        const auto & L = m.layers[il];
        // 1) mHC attention read + attn_norm
        k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_attn_read, h_in, T, D);
        k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, L.attn_norm, x_att, T, D, m.rms_eps);

        // 2) Shortcut MoE read (BEFORE attention modifies S!)
        if (L.ffn_kind == 2) {
            k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_moe_read, h_moe_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_moe_in, L.ffn_pre_exp_norm, x_routed, T, D, m.rms_eps);
        }

        // 3) Mixer: GDP or DSA Sparse-MQA
        if (L.is_recr) {
            const int gi = gdp_idx[il];
            nb_dense_fwd(L, NB_PROJ_Q, x_att, q_buf, lora_tmp, T, stream);
            nb_dense_fwd(L, NB_PROJ_K, x_att, k_buf, lora_tmp, T, stream);
            nb_dense_fwd(L, NB_PROJ_V, x_att, v_buf, lora_tmp, T, stream);
            k_nb_concat_qkv<<<dim3((C_gdp + 255) / 256, T), 256, 0, stream>>>(q_buf, k_buf, v_buf, qkv_buf, T, 3072, 9216, 4608);

            const float * c_in  = conv_legs + (size_t(lg) * n_gdp + gi) * conv_one_sz;
            float       * c_out = save_next_leg_state ? (conv_legs + (size_t(lg + 1) * n_gdp + gi) * conv_one_sz) : nullptr;
            k_nb_conv1d_silu_fwd<<<(C_gdp + 255) / 256, 256, 0, stream>>>(qkv_buf, c_in, L.ssm_conv1d, cpre_buf, mix_buf, c_out, T, C_gdp);

            nb_dense_fwd(L, NB_PROJ_SSM_ALPHA, x_att, graw_buf, lora_tmp, T, stream);
            nb_dense_fwd(L, NB_PROJ_SSM_BETA,  x_att, braw_buf, lora_tmp, T, stream);
            k_nb_gdp_prep_qk_gb_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                mix_buf, graw_buf, braw_buf, L.ssm_a, L.ssm_dt_b,
                qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, T, H_gdp, m.ssm_decay_min);

            const float * h_in_ptr  = H_legs + (size_t(lg) * n_gdp + gi) * H_one_sz;
            float       * h_out_ptr = save_next_leg_state ? (H_legs + (size_t(lg + 1) * n_gdp + gi) * H_one_sz) : nullptr;
            k_nb_gdp_recurrence_fwd<<<H_gdp, dim3(32, 16), 0, stream>>>(
                qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf,
                h_in_ptr, h_out_ptr, save_H_seg ? Hseg_buf : nullptr, orec_buf, T, H_gdp);

            nb_dense_fwd(L, NB_PROJ_GATE, x_att, wg_buf, lora_tmp, T, stream);
            k_nb_gdp_gate_norm_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(orec_buf, wg_buf, L.ssm_norm, unorm_b, T, H_gdp, m.rms_eps);
            nb_dense_fwd(L, NB_PROJ_O, unorm_b, att_out, lora_tmp, T, stream);
        } else {
            const int mi = mqa_idx[il];
            nb_dense_fwd(L, NB_PROJ_Q, x_att, q_buf, lora_tmp, T, stream);
            float * k_dst = K_all + (size_t(mi) * N + p0) * Hd;
            float * v_dst = V_all + (size_t(mi) * N + p0) * Hd;
            if (write_kv_cache) {
                nb_dense_fwd(L, NB_PROJ_K, x_att, k_dst, lora_tmp, T, stream);
                nb_dense_fwd(L, NB_PROJ_V, x_att, v_dst, lora_tmp, T, stream);
                if (need_sparse) {
                    const int id = m.idx_head_dim;
                    float * ik_dst = idx_k_all + (size_t(mi) * N + p0) * id;
                    nemochonk_rl_exact_bf16_mm(L.idx_wk, x_att, k_buf, id, T, D, D, D, id, 1.0f, 0.0f, stream);
                    k_nb_layernorm_fwd<<<T, 256, 0, stream>>>(k_buf, L.idx_k_norm, L.idx_k_norm_b, ik_dst, T, id, m.ln_eps);
                }
            }
            const int32_t * tk = compute_sparse_topk(L, mi, x_att, p0, T);
            k_nb_mqa_fwd<<<dim3(H_mqa, T), 32, 0, stream>>>(
                q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                tk, mqa_O, mqa_LSE, T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
            nb_dense_fwd(L, NB_PROJ_O, mqa_O, att_out, lora_tmp, T, stream);
        }

        // 4) mHC Attention Write -> S_nxt
        k_nb_mhc_write_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
            S_cur, L.hc_attn_mix, L.hc_attn_write, att_out, S_nxt, T, D);

        // 5) FFN (skip if ffn_kind == 0)
        if (L.ffn_kind == 1) {
            k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
            nb_dense_fwd(L, NB_PROJ_FFN_UP, x_ffn, ffn_u, lora_tmp, T, stream);
            k_nb_relu2_clamp_fwd<<<int((size_t(T) * m.dense_ff + 255) / 256), 256, 0, stream>>>(ffn_u, ffn_a, int64_t(T) * m.dense_ff, m.relu_clamp);
            nb_dense_fwd(L, NB_PROJ_FFN_DOWN, ffn_a, ffn_out, lora_tmp, T, stream);
            k_nb_mhc_write_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
                S_nxt, L.hc_ffn_mix, L.hc_ffn_write, ffn_out, S_cur, T, D);
        } else if (L.ffn_kind == 2) {
            k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
            // Shared expert
            nb_dense_fwd(L, NB_PROJ_SHEXP_UP, x_ffn, sh_u, lora_tmp, T, stream);
            k_nb_relu2_clamp_fwd<<<int((size_t(T) * m.moe_ff + 255) / 256), 256, 0, stream>>>(sh_u, sh_a, int64_t(T) * m.moe_ff, m.relu_clamp);
            nb_dense_fwd(L, NB_PROJ_SHEXP_DOWN, sh_a, sh_out, lora_tmp, T, stream);
            // Router + Latent + Routed MXFP4 experts
            nemochonk_rl_exact_f32_mm(L.ffn_gate_inp, x_routed, r_logits, m.n_expert, T, D, D, D, m.n_expert, 1.0f, 0.0f, stream);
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
            nb_dense_fwd(L, NB_PROJ_LAT_DOWN, x_routed, lat_b, lora_tmp, T, stream);
            nb_moe_exp_fwd(L.ffn_up_exps, L.ffn_up_exps_nb1, L.ffn_up_exps_nb2,
                L.exp_up_lora_a, L.exp_up_lora_b, L.exp_up_lora_r, L.exp_up_lora_scale,
                lat_b, r_ids, uexp_b, moe_lora_tmp, moe_lora_y,
                m.moe_latent, m.moe_ff, m.n_expert, 1, m.n_expert_used, T, stream);
            k_nb_relu2_clamp_fwd<<<int((size_t(T) * m.n_expert_used * m.moe_ff + 255) / 256), 256, 0, stream>>>(
                uexp_b, aexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
            nb_moe_exp_fwd(L.ffn_down_exps, L.ffn_down_exps_nb1, L.ffn_down_exps_nb2,
                L.exp_down_lora_a, L.exp_down_lora_b, L.exp_down_lora_r, L.exp_down_lora_scale,
                aexp_b, r_ids, oexp_b, moe_lora_tmp, moe_lora_y,
                m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, m.n_expert_used, T, stream);
            k_nb_moe_reduce_fwd<<<dim3((m.moe_latent + 255) / 256, T), 256, 0, stream>>>(oexp_b, r_w, latout_b, T, m.n_expert_used, m.moe_latent);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(latout_b, L.ffn_routed_norm, latnorm_b, T, m.moe_latent, m.rms_eps);
            nb_dense_fwd(L, NB_PROJ_LAT_UP, latnorm_b, rout_b, lora_tmp, T, stream);
            // ffn_out = shared + routed
            CUDA_CHECK(cudaMemcpyAsync(ffn_out, sh_out, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            k_nb_add_inplace<<<int((size_t(T) * D + 255) / 256), 256, 0, stream>>>(ffn_out, rout_b, 1.0f, int64_t(T) * D);
            k_nb_mhc_write_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
                S_nxt, L.hc_ffn_mix, L.hc_ffn_write, ffn_out, S_cur, T, D);
        } else {
            // No-FFN layer: copy S_nxt -> S_cur
            CUDA_CHECK(cudaMemcpyAsync(S_cur, S_nxt, size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    };

    // =======================================================================
    // PASS 1: Forward Sweep over all legs 0 .. n_legs-1
    // Saves cross-leg GDP states (H_legs, conv_legs) & full MQA KV cache (K_all, V_all)
    // and computes exact logprobs if !do_backward (FD eval mode!).
    // =======================================================================
    if (out_all_lp) out_all_lp->assign(N, 0.0f);

    const int fwd_end_leg = do_backward ? last_active_leg : (n_legs - 1);
    for (int lg = 0; lg <= fwd_end_leg; ++lg) {
        const int p0 = lg * leg_len;
        const int T  = std::min(leg_len, N - p0);
        const bool cache_last_leg = do_backward && (lg == last_active_leg);
        load_leg_embd(p0, T);
        for (int il = 0; il < m.n_layer; ++il) {
            if (cache_last_leg) {
                CUDA_CHECK(cudaMemcpyAsync(
                    S_in_layers + size_t(il) * T * 3 * D, S_cur,
                    size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            layer_fwd(il, lg, p0, T, /*save_next_leg_state=*/true, /*save_H_seg=*/false, /*write_kv_cache=*/true);
        }
        if (!do_backward && leg_has_active[lg]) {
            k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_cur, m.hc_head_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, m.output_norm, x_att, T, D, m.rms_eps);
            std::vector<float> h_lp_chunk(T, 0.0f);
            for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                const int C = std::min(LM_CHUNK, T - c0);
                nemochonk_rl_exact_bf16_mm(m.output_w_bf16, x_att + size_t(c0) * D, lm_logits, m.V, C, D, D, D, m.V, 1.0f, 0.0f, stream);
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

    if (!do_backward) return true;

    // =======================================================================
    // PASS 2: Reverse-Mode Baton Backward over legs last_active_leg .. 0
    // =======================================================================
    CUDA_CHECK(cudaMemsetAsync(dH_carry,    0, size_t(n_gdp) * H_one_sz    * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dconv_carry, 0, size_t(n_gdp) * conv_one_sz * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dK_all,      0, size_t(n_mqa) * N * Hd      * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dV_all,      0, size_t(n_mqa) * N * Hd      * sizeof(float), stream));

    for (int lg = last_active_leg; lg >= 0; --lg) {
        const int p0 = lg * leg_len;
        const int T  = std::min(leg_len, N - p0);
        if (leg_has_active[lg]) stats.legs_grad += 1;
        else                    stats.legs_nograd += 1;

        // 2a) Re-forward this leg saving all 40 layer input checkpoints S_in_layers[il]
        // (Skip on lg == last_active_leg since PASS 1 already cached S_in_layers & final S_cur!)
        if (lg != last_active_leg) {
            load_leg_embd(p0, T);
            for (int il = 0; il < m.n_layer; ++il) {
                CUDA_CHECK(cudaMemcpyAsync(
                    S_in_layers + size_t(il) * T * 3 * D, S_cur,
                    size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                layer_fwd(il, lg, p0, T, /*save_next_leg_state=*/false, /*save_H_seg=*/false, /*write_kv_cache=*/false);
            }
        }

        // 2b) Head readout + chunked 262K TIS/OPD LM-head backward -> dS_cur [T, 3, D]
        if (leg_has_active[lg]) {
            k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_cur, m.hc_head_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, m.output_norm, x_att, T, D, m.rms_eps);

            // Pass 2b.1: compute exact lp for this leg
            for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                const int C = std::min(LM_CHUNK, T - c0);
                nemochonk_rl_exact_bf16_mm(m.output_w_bf16, x_att + size_t(c0) * D, lm_logits, m.V, C, D, D, D, m.V, 1.0f, 0.0f, stream);
                k_nb_lm_head_lse_and_grad<<<C, 256, 0, stream>>>(
                    lm_logits, d_tgt + p0 + c0, d_mask + p0 + c0, nullptr, d_lp + c0, nullptr, C, m.V, false);
            }
            std::vector<float> h_lp_leg(T, 0.0f), h_dlp_leg(T, 0.0f);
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
            k_nb_mhc_read_bwd_add<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(d_h, m.hc_head_read, dS_cur, T, D, /*overwrite=*/true);
        } else {
            CUDA_CHECK(cudaMemsetAsync(dS_cur, 0, size_t(T) * 3 * D * sizeof(float), stream));
        }

        // 2c) Reverse through layers il = n_layer - 1 .. 0
        for (int il = m.n_layer - 1; il >= 0; --il) {
            const auto & L = m.layers[il];
            const float * S_layer_in = S_in_layers + size_t(il) * T * 3 * D;

            // Recompute this layer's activations from S_layer_in (with H_seg saved for GDP!)
            CUDA_CHECK(cudaMemcpyAsync(S_cur, S_layer_in, size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            // Step 1: Attention / Mixer forward
            k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_attn_read, h_in, T, D);
            k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_in, L.attn_norm, x_att, T, D, m.rms_eps);
            if (L.ffn_kind == 2) {
                k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_cur, L.hc_moe_read, h_moe_in, T, D);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_moe_in, L.ffn_pre_exp_norm, x_routed, T, D, m.rms_eps);
            }

            const int32_t * mqa_tk = nullptr;
            if (L.is_recr) {
                const int gi = gdp_idx[il];
                nb_dense_fwd(L, NB_PROJ_Q, x_att, q_buf, lora_tmp, T, stream);
                nb_dense_fwd(L, NB_PROJ_K, x_att, k_buf, lora_tmp, T, stream);
                nb_dense_fwd(L, NB_PROJ_V, x_att, v_buf, lora_tmp, T, stream);
                k_nb_concat_qkv<<<dim3((C_gdp + 255) / 256, T), 256, 0, stream>>>(q_buf, k_buf, v_buf, qkv_buf, T, 3072, 9216, 4608);
                const float * c_in = conv_legs + (size_t(lg) * n_gdp + gi) * conv_one_sz;
                k_nb_conv1d_silu_fwd<<<(C_gdp + 255) / 256, 256, 0, stream>>>(qkv_buf, c_in, L.ssm_conv1d, cpre_buf, mix_buf, nullptr, T, C_gdp);
                nb_dense_fwd(L, NB_PROJ_SSM_ALPHA, x_att, graw_buf, lora_tmp, T, stream);
                nb_dense_fwd(L, NB_PROJ_SSM_BETA,  x_att, braw_buf, lora_tmp, T, stream);
                k_nb_gdp_prep_qk_gb_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                    mix_buf, graw_buf, braw_buf, L.ssm_a, L.ssm_dt_b,
                    qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, T, H_gdp, m.ssm_decay_min);
                const float * h_in_ptr = H_legs + (size_t(lg) * n_gdp + gi) * H_one_sz;
                k_nb_gdp_recurrence_fwd<<<H_gdp, dim3(32, 16), 0, stream>>>(
                    qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, h_in_ptr, nullptr, Hseg_buf, orec_buf, T, H_gdp);
                nb_dense_fwd(L, NB_PROJ_GATE, x_att, wg_buf, lora_tmp, T, stream);
                k_nb_gdp_gate_norm_fwd<<<dim3(H_gdp, T), 32, 0, stream>>>(orec_buf, wg_buf, L.ssm_norm, unorm_b, T, H_gdp, m.rms_eps);
                nb_dense_fwd(L, NB_PROJ_O, unorm_b, att_out, lora_tmp, T, stream);
            } else {
                const int mi = mqa_idx[il];
                nb_dense_fwd(L, NB_PROJ_Q, x_att, q_buf, lora_tmp, T, stream);
                mqa_tk = compute_sparse_topk(L, mi, x_att, p0, T);
                k_nb_mqa_fwd<<<dim3(H_mqa, T), 32, 0, stream>>>(
                    q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                    mqa_tk, mqa_O, mqa_LSE, T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
                nb_dense_fwd(L, NB_PROJ_O, mqa_O, att_out, lora_tmp, T, stream);
            }
            // S_nxt = post-attention 3-stream state!
            k_nb_mhc_write_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
                S_cur, L.hc_attn_mix, L.hc_attn_write, att_out, S_nxt, T, D);

            // ---- Backward through FFN (dS_cur -> dS_nxt, plus d_x_routed for MoE) ----
            if (L.ffn_kind == 1) {
                k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
                nb_dense_fwd(L, NB_PROJ_FFN_UP, x_ffn, ffn_u, lora_tmp, T, stream);
                k_nb_relu2_clamp_fwd<<<int((size_t(T) * m.dense_ff + 255) / 256), 256, 0, stream>>>(ffn_u, ffn_a, int64_t(T) * m.dense_ff, m.relu_clamp);

                k_nb_mhc_write_bwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(dS_cur, L.hc_ffn_mix, L.hc_ffn_write, dS_nxt, d_ffn_out, T, D);
                nb_dense_bwd(st, L, il, NB_PROJ_FFN_DOWN, ffn_a, d_ffn_out, ffn_da, 0.0f, lora_tmp, lora_dtmp, T, stream);
                k_nb_relu2_clamp_bwd<<<int((size_t(T) * m.dense_ff + 255) / 256), 256, 0, stream>>>(ffn_u, ffn_da, ffn_du, int64_t(T) * m.dense_ff, m.relu_clamp);
                nb_dense_bwd(st, L, il, NB_PROJ_FFN_UP, x_ffn, ffn_du, d_x_ffn, 0.0f, lora_tmp, lora_dtmp, T, stream);
                volta_rmsnorm_bwd_f32(h_ffn_in, L.ffn_norm, d_x_ffn, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_ffn_read, dS_nxt, T, D, false);
            } else if (L.ffn_kind == 2) {
                k_nb_mhc_read_fwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S_nxt, L.hc_ffn_read, h_ffn_in, T, D);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(h_ffn_in, L.ffn_norm, x_ffn, T, D, m.rms_eps);
                // Recompute shared + routed intermediates
                nb_dense_fwd(L, NB_PROJ_SHEXP_UP, x_ffn, sh_u, lora_tmp, T, stream);
                k_nb_relu2_clamp_fwd<<<int((size_t(T) * m.moe_ff + 255) / 256), 256, 0, stream>>>(sh_u, sh_a, int64_t(T) * m.moe_ff, m.relu_clamp);

                nemochonk_rl_exact_f32_mm(L.ffn_gate_inp, x_routed, r_logits, m.n_expert, T, D, D, D, m.n_expert, 1.0f, 0.0f, stream);
                const bool use_fixed_bwd = (router_id_mode == 2);
                if (use_fixed_bwd && fixed_r_ids) {
                    CUDA_CHECK(cudaMemcpyAsync(r_ids, fixed_r_ids + (size_t(il) * N + p0) * m.n_expert_used,
                        size_t(T) * m.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                }
                k_nb_moe_router_fwd<<<T, 32, 0, stream>>>(
                    r_logits, L.ffn_exp_probs_b, r_ids, r_w, r_wraw, r_wsum,
                    T, m.n_expert, m.n_expert_used, m.expert_w_scale, m.expert_w_norm, m.router_bias_on_logits, use_fixed_bwd);
                nb_dense_fwd(L, NB_PROJ_LAT_DOWN, x_routed, lat_b, lora_tmp, T, stream);
                nb_moe_exp_fwd(L.ffn_up_exps, L.ffn_up_exps_nb1, L.ffn_up_exps_nb2,
                    L.exp_up_lora_a, L.exp_up_lora_b, L.exp_up_lora_r, L.exp_up_lora_scale,
                    lat_b, r_ids, uexp_b, moe_lora_tmp, moe_lora_y,
                    m.moe_latent, m.moe_ff, m.n_expert, 1, m.n_expert_used, T, stream);
                k_nb_relu2_clamp_fwd<<<int((size_t(T) * m.n_expert_used * m.moe_ff + 255) / 256), 256, 0, stream>>>(
                    uexp_b, aexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);
                nb_moe_exp_fwd(L.ffn_down_exps, L.ffn_down_exps_nb1, L.ffn_down_exps_nb2,
                    L.exp_down_lora_a, L.exp_down_lora_b, L.exp_down_lora_r, L.exp_down_lora_scale,
                    aexp_b, r_ids, oexp_b, moe_lora_tmp, moe_lora_y,
                    m.moe_ff, m.moe_latent, m.n_expert, m.n_expert_used, m.n_expert_used, T, stream);
                k_nb_moe_reduce_fwd<<<dim3((m.moe_latent + 255) / 256, T), 256, 0, stream>>>(oexp_b, r_w, latout_b, T, m.n_expert_used, m.moe_latent);
                k_nb_rmsnorm_fwd<<<T, 256, 0, stream>>>(latout_b, L.ffn_routed_norm, latnorm_b, T, m.moe_latent, m.rms_eps);

                // FFN write bwd -> dS_nxt, d_ffn_out
                k_nb_mhc_write_bwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(dS_cur, L.hc_ffn_mix, L.hc_ffn_write, dS_nxt, d_ffn_out, T, D);

                // Shared expert bwd -> d_x_ffn -> add into dS_nxt
                nb_dense_bwd(st, L, il, NB_PROJ_SHEXP_DOWN, sh_a, d_ffn_out, sh_da, 0.0f, lora_tmp, lora_dtmp, T, stream);
                k_nb_relu2_clamp_bwd<<<int((size_t(T) * m.moe_ff + 255) / 256), 256, 0, stream>>>(sh_u, sh_da, sh_du, int64_t(T) * m.moe_ff, m.relu_clamp);
                nb_dense_bwd(st, L, il, NB_PROJ_SHEXP_UP, x_ffn, sh_du, d_x_ffn, 0.0f, lora_tmp, lora_dtmp, T, stream);
                volta_rmsnorm_bwd_f32(h_ffn_in, L.ffn_norm, d_x_ffn, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_ffn_read, dS_nxt, T, D, false);

                // Routed branch bwd -> d_x_routed (will be added into dS_cur AFTER attn write bwd!)
                nb_dense_bwd(st, L, il, NB_PROJ_LAT_UP, latnorm_b, d_ffn_out, dlatnorm_b, 0.0f, lora_tmp, lora_dtmp, T, stream);
                volta_rmsnorm_bwd_f32(latout_b, L.ffn_routed_norm, dlatnorm_b, nullptr, dlatout_b, nullptr, T, m.moe_latent, m.rms_eps, stream);
                k_nb_moe_reduce_bwd<<<dim3(m.n_expert_used, T), 128, 0, stream>>>(dlatout_b, oexp_b, r_w, doexp_b, r_dw, T, m.n_expert_used, m.moe_latent);

                // ffn_down_exps bwd (MXFP4 + optional 3D LoRA) -> daexp_b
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

                // ReLU^2 bwd -> duexp_b
                k_nb_relu2_clamp_bwd<<<int((size_t(T) * m.n_expert_used * m.moe_ff + 255) / 256), 256, 0, stream>>>(
                    uexp_b, daexp_b, duexp_b, int64_t(T) * m.n_expert_used * m.moe_ff, m.relu_clamp);

                // ffn_up_exps bwd (MXFP4 + optional 3D LoRA) -> dlat_b (accumulated over n_used slots!)
                CUDA_CHECK(cudaMemsetAsync(dlat_b, 0, size_t(T) * m.moe_latent * sizeof(float), stream));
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

                // ffn_latent_down bwd + exact router bwd -> d_x_routed
                nb_dense_bwd(st, L, il, NB_PROJ_LAT_DOWN, x_routed, dlat_b, d_x_routed, 0.0f, lora_tmp, lora_dtmp, T, stream);
                k_nb_moe_router_bwd_dx<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
                    r_dw, r_wraw, r_wsum, r_ids, L.ffn_gate_inp, d_x_routed,
                    T, m.n_expert_used, D, m.expert_w_scale, m.expert_w_norm);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dS_nxt, dS_cur, size_t(T) * 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }

            // ---- Backward through Attention / Mixer (dS_nxt -> dS_cur) ----
            k_nb_mhc_write_bwd<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(dS_nxt, L.hc_attn_mix, L.hc_attn_write, dS_cur, d_att_out, T, D);

            if (L.is_recr) {
                const int gi = gdp_idx[il];
                nb_dense_bwd(st, L, il, NB_PROJ_O, unorm_b, d_att_out, dunorm_b, 0.0f, lora_tmp, lora_dtmp, T, stream);
                k_nb_gdp_gate_norm_bwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                    orec_buf, wg_buf, L.ssm_norm, dunorm_b, dorec_b, dwg_b, T, H_gdp, m.rms_eps);
                nb_dense_bwd(st, L, il, NB_PROJ_GATE, x_att, dwg_b, d_x_att, 0.0f, lora_tmp, lora_dtmp, T, stream);

                float * dh_ptr = dH_carry + size_t(gi) * H_one_sz;
                k_nb_gdp_recurrence_bwd<<<H_gdp, dim3(32, 16), 0, stream>>>(
                    qn_buf, kn_buf, vp_buf, glog_buf, bsig_buf, Hseg_buf, dorec_b,
                    dh_ptr, dh_ptr, Sdec_buf, delt_buf, err_buf_d,
                    dqn_buf, dkn_buf, dvp_buf, dglog_b, dbsig_b, T, H_gdp);

                k_nb_gdp_prep_qk_gb_bwd<<<dim3(H_gdp, T), 32, 0, stream>>>(
                    mix_buf, graw_buf, bsig_buf, L.ssm_a, L.ssm_dt_b,
                    dqn_buf, dkn_buf, dvp_buf, dglog_b, dbsig_b,
                    dmix_buf, dgraw_b, dbraw_b, T, H_gdp, m.ssm_decay_min);

                nb_dense_bwd(st, L, il, NB_PROJ_SSM_ALPHA, x_att, dgraw_b, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);
                nb_dense_bwd(st, L, il, NB_PROJ_SSM_BETA,  x_att, dbraw_b, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);

                float * dc_ptr = dconv_carry + size_t(gi) * conv_one_sz;
                k_nb_conv1d_silu_bwd<<<(C_gdp + 255) / 256, 256, 0, stream>>>(
                    cpre_buf, dmix_buf, L.ssm_conv1d, dc_ptr, dqkv_buf, dc_ptr, T, C_gdp);
                k_nb_split_dqkv<<<dim3((C_gdp + 255) / 256, T), 256, 0, stream>>>(dqkv_buf, dq_buf, dk_buf, dv_buf, T, 3072, 9216, 4608);

                nb_dense_bwd(st, L, il, NB_PROJ_Q, x_att, dq_buf, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);
                nb_dense_bwd(st, L, il, NB_PROJ_K, x_att, dk_buf, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);
                nb_dense_bwd(st, L, il, NB_PROJ_V, x_att, dv_buf, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);
            } else {
                const int mi = mqa_idx[il];
                nb_dense_bwd(st, L, il, NB_PROJ_O, mqa_O, d_att_out, dq_buf, 0.0f, lora_tmp, lora_dtmp, T, stream); // dq_buf temporarily holds d_mqa_O!
                k_nb_mqa_bwd<<<dim3(H_mqa, T), 32, 0, stream>>>(
                    q_buf, K_all + size_t(mi) * N * Hd, V_all + size_t(mi) * N * Hd,
                    mqa_O, mqa_LSE, dq_buf, mqa_tk,
                    dk_buf, dK_all + size_t(mi) * N * Hd, dV_all + size_t(mi) * N * Hd,
                    T, H_mqa, p0, K_sp, 1.0f / std::sqrt(float(Hd)));
                // dk_buf holds dQ[T, H_mqa*Hd]; dK_all[mi, p0..p0+T-1] and dV_all[mi, p0..p0+T-1] hold ALL accumulated dK, dV from this & future legs!
                nb_dense_bwd(st, L, il, NB_PROJ_Q, x_att, dk_buf, d_x_att, 0.0f, lora_tmp, lora_dtmp, T, stream);
                nb_dense_bwd(st, L, il, NB_PROJ_K, x_att, dK_all + (size_t(mi) * N + p0) * Hd, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);
                nb_dense_bwd(st, L, il, NB_PROJ_V, x_att, dV_all + (size_t(mi) * N + p0) * Hd, d_x_att, 1.0f, lora_tmp, lora_dtmp, T, stream);
            }

            // Backprop d_x_att -> attn_norm -> hc_attn_read -> add into dS_cur!
            volta_rmsnorm_bwd_f32(h_in, L.attn_norm, d_x_att, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
            k_nb_mhc_read_bwd_add<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_attn_read, dS_cur, T, D, false);

            // Backprop MoE shortcut d_x_routed -> ffn_pre_exp_norm -> hc_moe_read -> add into dS_cur!
            if (L.ffn_kind == 2) {
                volta_rmsnorm_bwd_f32(h_moe_in, L.ffn_pre_exp_norm, d_x_routed, nullptr, d_h, nullptr, T, D, m.rms_eps, stream);
                k_nb_mhc_read_bwd_add<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(d_h, L.hc_moe_read, dS_cur, T, D, false);
            }
        }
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

    auto & st = get_nb_state();
    std::lock_guard<std::mutex> lk(st.mu);

    if (!st.sync_params(*model, cfg->reset_opt != 0, stream)) {
        snprintf(out->err, sizeof(out->err), "failed to sync/allocate NemoChonk FP32 LoRA optimizer state");
        return false;
    }
    if (cfg->zero_grad_before) {
        st.zero_grads(stream);
    }

    const int leg_len = cfg->leg_len > 0 ? cfg->leg_len : 256;
    float ntok_denom = (cfg->ntok_total > 0) ? float(cfg->ntok_total) : 0.0f;
    if (ntok_denom <= 0.0f) {
        for (int e = 0; e < n_episodes; ++e) {
            for (int t = 0; t < episodes[e].seq_len - 1; ++t) {
                if (episodes[e].train_mask[t]) ntok_denom += 1.0f;
            }
        }
        if (ntok_denom <= 0.0f) ntok_denom = 1.0f;
    }

    nb_ep_stats total{};
    int64_t total_seq_toks = 0;
    for (int e = 0; e < n_episodes; ++e) {
        total_seq_toks += std::max(0, episodes[e].seq_len - 1);
        if (!nb_run_episode(st, *model, episodes[e], leg_len, ntok_denom, cfg->tis, cfg->use_is,
                true, 0, total, nullptr, stream, out->err, sizeof(out->err))) {
            return false;
        }
    }

    // Global grad norm check + FP32 AdamW step + in-place FP16 sync
    double grad_norm = 0.0;
    int32_t found_inf = 0;
    if (cfg->do_step && !st.params.empty()) {
        CUDA_CHECK(cudaMemsetAsync(st.d_norm_sq,   0, sizeof(float),   stream));
        CUDA_CHECK(cudaMemsetAsync(st.d_found_inf, 0, sizeof(int32_t), stream));
        const float inv_scale = 1.0f / st.loss_scale;
        for (const auto & s : st.params) {
            volta_grad_norm_sq_check(s.grad, s.numel, inv_scale, st.d_norm_sq, st.d_found_inf, stream);
        }
        float h_norm_sq = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_norm_sq, st.d_norm_sq,   sizeof(float),   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&found_inf, st.d_found_inf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        grad_norm = std::sqrt(double(h_norm_sq));

        if (!found_inf) {
            st.opt_step += 1;
            const double b1 = cfg->beta1 > 0.0f ? double(cfg->beta1) : 0.9;
            const double b2 = cfg->beta2 > 0.0f ? double(cfg->beta2) : 0.95;
            const float bc1_inv = float(1.0 / (1.0 - std::pow(b1, double(st.opt_step))));
            const float bc2_inv = float(1.0 / (1.0 - std::pow(b2, double(st.opt_step))));
            const float eps = cfg->eps > 0.0f ? cfg->eps : 1e-8f;
            for (auto & s : st.params) {
                volta_adamw_step_f32_to_f16(
                    s.f32_master, s.f16_ptr, s.grad, s.exp_avg, s.exp_avg_sq, s.numel,
                    cfg->lr, float(b1), float(b2), eps, cfg->weight_decay,
                    bc1_inv, bc2_inv, inv_scale, cfg->max_grad_norm,
                    st.d_norm_sq, st.d_found_inf, /*zero_grad=*/true, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            st.zero_grads(stream);
        }
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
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
    out->legs_grad        = total.legs_grad;
    out->legs_nograd      = total.legs_nograd;
    out->elapsed_ms       = elapsed_ms;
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

    if (!st.sync_params(*model, false, stream)) {
        snprintf(out->err, sizeof(out->err), "sync_params failed");
        return false;
    }
    st.zero_grads(stream);

    float ntok = 0.0f;
    for (int t = 0; t < ep->seq_len - 1; ++t) if (ep->train_mask[t]) ntok += 1.0f;
    if (ntok <= 0.0f) {
        snprintf(out->err, sizeof(out->err), "no active masked tokens for FD check");
        return false;
    }

    // 1) Analytical backward pass (use_is=0; record base top-K router IDs so smooth FD doesn't cross discrete top-K discontinuities!)
    nb_ep_stats base_stats{};
    if (!nb_run_episode(st, *model, *ep, leg_len, ntok, 0.0f, 0, true, 1, base_stats, nullptr, stream, out->err, sizeof(out->err))) {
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
        // Adaptive per-tensor step size keeping |dL| ~= 1.5e-3 (avoids ReLU^2 curvature on huge 8.4M-param 3D MoE tensors while staying above FP16 rounding!)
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
        nb_ep_stats st_p{};
        nb_run_episode(st, *model, *ep, leg_len, ntok, 0.0f, 0, false, 2, st_p, nullptr, stream, out->err, sizeof(out->err));
        // -eps
        k_nb_add_dir_f16<<<grd, blk, 0, stream>>>(d_orig, d_dir, s.f16_ptr, -eps_t, Np);
        nb_ep_stats st_m{};
        nb_run_episode(st, *model, *ep, leg_len, ntok, 0.0f, 0, false, 2, st_m, nullptr, stream, out->err, sizeof(out->err));
        // Restore original FP16 weights
        CUDA_CHECK(cudaMemcpy(s.f16_ptr, d_orig, size_t(Np) * sizeof(half), cudaMemcpyDeviceToDevice));
        cudaFree(d_orig);
        cudaFree(d_dir);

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
    out->ok = 1;
    out->max_rel_err = max_rel;
    return true;
}
