#include "nemochonk-rl-ops.cuh"

#include "common-arch.cuh"
#include "ggml-common.h"
#include "ggml-impl.h"

#include <cstdlib>

bool ggml_cuda_rl_exact_k_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e1 = std::getenv("RL_EXACT_K");
        const char * e2 = std::getenv("VOLTA_RL_EXACT_K");
        enabled = ((e1 && e1[0] == '1') || (e2 && e2[0] == '1')) ? 1 : 0;
    }
    return enabled != 0;
}

namespace {

static __device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Exact IEEE E8M0 -> FP32 * 0.5f matching ggml_cuda_e8m0_to_fp32(e) * 0.5f
static __device__ __forceinline__ float rl_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : (uint32_t(x - 1u) << 23);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float rl_mxfp4_val(uint32_t nib) {
    // kvalues_mxfp4: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
    static constexpr int8_t lut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return float(lut[nib & 0xFu]);
}

// ---------------------------------------------------------------------------
// 1. Batch-Invariant BF16 x F32 -> F32 GEMM (vectorized uint4 when K % 256 == 0)
// ---------------------------------------------------------------------------

template <int NWARPS, bool VEC8>
__launch_bounds__(32 * NWARPS)
static __global__ void k_nemochonk_exact_bf16_mm(
        const uint16_t * __restrict__ W,
        const float    * __restrict__ X,
        float          * __restrict__ Y,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t stride_y,
        float alpha, float beta) {
    const int m = blockIdx.x * NWARPS + threadIdx.y;
    const int n0 = blockIdx.y * 8;
    if (m >= M || n0 >= N) return;

    const int lane = threadIdx.x;
    const int n_cnt = min(8, N - n0);
    const uint16_t * w_row = W + int64_t(m) * stride_w;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if constexpr (VEC8) {
        const int nkb = K >> 8;
        for (int c = 0; c < nkb; ++c) {
            const int k_off = (c << 8) + (lane << 3);
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w_row + k_off));
            const float w0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(raw.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(raw.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(raw.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(raw.w & 0xFFFF0000u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j >= n_cnt) break;
                const float * xj = X + int64_t(n0 + j) * stride_x + k_off;
                const float4 x0 = __ldg(reinterpret_cast<const float4 *>(xj));
                const float4 x1 = __ldg(reinterpret_cast<const float4 *>(xj + 4));
                acc[j] = fmaf(w0, x0.x, acc[j]);
                acc[j] = fmaf(w1, x0.y, acc[j]);
                acc[j] = fmaf(w2, x0.z, acc[j]);
                acc[j] = fmaf(w3, x0.w, acc[j]);
                acc[j] = fmaf(w4, x1.x, acc[j]);
                acc[j] = fmaf(w5, x1.y, acc[j]);
                acc[j] = fmaf(w6, x1.z, acc[j]);
                acc[j] = fmaf(w7, x1.w, acc[j]);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wv = __uint_as_float(uint32_t(__ldg(&w_row[k])) << 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j >= n_cnt) break;
                acc[j] = fmaf(wv, __ldg(&X[int64_t(n0 + j) * stride_x + k]), acc[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= n_cnt) break;
        const float sum = warp_sum_f32(acc[j]);
        if (lane == 0) {
            float * dst = Y + int64_t(n0 + j) * stride_y + m;
            *dst = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * (*dst));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Batch-Invariant F32 x F32 -> F32 GEMM (router gate_inp, etc.)
// ---------------------------------------------------------------------------

template <int NWARPS>
__launch_bounds__(32 * NWARPS)
static __global__ void k_nemochonk_exact_f32_mm(
        const float * __restrict__ W,
        const float * __restrict__ X,
        float       * __restrict__ Y,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t stride_y,
        float alpha, float beta) {
    const int m = blockIdx.x * NWARPS + threadIdx.y;
    const int n0 = blockIdx.y * 4;
    if (m >= M || n0 >= N) return;

    const int lane = threadIdx.x;
    const int n_cnt = min(4, N - n0);
    const float * w_row = W + int64_t(m) * stride_w;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = lane; k < K; k += 32) {
        const float wv = __ldg(&w_row[k]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= n_cnt) break;
            acc[j] = fmaf(wv, __ldg(&X[int64_t(n0 + j) * stride_x + k]), acc[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= n_cnt) break;
        const float sum = warp_sum_f32(acc[j]);
        if (lane == 0) {
            float * dst = Y + int64_t(n0 + j) * stride_y + m;
            *dst = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * (*dst));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Batch-Invariant MXFP4 Routed-MoE MUL_MAT_ID (exact K-order for N=1..4096)
// ---------------------------------------------------------------------------

template <int NWARPS>
__launch_bounds__(32 * NWARPS)
static __global__ void k_nemochonk_exact_mxfp4_mm_id(
        const uint8_t * __restrict__ W_bytes,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
        size_t nb01, size_t nb02,
        int64_t s11, int64_t s12,
        int64_t ids_s1,
        int64_t s1, int64_t s2) {
    const int row   = blockIdx.x * NWARPS + threadIdx.y;
    const int e_idx = blockIdx.y;
    const int t     = blockIdx.z;
    if (row >= M || e_idx >= n_used || t >= n_tokens) return;

    const int lane = threadIdx.x;
    const int exp_id = ids[int64_t(t) * ids_s1 + e_idx];
    if (exp_id < 0 || exp_id >= n_experts) {
        if (lane == 0) {
            Y[int64_t(t) * s2 + int64_t(e_idx) * s1 + row] = 0.0f;
        }
        return;
    }

    const int in_slot = (n_in_slots == 1) ? 0 : e_idx;
    const float * x_row = X + int64_t(t) * s12 + int64_t(in_slot) * s11;
    const block_mxfp4 * w_row = reinterpret_cast<const block_mxfp4 *>(
        W_bytes + size_t(exp_id) * nb02 + size_t(row) * nb01);

    const int n_blocks = K >> 5; // QK_MXFP4 == 32
    float acc = 0.0f;

    // Each lane handles whole 32-element block_mxfp4 blocks in deterministic stride-32 order
    for (int ib = lane; ib < n_blocks; ib += 32) {
        const block_mxfp4 blk = w_row[ib];
        const float d = rl_e8m0_to_fp32_half(blk.e);
        const float * xb = x_row + (ib << 5);
        float bsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = blk.qs[j];
            bsum = fmaf(rl_mxfp4_val(q & 0xFu), __ldg(&xb[j]),      bsum);
            bsum = fmaf(rl_mxfp4_val(q >> 4),   __ldg(&xb[j + 16]), bsum);
        }
        acc = fmaf(d, bsum, acc);
    }

    const float sum = warp_sum_f32(acc);
    if (lane == 0) {
        Y[int64_t(t) * s2 + int64_t(e_idx) * s1 + row] = sum;
    }
}

// ---------------------------------------------------------------------------
// 4. Batch-Invariant FP16 Routed-MoE LoRA MUL_MAT_ID
// ---------------------------------------------------------------------------

template <int NWARPS>
__launch_bounds__(32 * NWARPS)
static __global__ void k_nemochonk_exact_f16_mm_id(
        const half    * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
        int64_t s01, int64_t s02,
        int64_t s11, int64_t s12,
        int64_t ids_s1,
        int64_t s1, int64_t s2) {
    const int row   = blockIdx.x * NWARPS + threadIdx.y;
    const int e_idx = blockIdx.y;
    const int t     = blockIdx.z;
    if (row >= M || e_idx >= n_used || t >= n_tokens) return;

    const int lane = threadIdx.x;
    const int exp_id = ids[int64_t(t) * ids_s1 + e_idx];
    if (exp_id < 0 || exp_id >= n_experts) {
        if (lane == 0) {
            Y[int64_t(t) * s2 + int64_t(e_idx) * s1 + row] = 0.0f;
        }
        return;
    }

    const int in_slot = (n_in_slots == 1) ? 0 : e_idx;
    const float * x_row = X + int64_t(t) * s12 + int64_t(in_slot) * s11;
    const half  * w_row = W + int64_t(exp_id) * s02 + int64_t(row) * s01;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float wv = __half2float(__ldg(&w_row[k]));
        const float xv = __half2float(__float2half_rn(__ldg(&x_row[k])));
        acc = fmaf(wv, xv, acc);
    }

    const float sum = warp_sum_f32(acc);
    if (lane == 0) {
        Y[int64_t(t) * s2 + int64_t(e_idx) * s1 + row] = sum;
    }
}

// ---------------------------------------------------------------------------
// 5. Phase 3 M2 Backward Kernels: BF16 dX = dY @ W and MXFP4 dX = dY @ W_mxfp4
// ---------------------------------------------------------------------------

// Tiled BF16 transpose backward: dX[N, K] = beta * dX + alpha * dY[N, M] @ W_bf16[M, K]
// Each block computes a [TILE_N=32, TILE_K=32] tile of dX (4 outputs/thread) to halve W DRAM traffic!
static __global__ void k_nemochonk_bwd_bf16_dx(
        const uint16_t * __restrict__ W,   // [M, K]
        const float    * __restrict__ dY,  // [N, M]
        float          * __restrict__ dX,  // [N, K]
        int M, int N, int K,
        float alpha, float beta) {
    constexpr int TN = 32;
    constexpr int TK = 32;
    constexpr int TM = 16;

    __shared__ float sW[TM][TK + 1];
    __shared__ float sY[TN][TM + 1];

    const int k0 = blockIdx.x * TK;
    const int n0 = blockIdx.y * TN;
    const int tid = threadIdx.x; // 0..255 (16x16)
    const int ty = tid >> 4;     // 0..15 (2 n's per thread: ty and ty+16)
    const int tx = tid & 15;     // 0..15 (2 k's per thread: tx and tx+16)

    float acc00 = 0.0f, acc01 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f;

    for (int m0 = 0; m0 < M; m0 += TM) {
        const int wm = m0 + ty;
        if (wm < M) {
            const int wk0 = k0 + tx;
            const int wk1 = k0 + tx + 16;
            sW[ty][tx]      = (wk0 < K) ? __uint_as_float(uint32_t(__ldg(&W[size_t(wm) * K + wk0])) << 16) : 0.0f;
            sW[ty][tx + 16] = (wk1 < K) ? __uint_as_float(uint32_t(__ldg(&W[size_t(wm) * K + wk1])) << 16) : 0.0f;
        } else {
            sW[ty][tx] = 0.0f;
            sW[ty][tx + 16] = 0.0f;
        }

        const int ym = m0 + tx;
        const int yn0 = n0 + ty;
        const int yn1 = n0 + ty + 16;
        sY[ty][tx]      = (yn0 < N && ym < M) ? __ldg(&dY[size_t(yn0) * M + ym]) : 0.0f;
        sY[ty + 16][tx] = (yn1 < N && ym < M) ? __ldg(&dY[size_t(yn1) * M + ym]) : 0.0f;

        __syncthreads();

#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            const float y0 = sY[ty][mi];
            const float y1 = sY[ty + 16][mi];
            const float w0 = sW[mi][tx];
            const float w1 = sW[mi][tx + 16];
            acc00 = fmaf(y0, w0, acc00);
            acc01 = fmaf(y0, w1, acc01);
            acc10 = fmaf(y1, w0, acc10);
            acc11 = fmaf(y1, w1, acc11);
        }
        __syncthreads();
    }

    const int k_a = k0 + tx;
    const int k_b = k0 + tx + 16;
    const int n_a = n0 + ty;
    const int n_b = n0 + ty + 16;
    if (n_a < N) {
        if (k_a < K) {
            float * p = &dX[size_t(n_a) * K + k_a];
            *p = (beta == 0.0f) ? (alpha * acc00) : fmaf(alpha, acc00, beta * (*p));
        }
        if (k_b < K) {
            float * p = &dX[size_t(n_a) * K + k_b];
            *p = (beta == 0.0f) ? (alpha * acc01) : fmaf(alpha, acc01, beta * (*p));
        }
    }
    if (n_b < N) {
        if (k_a < K) {
            float * p = &dX[size_t(n_b) * K + k_a];
            *p = (beta == 0.0f) ? (alpha * acc10) : fmaf(alpha, acc10, beta * (*p));
        }
        if (k_b < K) {
            float * p = &dX[size_t(n_b) * K + k_b];
            *p = (beta == 0.0f) ? (alpha * acc11) : fmaf(alpha, acc11, beta * (*p));
        }
    }
}

// MXFP4 transpose backward:
//   For each (token t, expert_slot e, 32-elem K-block kb):
//   Warp of 32 lanes owns the 32 elements of K-block kb (lane = 0..31):
//     Loops over m = 0..M-1:
//       reads blk = W_mxfp4[exp_id, m, kb] (17 bytes, broadcast across warp!)
//       reads dy  = dY[t, e, m]            (4 bytes, broadcast across warp!)
//       lane i accumulates dy * d * kvalues_mxfp4[nibble_i] into acc!
//   Then writes (or atomicAdds across n_used if shared slot) dX[t, out_slot, kb*32 + lane]!
static __global__ void k_nemochonk_bwd_mxfp4_dx_id(
        const uint8_t * __restrict__ W_bytes,
        const float   * __restrict__ dY,
        const int32_t * __restrict__ ids,
        float         * __restrict__ dX,
        int K, int M, int n_experts, int n_used, int n_tokens,
        size_t nb01, size_t nb02,
        bool accumulate_to_shared_slot) {
    const int kb    = blockIdx.x * blockDim.y + threadIdx.y; // 0 .. K/32 - 1
    const int e_idx = blockIdx.y;
    const int t     = blockIdx.z;
    const int n_kb  = K >> 5;
    if (kb >= n_kb || e_idx >= n_used || t >= n_tokens) return;

    const int lane = threadIdx.x; // 0..31 -> element within 32-elem block
    const int exp_id = ids[int64_t(t) * n_used + e_idx];
    if (exp_id < 0 || exp_id >= n_experts) return;

    const uint8_t * exp_base = W_bytes + size_t(exp_id) * nb02;
    const float   * dy_row   = dY + (size_t(t) * n_used + e_idx) * size_t(M);

    const int q_byte_idx = lane & 15;
    const int q_shift    = (lane >= 16) ? 4 : 0;

    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        const float dy = __ldg(&dy_row[m]);
        if (dy == 0.0f) continue;
        const block_mxfp4 * blk = reinterpret_cast<const block_mxfp4 *>(exp_base + size_t(m) * nb01) + kb;
        const float d = rl_e8m0_to_fp32_half(__ldg(&blk->e));
        const uint8_t qb = __ldg(&blk->qs[q_byte_idx]);
        const float wv = d * rl_mxfp4_val((qb >> q_shift) & 0xFu);
        acc = fmaf(dy, wv, acc);
    }

    const int k = (kb << 5) + lane;
    if (accumulate_to_shared_slot) {
        atomicAdd(&dX[size_t(t) * K + k], acc);
    } else {
        dX[(size_t(t) * n_used + e_idx) * size_t(K) + k] = acc;
    }
}

} // namespace

void nemochonk_rl_exact_bf16_mm(
        const void * W_bf16,
        const float * X_f32,
        float * Y_f32,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t stride_y,
        float alpha, float beta,
        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((M + NWARPS - 1) / NWARPS), (unsigned int)((N + 7) / 8), 1);

    const bool vec8_ok = ((K & 255) == 0)
        && ((stride_w & 7) == 0)
        && ((stride_x & 3) == 0)
        && ((((uintptr_t) W_bf16) & 15u) == 0)
        && ((((uintptr_t) X_f32)  & 15u) == 0);

    if (vec8_ok) {
        k_nemochonk_exact_bf16_mm<NWARPS, true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t *>(W_bf16), X_f32, Y_f32,
            M, N, K, stride_w, stride_x, stride_y, alpha, beta);
    } else {
        k_nemochonk_exact_bf16_mm<NWARPS, false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t *>(W_bf16), X_f32, Y_f32,
            M, N, K, stride_w, stride_x, stride_y, alpha, beta);
    }
}

void nemochonk_rl_exact_f32_mm(
        const float * W_f32,
        const float * X_f32,
        float * Y_f32,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t stride_y,
        float alpha, float beta,
        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((M + NWARPS - 1) / NWARPS), (unsigned int)((N + 3) / 4), 1);
    k_nemochonk_exact_f32_mm<NWARPS><<<grid, block, 0, stream>>>(
        W_f32, X_f32, Y_f32, M, N, K, stride_w, stride_x, stride_y, alpha, beta);
}

void nemochonk_rl_exact_mxfp4_mm_id(
        const void * W_mxfp4,
        const float * X_f32,
        const int32_t * ids,
        float * Y_f32,
        int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
        size_t nb01, size_t nb02,
        int64_t s11, int64_t s12,
        int64_t ids_s1,
        int64_t s1, int64_t s2,
        cudaStream_t stream) {
    if (M <= 0 || n_used <= 0 || n_tokens <= 0 || K <= 0) return;
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((M + NWARPS - 1) / NWARPS), (unsigned int)n_used, (unsigned int)n_tokens);
    k_nemochonk_exact_mxfp4_mm_id<NWARPS><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(W_mxfp4), X_f32, ids, Y_f32,
        K, M, n_experts, n_in_slots, n_used, n_tokens,
        nb01, nb02, s11, s12, ids_s1, s1, s2);
}

void nemochonk_rl_exact_f16_mm_id(
        const half * W_f16,
        const float * X_f32,
        const int32_t * ids,
        float * Y_f32,
        int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
        int64_t s01, int64_t s02,
        int64_t s11, int64_t s12,
        int64_t ids_s1,
        int64_t s1, int64_t s2,
        cudaStream_t stream) {
    if (M <= 0 || n_used <= 0 || n_tokens <= 0 || K <= 0) return;
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((M + NWARPS - 1) / NWARPS), (unsigned int)n_used, (unsigned int)n_tokens);
    k_nemochonk_exact_f16_mm_id<NWARPS><<<grid, block, 0, stream>>>(
        W_f16, X_f32, ids, Y_f32,
        K, M, n_experts, n_in_slots, n_used, n_tokens,
        s01, s02, s11, s12, ids_s1, s1, s2);
}

void nemochonk_bwd_bf16_dx(
        const void * W_bf16,
        const float * dY_f32,
        float * dX_f32,
        int M, int N, int K,
        float alpha, float beta,
        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 block(256, 1, 1);
    const dim3 grid((unsigned int)((K + 31) / 32), (unsigned int)((N + 31) / 32), 1);
    k_nemochonk_bwd_bf16_dx<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t *>(W_bf16), dY_f32, dX_f32, M, N, K, alpha, beta);
}

void nemochonk_bwd_mxfp4_dx_id(
        const void * W_mxfp4,
        const float * dY_f32,
        const int32_t * ids,
        float * dX_f32,
        int K, int M, int n_experts, int n_used, int n_tokens,
        size_t nb01, size_t nb02,
        bool accumulate_to_shared_slot,
        cudaStream_t stream) {
    if (K <= 0 || M <= 0 || n_used <= 0 || n_tokens <= 0) return;
    const int n_kb = K >> 5;
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((n_kb + NWARPS - 1) / NWARPS), (unsigned int)n_used, (unsigned int)n_tokens);
    k_nemochonk_bwd_mxfp4_dx_id<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(W_mxfp4), dY_f32, ids, dX_f32,
        K, M, n_experts, n_used, n_tokens, nb01, nb02, accumulate_to_shared_slot);
}
