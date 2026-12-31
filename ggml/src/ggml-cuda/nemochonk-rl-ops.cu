#include "nemochonk-rl-ops.cuh"

#include "common-arch.cuh"
#include "ggml-common.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cuda_bf16.h>
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include <mma.h>
#endif

int ggml_cuda_rl_exact_k_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char * e1 = std::getenv("RL_EXACT_K");
        const char * e2 = std::getenv("VOLTA_RL_EXACT_K");
        if (e1 && e1[0] == '2') {
            mode = 2;
        } else if ((e1 && e1[0] == '1') || (e2 && e2[0] == '1')) {
            mode = 1;
        } else {
            mode = 0;
        }
    }
    return mode;
}

bool ggml_cuda_rl_exact_k_enabled() {
    return ggml_cuda_rl_exact_k_mode() != 0;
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
    // Pure 1-cycle register math via __byte_perm (ZERO local/constant-memory lookup!).
    const uint32_t m = nib & 7u;
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, m) & 0xFFu;
    const float f = __uint2float_rn(mag);
    return (nib & 8u) ? -f : f;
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

// Bit-exact expert-grouped MXFP4 MUL_MAT_ID for N >= 8 (prefill & /rl/teacher_lp):
// Reads each active expert's MXFP4 weights ONCE per chunk of up to TM=8 routed tokens
// while preserving the 100% bit-identical FP32 K-order FMA accumulation of k_nemochonk_exact_mxfp4_mm_id!
static __global__ void k_nemochonk_group_ids_by_expert(
        const int32_t * __restrict__ ids,
        int32_t       * __restrict__ exp_off,  // [n_experts + 1]
        int32_t       * __restrict__ exp_cur,  // [n_experts]
        int32_t       * __restrict__ order,    // [n_tokens * n_used]
        int n_experts, int n_used, int n_tokens, int64_t ids_s1) {
    const int tid = threadIdx.x;
    const int total = n_tokens * n_used;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        exp_cur[e] = 0;
    }
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        const int t = i / n_used;
        const int s = i - t * n_used;
        const int e = ids[int64_t(t) * ids_s1 + s];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&exp_cur[e], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < n_experts; ++e) {
            exp_off[e] = sum;
            const int c = exp_cur[e];
            exp_cur[e] = sum;
            sum += c;
        }
        exp_off[n_experts] = sum;
    }
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        const int t = i / n_used;
        const int s = i - t * n_used;
        const int e = ids[int64_t(t) * ids_s1 + s];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&exp_cur[e], 1);
            order[pos] = i;
        }
    }
}

template <int NWARPS, int TM>
__launch_bounds__(32 * NWARPS)
static __global__ void k_nemochonk_exact_mxfp4_mm_id_grouped(
        const uint8_t * __restrict__ W_bytes,
        const float   * __restrict__ X,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ order,
        float         * __restrict__ Y,
        int K, int M, int n_experts, int n_in_slots, int n_used,
        size_t nb01, size_t nb02,
        int64_t s11, int64_t s12,
        int64_t s1, int64_t s2) {
    const int row    = blockIdx.x * NWARPS + threadIdx.y;
    const int exp_id = blockIdx.y;
    if (row >= M || exp_id >= n_experts) return;

    const int beg = exp_off[exp_id];
    const int end = exp_off[exp_id + 1];
    if (beg >= end) return;

    const int lane = threadIdx.x;
    const block_mxfp4 * w_row = reinterpret_cast<const block_mxfp4 *>(
        W_bytes + size_t(exp_id) * nb02 + size_t(row) * nb01);
    const int n_blocks = K >> 5;

    for (int base = beg; base < end; base += TM) {
        const int cnt = (end - base < TM) ? (end - base) : TM;
        const float * x_ptrs[TM];
        int t_arr[TM];
        int s_arr[TM];
        float acc[TM];
#pragma unroll
        for (int c = 0; c < TM; ++c) {
            acc[c] = 0.0f;
            if (c < cnt) {
                const int item = order[base + c];
                const int t = item / n_used;
                const int s = item - t * n_used;
                t_arr[c] = t;
                s_arr[c] = s;
                const int in_slot = (n_in_slots == 1) ? 0 : s;
                x_ptrs[c] = X + int64_t(t) * s12 + int64_t(in_slot) * s11;
            } else {
                x_ptrs[c] = nullptr;
                t_arr[c] = 0;
                s_arr[c] = 0;
            }
        }

        for (int ib = lane; ib < n_blocks; ib += 32) {
            const block_mxfp4 blk = w_row[ib];
            const float d = rl_e8m0_to_fp32_half(blk.e);
            const int xoff = ib << 5;
            if (cnt == TM) {
                float bsum[TM];
#pragma unroll
                for (int c = 0; c < TM; ++c) bsum[c] = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = blk.qs[j];
                    const float w0 = rl_mxfp4_val(q & 0xFu);
                    const float w1 = rl_mxfp4_val(q >> 4);
#pragma unroll
                    for (int c = 0; c < TM; ++c) {
                        const float * xb = x_ptrs[c] + xoff;
                        bsum[c] = fmaf(w0, __ldg(&xb[j]),      bsum[c]);
                        bsum[c] = fmaf(w1, __ldg(&xb[j + 16]), bsum[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < TM; ++c) acc[c] = fmaf(d, bsum[c], acc[c]);
            } else {
                for (int c = 0; c < cnt; ++c) {
                    const float * xb = x_ptrs[c] + xoff;
                    float bsum = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t q = blk.qs[j];
                        bsum = fmaf(rl_mxfp4_val(q & 0xFu), __ldg(&xb[j]),      bsum);
                        bsum = fmaf(rl_mxfp4_val(q >> 4),   __ldg(&xb[j + 16]), bsum);
                    }
                    acc[c] = fmaf(d, bsum, acc[c]);
                }
            }
        }

        for (int c = 0; c < cnt; ++c) {
            const float sum = warp_sum_f32(acc[c]);
            if (lane == 0) {
                Y[int64_t(t_arr[c]) * s2 + int64_t(s_arr[c]) * s1 + row] = sum;
            }
        }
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

// Fast zero-sync vectorized FP16 3D routed-MoE LoRA MUL_MAT_ID:
//  (a) Small-K (K <= 64, e.g. lora_b [r_exp, M, E]): 1 thread per output row, shared-memory X load, zero idle threads!
//      Optionally fuses SCALE(scale) + ADD(res) directly into the writeback.
template <bool FUSED_ADD>
static __global__ void __launch_bounds__(256) k_nemochonk_fast_f16_mm_id_smallk(
        const half    * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        const float   * __restrict__ res,
        float         * __restrict__ Y,
        float scale,
        int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
        int64_t s01, int64_t s02,
        int64_t s11, int64_t s12,
        int64_t ids_s1,
        int64_t res_s1, int64_t res_s2,
        int64_t s1, int64_t s2) {
    const int row   = blockIdx.x * 256 + threadIdx.x;
    const int e_idx = blockIdx.y;
    const int t     = blockIdx.z;
    if (e_idx >= n_used || t >= n_tokens) return;

    const int exp_id = ids[int64_t(t) * ids_s1 + e_idx];
    if (exp_id < 0 || exp_id >= n_experts) {
        if (row < M) {
            const float base_v = FUSED_ADD ? __ldg(&res[int64_t(t) * res_s2 + int64_t(e_idx) * res_s1 + row]) : 0.0f;
            Y[int64_t(t) * s2 + int64_t(e_idx) * s1 + row] = base_v;
        }
        return;
    }

    __shared__ float sx[64];
    if (threadIdx.x < K) {
        const int in_slot = (n_in_slots == 1) ? 0 : e_idx;
        const float xv = __ldg(&X[int64_t(t) * s12 + int64_t(in_slot) * s11 + threadIdx.x]);
        const float xr = __half2float(__float2half_rn(xv));
        sx[threadIdx.x] = FUSED_ADD ? (scale * xr) : xr;
    }
    __syncthreads();

    if (row >= M) return;

    const half * w_row = W + int64_t(exp_id) * s02 + int64_t(row) * s01;
    float acc = 0.0f;
    if (K == 4 && ((((uintptr_t) w_row) & 7u) == 0)) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(w_row));
        const half2 h01 = *reinterpret_cast<const half2 *>(&raw.x);
        const half2 h23 = *reinterpret_cast<const half2 *>(&raw.y);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        acc = fmaf(f01.x, sx[0], fmaf(f01.y, sx[1], fmaf(f23.x, sx[2], f23.y * sx[3])));
    } else if (K == 8 && ((((uintptr_t) w_row) & 15u) == 0)) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w_row));
        const float2 f01 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
        acc = fmaf(f01.x, sx[0], acc); acc = fmaf(f01.y, sx[1], acc);
        acc = fmaf(f23.x, sx[2], acc); acc = fmaf(f23.y, sx[3], acc);
        acc = fmaf(f45.x, sx[4], acc); acc = fmaf(f45.y, sx[5], acc);
        acc = fmaf(f67.x, sx[6], acc); acc = fmaf(f67.y, sx[7], acc);
    } else {
        for (int k = 0; k < K; ++k) {
            acc = fmaf(__half2float(__ldg(&w_row[k])), sx[k], acc);
        }
    }
    if constexpr (FUSED_ADD) {
        acc += __ldg(&res[int64_t(t) * res_s2 + int64_t(e_idx) * res_s1 + row]);
    }
    Y[int64_t(t) * s2 + int64_t(e_idx) * s1 + row] = acc;
}

// Fast zero-cast multi-CTA dense FP16 LoRA_A: Y[M<=64, N<=32] = W_f16[K, M] @ X_f32[K, N]
// Launches M * ceil(N / M_TILE) CTAs of 8 warps (256 threads) so all SMs stay saturated instead of grid=(1,1)!
template <int M_TILE, bool VEC8>
static __global__ void __launch_bounds__(256) k_nemochonk_fast_dense_lora_a_f16(
        const half  * __restrict__ W,
        const float * __restrict__ X,
        float       * __restrict__ Y,
        int K, int M, int N,
        int64_t stride_w, int64_t stride_x, int64_t stride_y) {
    const int m  = blockIdx.x;
    const int n0 = blockIdx.y * M_TILE;
    if (m >= M || n0 >= N) return;

    const int lane  = threadIdx.x; // 0..31
    const int warp  = threadIdx.y; // 0..7
    const int tid   = (warp << 5) | lane;
    const int n_cnt = min(M_TILE, N - n0);
    const half * w_row = W + int64_t(m) * stride_w;

    float acc[M_TILE];
#pragma unroll
    for (int j = 0; j < M_TILE; ++j) acc[j] = 0.0f;

    if constexpr (VEC8) {
        for (int k = tid << 3; k < K; k += 256 << 3) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w_row + k));
            const float2 w01 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
            const float2 w23 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
            const float2 w45 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
            const float2 w67 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
#pragma unroll
            for (int j = 0; j < M_TILE; ++j) {
                if (j >= n_cnt) break;
                const float * xj = X + int64_t(n0 + j) * stride_x + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4 *>(xj));
                const float4 x1 = __ldg(reinterpret_cast<const float4 *>(xj + 4));
                acc[j] = fmaf(w01.x, x0.x, acc[j]);
                acc[j] = fmaf(w01.y, x0.y, acc[j]);
                acc[j] = fmaf(w23.x, x0.z, acc[j]);
                acc[j] = fmaf(w23.y, x0.w, acc[j]);
                acc[j] = fmaf(w45.x, x1.x, acc[j]);
                acc[j] = fmaf(w45.y, x1.y, acc[j]);
                acc[j] = fmaf(w67.x, x1.z, acc[j]);
                acc[j] = fmaf(w67.y, x1.w, acc[j]);
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            const float wv = __half2float(__ldg(&w_row[k]));
#pragma unroll
            for (int j = 0; j < M_TILE; ++j) {
                if (j >= n_cnt) break;
                acc[j] = fmaf(wv, __ldg(&X[int64_t(n0 + j) * stride_x + k]), acc[j]);
            }
        }
    }

    __shared__ float s_red[8][M_TILE];
#pragma unroll
    for (int j = 0; j < M_TILE; ++j) {
        if (j >= n_cnt) break;
        const float wsum = warp_sum_f32(acc[j]);
        if (lane == 0) {
            s_red[warp][j] = wsum;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < n_cnt) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w][lane];
        }
        Y[int64_t(n0 + lane) * stride_y + m] = tot;
    }
}

// 2-row/CTA dense FP16 LoRA_A for N >= 9: halves X L2 traffic and aligns M=32, N=24 to exact 48 CTAs (1 CTA/SM)!
template <int M_TILE, bool VEC8>
static __global__ void __launch_bounds__(256) k_nemochonk_fast_dense_lora_a_f16_r2(
        const half  * __restrict__ W,
        const float * __restrict__ X,
        float       * __restrict__ Y,
        int K, int M, int N,
        int64_t stride_w, int64_t stride_x, int64_t stride_y) {
    const int m0 = blockIdx.x * 2;
    const int n0 = blockIdx.y * M_TILE;
    if (m0 >= M || n0 >= N) return;

    const bool has_m1 = (m0 + 1) < M;
    const int lane  = threadIdx.x; // 0..31
    const int warp  = threadIdx.y; // 0..7
    const int tid   = (warp << 5) | lane;
    const int n_cnt = min(M_TILE, N - n0);
    const half * w_row0 = W + int64_t(m0) * stride_w;
    const half * w_row1 = has_m1 ? (W + int64_t(m0 + 1) * stride_w) : w_row0;

    float acc0[M_TILE], acc1[M_TILE];
#pragma unroll
    for (int j = 0; j < M_TILE; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

    if constexpr (VEC8) {
        for (int k = tid << 3; k < K; k += 256 << 3) {
            const uint4 r0 = __ldg(reinterpret_cast<const uint4 *>(w_row0 + k));
            const uint4 r1 = __ldg(reinterpret_cast<const uint4 *>(w_row1 + k));
            const float2 a01 = __half22float2(*reinterpret_cast<const half2 *>(&r0.x));
            const float2 a23 = __half22float2(*reinterpret_cast<const half2 *>(&r0.y));
            const float2 a45 = __half22float2(*reinterpret_cast<const half2 *>(&r0.z));
            const float2 a67 = __half22float2(*reinterpret_cast<const half2 *>(&r0.w));
            const float2 b01 = __half22float2(*reinterpret_cast<const half2 *>(&r1.x));
            const float2 b23 = __half22float2(*reinterpret_cast<const half2 *>(&r1.y));
            const float2 b45 = __half22float2(*reinterpret_cast<const half2 *>(&r1.z));
            const float2 b67 = __half22float2(*reinterpret_cast<const half2 *>(&r1.w));
#pragma unroll
            for (int j = 0; j < M_TILE; ++j) {
                if (j >= n_cnt) break;
                const float * xj = X + int64_t(n0 + j) * stride_x + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4 *>(xj));
                const float4 x1 = __ldg(reinterpret_cast<const float4 *>(xj + 4));
                acc0[j] = fmaf(a01.x, x0.x, acc0[j]); acc1[j] = fmaf(b01.x, x0.x, acc1[j]);
                acc0[j] = fmaf(a01.y, x0.y, acc0[j]); acc1[j] = fmaf(b01.y, x0.y, acc1[j]);
                acc0[j] = fmaf(a23.x, x0.z, acc0[j]); acc1[j] = fmaf(b23.x, x0.z, acc1[j]);
                acc0[j] = fmaf(a23.y, x0.w, acc0[j]); acc1[j] = fmaf(b23.y, x0.w, acc1[j]);
                acc0[j] = fmaf(a45.x, x1.x, acc0[j]); acc1[j] = fmaf(b45.x, x1.x, acc1[j]);
                acc0[j] = fmaf(a45.y, x1.y, acc0[j]); acc1[j] = fmaf(b45.y, x1.y, acc1[j]);
                acc0[j] = fmaf(a67.x, x1.z, acc0[j]); acc1[j] = fmaf(b67.x, x1.z, acc1[j]);
                acc0[j] = fmaf(a67.y, x1.w, acc0[j]); acc1[j] = fmaf(b67.y, x1.w, acc1[j]);
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            const float w0 = __half2float(__ldg(&w_row0[k]));
            const float w1 = __half2float(__ldg(&w_row1[k]));
#pragma unroll
            for (int j = 0; j < M_TILE; ++j) {
                if (j >= n_cnt) break;
                const float xv = __ldg(&X[int64_t(n0 + j) * stride_x + k]);
                acc0[j] = fmaf(w0, xv, acc0[j]);
                acc1[j] = fmaf(w1, xv, acc1[j]);
            }
        }
    }

    __shared__ float s_red[2][8][M_TILE];
#pragma unroll
    for (int j = 0; j < M_TILE; ++j) {
        if (j >= n_cnt) break;
        const float wsum0 = warp_sum_f32(acc0[j]);
        const float wsum1 = warp_sum_f32(acc1[j]);
        if (lane == 0) {
            s_red[0][warp][j] = wsum0;
            s_red[1][warp][j] = wsum1;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < n_cnt) {
        float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            t0 += s_red[0][w][lane];
            t1 += s_red[1][w][lane];
        }
        Y[int64_t(n0 + lane) * stride_y + m0] = t0;
        if (has_m1) {
            Y[int64_t(n0 + lane) * stride_y + m0 + 1] = t1;
        }
    }
}

// Fused dense FP16 LoRA_B + SCALE + ADD for K == 32:
// 64 rows/CTA (64 threads = 2 warps): coalesced uint4 (16B) W loads into bank-conflict-free SMEM,
// SMEM broadcast of sA[j][0..31], 0 warp shuffles, and 100% active 256B coalesced res/dst transactions!
template <int M_MAX>
static __global__ void __launch_bounds__(64, 8) k_nemochonk_fast_dense_lora_b32_scale_add(
        const half  * __restrict__ W,
        const float * __restrict__ A,
        const float * __restrict__ res,
        float       * __restrict__ dst,
        float scale,
        int M, int N,
        int64_t stride_w, int64_t stride_a, int64_t stride_res, int64_t stride_dst) {
    const int tid = threadIdx.x; // 0..63

    __shared__ float    sA[M_MAX][32];
    __shared__ uint32_t sW[64][20]; // 16 half2s + 4 pad (16B aligned & bank-conflict-free)

    const int total_a = N * 32;
    for (int idx = tid; idx < total_a; idx += 64) {
        const int j = idx >> 5;
        const int k = idx & 31;
        sA[j][k] = scale * __ldg(&A[int64_t(j) * stride_a + k]);
    }

    const int row_base = blockIdx.x * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int idx   = (t << 6) + tid; // 0..255
        const int r_loc = idx >> 2;       // 0..63
        const int h2_0  = (idx & 3) << 2; // 0, 4, 8, 12
        const int row_g = row_base + r_loc;
        const uint4 raw = (row_g < M)
            ? __ldg(reinterpret_cast<const uint4 *>(W + int64_t(row_g) * stride_w + (h2_0 << 1)))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(&sW[r_loc][h2_0]) = raw;
    }
    __syncthreads();

    const int row = row_base + tid;
    if (row >= M) return;

    float wreg[32];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 u = *reinterpret_cast<const uint4 *>(&sW[tid][g << 2]);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&u.w));
        wreg[g * 8 + 0] = f0.x; wreg[g * 8 + 1] = f0.y;
        wreg[g * 8 + 2] = f1.x; wreg[g * 8 + 3] = f1.y;
        wreg[g * 8 + 4] = f2.x; wreg[g * 8 + 5] = f2.y;
        wreg[g * 8 + 6] = f3.x; wreg[g * 8 + 7] = f3.y;
    }

    for (int j = 0; j < N; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            sum = fmaf(wreg[k], sA[j][k], sum);
        }
        const float rv = __ldg(&res[int64_t(j) * stride_res + row]);
        dst[int64_t(j) * stride_dst + row] = rv + sum;
    }
}

static __global__ void __launch_bounds__(256) k_nemochonk_mhc3_read_rmsnorm(
        const float * __restrict__ w_read,
        const float * __restrict__ streams,
        const float * __restrict__ norm_w,
        float       * __restrict__ dst,
        int D, float eps) {
    const int col  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    extern __shared__ float smem[];
    float * s_v   = smem;         // [D]
    float * s_red = smem + D;     // [8]

    const float w0 = __ldg(&w_read[0]);
    const float w1 = __ldg(&w_read[1]);
    const float w2 = __ldg(&w_read[2]);

    const float * s_col = streams + size_t(col) * size_t(D) * 3;
    float *       d_col = dst     + size_t(col) * size_t(D);

    const int n4 = D >> 2;
    float sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        const float4 * sp = reinterpret_cast<const float4 *>(s_col + i4 * 12);
        const float4 f0 = __ldg(&sp[0]);
        const float4 f1 = __ldg(&sp[1]);
        const float4 f2 = __ldg(&sp[2]);
        const float v0 = fmaf(w2, f0.z, fmaf(w1, f0.y, w0 * f0.x));
        const float v1 = fmaf(w2, f1.y, fmaf(w1, f1.x, w0 * f0.w));
        const float v2 = fmaf(w2, f2.x, fmaf(w1, f1.w, w0 * f1.z));
        const float v3 = fmaf(w2, f2.w, fmaf(w1, f2.z, w0 * f2.y));
        *reinterpret_cast<float4 *>(&s_v[i4 << 2]) = make_float4(v0, v1, v2, v3);
        sq = fmaf(v0, v0, sq);
        sq = fmaf(v1, v1, sq);
        sq = fmaf(v2, v2, sq);
        sq = fmaf(v3, v3, sq);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
            s_red[0] = rsqrtf(v / float(D) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_red[0];
    const float4 * nw4  = reinterpret_cast<const float4 *>(norm_w);
    const float4 * sv4  = reinterpret_cast<const float4 *>(s_v);
    float4       * dst4 = reinterpret_cast<float4 *>(d_col);
    for (int i4 = tid; i4 < n4; i4 += 256) {
        const float4 vv = sv4[i4];
        const float4 nw = __ldg(&nw4[i4]);
        dst4[i4] = make_float4(
            (vv.x * inv_rms) * nw.x,
            (vv.y * inv_rms) * nw.y,
            (vv.z * inv_rms) * nw.z,
            (vv.w * inv_rms) * nw.w);
    }
}

static __global__ void __launch_bounds__(256) k_nemochonk_mhc3_write(
        const float * __restrict__ mix,
        const float *       streams,
        const float * __restrict__ w_write,
        const float * __restrict__ update,
        float       *       dst,
        int64_t n4_tot) {
    const float m00 = __ldg(&mix[0]), m01 = __ldg(&mix[1]), m02 = __ldg(&mix[2]);
    const float m10 = __ldg(&mix[3]), m11 = __ldg(&mix[4]), m12 = __ldg(&mix[5]);
    const float m20 = __ldg(&mix[6]), m21 = __ldg(&mix[7]), m22 = __ldg(&mix[8]);
    const float ww0 = __ldg(&w_write[0]);
    const float ww1 = __ldg(&w_write[1]);
    const float ww2 = __ldg(&w_write[2]);

    const int64_t stride = int64_t(gridDim.x) * 256;
    for (int64_t i4 = int64_t(blockIdx.x) * 256 + threadIdx.x; i4 < n4_tot; i4 += stride) {
        const float4 * sp = reinterpret_cast<const float4 *>(streams + i4 * 12);
        const float4 f0 = sp[0];
        const float4 f1 = sp[1];
        const float4 f2 = sp[2];
        const float4 u4 = __ldg(reinterpret_cast<const float4 *>(update + i4 * 4));

        const float s0_0 = f0.x, s0_1 = f0.y, s0_2 = f0.z;
        const float s1_0 = f0.w, s1_1 = f1.x, s1_2 = f1.y;
        const float s2_0 = f1.z, s2_1 = f1.w, s2_2 = f2.x;
        const float s3_0 = f2.y, s3_1 = f2.z, s3_2 = f2.w;

        const float4 o0 = make_float4(
            fmaf(ww0, u4.x, fmaf(m02, s0_2, fmaf(m01, s0_1, m00 * s0_0))),
            fmaf(ww1, u4.x, fmaf(m12, s0_2, fmaf(m11, s0_1, m10 * s0_0))),
            fmaf(ww2, u4.x, fmaf(m22, s0_2, fmaf(m21, s0_1, m20 * s0_0))),
            fmaf(ww0, u4.y, fmaf(m02, s1_2, fmaf(m01, s1_1, m00 * s1_0))));
        const float4 o1 = make_float4(
            fmaf(ww1, u4.y, fmaf(m12, s1_2, fmaf(m11, s1_1, m10 * s1_0))),
            fmaf(ww2, u4.y, fmaf(m22, s1_2, fmaf(m21, s1_1, m20 * s1_0))),
            fmaf(ww0, u4.z, fmaf(m02, s2_2, fmaf(m01, s2_1, m00 * s2_0))),
            fmaf(ww1, u4.z, fmaf(m12, s2_2, fmaf(m11, s2_1, m10 * s2_0))));
        const float4 o2 = make_float4(
            fmaf(ww2, u4.z, fmaf(m22, s2_2, fmaf(m21, s2_1, m20 * s2_0))),
            fmaf(ww0, u4.w, fmaf(m02, s3_2, fmaf(m01, s3_1, m00 * s3_0))),
            fmaf(ww1, u4.w, fmaf(m12, s3_2, fmaf(m11, s3_1, m10 * s3_0))),
            fmaf(ww2, u4.w, fmaf(m22, s3_2, fmaf(m21, s3_1, m20 * s3_0))));

        float4 * dp = reinterpret_cast<float4 *>(dst + i4 * 12);
        dp[0] = o0;
        dp[1] = o1;
        dp[2] = o2;
    }
}

// Generic fused dense FP16 LoRA_B + SCALE + ADD for any K <= 64
template <int M_MAX>
static __global__ void __launch_bounds__(128) k_nemochonk_fast_dense_lora_b_generic_scale_add(
        const half  * __restrict__ W,
        const float * __restrict__ A,
        const float * __restrict__ res,
        float       * __restrict__ dst,
        float scale,
        int K, int M, int N,
        int64_t stride_w, int64_t stride_a, int64_t stride_res, int64_t stride_dst) {
    const int tid = threadIdx.x;
    __shared__ float sA[M_MAX][64];
    const int total_a = N * K;
    for (int idx = tid; idx < total_a; idx += 128) {
        const int j = idx / K;
        const int k = idx - j * K;
        sA[j][k] = scale * __ldg(&A[int64_t(j) * stride_a + k]);
    }
    __syncthreads();

    const int row = blockIdx.x * 128 + tid;
    if (row >= M) return;

    const half * w_row = W + int64_t(row) * stride_w;
    float wreg[64];
    for (int k = 0; k < K; ++k) {
        wreg[k] = __half2float(__ldg(&w_row[k]));
    }
    for (int j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(wreg[k], sA[j][k], acc);
        }
        dst[int64_t(j) * stride_dst + row] = __ldg(&res[int64_t(j) * stride_res + row]) + acc;
    }
}

//  (b) Vectorized 8-half/lane K-reduction (e.g. lora_a [K=768/4096, r_exp=4, E]):
template <int NWARPS>
static __global__ void __launch_bounds__(32 * NWARPS) k_nemochonk_fast_f16_mm_id_vec8(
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
    const int nkb = K >> 8;
    for (int c = 0; c < nkb; ++c) {
        const int k_off = (c << 8) + (lane << 3);
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w_row + k_off));
        const float4 x0 = __ldg(reinterpret_cast<const float4 *>(x_row + k_off));
        const float4 x1 = __ldg(reinterpret_cast<const float4 *>(x_row + k_off + 4));
        const float2 w01 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
        const float2 w45 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
        const float2 w67 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
        acc = fmaf(w01.x, __half2float(__float2half_rn(x0.x)), acc);
        acc = fmaf(w01.y, __half2float(__float2half_rn(x0.y)), acc);
        acc = fmaf(w23.x, __half2float(__float2half_rn(x0.z)), acc);
        acc = fmaf(w23.y, __half2float(__float2half_rn(x0.w)), acc);
        acc = fmaf(w45.x, __half2float(__float2half_rn(x1.x)), acc);
        acc = fmaf(w45.y, __half2float(__float2half_rn(x1.y)), acc);
        acc = fmaf(w67.x, __half2float(__float2half_rn(x1.z)), acc);
        acc = fmaf(w67.y, __half2float(__float2half_rn(x1.w)), acc);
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
    // RL_EXACT_K=2 fast-parity path: dispatch exact same 15-bit Split-BF16 WMMA grouped MXFP4 kernel used by baton_step!
    const bool contig_ok = (s1 == M) && (s2 == int64_t(n_used) * M) &&
        ((n_in_slots == 1) ? (s12 == K) : (s11 == K && s12 == int64_t(n_used) * K));
    if (ggml_cuda_rl_exact_k_mode() == 2 && n_tokens >= 8 && (K % 128 == 0) &&
            n_experts > 0 && n_experts <= 512 && int64_t(n_tokens) * n_used <= 65536 && contig_ok) {
        static int32_t          * d_cnt  = nullptr;
        static int32_t          * d_off  = nullptr;
        static int32_t          * d_cur  = nullptr;
        static int32_t          * d_ste  = nullptr;
        static int32_t          * d_inv  = nullptr;
        static nb_moe_tile_desc * d_tls  = nullptr;
        static int32_t          * d_ntls = nullptr;
        static int cap_exp = 0;
        static int cap_e   = 0;
        const int E = n_tokens * n_used;
        if (n_experts > cap_exp) {
            if (d_cnt)  cudaFree(d_cnt);
            if (d_off)  cudaFree(d_off);
            if (d_cur)  cudaFree(d_cur);
            if (!d_ntls) cudaMalloc(&d_ntls, sizeof(int32_t));
            cap_exp = std::max(n_experts, 512);
            cudaMalloc(&d_cnt, size_t(cap_exp)     * sizeof(int32_t));
            cudaMalloc(&d_off, size_t(cap_exp + 1) * sizeof(int32_t));
            cudaMalloc(&d_cur, size_t(cap_exp)     * sizeof(int32_t));
        }
        if (E > cap_e) {
            if (d_ste) cudaFree(d_ste);
            if (d_inv) cudaFree(d_inv);
            if (d_tls) cudaFree(d_tls);
            cap_e = std::max(E, 8192);
            const int cap_t = cap_exp + cap_e / 64 + 4;
            cudaMalloc(&d_ste, size_t(cap_e) * sizeof(int32_t));
            cudaMalloc(&d_inv, size_t(cap_e) * sizeof(int32_t));
            cudaMalloc(&d_tls, size_t(cap_t) * sizeof(nb_moe_tile_desc));
        }
        const int max_tiles = (ids_s1 == n_used)
            ? nemochonk_moe_sort_and_tile(ids, d_cnt, d_off, d_cur, d_ste, d_inv, d_tls, d_ntls, n_experts, n_used, n_tokens, stream)
            : nemochonk_moe_sort_and_tile_strided(ids, d_cnt, d_off, d_cur, d_ste, d_inv, d_tls, d_ntls, n_experts, n_used, n_tokens, ids_s1, stream);
        nemochonk_moe_mxfp4_grouped_fwd(
            W_mxfp4, X_f32, d_ste, d_tls, d_ntls, max_tiles, Y_f32,
            K, M, n_in_slots, n_used, nb01, nb02,
            /*X_is_permuted=*/false, /*Y_is_permuted=*/false, stream);
        return;
    }
    constexpr int NWARPS = 4;
    if (n_tokens >= 8 && n_experts > 0 && n_experts <= 1024 && int64_t(n_tokens) * n_used <= 65536) {
        static int32_t * d_exp_off = nullptr;
        static int32_t * d_exp_cur = nullptr;
        static int32_t * d_order   = nullptr;
        static int cap_exp = 0;
        static int cap_ord = 0;
        const int need_ord = n_tokens * n_used;
        if (n_experts > cap_exp) {
            if (d_exp_off) cudaFree(d_exp_off);
            if (d_exp_cur) cudaFree(d_exp_cur);
            cap_exp = std::max(n_experts, 512);
            cudaMalloc(&d_exp_off, size_t(cap_exp + 1) * sizeof(int32_t));
            cudaMalloc(&d_exp_cur, size_t(cap_exp) * sizeof(int32_t));
        }
        if (need_ord > cap_ord) {
            if (d_order) cudaFree(d_order);
            cap_ord = std::max(need_ord, 8192);
            cudaMalloc(&d_order, size_t(cap_ord) * sizeof(int32_t));
        }
        k_nemochonk_group_ids_by_expert<<<1, 256, 0, stream>>>(
            ids, d_exp_off, d_exp_cur, d_order, n_experts, n_used, n_tokens, ids_s1);
        const dim3 block(32, NWARPS, 1);
        const dim3 grid((unsigned int)((M + NWARPS - 1) / NWARPS), (unsigned int)n_experts, 1);
        k_nemochonk_exact_mxfp4_mm_id_grouped<NWARPS, 8><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(W_mxfp4), X_f32, d_exp_off, d_order, Y_f32,
            K, M, n_experts, n_in_slots, n_used, nb01, nb02, s11, s12, s1, s2);
        return;
    }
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

void nemochonk_fast_f16_mm_id(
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
    if (K <= 64) {
        const dim3 block(256, 1, 1);
        const dim3 grid((unsigned int)((M + 255) / 256), (unsigned int)n_used, (unsigned int)n_tokens);
        k_nemochonk_fast_f16_mm_id_smallk<false><<<grid, block, 0, stream>>>(
            W_f16, X_f32, ids, nullptr, Y_f32, 1.0f,
            K, M, n_experts, n_in_slots, n_used, n_tokens,
            s01, s02, s11, s12, ids_s1, 0, 0, s1, s2);
        return;
    }
    const bool vec8_ok = ((K & 255) == 0)
        && ((s01 & 7) == 0) && ((s02 & 7) == 0)
        && ((s11 & 3) == 0) && ((s12 & 3) == 0)
        && ((((uintptr_t) W_f16) & 15u) == 0)
        && ((((uintptr_t) X_f32) & 15u) == 0);
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((M + NWARPS - 1) / NWARPS), (unsigned int)n_used, (unsigned int)n_tokens);
    if (vec8_ok) {
        k_nemochonk_fast_f16_mm_id_vec8<NWARPS><<<grid, block, 0, stream>>>(
            W_f16, X_f32, ids, Y_f32,
            K, M, n_experts, n_in_slots, n_used, n_tokens,
            s01, s02, s11, s12, ids_s1, s1, s2);
    } else {
        k_nemochonk_exact_f16_mm_id<NWARPS><<<grid, block, 0, stream>>>(
            W_f16, X_f32, ids, Y_f32,
            K, M, n_experts, n_in_slots, n_used, n_tokens,
            s01, s02, s11, s12, ids_s1, s1, s2);
    }
}

void nemochonk_fast_f16_mm_id_scale_add(
        const half * W_f16,
        const float * X_f32,
        const int32_t * ids,
        const float * res_f32,
        float * Y_f32,
        float scale,
        int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
        int64_t s01, int64_t s02,
        int64_t s11, int64_t s12,
        int64_t ids_s1,
        int64_t res_s1, int64_t res_s2,
        int64_t s1, int64_t s2,
        cudaStream_t stream) {
    if (M <= 0 || n_used <= 0 || n_tokens <= 0 || K <= 0) return;
    const dim3 block(256, 1, 1);
    const dim3 grid((unsigned int)((M + 255) / 256), (unsigned int)n_used, (unsigned int)n_tokens);
    k_nemochonk_fast_f16_mm_id_smallk<true><<<grid, block, 0, stream>>>(
        W_f16, X_f32, ids, res_f32, Y_f32, scale,
        K, M, n_experts, n_in_slots, n_used, n_tokens,
        s01, s02, s11, s12, ids_s1, res_s1, res_s2, s1, s2);
}

void nemochonk_fast_dense_lora_a_f16(
        const half * W_f16,
        const float * X_f32,
        float * Y_f32,
        int K, int M, int N,
        int64_t stride_w, int64_t stride_x, int64_t stride_y,
        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool vec8_ok = ((K & 7) == 0)
        && ((stride_w & 7) == 0)
        && ((stride_x & 3) == 0)
        && ((((uintptr_t) W_f16) & 15u) == 0)
        && ((((uintptr_t) X_f32) & 15u) == 0);
    const dim3 block(32, 8, 1);
    if (N == 1) {
        const dim3 grid((unsigned int) M, 1, 1);
        if (vec8_ok) k_nemochonk_fast_dense_lora_a_f16<1, true><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
        else         k_nemochonk_fast_dense_lora_a_f16<1, false><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
    } else if (N <= 4) {
        const dim3 grid((unsigned int) M, 1, 1);
        if (vec8_ok) k_nemochonk_fast_dense_lora_a_f16<4, true><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
        else         k_nemochonk_fast_dense_lora_a_f16<4, false><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
    } else if (N <= 8) {
        const dim3 grid((unsigned int) M, 1, 1);
        if (vec8_ok) k_nemochonk_fast_dense_lora_a_f16<8, true><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
        else         k_nemochonk_fast_dense_lora_a_f16<8, false><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
    } else {
        const dim3 grid((unsigned int)((M + 1) / 2), (unsigned int)((N + 7) / 8), 1);
        if (vec8_ok) k_nemochonk_fast_dense_lora_a_f16_r2<8, true><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
        else         k_nemochonk_fast_dense_lora_a_f16_r2<8, false><<<grid, block, 0, stream>>>(W_f16, X_f32, Y_f32, K, M, N, stride_w, stride_x, stride_y);
    }
}

void nemochonk_fast_dense_lora_b_scale_add(
        const half * W_f16,
        const float * A_f32,
        const float * res_f32,
        float * dst_f32,
        float scale,
        int K, int M, int N,
        int64_t stride_w, int64_t stride_a, int64_t stride_res, int64_t stride_dst,
        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K == 32 && ((stride_w & 7) == 0) && ((((uintptr_t) W_f16) & 15u) == 0)) {
        const dim3 block(64, 1, 1);
        const dim3 grid((unsigned int)((M + 63) / 64), 1, 1);
        if (N <= 8) {
            k_nemochonk_fast_dense_lora_b32_scale_add<8><<<grid, block, 0, stream>>>(
                W_f16, A_f32, res_f32, dst_f32, scale, M, N, stride_w, stride_a, stride_res, stride_dst);
        } else if (N <= 24) {
            k_nemochonk_fast_dense_lora_b32_scale_add<24><<<grid, block, 0, stream>>>(
                W_f16, A_f32, res_f32, dst_f32, scale, M, N, stride_w, stride_a, stride_res, stride_dst);
        } else if (N <= 32) {
            k_nemochonk_fast_dense_lora_b32_scale_add<32><<<grid, block, 0, stream>>>(
                W_f16, A_f32, res_f32, dst_f32, scale, M, N, stride_w, stride_a, stride_res, stride_dst);
        } else if (N <= 48) {
            k_nemochonk_fast_dense_lora_b32_scale_add<48><<<grid, block, 0, stream>>>(
                W_f16, A_f32, res_f32, dst_f32, scale, M, N, stride_w, stride_a, stride_res, stride_dst);
        } else {
            k_nemochonk_fast_dense_lora_b32_scale_add<64><<<grid, block, 0, stream>>>(
                W_f16, A_f32, res_f32, dst_f32, scale, M, N, stride_w, stride_a, stride_res, stride_dst);
        }
        return;
    }
    const dim3 block(128, 1, 1);
    const dim3 grid((unsigned int)((M + 127) / 128), 1, 1);
    if (N <= 8) {
        k_nemochonk_fast_dense_lora_b_generic_scale_add<8><<<grid, block, 0, stream>>>(
            W_f16, A_f32, res_f32, dst_f32, scale, K, M, N, stride_w, stride_a, stride_res, stride_dst);
    } else if (N <= 24) {
        k_nemochonk_fast_dense_lora_b_generic_scale_add<24><<<grid, block, 0, stream>>>(
            W_f16, A_f32, res_f32, dst_f32, scale, K, M, N, stride_w, stride_a, stride_res, stride_dst);
    } else if (N <= 32) {
        k_nemochonk_fast_dense_lora_b_generic_scale_add<32><<<grid, block, 0, stream>>>(
            W_f16, A_f32, res_f32, dst_f32, scale, K, M, N, stride_w, stride_a, stride_res, stride_dst);
    } else if (N <= 48) {
        k_nemochonk_fast_dense_lora_b_generic_scale_add<48><<<grid, block, 0, stream>>>(
            W_f16, A_f32, res_f32, dst_f32, scale, K, M, N, stride_w, stride_a, stride_res, stride_dst);
    } else {
        k_nemochonk_fast_dense_lora_b_generic_scale_add<64><<<grid, block, 0, stream>>>(
            W_f16, A_f32, res_f32, dst_f32, scale, K, M, N, stride_w, stride_a, stride_res, stride_dst);
    }
}

void nemochonk_fast_mhc3_read_rmsnorm(
        const float * w_read,
        const float * streams,
        const float * norm_w,
        float * dst,
        int D, int M, float eps,
        cudaStream_t stream) {
    if (D <= 0 || M <= 0) return;
    const size_t smem_bytes = size_t(D + 8) * sizeof(float);
    k_nemochonk_mhc3_read_rmsnorm<<<(unsigned int) M, 256, smem_bytes, stream>>>(
        w_read, streams, norm_w, dst, D, eps);
}

void nemochonk_fast_mhc3_write(
        const float * mix,
        const float * streams,
        const float * w_write,
        const float * update,
        float * dst,
        int64_t N_tot,
        cudaStream_t stream) {
    if (N_tot <= 0) return;
    const int64_t n4 = N_tot >> 2;
    const unsigned int blocks = (unsigned int) std::min<int64_t>(384, (n4 + 255) / 256);
    k_nemochonk_mhc3_write<<<blocks, 256, 0, stream>>>(
        mix, streams, w_write, update, dst, n4);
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

// ===========================================================================
// Phase 3 Opt (Commit 5): GPU Counting Sort + Grouped MXFP4 Tensor Core MoE
// ===========================================================================

namespace {

static constexpr int NB_MOE_BN = 64;

// Strided-ids variant for ggml MUL_MAT_ID (where ids is a view of argsort with ids_s1 = 512 != n_used = 10)
static __global__ void k_moe_count_experts_strided(
        const int32_t * __restrict__ ids,
        int32_t       * __restrict__ counts,
        int n_tokens, int n_used, int64_t ids_s1, int n_experts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int E = n_tokens * n_used;
    if (i >= E) return;
    const int t = i / n_used;
    const int s = i - t * n_used;
    const int e = ids[int64_t(t) * ids_s1 + s];
    if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1);
}

static __global__ void k_moe_scatter_sort_strided(
        const int32_t * __restrict__ ids,
        int32_t       * __restrict__ cursor,
        int32_t       * __restrict__ sorted_te,
        int32_t       * __restrict__ inv_perm,
        int n_tokens, int n_used, int64_t ids_s1, int n_experts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int E = n_tokens * n_used;
    if (i >= E) return;
    const int t = i / n_used;
    const int s = i - t * n_used;
    const int e = ids[int64_t(t) * ids_s1 + s];
    if (e >= 0 && e < n_experts) {
        const int pos = atomicAdd(&cursor[e], 1);
        sorted_te[pos] = i;
        if (inv_perm) inv_perm[i] = pos;
    }
}

static __global__ void k_moe_count_experts(
        const int32_t * __restrict__ ids,
        int32_t       * __restrict__ counts,
        int E, int n_experts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const int e = ids[i];
    if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1);
}

// Single-block exclusive prefix sum + tile worklist builder (n_experts <= 512)
static __global__ void k_moe_prefix_and_tiles(
        const int32_t    * __restrict__ counts,
        int32_t          * __restrict__ offsets,
        int32_t          * __restrict__ cursor,
        nb_moe_tile_desc * __restrict__ tiles,
        int32_t          * __restrict__ d_n_tiles,
        int n_experts) {
    __shared__ int32_t sm_cnt[512];
    __shared__ int32_t sm_nt[512];
    const int tid = threadIdx.x;
    const int c   = (tid < n_experts) ? counts[tid] : 0;
    sm_cnt[tid] = c;
    sm_nt[tid]  = (c > 0) ? ((c + NB_MOE_BN - 1) / NB_MOE_BN) : 0;
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int toff = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int ce = sm_cnt[e];
            const int nt = sm_nt[e];
            offsets[e] = off;
            cursor[e]  = off;
            for (int ti = 0; ti < nt; ++ti) {
                const int st = ti * NB_MOE_BN;
                const int cn = min(NB_MOE_BN, ce - st);
                tiles[toff++] = { e, off + st, cn };
            }
            off += ce;
        }
        offsets[n_experts] = off;
        d_n_tiles[0]       = toff;
    }
}

static __global__ void k_moe_scatter_sort(
        const int32_t * __restrict__ ids,
        int32_t       * __restrict__ cursor,
        int32_t       * __restrict__ sorted_te,
        int32_t       * __restrict__ inv_perm,
        int E, int n_experts) {
    const int te = blockIdx.x * blockDim.x + threadIdx.x;
    if (te >= E) return;
    const int e = ids[te];
    if (e >= 0 && e < n_experts) {
        const int pos = atomicAdd(&cursor[e], 1);
        sorted_te[pos] = te;
        if (inv_perm) inv_perm[te] = pos;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Pure-register 3-cycle lossless MXFP4 nibble -> BF16 uint16_t (ZERO SMEM bank conflicts, ZERO FP32 casts!)
// Matches kvalues_mxfp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} bit-for-bit!
static __device__ __forceinline__ uint32_t rl_mxfp4_bf16_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    if (m == 0u) return 0u;
    return ((0xFDu + m + uint32_t(m >= 2u)) << 6) | ((nib & 8u) << 12);
}

// Exact lossless E8M0 * 0.5 -> BF16x2 pair (zero FP32->BF16 conversion instruction!)
static __device__ __forceinline__ uint32_t rl_e8m0_to_bf16x2_half_bits(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (uint32_t(x - 1u) << 23);
    const uint32_t d16  = bits >> 16;
    return (d16 << 16) | d16;
}
#endif

// Grouped MXFP4 Forward: BM=64, BN=64, BK=128 (20.5 KB SMEM -> 4 blocks/SM on GB10!),
// 16-thread/row coalesced uint32_t raw loads (68B/row -> ZERO byte-by-byte LDG.E.U8!),
// 15-bit Split-BF16 X (sXhi/sXlo, dual fragXhi/fragXlo -> zero WAW stalls!), pure-register BF16 HMUL2, 2 acc frags (0 spills!).
static inline bool nb_mxfp4_q8_act_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("NB_MXFP4_Q8_ACT");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0 && ggml_cuda_rl_exact_k_mode() != 1;
}

template <bool Q8_ACT = false>
__launch_bounds__(256, 3)
static __global__ void k_nb_mxfp4_grouped_fwd_wmma(
        const uint8_t          * __restrict__ W_bytes,
        const float            * __restrict__ X_f32,
        const int32_t          * __restrict__ sorted_te,
        const nb_moe_tile_desc * __restrict__ tiles,
        const int32_t          * __restrict__ d_n_tiles,
        float                  * __restrict__ Y_f32,
        int K, int M, int n_in_slots, int n_used,
        size_t nb01, size_t nb02,
        bool X_is_permuted, bool Y_is_permuted) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= d_n_tiles[0]) return;

    const nb_moe_tile_desc tile = tiles[tile_idx];
    const int m0 = blockIdx.x * 64;
    if (m0 >= M || tile.cnt <= 0) return;

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;

    __shared__ int32_t s_te[64];
    __shared__ int32_t s_xrow[64];
    if (tid < tile.cnt) {
        const int pos = tile.start + tid;
        if (X_is_permuted && Y_is_permuted) {
            s_te[tid]   = pos;
            s_xrow[tid] = pos;
        } else {
            const int te = sorted_te[pos];
            s_te[tid]   = Y_is_permuted ? pos : te;
            s_xrow[tid] = X_is_permuted ? pos : ((n_in_slots == 1) ? (te / n_used) : te);
        }
    } else if (tid < 64) {
        s_te[tid]   = -1;
        s_xrow[tid] = -1;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    union smem_u {
        struct {
            uint32_t      sRaw[2][64][18]; //  9.0 KB: double-buffered coalesced 68B/row raw loads!
            __nv_bfloat16 sW[64][72];      //  9.0 KB: +8 BF16 padding -> ZERO 16-way bank conflicts!
            __nv_bfloat16 sXhi[32][72];    //  4.5 KB: +8 BF16 padding -> ZERO 16-way bank conflicts!
            __nv_bfloat16 sXlo[32][72];    //  4.5 KB: +8 BF16 padding -> 15-bit Split-BF16 exact!
        } tile;                            // 27.0 KB total -> 3 blocks/SM (768 thr/SM) + DRAM overlap!
        float sOut[32][64];                //  8.0 KB: reused across token-halves
    };
    __shared__ smem_u sm;

    const int wn = warp_id >> 2; // 0..1
    const int wm = warp_id & 3;  // 0..3 (16 M-cols each -> 64 M-cols total)
    const bool has_hi = (tile.cnt > 32);
    const bool wn_act = (wn * 16 < tile.cnt);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> a0, a1; // lo32, hi32 (ONLY 2 acc frags -> 0 spills!)
    wmma::fill_fragment(a0, 0.0f);
    wmma::fill_fragment(a1, 0.0f);

    const uint8_t * exp_base = W_bytes + size_t(tile.exp_id) * nb02;
    const int n_kb = K >> 5;
    const bool u32_aligned = ((nb01 & 3u) == 0u) && ((((uintptr_t) exp_base) & 3u) == 0u);

    const int hw_id  = tid >> 4; // 0..15
    const int hw_l   = tid & 15; // 0..15
    const int w_row  = tid >> 2;       // 0..63
    const int w_blk  = (tid >> 1) & 1; // 0..1
    const int w_half = tid & 1;        // 0..1
    const int x_tok  = tid >> 3;       // 0..31
    const int x_koff = (tid & 7) << 3; // 0, 8, ..., 56

    auto load_sraw = [&](int buf, int kb_start) {
        const int r_blk = min(4, n_kb - kb_start);
        const bool f4   = (r_blk == 4) && u32_aligned;
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            const int row = pp * 16 + hw_id;
            const int gm  = m0 + row;
            if (gm < M) {
                const uint8_t * rp = exp_base + size_t(gm) * nb01 + size_t(kb_start) * 17;
                if (f4) {
                    const uint32_t * ru = reinterpret_cast<const uint32_t *>(rp);
                    sm.tile.sRaw[buf][row][hw_l] = __ldg(&ru[hw_l]);
                    if (hw_l == 0) sm.tile.sRaw[buf][row][16] = __ldg(&ru[16]);
                } else {
                    const int nbytes = r_blk * 17;
                    uint8_t * dst_b = reinterpret_cast<uint8_t *>(sm.tile.sRaw[buf][row]);
                    for (int bi = hw_l; bi < nbytes; bi += 16) dst_b[bi] = __ldg(&rp[bi]);
                }
            }
        }
    };

    // Prefetch first 4-block weight tile into sRaw[0] (shares initial s_te/s_xrow barrier!)
    if (0 < n_kb) load_sraw(0, 0);
    __syncthreads();

    int cur_buf = 0;
    for (int kb0 = 0; kb0 < n_kb; kb0 += 4) {
        const int rem_blk = min(4, n_kb - kb0);
        const int n_sub   = (rem_blk + 1) >> 1;
        const int next_kb = kb0 + 4;
        const int nxt_buf = cur_buf ^ 1;

        for (int sub = 0; sub < n_sub; ++sub) {
            const int gk = (kb0 << 5) + (sub << 6) + x_koff;

            // Load lo32 tokens into bank-conflict-free sXhi/sXlo
            {
                const int xrow = (x_tok < tile.cnt) ? s_xrow[x_tok] : -1;
                __nv_bfloat162 * shi2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sXhi[x_tok][x_koff]);
                __nv_bfloat162 * slo2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sXlo[x_tok][x_koff]);
                float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (xrow >= 0 && gk < K) {
                    const float * xp = X_f32 + size_t(xrow) * K + gk;
                    v0 = __ldg(reinterpret_cast<const float4 *>(xp + 0));
                    v1 = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                }
                if constexpr (Q8_ACT) {
                    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    const float d = amax * (1.0f / 127.0f);
                    if (d > 1.17549435e-38f) {
                        v0.x = d * roundf(v0.x / d); v0.y = d * roundf(v0.y / d);
                        v0.z = d * roundf(v0.z / d); v0.w = d * roundf(v0.w / d);
                        v1.x = d * roundf(v1.x / d); v1.y = d * roundf(v1.y / d);
                        v1.z = d * roundf(v1.z / d); v1.w = d * roundf(v1.w / d);
                    } else {
                        v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                if (xrow >= 0 && gk < K) {
                    const __nv_bfloat162 h00 = __floats2bfloat162_rn(v0.x, v0.y);
                    const __nv_bfloat162 h01 = __floats2bfloat162_rn(v0.z, v0.w);
                    const __nv_bfloat162 h10 = __floats2bfloat162_rn(v1.x, v1.y);
                    const __nv_bfloat162 h11 = __floats2bfloat162_rn(v1.z, v1.w);
                    const float2 f00 = __bfloat1622float2(h00);
                    const float2 f01 = __bfloat1622float2(h01);
                    const float2 f10 = __bfloat1622float2(h10);
                    const float2 f11 = __bfloat1622float2(h11);
                    shi2[0] = h00; shi2[1] = h01; shi2[2] = h10; shi2[3] = h11;
                    slo2[0] = __floats2bfloat162_rn(v0.x - f00.x, v0.y - f00.y);
                    slo2[1] = __floats2bfloat162_rn(v0.z - f01.x, v0.w - f01.y);
                    slo2[2] = __floats2bfloat162_rn(v1.x - f10.x, v1.y - f10.y);
                    slo2[3] = __floats2bfloat162_rn(v1.z - f11.x, v1.w - f11.y);
                } else {
                    const __nv_bfloat162 bz2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
                    for (int c = 0; c < 4; ++c) { shi2[c] = bz2; slo2[c] = bz2; }
                }
            }

            // Pure-register MXFP4 -> BF16 dequant from SMEM sRaw[cur_buf] into bank-conflict-free sW[64][72]
            const int gm     = m0 + w_row;
            const int kb_loc = sub * 2 + w_blk;
            __nv_bfloat162 * sw_dst2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sW[w_row][(w_blk << 5) + (w_half << 3)]);
            if (gm < M && kb_loc < rem_blk) {
                const uint8_t * bp = reinterpret_cast<const uint8_t *>(sm.tile.sRaw[cur_buf][w_row]) + kb_loc * 17;
                const uint32_t d_bits = rl_e8m0_to_bf16x2_half_bits(bp[0]);
                const __nv_bfloat162 d2 = *reinterpret_cast<const __nv_bfloat162 *>(&d_bits);
                const uint8_t * qp = bp + 1 + (w_half << 3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint8_t q0 = qp[2 * j + 0];
                    const uint8_t q1 = qp[2 * j + 1];
                    const uint32_t p_lo = rl_mxfp4_bf16_bits(q0 & 0xFu) | (rl_mxfp4_bf16_bits(q1 & 0xFu) << 16);
                    const uint32_t p_hi = rl_mxfp4_bf16_bits(q0 >> 4)   | (rl_mxfp4_bf16_bits(q1 >> 4)   << 16);
                    sw_dst2[j]     = __hmul2(d2, *reinterpret_cast<const __nv_bfloat162 *>(&p_lo));
                    sw_dst2[j + 8] = __hmul2(d2, *reinterpret_cast<const __nv_bfloat162 *>(&p_hi));
                }
            } else {
                const __nv_bfloat162 bz2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
                for (int j = 0; j < 4; ++j) { sw_dst2[j] = bz2; sw_dst2[j + 8] = bz2; }
            }
            __syncthreads();

            // Overlap NEXT kb0+4 weight DRAM prefetch into sRaw[nxt_buf] while Tensor Cores crunch last sub!
            if (sub == n_sub - 1 && next_kb < n_kb) {
                load_sraw(nxt_buf, next_kb);
            }

            if (wn_act) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fragXhi, fragXlo;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fragW;
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::load_matrix_sync(fragW,   &sm.tile.sW[wm * 16][ks],   72);
                    wmma::load_matrix_sync(fragXhi, &sm.tile.sXhi[wn * 16][ks], 72);
                    wmma::load_matrix_sync(fragXlo, &sm.tile.sXlo[wn * 16][ks], 72);
                    wmma::mma_sync(a0, fragXhi, fragW, a0);
                    wmma::mma_sync(a0, fragXlo, fragW, a0);
                }
            }
            __syncthreads();

            if (has_hi) {
                const int tok = 32 + x_tok;
                const int xrow = (tok < tile.cnt) ? s_xrow[tok] : -1;
                __nv_bfloat162 * shi2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sXhi[x_tok][x_koff]);
                __nv_bfloat162 * slo2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sXlo[x_tok][x_koff]);
                float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (xrow >= 0 && gk < K) {
                    const float * xp = X_f32 + size_t(xrow) * K + gk;
                    v0 = __ldg(reinterpret_cast<const float4 *>(xp + 0));
                    v1 = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                }
                if constexpr (Q8_ACT) {
                    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    const float d = amax * (1.0f / 127.0f);
                    if (d > 1.17549435e-38f) {
                        v0.x = d * roundf(v0.x / d); v0.y = d * roundf(v0.y / d);
                        v0.z = d * roundf(v0.z / d); v0.w = d * roundf(v0.w / d);
                        v1.x = d * roundf(v1.x / d); v1.y = d * roundf(v1.y / d);
                        v1.z = d * roundf(v1.z / d); v1.w = d * roundf(v1.w / d);
                    } else {
                        v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                if (xrow >= 0 && gk < K) {
                    const __nv_bfloat162 h00 = __floats2bfloat162_rn(v0.x, v0.y);
                    const __nv_bfloat162 h01 = __floats2bfloat162_rn(v0.z, v0.w);
                    const __nv_bfloat162 h10 = __floats2bfloat162_rn(v1.x, v1.y);
                    const __nv_bfloat162 h11 = __floats2bfloat162_rn(v1.z, v1.w);
                    const float2 f00 = __bfloat1622float2(h00);
                    const float2 f01 = __bfloat1622float2(h01);
                    const float2 f10 = __bfloat1622float2(h10);
                    const float2 f11 = __bfloat1622float2(h11);
                    shi2[0] = h00; shi2[1] = h01; shi2[2] = h10; shi2[3] = h11;
                    slo2[0] = __floats2bfloat162_rn(v0.x - f00.x, v0.y - f00.y);
                    slo2[1] = __floats2bfloat162_rn(v0.z - f01.x, v0.w - f01.y);
                    slo2[2] = __floats2bfloat162_rn(v1.x - f10.x, v1.y - f10.y);
                    slo2[3] = __floats2bfloat162_rn(v1.z - f11.x, v1.w - f11.y);
                } else {
                    const __nv_bfloat162 bz2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
                    for (int c = 0; c < 4; ++c) { shi2[c] = bz2; slo2[c] = bz2; }
                }
                __syncthreads();
                if (32 + wn * 16 < tile.cnt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fragXhi, fragXlo;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fragW;
#pragma unroll
                    for (int ks = 0; ks < 64; ks += 16) {
                        wmma::load_matrix_sync(fragW,   &sm.tile.sW[wm * 16][ks],   72);
                        wmma::load_matrix_sync(fragXhi, &sm.tile.sXhi[wn * 16][ks], 72);
                        wmma::load_matrix_sync(fragXlo, &sm.tile.sXlo[wn * 16][ks], 72);
                        wmma::mma_sync(a1, fragXhi, fragW, a1);
                        wmma::mma_sync(a1, fragXlo, fragW, a1);
                    }
                }
                __syncthreads();
            }
        }
        cur_buf = nxt_buf;
    }

    auto flush_h = [&](int tok_off, int cnt_h,
                       const wmma::fragment<wmma::accumulator, 16, 16, 16, float> & f) {
        wmma::store_matrix_sync(&sm.sOut[wn * 16][wm * 16], f, 64, wmma::mem_row_major);
        __syncthreads();
        const bool m_full = (m0 + 64 <= M);
        for (int n_loc = warp_id; n_loc < cnt_h; n_loc += 8) {
            float * yd = Y_f32 + size_t(s_te[tok_off + n_loc]) * M + m0;
            if (m_full) {
                if (lane < 16) reinterpret_cast<float4 *>(yd)[lane] = reinterpret_cast<const float4 *>(&sm.sOut[n_loc][lane * 4])[0];
            } else {
                if (m0 + lane < M)      yd[lane]      = sm.sOut[n_loc][lane];
                if (m0 + lane + 32 < M) yd[lane + 32] = sm.sOut[n_loc][lane + 32];
            }
        }
        __syncthreads();
    };

    flush_h(0, min(32, tile.cnt), a0);
    if (has_hi) flush_h(32, tile.cnt - 32, a1);
#else
    __syncthreads();
    const uint8_t * exp_base = W_bytes + size_t(tile.exp_id) * nb02;
    const int n_kb = K >> 5;
    for (int m_loc = warp_id; m_loc < 64; m_loc += 8) {
        const int gm = m0 + m_loc;
        if (gm >= M) continue;
        const block_mxfp4 * w_row_p = reinterpret_cast<const block_mxfp4 *>(exp_base + size_t(gm) * nb01);
        for (int n_loc = 0; n_loc < tile.cnt; ++n_loc) {
            const float * xr = X_f32 + size_t(s_xrow[n_loc]) * K;
            float acc = 0.0f;
            for (int kb = lane; kb < n_kb; kb += 32) {
                const block_mxfp4 blk = w_row_p[kb];
                const float d = rl_e8m0_to_fp32_half(blk.e);
                const float * xb = xr + (kb << 5);
                float bs = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = blk.qs[j];
                    bs = fmaf(rl_mxfp4_val(q & 0xFu), xb[j],      bs);
                    bs = fmaf(rl_mxfp4_val(q >> 4),   xb[j + 16], bs);
                }
                acc = fmaf(d, bs, acc);
            }
            const float s = warp_sum_f32(acc);
            if (lane == 0) Y_f32[size_t(s_te[n_loc]) * M + gm] = s;
        }
    }
#endif
}

// Grouped MXFP4 Backward: BK_OUT=128 (4 blocks = 68B/row, 16-thread coalesced uint32_t load into 2.3 KB sRaw!),
// BN=64, BM_RED=32, 8 warps = 256 threads, 16 KB SMEM (6 blocks/SM!), 4 acc frags (0 spills!), pure-register BF16 HMUL2!
__launch_bounds__(256)
static __global__ void k_nb_mxfp4_grouped_bwd_wmma(
        const uint8_t          * __restrict__ W_bytes,
        const float            * __restrict__ dY_f32,
        const int32_t          * __restrict__ sorted_te,
        const nb_moe_tile_desc * __restrict__ tiles,
        const int32_t          * __restrict__ d_n_tiles,
        float                  * __restrict__ dX_f32,
        int K, int M, int n_used,
        size_t nb01, size_t nb02,
        bool accumulate_to_shared_slot,
        bool dY_is_permuted, bool dX_is_permuted) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= d_n_tiles[0]) return;

    const nb_moe_tile_desc tile = tiles[tile_idx];
    const int kb0 = blockIdx.x * 4;
    const int k0  = kb0 << 5; // 128 K-cols per block!
    if (k0 >= K || tile.cnt <= 0) return;

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;

    __shared__ int32_t s_dyrow[64];
    __shared__ int32_t s_dxrow[64];
    if (tid < tile.cnt) {
        const int pos = tile.start + tid;
        if (dY_is_permuted && dX_is_permuted && !accumulate_to_shared_slot) {
            s_dyrow[tid] = pos;
            s_dxrow[tid] = pos;
        } else {
            const int te = sorted_te[pos];
            s_dyrow[tid] = dY_is_permuted ? pos : te;
            s_dxrow[tid] = accumulate_to_shared_slot ? (te / n_used) : (dX_is_permuted ? pos : te);
        }
    } else if (tid < 64) {
        s_dyrow[tid] = -1;
        s_dxrow[tid] = -1;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    union smem_u {
        struct {
            uint32_t      sRaw[2][32][18]; // 4.6 KB: double-buffered coalesced 68B/row raw loads!
            __nv_bfloat16 sW[32][136];     // 8.5 KB: +8 BF16 padding -> ZERO 16-way bank conflicts!
            __nv_bfloat16 sDY[64][40];     // 5.0 KB: +8 BF16 padding -> ZERO 8-way bank conflicts!
        } tile;                            // 18.1 KB total -> 5 blocks/SM + DRAM overlap!
        float sOut[32][128];               // 16.0 KB
    };
    __shared__ smem_u sm;

    const int wn = warp_id >> 2; // 0..1
    const int wk = warp_id & 3;  // 0..3

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc00, acc01, acc10, acc11;
    wmma::fill_fragment(acc00, 0.0f);
    wmma::fill_fragment(acc01, 0.0f);
    wmma::fill_fragment(acc10, 0.0f);
    wmma::fill_fragment(acc11, 0.0f);

    const uint8_t * exp_base = W_bytes + size_t(tile.exp_id) * nb02;
    const int n_kb = K >> 5;
    const int rem_blk = min(4, n_kb - kb0);
    const bool full4  = (rem_blk == 4) && ((nb01 & 3u) == 0u) && ((((uintptr_t) exp_base) & 3u) == 0u);
    const bool has_hi = (tile.cnt > 32);
    const bool wn_act = (wn * 16 < tile.cnt);
    const bool hi_act = (32 + wn * 16 < tile.cnt);

    const int hw_id  = tid >> 4; // 0..15 (2 passes -> 32 rows!)
    const int hw_l   = tid & 15; // 0..15
    const int w_row  = tid >> 3;        // 0..31
    const int w_blk  = (tid >> 1) & 3;  // 0..3
    const int w_half = tid & 1;         // 0..1
    const int dy_tok = tid >> 2;        // 0..63
    const int dy_mo  = (tid & 3) << 3;  // 0, 8, 16, 24

    auto load_sraw_bwd = [&](int buf, int m_start) {
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
            const int row = pp * 16 + hw_id;
            const int gm  = m_start + row;
            if (gm < M) {
                const uint8_t * rp = exp_base + size_t(gm) * nb01 + size_t(kb0) * 17;
                if (full4) {
                    const uint32_t * ru = reinterpret_cast<const uint32_t *>(rp);
                    sm.tile.sRaw[buf][row][hw_l] = __ldg(&ru[hw_l]);
                    if (hw_l == 0) sm.tile.sRaw[buf][row][16] = __ldg(&ru[16]);
                } else {
                    const int nbytes = rem_blk * 17;
                    uint8_t * dst_b = reinterpret_cast<uint8_t *>(sm.tile.sRaw[buf][row]);
                    for (int bi = hw_l; bi < nbytes; bi += 16) dst_b[bi] = __ldg(&rp[bi]);
                }
            }
        }
    };

    // Prefetch m0=0 into sRaw[0] (shares initial s_dyrow/s_dxrow barrier -> saves 1 barrier/iter!)
    if (0 < M) load_sraw_bwd(0, 0);
    __syncthreads();

    int cur_buf = 0;
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int nxt_buf = cur_buf ^ 1;

        // 1) Load dY[0..tile.cnt-1, m0..m0+31] into bank-conflict-free sDY[64][40]
        const int dyrow = (dy_tok < tile.cnt) ? s_dyrow[dy_tok] : -1;
        __nv_bfloat162 * sdy_dst2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sDY[dy_tok][dy_mo]);
        if (dyrow >= 0 && m0 + dy_mo < M) {
            const float * yp = dY_f32 + size_t(dyrow) * M + m0 + dy_mo;
            const float4 v0 = __ldg(reinterpret_cast<const float4 *>(yp));
            const float4 v1 = __ldg(reinterpret_cast<const float4 *>(yp + 4));
            sdy_dst2[0] = __floats2bfloat162_rn(v0.x, v0.y);
            sdy_dst2[1] = __floats2bfloat162_rn(v0.z, v0.w);
            sdy_dst2[2] = __floats2bfloat162_rn(v1.x, v1.y);
            sdy_dst2[3] = __floats2bfloat162_rn(v1.z, v1.w);
        } else if (dy_tok < (has_hi ? 64 : 32)) {
            const __nv_bfloat162 bz2 = __floats2bfloat162_rn(0.0f, 0.0f);
            sdy_dst2[0] = bz2; sdy_dst2[1] = bz2; sdy_dst2[2] = bz2; sdy_dst2[3] = bz2;
        }

        // 2) Pure-register 4-block MXFP4 -> BF16 dequant from SMEM sRaw[cur_buf] into bank-conflict-free sW[32][136]
        const int gm = m0 + w_row;
        __nv_bfloat162 * sw_dst2 = reinterpret_cast<__nv_bfloat162 *>(&sm.tile.sW[w_row][(w_blk << 5) + (w_half << 3)]);
        if (gm < M && w_blk < rem_blk) {
            const uint8_t * bp = reinterpret_cast<const uint8_t *>(sm.tile.sRaw[cur_buf][w_row]) + w_blk * 17;
            const uint32_t d_bits = rl_e8m0_to_bf16x2_half_bits(bp[0]);
            const __nv_bfloat162 d2 = *reinterpret_cast<const __nv_bfloat162 *>(&d_bits);
            const uint8_t * qp = bp + 1 + (w_half << 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t q0 = qp[2 * j + 0];
                const uint8_t q1 = qp[2 * j + 1];
                const uint32_t p_lo = rl_mxfp4_bf16_bits(q0 & 0xFu) | (rl_mxfp4_bf16_bits(q1 & 0xFu) << 16);
                const uint32_t p_hi = rl_mxfp4_bf16_bits(q0 >> 4)   | (rl_mxfp4_bf16_bits(q1 >> 4)   << 16);
                sw_dst2[j]     = __hmul2(d2, *reinterpret_cast<const __nv_bfloat162 *>(&p_lo));
                sw_dst2[j + 8] = __hmul2(d2, *reinterpret_cast<const __nv_bfloat162 *>(&p_hi));
            }
        } else {
            const __nv_bfloat162 bz2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) { sw_dst2[j] = bz2; sw_dst2[j + 8] = bz2; }
        }
        __syncthreads();

        // 3) Overlap NEXT m0+32 weight DRAM prefetch into sRaw[nxt_buf] while Tensor Cores crunch!
        if (m0 + 32 < M) {
            load_sraw_bwd(nxt_buf, m0 + 32);
        }

        if (wn_act) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fragDY0, fragDY1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fragW0, fragW1;
#pragma unroll
            for (int ms = 0; ms < 32; ms += 16) {
                wmma::load_matrix_sync(fragW0,  &sm.tile.sW[ms][wk * 32 + 0],  136);
                wmma::load_matrix_sync(fragW1,  &sm.tile.sW[ms][wk * 32 + 16], 136);
                wmma::load_matrix_sync(fragDY0, &sm.tile.sDY[wn * 16][ms], 40);
                wmma::mma_sync(acc00, fragDY0, fragW0, acc00);
                wmma::mma_sync(acc01, fragDY0, fragW1, acc01);
                if (hi_act) {
                    wmma::load_matrix_sync(fragDY1, &sm.tile.sDY[32 + wn * 16][ms], 40);
                    wmma::mma_sync(acc10, fragDY1, fragW0, acc10);
                    wmma::mma_sync(acc11, fragDY1, fragW1, acc11);
                }
            }
        }
        __syncthreads();
        cur_buf = nxt_buf;
    }

    const bool k_full = (k0 + 128 <= K);
    wmma::store_matrix_sync(&sm.sOut[wn * 16][wk * 32 + 0],  acc00, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.sOut[wn * 16][wk * 32 + 16], acc01, 128, wmma::mem_row_major);
    __syncthreads();

    const int cnt0 = min(32, tile.cnt);
    for (int n_loc = warp_id; n_loc < cnt0; n_loc += 8) {
        const size_t base = size_t(s_dxrow[n_loc]) * K + k0;
        if (!accumulate_to_shared_slot && k_full) {
            reinterpret_cast<float4 *>(dX_f32 + base)[lane] = reinterpret_cast<const float4 *>(&sm.sOut[n_loc][lane * 4])[0];
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int kl = c * 32 + lane;
                if (k0 + kl < K) {
                    if (accumulate_to_shared_slot) atomicAdd(&dX_f32[base + kl], sm.sOut[n_loc][kl]);
                    else                           dX_f32[base + kl] = sm.sOut[n_loc][kl];
                }
            }
        }
    }

    if (has_hi) {
        __syncthreads();
        wmma::store_matrix_sync(&sm.sOut[wn * 16][wk * 32 + 0],  acc10, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm.sOut[wn * 16][wk * 32 + 16], acc11, 128, wmma::mem_row_major);
        __syncthreads();
        const int cnt1 = tile.cnt - 32;
        for (int n_loc = warp_id; n_loc < cnt1; n_loc += 8) {
            const size_t base = size_t(s_dxrow[32 + n_loc]) * K + k0;
            if (!accumulate_to_shared_slot && k_full) {
                reinterpret_cast<float4 *>(dX_f32 + base)[lane] = reinterpret_cast<const float4 *>(&sm.sOut[n_loc][lane * 4])[0];
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int kl = c * 32 + lane;
                    if (k0 + kl < K) {
                        if (accumulate_to_shared_slot) atomicAdd(&dX_f32[base + kl], sm.sOut[n_loc][kl]);
                        else                           dX_f32[base + kl] = sm.sOut[n_loc][kl];
                    }
                }
            }
        }
    }
#else
    __syncthreads();
    const uint8_t * exp_base = W_bytes + size_t(tile.exp_id) * nb02;
    const int q_byte_idx = lane & 15;
    const int q_shift    = (lane >= 16) ? 4 : 0;
    for (int b = 0; b < 4; ++b) {
        const int kb = kb0 + b;
        if ((kb << 5) >= K) break;
        for (int n_loc = warp_id; n_loc < tile.cnt; n_loc += 8) {
            const float * dyr = dY_f32 + size_t(s_dyrow[n_loc]) * M;
            float acc = 0.0f;
            for (int m = 0; m < M; ++m) {
                const float dy = dyr[m];
                if (dy == 0.0f) continue;
                const block_mxfp4 * blk = reinterpret_cast<const block_mxfp4 *>(exp_base + size_t(m) * nb01) + kb;
                const float d = rl_e8m0_to_fp32_half(blk->e);
                acc = fmaf(dy, d * rl_mxfp4_val((blk->qs[q_byte_idx] >> q_shift) & 0xFu), acc);
            }
            const int gk = (kb << 5) + lane;
            const size_t base = size_t(s_dxrow[n_loc]) * K + gk;
            if (accumulate_to_shared_slot) atomicAdd(&dX_f32[base], acc);
            else                           dX_f32[base] = acc;
        }
    }
#endif
}

static __device__ __forceinline__ float nb_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

// ===========================================================================
// Fast Coalesced float4 + Register-Resident Grouped 3D MoE LoRA (Zero Register Spills!)
// ALL 4 kernels use block=256 (1024 cols/block, grid.y = ceil(dim/1024)) -> 4x SM blocks + 0 spills!
// ===========================================================================

// Step 1: tmp[pos, ri] = X[xrow, :] @ A[e, ri, :]^T (grid=(n_experts, ceil(K/1024)), block=256!)
// Uses 4-token double-buffered SMEM reduction -> 0.25 barriers/token!
template <int MAX_R>
__launch_bounds__(256)
static __global__ void k_nb_moe_lora_grp_fwd_a_vec4(
        const half    * __restrict__ A_f16,
        const float   * __restrict__ X_f32,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_te,
        float         * __restrict__ tmp, // [E, r] indexed by sorted pos!
        int K, int r, int n_in_slots, int n_used, bool X_is_permuted, bool multi_chunk) {
    const int e = blockIdx.x;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int k4     = (blockIdx.y * 256 + tid) << 2;

    const half * a_exp = A_f16 + size_t(e) * r * K;
    float4 av[MAX_R];
#pragma unroll
    for (int ri = 0; ri < MAX_R; ++ri) {
        if (ri < r && k4 < K) {
            const half * ap = a_exp + size_t(ri) * K + k4;
            const half2 h0 = __ldg(reinterpret_cast<const half2 *>(ap));
            const half2 h1 = __ldg(reinterpret_cast<const half2 *>(ap + 2));
            av[ri] = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        } else {
            av[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float sm[2][4][8][MAX_R];
    int buf = 0;

    for (int pos0 = start; pos0 < end; pos0 += 4) {
        const int nb = min(4, end - pos0);
        for (int b = 0; b < nb; ++b) {
            const int pos = pos0 + b;
            const int xrow = X_is_permuted ? pos : ((n_in_slots == 1) ? (sorted_te[pos] / n_used) : sorted_te[pos]);
            const float4 xv = (k4 < K) ? __ldg(reinterpret_cast<const float4 *>(X_f32 + size_t(xrow) * K + k4))
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (ri >= r) break;
                float s = av[ri].x * xv.x + av[ri].y * xv.y + av[ri].z * xv.z + av[ri].w * xv.w;
                s = warp_sum_f32(s);
                if (lane == 0) sm[buf][b][warp][ri] = s;
            }
        }
        __syncthreads();
        if (warp < nb && lane < r) {
            const int pos = pos0 + warp;
            float tot = sm[buf][warp][0][lane] + sm[buf][warp][1][lane] + sm[buf][warp][2][lane] + sm[buf][warp][3][lane]
                      + sm[buf][warp][4][lane] + sm[buf][warp][5][lane] + sm[buf][warp][6][lane] + sm[buf][warp][7][lane];
            if (multi_chunk) atomicAdd(&tmp[size_t(pos) * r + lane], tot);
            else             tmp[size_t(pos) * r + lane] = tot;
        }
        buf ^= 1;
    }
}

// Step 2: Y[yrow, m4] += scale * tmp[pos, :] @ B[e, m4, :]^T
// Optionally fuses ReLU^2 clamp (writing A_relu2_out), BF16 cache save (Y_bf16_cache),
// AND next-stage down_exps LoRA A projection (next_A_f16 -> next_lora_tmp) with 4-token batched SMEM reduction!
template <int MAX_R>
__launch_bounds__(256)
static __global__ void k_nb_moe_lora_grp_fwd_b_vec4(
        const half    * __restrict__ B_f16,
        const float   * __restrict__ tmp,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_te,
        float         * __restrict__ Y_f32,
        float         * __restrict__ A_relu2_out,
        __nv_bfloat16 * __restrict__ Y_bf16_cache,
        const half    * __restrict__ next_A_f16,
        float         * __restrict__ next_lora_tmp,
        int M, int r, int next_r, float scale, float relu_clamp,
        bool Y_is_permuted, bool next_multi_chunk) {
    const int e = blockIdx.x;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m4   = (blockIdx.y * 256 + tid) << 2;
    const bool valid = (m4 < M);
    const bool do_next = (next_A_f16 != nullptr && next_lora_tmp != nullptr && A_relu2_out != nullptr && next_r > 0);
    if (!do_next && !valid) return;

    const half * b_exp = B_f16 + size_t(e) * M * r;
    float4 bv[MAX_R];
#pragma unroll
    for (int ri = 0; ri < MAX_R; ++ri) {
        if (ri < r && valid) {
            bv[ri] = make_float4(
                scale * __half2float(__ldg(&b_exp[size_t(m4 + 0) * r + ri])),
                scale * __half2float(__ldg(&b_exp[size_t(m4 + 1) * r + ri])),
                scale * __half2float(__ldg(&b_exp[size_t(m4 + 2) * r + ri])),
                scale * __half2float(__ldg(&b_exp[size_t(m4 + 3) * r + ri])));
        } else {
            bv[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float4 na_v[MAX_R];
    if (do_next) {
        const half * na_exp = next_A_f16 + size_t(e) * next_r * M;
#pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (ri < next_r && valid) {
                const half * ap = na_exp + size_t(ri) * M + m4;
                const half2 h0 = __ldg(reinterpret_cast<const half2 *>(ap));
                const half2 h1 = __ldg(reinterpret_cast<const half2 *>(ap + 2));
                na_v[ri] = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
            } else {
                na_v[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    auto relu2_fn = [relu_clamp] __device__ (float xv) -> float {
        if (xv <= 0.0f) return 0.0f;
        if (relu_clamp > 0.0f) { const float z = relu_clamp * nb_fast_tanhf(xv / relu_clamp); return z * z; }
        return xv * xv;
    };

    if (!do_next) {
        for (int pos = start; pos < end; ++pos) {
            const int yrow = Y_is_permuted ? pos : sorted_te[pos];
            const float * tr = tmp + size_t(pos) * r;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (ri >= r) break;
                const float tv = tr[ri];
                acc.x = fmaf(tv, bv[ri].x, acc.x);
                acc.y = fmaf(tv, bv[ri].y, acc.y);
                acc.z = fmaf(tv, bv[ri].z, acc.z);
                acc.w = fmaf(tv, bv[ri].w, acc.w);
            }
            float4 * yp = reinterpret_cast<float4 *>(Y_f32 + size_t(yrow) * M + m4);
            float4 cur = *yp;
            cur.x += acc.x; cur.y += acc.y; cur.z += acc.z; cur.w += acc.w;
            if (Y_bf16_cache) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                __nv_bfloat162 b0 = __floats2bfloat162_rn(cur.x, cur.y);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(cur.z, cur.w);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t *>(&b0);
                packed.y = *reinterpret_cast<const uint32_t *>(&b1);
                *reinterpret_cast<uint2 *>(Y_bf16_cache + size_t(yrow) * M + m4) = packed;
#else
                __nv_bfloat16 * dst_b = Y_bf16_cache + size_t(yrow) * M + m4;
                dst_b[0] = __float2bfloat16_rn(cur.x); dst_b[1] = __float2bfloat16_rn(cur.y);
                dst_b[2] = __float2bfloat16_rn(cur.z); dst_b[3] = __float2bfloat16_rn(cur.w);
#endif
            }
            if (A_relu2_out) {
                *reinterpret_cast<float4 *>(A_relu2_out + size_t(yrow) * M + m4) =
                    make_float4(relu2_fn(cur.x), relu2_fn(cur.y), relu2_fn(cur.z), relu2_fn(cur.w));
                if (!Y_bf16_cache) *yp = cur;
            } else {
                *yp = cur;
            }
        }
        return;
    }

    // Fused path: compute Y + mc_uexp + aexp_b AND dot(aexp_b, next_A) with double-buffered 4-token SMEM -> 0.25 barriers/tok!
    __shared__ float sm[2][4][8][MAX_R];
    int buf = 0;
    for (int pos0 = start; pos0 < end; pos0 += 4) {
        const int nb = min(4, end - pos0);
        for (int b = 0; b < nb; ++b) {
            const int pos = pos0 + b;
            float4 av_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                const int yrow = Y_is_permuted ? pos : sorted_te[pos];
                const float * tr = tmp + size_t(pos) * r;
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int ri = 0; ri < MAX_R; ++ri) {
                    if (ri >= r) break;
                    const float tv = tr[ri];
                    acc.x = fmaf(tv, bv[ri].x, acc.x);
                    acc.y = fmaf(tv, bv[ri].y, acc.y);
                    acc.z = fmaf(tv, bv[ri].z, acc.z);
                    acc.w = fmaf(tv, bv[ri].w, acc.w);
                }
                float4 * yp = reinterpret_cast<float4 *>(Y_f32 + size_t(yrow) * M + m4);
                float4 cur = *yp;
                cur.x += acc.x; cur.y += acc.y; cur.z += acc.z; cur.w += acc.w;
                if (Y_bf16_cache) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(cur.x, cur.y);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(cur.z, cur.w);
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t *>(&b0);
                    packed.y = *reinterpret_cast<const uint32_t *>(&b1);
                    *reinterpret_cast<uint2 *>(Y_bf16_cache + size_t(yrow) * M + m4) = packed;
#else
                    __nv_bfloat16 * dst_b = Y_bf16_cache + size_t(yrow) * M + m4;
                    dst_b[0] = __float2bfloat16_rn(cur.x); dst_b[1] = __float2bfloat16_rn(cur.y);
                    dst_b[2] = __float2bfloat16_rn(cur.z); dst_b[3] = __float2bfloat16_rn(cur.w);
#endif
                } else {
                    *yp = cur;
                }
                av_out = make_float4(relu2_fn(cur.x), relu2_fn(cur.y), relu2_fn(cur.z), relu2_fn(cur.w));
                *reinterpret_cast<float4 *>(A_relu2_out + size_t(yrow) * M + m4) = av_out;
            }
#pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (ri >= next_r) break;
                float s = na_v[ri].x * av_out.x + na_v[ri].y * av_out.y + na_v[ri].z * av_out.z + na_v[ri].w * av_out.w;
                s = warp_sum_f32(s);
                if (lane == 0) sm[buf][b][warp][ri] = s;
            }
        }
        __syncthreads();
        if (warp < nb && lane < next_r) {
            const int pos = pos0 + warp;
            float tot = sm[buf][warp][0][lane] + sm[buf][warp][1][lane] + sm[buf][warp][2][lane] + sm[buf][warp][3][lane]
                      + sm[buf][warp][4][lane] + sm[buf][warp][5][lane] + sm[buf][warp][6][lane] + sm[buf][warp][7][lane];
            if (next_multi_chunk) atomicAdd(&next_lora_tmp[size_t(pos) * next_r + lane], tot);
            else                  next_lora_tmp[size_t(pos) * next_r + lane] = tot;
        }
        buf ^= 1;
    }
}

// Fused Backward Step 1+2: grid=(n_experts, ceil(M/1024)), block=256 -> 0 spills, 4x SM parallelism!
template <int MAX_R>
__launch_bounds__(256)
static __global__ void k_nb_moe_lora_grp_bwd_db_dtmp_vec4(
        const float   * __restrict__ dY_f32,
        const float   * __restrict__ tmp,
        const half    * __restrict__ B_f16,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_te,
        float         * __restrict__ dB_f32,
        float         * __restrict__ d_tmp,
        int M, int r, float scale, bool dY_is_permuted, bool multi_chunk) {
    const int e = blockIdx.x;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int m4     = (blockIdx.y * 256 + tid) << 2;

    const half * b_exp = B_f16 + size_t(e) * M * r;
    float4 bv[MAX_R], db[MAX_R];
#pragma unroll
    for (int ri = 0; ri < MAX_R; ++ri) {
        db[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ri < r && m4 < M) {
            bv[ri] = make_float4(
                __half2float(__ldg(&b_exp[size_t(m4 + 0) * r + ri])),
                __half2float(__ldg(&b_exp[size_t(m4 + 1) * r + ri])),
                __half2float(__ldg(&b_exp[size_t(m4 + 2) * r + ri])),
                __half2float(__ldg(&b_exp[size_t(m4 + 3) * r + ri])));
        } else {
            bv[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float sm[2][4][8][MAX_R];
    int buf = 0;

    for (int pos0 = start; pos0 < end; pos0 += 4) {
        const int nb = min(4, end - pos0);
        for (int b = 0; b < nb; ++b) {
            const int pos = pos0 + b;
            const int dyrow = dY_is_permuted ? pos : sorted_te[pos];
            const float4 dy = (m4 < M) ? __ldg(reinterpret_cast<const float4 *>(dY_f32 + size_t(dyrow) * M + m4))
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float * tr = tmp + size_t(pos) * r;
#pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (ri >= r) break;
                if (dB_f32) {
                    const float tv = tr[ri];
                    db[ri].x = fmaf(dy.x, tv, db[ri].x);
                    db[ri].y = fmaf(dy.y, tv, db[ri].y);
                    db[ri].z = fmaf(dy.z, tv, db[ri].z);
                    db[ri].w = fmaf(dy.w, tv, db[ri].w);
                }
                float dt = dy.x * bv[ri].x + dy.y * bv[ri].y + dy.z * bv[ri].z + dy.w * bv[ri].w;
                dt = warp_sum_f32(dt);
                if (lane == 0) sm[buf][b][warp][ri] = dt;
            }
        }
        __syncthreads();
        if (warp < nb && lane < r) {
            const int pos = pos0 + warp;
            float tot = scale * (sm[buf][warp][0][lane] + sm[buf][warp][1][lane] + sm[buf][warp][2][lane] + sm[buf][warp][3][lane]
                               + sm[buf][warp][4][lane] + sm[buf][warp][5][lane] + sm[buf][warp][6][lane] + sm[buf][warp][7][lane]);
            if (multi_chunk) atomicAdd(&d_tmp[size_t(pos) * r + lane], tot);
            else             d_tmp[size_t(pos) * r + lane] = tot;
        }
        buf ^= 1;
    }

    if (dB_f32 && m4 < M) {
        float * db_exp = dB_f32 + size_t(e) * M * r;
#pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (ri >= r) break;
            db_exp[size_t(m4 + 0) * r + ri] += scale * db[ri].x;
            db_exp[size_t(m4 + 1) * r + ri] += scale * db[ri].y;
            db_exp[size_t(m4 + 2) * r + ri] += scale * db[ri].z;
            db_exp[size_t(m4 + 3) * r + ri] += scale * db[ri].w;
        }
    }
}

// Backward Step 3: dA[e, ri, k4] += sum d_tmp*X (atomic-free, float4!) AND dX[xrow, k4] += d_tmp @ A[e]
// Optionally fuses ReLU^2 clamp backward (u_relu2_in -> du_relu2_out) eliminating 16.4 GB of daexp_b traffic!
template <int MAX_R>
__launch_bounds__(256)
static __global__ void k_nb_moe_lora_grp_bwd_da_dx_vec4(
        const float   * __restrict__ d_tmp,
        const float   * __restrict__ X_f32,
        const half    * __restrict__ A_f16,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_te,
        float         * __restrict__ dA_f32,
        float         * __restrict__ dX_f32,
        const float   * __restrict__ u_relu2_in,
        float         * __restrict__ du_relu2_out,
        int K, int r, int n_in_slots, int n_used, float relu_clamp,
        bool X_is_permuted, bool dX_is_permuted) {
    const int e  = blockIdx.x;
    const int k4 = (blockIdx.y * 256 + threadIdx.x) << 2;
    if (k4 >= K) return;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const half * a_exp = A_f16 + size_t(e) * r * K;
    float4 av[MAX_R], da[MAX_R];
#pragma unroll
    for (int ri = 0; ri < MAX_R; ++ri) {
        da[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ri < r) {
            const half * ap = a_exp + size_t(ri) * K + k4;
            const half2 h0 = __ldg(reinterpret_cast<const half2 *>(ap));
            const half2 h1 = __ldg(reinterpret_cast<const half2 *>(ap + 2));
            av[ri] = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        } else {
            av[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    auto relu2_bwd = [relu_clamp] __device__ (float xv, float dy) -> float {
        if (xv <= 0.0f) return 0.0f;
        if (relu_clamp > 0.0f) {
            const float th = nb_fast_tanhf(xv / relu_clamp);
            return dy * (2.0f * (relu_clamp * th) * (1.0f - th * th));
        }
        return dy * (2.0f * xv);
    };

    for (int pos = start; pos < end; ++pos) {
        const int xrow  = X_is_permuted  ? pos : ((n_in_slots == 1) ? (sorted_te[pos] / n_used) : sorted_te[pos]);
        const int dxrow = dX_is_permuted ? pos : ((n_in_slots == 1) ? (sorted_te[pos] / n_used) : sorted_te[pos]);
        const float4 xv = __ldg(reinterpret_cast<const float4 *>(X_f32 + size_t(xrow) * K + k4));
        const float * dtr = d_tmp + size_t(pos) * r;
        float4 dx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (ri >= r) break;
            const float dt = dtr[ri];
            da[ri].x = fmaf(dt, xv.x, da[ri].x);
            da[ri].y = fmaf(dt, xv.y, da[ri].y);
            da[ri].z = fmaf(dt, xv.z, da[ri].z);
            da[ri].w = fmaf(dt, xv.w, da[ri].w);
            dx.x = fmaf(dt, av[ri].x, dx.x);
            dx.y = fmaf(dt, av[ri].y, dx.y);
            dx.z = fmaf(dt, av[ri].z, dx.z);
            dx.w = fmaf(dt, av[ri].w, dx.w);
        }
        float * dxp = dX_f32 + size_t(dxrow) * K + k4;
        if (n_in_slots == 1 && !dX_is_permuted) {
            atomicAdd(dxp + 0, dx.x);
            atomicAdd(dxp + 1, dx.y);
            atomicAdd(dxp + 2, dx.z);
            atomicAdd(dxp + 3, dx.w);
        } else if (u_relu2_in && du_relu2_out) {
            float4 cur = *reinterpret_cast<const float4 *>(dxp);
            cur.x += dx.x; cur.y += dx.y; cur.z += dx.z; cur.w += dx.w;
            const float4 uv = __ldg(reinterpret_cast<const float4 *>(u_relu2_in + size_t(dxrow) * K + k4));
            *reinterpret_cast<float4 *>(du_relu2_out + size_t(dxrow) * K + k4) = make_float4(
                relu2_bwd(uv.x, cur.x), relu2_bwd(uv.y, cur.y), relu2_bwd(uv.z, cur.z), relu2_bwd(uv.w, cur.w));
        } else {
            float4 cur = *reinterpret_cast<float4 *>(dxp);
            cur.x += dx.x; cur.y += dx.y; cur.z += dx.z; cur.w += dx.w;
            *reinterpret_cast<float4 *>(dxp) = cur;
        }
    }

    if (dA_f32) {
        float * da_exp = dA_f32 + size_t(e) * r * K;
#pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (ri >= r) break;
            float4 * dp = reinterpret_cast<float4 *>(da_exp + size_t(ri) * K + k4);
            float4 cur = *dp;
            cur.x += da[ri].x; cur.y += da[ri].y; cur.z += da[ri].z; cur.w += da[ri].w;
            *dp = cur;
        }
    }
}

// Ultra-Fused 1-Pass Direct-BF16 Middle MoE Backward (down dA/dX + ReLU^2 bwd + up dB/dtmp)
// Reads mc_uexp (BF16) + daexp_b -> writes duexp_b, dA_dn, dB_up, up_dtmp with 4-token batched SMEM -> -27 GB DRAM!
template <int MAX_R>
__launch_bounds__(256, 2)
static __global__ void k_nb_moe_lora_fused_dn_da_relu2_up_db_vec4(
        const __nv_bfloat16 * __restrict__ mc_uexp_bf16,
        const float         * __restrict__ daexp_b,
        float               * __restrict__ duexp_b,
        const float         * __restrict__ dn_dtmp,
        const half          * __restrict__ A_dn_f16,
        float               * __restrict__ dA_dn_f32,
        const float         * __restrict__ up_tmp,
        const half          * __restrict__ B_up_f16,
        float               * __restrict__ dB_up_f32,
        float               * __restrict__ up_dtmp,
        const int32_t       * __restrict__ exp_offsets,
        int K_ff, int r_dn, int r_up, float scale_up, float relu_clamp, bool multi_chunk) {
    const int e = blockIdx.x;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k4   = (blockIdx.y * 256 + tid) << 2;
    const bool valid = (k4 < K_ff);

    const half * a_exp = A_dn_f16 + size_t(e) * r_dn * K_ff;
    const half * b_exp = B_up_f16 + size_t(e) * K_ff * r_up;
    float4 av[MAX_R], da[MAX_R], bv[MAX_R], db[MAX_R];
#pragma unroll
    for (int ri = 0; ri < MAX_R; ++ri) {
        da[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        db[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ri < r_dn && valid) {
            const half * ap = a_exp + size_t(ri) * K_ff + k4;
            const half2 h0 = __ldg(reinterpret_cast<const half2 *>(ap));
            const half2 h1 = __ldg(reinterpret_cast<const half2 *>(ap + 2));
            av[ri] = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        } else {
            av[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (ri < r_up && valid) {
            bv[ri] = make_float4(
                __half2float(__ldg(&b_exp[size_t(k4 + 0) * r_up + ri])),
                __half2float(__ldg(&b_exp[size_t(k4 + 1) * r_up + ri])),
                __half2float(__ldg(&b_exp[size_t(k4 + 2) * r_up + ri])),
                __half2float(__ldg(&b_exp[size_t(k4 + 3) * r_up + ri])));
        } else {
            bv[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    auto relu2_fwd_bwd = [relu_clamp] __device__ (float uv, float dy, float & a_out, float & du_out) {
        if (uv <= 0.0f) { a_out = 0.0f; du_out = 0.0f; return; }
        if (relu_clamp > 0.0f) {
            const float th = nb_fast_tanhf(uv / relu_clamp);
            const float z  = relu_clamp * th;
            a_out  = z * z;
            du_out = dy * (2.0f * z * (1.0f - th * th));
        } else {
            a_out  = uv * uv;
            du_out = dy * (2.0f * uv);
        }
    };

    __shared__ float sm[2][4][8][MAX_R];
    int buf = 0;
    for (int pos0 = start; pos0 < end; pos0 += 4) {
        const int nb = min(4, end - pos0);
        for (int b = 0; b < nb; ++b) {
            const int pos = pos0 + b;
            float4 du = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                float4 uv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint2 pk = __ldg(reinterpret_cast<const uint2 *>(mc_uexp_bf16 + size_t(pos) * K_ff + k4));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pk.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pk.y));
                uv = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
                const __nv_bfloat16 * up = mc_uexp_bf16 + size_t(pos) * K_ff + k4;
                uv = make_float4(__bfloat162float(up[0]), __bfloat162float(up[1]), __bfloat162float(up[2]), __bfloat162float(up[3]));
#endif
                float4 cur = __ldg(reinterpret_cast<const float4 *>(daexp_b + size_t(pos) * K_ff + k4));
                const float * dtr = dn_dtmp + size_t(pos) * r_dn;
#pragma unroll
                for (int ri = 0; ri < MAX_R; ++ri) {
                    if (ri >= r_dn) break;
                    const float dt = dtr[ri];
                    cur.x = fmaf(dt, av[ri].x, cur.x);
                    cur.y = fmaf(dt, av[ri].y, cur.y);
                    cur.z = fmaf(dt, av[ri].z, cur.z);
                    cur.w = fmaf(dt, av[ri].w, cur.w);
                }
                float4 a_v;
                relu2_fwd_bwd(uv.x, cur.x, a_v.x, du.x);
                relu2_fwd_bwd(uv.y, cur.y, a_v.y, du.y);
                relu2_fwd_bwd(uv.z, cur.z, a_v.z, du.z);
                relu2_fwd_bwd(uv.w, cur.w, a_v.w, du.w);
                *reinterpret_cast<float4 *>(duexp_b + size_t(pos) * K_ff + k4) = du;

                if (dA_dn_f32) {
#pragma unroll
                    for (int ri = 0; ri < MAX_R; ++ri) {
                        if (ri >= r_dn) break;
                        const float dt = dtr[ri];
                        da[ri].x = fmaf(dt, a_v.x, da[ri].x);
                        da[ri].y = fmaf(dt, a_v.y, da[ri].y);
                        da[ri].z = fmaf(dt, a_v.z, da[ri].z);
                        da[ri].w = fmaf(dt, a_v.w, da[ri].w);
                    }
                }
                if (dB_up_f32) {
                    const float * utr = up_tmp + size_t(pos) * r_up;
#pragma unroll
                    for (int ri = 0; ri < MAX_R; ++ri) {
                        if (ri >= r_up) break;
                        const float tv = utr[ri];
                        db[ri].x = fmaf(du.x, tv, db[ri].x);
                        db[ri].y = fmaf(du.y, tv, db[ri].y);
                        db[ri].z = fmaf(du.z, tv, db[ri].z);
                        db[ri].w = fmaf(du.w, tv, db[ri].w);
                    }
                }
            }
#pragma unroll
            for (int ri = 0; ri < MAX_R; ++ri) {
                if (ri >= r_up) break;
                float dt_u = du.x * bv[ri].x + du.y * bv[ri].y + du.z * bv[ri].z + du.w * bv[ri].w;
                dt_u = warp_sum_f32(dt_u);
                if (lane == 0) sm[buf][b][warp][ri] = dt_u;
            }
        }
        __syncthreads();
        if (warp < nb && lane < r_up) {
            const int pos = pos0 + warp;
            float tot = scale_up * (sm[buf][warp][0][lane] + sm[buf][warp][1][lane] + sm[buf][warp][2][lane] + sm[buf][warp][3][lane]
                                  + sm[buf][warp][4][lane] + sm[buf][warp][5][lane] + sm[buf][warp][6][lane] + sm[buf][warp][7][lane]);
            if (multi_chunk) atomicAdd(&up_dtmp[size_t(pos) * r_up + lane], tot);
            else             up_dtmp[size_t(pos) * r_up + lane] = tot;
        }
        buf ^= 1;
    }

    if (dA_dn_f32 && valid) {
        float * da_exp = dA_dn_f32 + size_t(e) * r_dn * K_ff;
#pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (ri >= r_dn) break;
            float4 * dp = reinterpret_cast<float4 *>(da_exp + size_t(ri) * K_ff + k4);
            float4 cur = *dp;
            cur.x += da[ri].x; cur.y += da[ri].y; cur.z += da[ri].z; cur.w += da[ri].w;
            *dp = cur;
        }
    }
    if (dB_up_f32 && valid) {
        float * db_exp = dB_up_f32 + size_t(e) * K_ff * r_up;
#pragma unroll
        for (int ri = 0; ri < MAX_R; ++ri) {
            if (ri >= r_up) break;
            db_exp[size_t(k4 + 0) * r_up + ri] += scale_up * db[ri].x;
            db_exp[size_t(k4 + 1) * r_up + ri] += scale_up * db[ri].y;
            db_exp[size_t(k4 + 2) * r_up + ri] += scale_up * db[ri].z;
            db_exp[size_t(k4 + 3) * r_up + ri] += scale_up * db[ri].w;
        }
    }
}

// Deterministic, atomic-free Fused Unperm + Weighted Reduce Forward: oexp_perm[pos, D_lat] -> lat_out[T, D_lat]!
static __global__ void k_nb_moe_unperm_reduce_fwd(
        const float   * __restrict__ oexp_perm,
        const int32_t * __restrict__ inv_perm,
        const float   * __restrict__ weights,
        float         * __restrict__ lat_out,
        int T, int n_used, int D_lat) {
    const int t  = blockIdx.x;
    if (t >= T) return;
    const int d4 = threadIdx.x << 2;
    if (d4 >= D_lat) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int base_te = t * n_used;
    for (int u = 0; u < n_used; ++u) {
        const int pos = inv_perm[base_te + u];
        const float w = weights[base_te + u];
        const float4 v = __ldg(reinterpret_cast<const float4 *>(oexp_perm + size_t(pos) * D_lat + d4));
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
    }
    *reinterpret_cast<float4 *>(lat_out + size_t(t) * D_lat + d4) = acc;
}

// Fused Reduce Backward directly into contiguous doexp_perm[pos, D_lat] + d_weights[te] (zero atomics!)
// Supports direct-BF16 oexp_bf16_perm read (eliminates mc_oexp -> oexp_b FP32 restore!).
static __global__ void k_nb_moe_reduce_bwd_perm(
        const float         * __restrict__ d_lat_out,
        const float         * __restrict__ oexp_perm,
        const __nv_bfloat16 * __restrict__ oexp_bf16_perm,
        const int32_t       * __restrict__ sorted_te,
        const float         * __restrict__ weights,
        float               * __restrict__ doexp_perm,
        float               * __restrict__ d_weights,
        int E, int n_used, int D_lat) {
    const int pos  = blockIdx.x;
    if (pos >= E) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const int te  = sorted_te[pos];
    const int t   = te / n_used;
    const float w = weights[te];

    float dw = 0.0f;
    for (int d4 = tid << 2; d4 < D_lat; d4 += blockDim.x << 2) {
        const float4 g = __ldg(reinterpret_cast<const float4 *>(d_lat_out + size_t(t) * D_lat + d4));
        float4 oe;
        if (oexp_bf16_perm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint2 pk = __ldg(reinterpret_cast<const uint2 *>(oexp_bf16_perm + size_t(pos) * D_lat + d4));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pk.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pk.y));
            oe = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
            const __nv_bfloat16 * op = oexp_bf16_perm + size_t(pos) * D_lat + d4;
            oe = make_float4(__bfloat162float(op[0]), __bfloat162float(op[1]), __bfloat162float(op[2]), __bfloat162float(op[3]));
#endif
        } else {
            oe = __ldg(reinterpret_cast<const float4 *>(oexp_perm + size_t(pos) * D_lat + d4));
        }
        *reinterpret_cast<float4 *>(doexp_perm + size_t(pos) * D_lat + d4) =
            make_float4(g.x * w, g.y * w, g.z * w, g.w * w);
        dw = fmaf(g.x, oe.x, dw);
        dw = fmaf(g.y, oe.y, dw);
        dw = fmaf(g.z, oe.z, dw);
        dw = fmaf(g.w, oe.w, dw);
    }
    dw = warp_sum_f32(dw);
    __shared__ float sm[16];
    if (lane == 0) sm[warp] = dw;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? sm[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) d_weights[te] = tot;
    }
}

} // namespace

int nemochonk_moe_sort_and_tile_strided(
        const int32_t    * ids,
        int32_t          * exp_counts,
        int32_t          * exp_offsets,
        int32_t          * exp_cursor,
        int32_t          * sorted_te,
        int32_t          * inv_perm,
        nb_moe_tile_desc * tiles,
        int32_t          * d_n_tiles,
        int n_experts, int n_used, int n_tokens, int64_t ids_s1,
        cudaStream_t stream) {
    const int E = n_tokens * n_used;
    const int max_tiles = std::min(E, n_experts) + E / NB_MOE_BN + 1;
    cudaMemsetAsync(exp_counts, 0, size_t(n_experts) * sizeof(int32_t), stream);
    k_moe_count_experts_strided<<<(E + 255) / 256, 256, 0, stream>>>(ids, exp_counts, n_tokens, n_used, ids_s1, n_experts);
    k_moe_prefix_and_tiles<<<1, 512, 0, stream>>>(exp_counts, exp_offsets, exp_cursor, tiles, d_n_tiles, n_experts);
    k_moe_scatter_sort_strided<<<(E + 255) / 256, 256, 0, stream>>>(ids, exp_cursor, sorted_te, inv_perm, n_tokens, n_used, ids_s1, n_experts);
    return max_tiles;
}

int nemochonk_moe_sort_and_tile(
        const int32_t    * ids,
        int32_t          * exp_counts,
        int32_t          * exp_offsets,
        int32_t          * exp_cursor,
        int32_t          * sorted_te,
        int32_t          * inv_perm,
        nb_moe_tile_desc * tiles,
        int32_t          * d_n_tiles,
        int n_experts, int n_used, int n_tokens,
        cudaStream_t stream) {
    const int E = n_tokens * n_used;
    const int max_tiles = std::min(E, n_experts) + E / NB_MOE_BN + 1;
    cudaMemsetAsync(exp_counts, 0, size_t(n_experts) * sizeof(int32_t), stream);
    k_moe_count_experts<<<(E + 255) / 256, 256, 0, stream>>>(ids, exp_counts, E, n_experts);
    k_moe_prefix_and_tiles<<<1, 512, 0, stream>>>(exp_counts, exp_offsets, exp_cursor, tiles, d_n_tiles, n_experts);
    k_moe_scatter_sort<<<(E + 255) / 256, 256, 0, stream>>>(ids, exp_cursor, sorted_te, inv_perm, E, n_experts);
    return max_tiles;
}

void nemochonk_moe_mxfp4_grouped_fwd(
        const void             * W_mxfp4,
        const float            * X_f32,
        const int32_t          * sorted_te,
        const nb_moe_tile_desc * tiles,
        const int32_t          * d_n_tiles,
        int                      max_tiles,
        float                  * Y_f32,
        int K, int M, int n_in_slots, int n_used,
        size_t nb01, size_t nb02,
        bool X_is_permuted, bool Y_is_permuted,
        cudaStream_t stream,
        bool allow_q8_act) {
    if (M <= 0 || K <= 0 || max_tiles <= 0) return;
    const dim3 grid((unsigned int)((M + 63) / 64), (unsigned int)max_tiles, 1);
    if (allow_q8_act && nb_mxfp4_q8_act_enabled()) {
        k_nb_mxfp4_grouped_fwd_wmma<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(W_mxfp4), X_f32, sorted_te, tiles, d_n_tiles,
            Y_f32, K, M, n_in_slots, n_used, nb01, nb02, X_is_permuted, Y_is_permuted);
    } else {
        k_nb_mxfp4_grouped_fwd_wmma<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(W_mxfp4), X_f32, sorted_te, tiles, d_n_tiles,
            Y_f32, K, M, n_in_slots, n_used, nb01, nb02, X_is_permuted, Y_is_permuted);
    }
}

void nemochonk_moe_mxfp4_grouped_bwd_dx(
        const void             * W_mxfp4,
        const float            * dY_f32,
        const int32_t          * sorted_te,
        const nb_moe_tile_desc * tiles,
        const int32_t          * d_n_tiles,
        int                      max_tiles,
        float                  * dX_f32,
        int K, int M, int n_used,
        size_t nb01, size_t nb02,
        bool accumulate_to_shared_slot,
        bool dY_is_permuted, bool dX_is_permuted,
        cudaStream_t stream) {
    if (M <= 0 || K <= 0 || max_tiles <= 0) return;
    const dim3 grid((unsigned int)((K + 127) / 128), (unsigned int)max_tiles, 1);
    k_nb_mxfp4_grouped_bwd_wmma<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(W_mxfp4), dY_f32, sorted_te, tiles, d_n_tiles,
        dX_f32, K, M, n_used, nb01, nb02, accumulate_to_shared_slot, dY_is_permuted, dX_is_permuted);
}

static inline void launch_moe_lora_fwd_a(
        const half * A_f16, const float * X_f32, const int32_t * exp_offsets, const int32_t * sorted_te,
        float * lora_tmp, int K, int r, int n_experts, int n_in_slots, int n_used, int E_total, bool X_is_permuted, cudaStream_t stream) {
    const int n_ch = (K + 1023) / 1024;
    if (n_ch > 1 && E_total > 0) {
        cudaMemsetAsync(lora_tmp, 0, size_t(E_total) * r * sizeof(float), stream);
    }
    const dim3 grd((unsigned int)n_experts, (unsigned int)n_ch, 1);
    if (r <= 4) {
        k_nb_moe_lora_grp_fwd_a_vec4<4><<<grd, 256, 0, stream>>>(
            A_f16, X_f32, exp_offsets, sorted_te, lora_tmp, K, r, n_in_slots, n_used, X_is_permuted, n_ch > 1);
    } else {
        k_nb_moe_lora_grp_fwd_a_vec4<16><<<grd, 256, 0, stream>>>(
            A_f16, X_f32, exp_offsets, sorted_te, lora_tmp, K, r, n_in_slots, n_used, X_is_permuted, n_ch > 1);
    }
}

void nemochonk_moe_lora_grouped_fwd_add(
        const half    * A_f16,
        const half    * B_f16,
        const float   * X_f32,
        const int32_t * exp_offsets,
        const int32_t * sorted_te,
        float         * lora_tmp,
        float         * Y_f32,
        int K, int M, int r, int n_experts, int n_in_slots, int n_used, int E_total,
        float scale,
        bool X_is_permuted, bool Y_is_permuted,
        cudaStream_t stream,
        float * A_relu2_out,
        float   relu_clamp,
        void  * Y_bf16_cache,
        bool    reuse_lora_tmp,
        const half * next_A_f16,
        float * next_lora_tmp,
        int     next_r) {
    if (!A_f16 || !B_f16 || r <= 0 || scale == 0.0f) return;
    if (!reuse_lora_tmp) {
        launch_moe_lora_fwd_a(A_f16, X_f32, exp_offsets, sorted_te, lora_tmp, K, r, n_experts, n_in_slots, n_used, E_total, X_is_permuted, stream);
    }
    const int n_ch_m = (M + 1023) / 1024;
    if (next_A_f16 && next_lora_tmp && A_relu2_out && next_r > 0 && n_ch_m > 1 && E_total > 0) {
        cudaMemsetAsync(next_lora_tmp, 0, size_t(E_total) * next_r * sizeof(float), stream);
    }
    const dim3 grd_b((unsigned int)n_experts, (unsigned int)n_ch_m, 1);
    auto * y_cache = reinterpret_cast<__nv_bfloat16 *>(Y_bf16_cache);
    const int max_r = (next_A_f16 && next_r > r) ? next_r : r;
    if (max_r <= 4) {
        k_nb_moe_lora_grp_fwd_b_vec4<4><<<grd_b, 256, 0, stream>>>(
            B_f16, lora_tmp, exp_offsets, sorted_te, Y_f32, A_relu2_out, y_cache, next_A_f16, next_lora_tmp,
            M, r, next_r, scale, relu_clamp, Y_is_permuted, n_ch_m > 1);
    } else {
        k_nb_moe_lora_grp_fwd_b_vec4<16><<<grd_b, 256, 0, stream>>>(
            B_f16, lora_tmp, exp_offsets, sorted_te, Y_f32, A_relu2_out, y_cache, next_A_f16, next_lora_tmp,
            M, r, next_r, scale, relu_clamp, Y_is_permuted, n_ch_m > 1);
    }
}

void nemochonk_moe_lora_grouped_bwd_db_dtmp(
        const half    * B_f16,
        const float   * dY_f32,
        const float   * lora_tmp,
        const int32_t * exp_offsets,
        const int32_t * sorted_te,
        float         * dB_f32,
        float         * lora_dtmp,
        int M, int r, int n_experts, int E_total,
        float scale, bool dY_is_permuted,
        cudaStream_t stream) {
    if (!B_f16 || r <= 0 || scale == 0.0f) return;
    const int n_ch_m = (M + 1023) / 1024;
    if (n_ch_m > 1 && E_total > 0) {
        cudaMemsetAsync(lora_dtmp, 0, size_t(E_total) * r * sizeof(float), stream);
    }
    const dim3 grd_m((unsigned int)n_experts, (unsigned int)n_ch_m, 1);
    if (r <= 4) {
        k_nb_moe_lora_grp_bwd_db_dtmp_vec4<4><<<grd_m, 256, 0, stream>>>(
            dY_f32, lora_tmp, B_f16, exp_offsets, sorted_te, dB_f32, lora_dtmp, M, r, scale, dY_is_permuted, n_ch_m > 1);
    } else {
        k_nb_moe_lora_grp_bwd_db_dtmp_vec4<16><<<grd_m, 256, 0, stream>>>(
            dY_f32, lora_tmp, B_f16, exp_offsets, sorted_te, dB_f32, lora_dtmp, M, r, scale, dY_is_permuted, n_ch_m > 1);
    }
}

void nemochonk_moe_lora_grouped_bwd_da_dx(
        const half    * A_f16,
        const float   * X_f32,
        const float   * lora_dtmp,
        const int32_t * exp_offsets,
        const int32_t * sorted_te,
        float         * dA_f32,
        float         * dX_f32,
        int K, int r, int n_experts, int n_in_slots, int n_used,
        bool X_is_permuted, bool dX_is_permuted,
        cudaStream_t stream) {
    if (!A_f16 || r <= 0) return;
    const dim3 grd_a((unsigned int)n_experts, (unsigned int)((K + 1023) / 1024), 1);
    if (r <= 4) {
        k_nb_moe_lora_grp_bwd_da_dx_vec4<4><<<grd_a, 256, 0, stream>>>(
            lora_dtmp, X_f32, A_f16, exp_offsets, sorted_te, dA_f32, dX_f32, nullptr, nullptr, K, r, n_in_slots, n_used, 0.0f, X_is_permuted, dX_is_permuted);
    } else {
        k_nb_moe_lora_grp_bwd_da_dx_vec4<16><<<grd_a, 256, 0, stream>>>(
            lora_dtmp, X_f32, A_f16, exp_offsets, sorted_te, dA_f32, dX_f32, nullptr, nullptr, K, r, n_in_slots, n_used, 0.0f, X_is_permuted, dX_is_permuted);
    }
}

void nemochonk_moe_lora_fused_dn_da_relu2_up_db(
        const void    * mc_uexp_bf16,
        const float   * daexp_b,
        float         * duexp_b,
        const float   * dn_dtmp,
        const half    * A_dn_f16,
        float         * dA_dn_f32,
        const float   * up_tmp,
        const half    * B_up_f16,
        float         * dB_up_f32,
        float         * up_dtmp,
        const int32_t * exp_offsets,
        int K_ff, int r_dn, int r_up, int n_experts, int E_total,
        float scale_up, float relu_clamp,
        cudaStream_t stream) {
    const int n_ch = (K_ff + 1023) / 1024;
    if (n_ch > 1 && E_total > 0) {
        cudaMemsetAsync(up_dtmp, 0, size_t(E_total) * r_up * sizeof(float), stream);
    }
    const dim3 grd((unsigned int)n_experts, (unsigned int)n_ch, 1);
    const auto * u_bf16 = reinterpret_cast<const __nv_bfloat16 *>(mc_uexp_bf16);
    const int max_r = (r_dn > r_up) ? r_dn : r_up;
    if (max_r <= 4) {
        k_nb_moe_lora_fused_dn_da_relu2_up_db_vec4<4><<<grd, 256, 0, stream>>>(
            u_bf16, daexp_b, duexp_b, dn_dtmp, A_dn_f16, dA_dn_f32, up_tmp, B_up_f16, dB_up_f32, up_dtmp,
            exp_offsets, K_ff, r_dn, r_up, scale_up, relu_clamp, n_ch > 1);
    } else {
        k_nb_moe_lora_fused_dn_da_relu2_up_db_vec4<16><<<grd, 256, 0, stream>>>(
            u_bf16, daexp_b, duexp_b, dn_dtmp, A_dn_f16, dA_dn_f32, up_tmp, B_up_f16, dB_up_f32, up_dtmp,
            exp_offsets, K_ff, r_dn, r_up, scale_up, relu_clamp, n_ch > 1);
    }
}

void nemochonk_moe_lora_grouped_bwd(
        const half    * A_f16,
        const half    * B_f16,
        const float   * X_f32,
        const float   * dY_f32,
        const int32_t * exp_offsets,
        const int32_t * sorted_te,
        float         * lora_tmp,
        float         * lora_dtmp,
        float         * dA_f32,
        float         * dB_f32,
        float         * dX_f32,
        int K, int M, int r, int n_experts, int n_in_slots, int n_used, int E_total,
        float scale,
        bool X_is_permuted, bool dY_is_permuted, bool dX_is_permuted,
        bool reuse_lora_tmp,
        cudaStream_t stream,
        const float * u_relu2_in,
        float       * du_relu2_out,
        float         relu_clamp) {
    if (!A_f16 || !B_f16 || r <= 0 || scale == 0.0f) return;
    if (!reuse_lora_tmp) {
        launch_moe_lora_fwd_a(A_f16, X_f32, exp_offsets, sorted_te, lora_tmp, K, r, n_experts, n_in_slots, n_used, E_total, X_is_permuted, stream);
    }
    nemochonk_moe_lora_grouped_bwd_db_dtmp(B_f16, dY_f32, lora_tmp, exp_offsets, sorted_te, dB_f32, lora_dtmp, M, r, n_experts, E_total, scale, dY_is_permuted, stream);
    const dim3 grd_a((unsigned int)n_experts, (unsigned int)((K + 1023) / 1024), 1);
    if (r <= 4) {
        k_nb_moe_lora_grp_bwd_da_dx_vec4<4><<<grd_a, 256, 0, stream>>>(
            lora_dtmp, X_f32, A_f16, exp_offsets, sorted_te, dA_f32, dX_f32, u_relu2_in, du_relu2_out, K, r, n_in_slots, n_used, relu_clamp, X_is_permuted, dX_is_permuted);
    } else {
        k_nb_moe_lora_grp_bwd_da_dx_vec4<16><<<grd_a, 256, 0, stream>>>(
            lora_dtmp, X_f32, A_f16, exp_offsets, sorted_te, dA_f32, dX_f32, u_relu2_in, du_relu2_out, K, r, n_in_slots, n_used, relu_clamp, X_is_permuted, dX_is_permuted);
    }
}

void nemochonk_moe_unperm_reduce_fwd(
        const float   * oexp_perm,
        const int32_t * inv_perm,
        const float   * weights,
        float         * lat_out,
        int T, int n_used, int D_lat,
        cudaStream_t stream) {
    if (T <= 0) return;
    const int blk = (((D_lat + 3) / 4) + 31) & ~31; // 192 for D_lat=768 -> 1 thread per float4, ZERO atomics!
    k_nb_moe_unperm_reduce_fwd<<<T, blk, 0, stream>>>(oexp_perm, inv_perm, weights, lat_out, T, n_used, D_lat);
}

void nemochonk_moe_reduce_bwd_perm(
        const float   * d_lat_out,
        const float   * oexp_perm,
        const int32_t * sorted_te,
        const float   * weights,
        float         * doexp_perm,
        float         * d_weights,
        int T, int n_used, int D_lat,
        cudaStream_t stream,
        const void    * oexp_bf16_perm) {
    const int E = T * n_used;
    const int blk = std::min(256, (((D_lat + 3) / 4) + 31) & ~31);
    k_nb_moe_reduce_bwd_perm<<<E, blk, 0, stream>>>(
        d_lat_out, oexp_perm, reinterpret_cast<const __nv_bfloat16 *>(oexp_bf16_perm),
        sorted_te, weights, doexp_perm, d_weights, E, n_used, D_lat);
}
