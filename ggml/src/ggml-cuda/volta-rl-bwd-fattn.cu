#include "volta-rl-bwd-fattn.cuh"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mma.h>
#include <mutex>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define VOLTA_FA_SM70 1
#else
#define VOLTA_FA_SM70 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define VOLTA_FA_SM80 1
#else
#define VOLTA_FA_SM80 0
#endif

#if VOLTA_FA_SM70 || VOLTA_FA_SM80

// Generic cooperative loader for [N_R, 128] -> smem[N_R][68] half2 across N_THR threads
template <typename SrcT, int N_R, int N_THR>
__device__ __forceinline__ void fa_load_Rx128_to_h2(
    half2 (&smem)[N_R][68],
    const SrcT * __restrict__ src,
    int row_base, int n_rows_total, int h_idx, int n_heads, int tid)
{
    constexpr int TOTAL_V8 = N_R * 16; // 16 groups of 8 elems per row
    #pragma unroll
    for (int idx = tid; idx < TOTAL_V8; idx += N_THR) {
        const int r  = idx >> 4;
        const int c8 = idx & 15;
        const int gr = row_base + r;
        if (gr < n_rows_total) {
            const int64_t off = ((int64_t)gr * n_heads + h_idx) * 128 + c8 * 8;
            if constexpr (std::is_same_v<SrcT, half>) {
                *reinterpret_cast<uint4 *>(&smem[r][c8 * 4]) =
                    __ldg(reinterpret_cast<const uint4 *>(src + off));
            } else {
                const float4 f0 = __ldg(reinterpret_cast<const float4 *>(src + off + 0));
                const float4 f1 = __ldg(reinterpret_cast<const float4 *>(src + off + 4));
                smem[r][c8 * 4 + 0] = __floats2half2_rn(f0.x, f0.y);
                smem[r][c8 * 4 + 1] = __floats2half2_rn(f0.z, f0.w);
                smem[r][c8 * 4 + 2] = __floats2half2_rn(f1.x, f1.y);
                smem[r][c8 * 4 + 3] = __floats2half2_rn(f1.z, f1.w);
            }
        } else {
            *reinterpret_cast<uint4 *>(&smem[r][c8 * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
}

// Load [32, 128] Q4_1 KV tile (4 blocks/row = 128 blocks) across N_THR threads (128 or 256)
template <int N_THR>
__device__ __forceinline__ void fa_load_32x128_q4_1_to_h2(
    half2 (&smem)[32][68],
    const volta_block_q4_1 * __restrict__ src,
    int row_base, int n_rows_total, int h_kv, int H_kv, int tid)
{
    if (tid >= 128) return;
    const int r   = tid >> 2;
    const int blk = tid & 3;
    const int gr  = row_base + r;
    const int c_h2 = blk * 16;
    if (gr < n_rows_total) {
        const volta_block_q4_1 * b = src + ((int64_t)gr * H_kv + h_kv) * 4 + blk;
        const half2 dm = b->dm;
        const float d = __half2float(__low2half(dm));
        const float m = __half2float(__high2half(dm));
        const uint32_t * qs4 = reinterpret_cast<const uint32_t *>(b->qs);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = qs4[w];
            const float l0 = fminf(fmaxf((float)((v >>  0) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float l1 = fminf(fmaxf((float)((v >>  8) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float l2 = fminf(fmaxf((float)((v >> 16) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float l3 = fminf(fmaxf((float)((v >> 24) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float h0 = fminf(fmaxf((float)((v >>  4) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float h1 = fminf(fmaxf((float)((v >> 12) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float h2 = fminf(fmaxf((float)((v >> 20) & 0xFu) * d + m, -65504.0f), 65504.0f);
            const float h3 = fminf(fmaxf((float)((v >> 28) & 0xFu) * d + m, -65504.0f), 65504.0f);
            smem[r][c_h2 + w * 2 + 0]     = __floats2half2_rn(l0, l1);
            smem[r][c_h2 + w * 2 + 1]     = __floats2half2_rn(l2, l3);
            smem[r][c_h2 + 8 + w * 2 + 0] = __floats2half2_rn(h0, h1);
            smem[r][c_h2 + 8 + w * 2 + 1] = __floats2half2_rn(h2, h3);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) smem[r][c_h2 + j] = __float2half2_rn(0.0f);
    }
}

#endif // VOLTA_FA_SM70 || VOLTA_FA_SM80

#if VOLTA_FA_SM70

__device__ __forceinline__ int fa_r_in_warp(int lane) {
    return (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 3);
}

__device__ __forceinline__ void fa_mma_m8n8k4_k8(float d[8], const half2 a[4], const half2 b[4]) {
    const int * ai = reinterpret_cast<const int *>(a);
    const int * bi = reinterpret_cast<const int *>(b);
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13}, {%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(ai[0]), "r"(ai[1]), "r"(bi[0]), "r"(bi[1]),
          "r"(ai[2]), "r"(ai[3]), "r"(bi[2]), "r"(bi[3]));
}

// Volta sm_70 native row.row HMMA.884 (A[32, 8] row-major @ B[8, 8] row-major -> C[32, 8])
// Zero transpose needed for P@V, dS@K, P^T@dO, dS^T@Q!
__device__ __forceinline__ void fa_mma_m8n8k4_rr_k8(float d[8], const half2 a[4], const half2 b[4]) {
    const int * ai = reinterpret_cast<const int *>(a);
    const int * bi = reinterpret_cast<const int *>(b);
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13}, {%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(ai[0]), "r"(ai[1]), "r"(bi[0]), "r"(bi[1]),
          "r"(ai[2]), "r"(ai[3]), "r"(bi[2]), "r"(bi[3]));
}

// Transpose src[32][68] -> dst[128][20] across N_THR threads (128 or 256!)
template <int N_THR>
__device__ __forceinline__ void fa_transpose_32x128_to_128x32(
    const half2 (&src)[32][68],
    half2 (&dst)[128][20],
    int tid)
{
    if constexpr (N_THR == 256) {
        // 256 threads: 2 threads per d-row (k2 in 0..7 or 8..15) -> 2x faster!
        const int d   = tid >> 1;
        const int dh  = d >> 1;
        const int hi  = d & 1;
        const int k0  = (tid & 1) * 8;
        #pragma unroll
        for (int k2 = k0; k2 < k0 + 8; ++k2) {
            const half2 v0 = src[k2 * 2 + 0][dh];
            const half2 v1 = src[k2 * 2 + 1][dh];
            const half h0 = hi ? __high2half(v0) : __low2half(v0);
            const half h1 = hi ? __high2half(v1) : __low2half(v1);
            dst[d][k2] = __halves2half2(h0, h1);
        }
    } else {
        const int d  = tid;
        const int dh = d >> 1;
        const int hi = d & 1;
        #pragma unroll
        for (int k2 = 0; k2 < 16; ++k2) {
            const half2 v0 = src[k2 * 2 + 0][dh];
            const half2 v1 = src[k2 * 2 + 1][dh];
            const half h0 = hi ? __high2half(v0) : __low2half(v0);
            const half h1 = hi ? __high2half(v1) : __low2half(v1);
            dst[d][k2] = __halves2half2(h0, h1);
        }
    }
}

#endif // VOLTA_FA_SM70

// ---------------------------------------------------------------------------
// 1. Forward Flash Attention (F16 or Q4_1 KV) with exact LSE save
//    BQ=32, BK=32, Hd=128, 4 warps = 128 threads, occ=2, 0 spills
// ---------------------------------------------------------------------------
template <bool IS_Q4_1, bool FP16_VKQ = false>
__global__ void __launch_bounds__(128, 2)
volta_fattn_fwd_lse_kernel(
    const half * __restrict__ Q,
    const void * __restrict__ K_cache,
    const void * __restrict__ V_cache,
    float * __restrict__ O,
    float * __restrict__ LSE,
    int T, int L_kv, int s_pos,
    int H, int H_kv, int window,
    float scale)
{
#if VOLTA_FA_SM70
    const int q_block = blockIdx.x * 32;
    const int h       = blockIdx.y;
    const int gqa     = H / H_kv;
    const int h_kv    = h / gqa;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ half2 sQ[32][68];
    __shared__ half2 sK[32][68];
    __shared__ half2 sVt[128][20];
    __shared__ float sS[32][36];
    __shared__ half2 sP[32][20];
    __shared__ float sM[32];
    __shared__ float sL[32];
    __shared__ float sAlpha[32];

    fa_load_Rx128_to_h2<half, 32, 128>(sQ, Q, q_block, T, h, H, tid);
    if (tid < 32) {
        sM[tid] = -1e30f;
        sL[tid] = 0.0f;
    }
    __syncthreads();

    const int q_pos_min = s_pos + q_block;
    const int q_pos_max = s_pos + min(T - 1, q_block + 31);
    const int kv_start  = (window > 0) ? max(0, (q_pos_min - window + 1) & ~31) : 0;
    const int kv_end    = min(L_kv, q_pos_max + 1);

    const int a_row_lane = fa_r_in_warp(lane);
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base = (lane & 2);

    float o_acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) o_acc[j][l] = 0.0f;

    for (int k_block = kv_start; k_block < kv_end; k_block += 32) {
        if constexpr (IS_Q4_1) {
            fa_load_32x128_q4_1_to_h2<128>(sK, reinterpret_cast<const volta_block_q4_1 *>(K_cache), k_block, L_kv, h_kv, H_kv, tid);
        } else {
            fa_load_Rx128_to_h2<half, 32, 128>(sK, reinterpret_cast<const half *>(K_cache), k_block, L_kv, h_kv, H_kv, tid);
        }
        __syncthreads();

        float s_acc[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            half2 a[4], b[4];
            *reinterpret_cast<uint4 *>(a) = *reinterpret_cast<const uint4 *>(&sQ[a_row_lane][kd * 4]);
            *reinterpret_cast<uint4 *>(b) = *reinterpret_cast<const uint4 *>(&sK[warp * 8 + b_row_lane][kd * 4]);
            fa_mma_m8n8k4_k8(s_acc, a, b);
        }

        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int qr = i_base + (l & 2);
            const int kc = warp * 8 + j_base + (l & 5);
            const int q_pos = s_pos + q_block + qr;
            const int k_pos = k_block + kc;
            const bool valid = (q_block + qr < T) && (k_pos < L_kv) &&
                               (k_pos <= q_pos) && (window <= 0 || (q_pos - k_pos) < window);
            sS[qr][kc] = valid ? (s_acc[l] * scale) : -1e30f;
        }
        __syncthreads();

        if constexpr (IS_Q4_1) {
            fa_load_32x128_q4_1_to_h2<128>(sK, reinterpret_cast<const volta_block_q4_1 *>(V_cache), k_block, L_kv, h_kv, H_kv, tid);
        } else {
            fa_load_Rx128_to_h2<half, 32, 128>(sK, reinterpret_cast<const half *>(V_cache), k_block, L_kv, h_kv, H_kv, tid);
        }

        if (tid < 32) {
            const int qr = tid;
            float m_old = sM[qr];
            float m_new = m_old;
            #pragma unroll
            for (int k = 0; k < 32; ++k) m_new = fmaxf(m_new, sS[qr][k]);
            const float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
            float l_new = sL[qr] * alpha;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float s0 = sS[qr][k * 2 + 0];
                const float s1 = sS[qr][k * 2 + 1];
                const float p0 = (s0 > -1e20f) ? expf(s0 - m_new) : 0.0f;
                const float p1 = (s1 > -1e20f) ? expf(s1 - m_new) : 0.0f;
                l_new += p0 + p1;
                sP[qr][k] = __floats2half2_rn(p0, p1);
            }
            sM[qr]     = m_new;
            sL[qr]     = l_new;
            sAlpha[qr] = alpha;
        }
        __syncthreads();

        fa_transpose_32x128_to_128x32<128>(sK, sVt, tid);
        __syncthreads();

        const float a_even = FP16_VKQ ? __half2float(__float2half_rn(sAlpha[i_base]))     : sAlpha[i_base];
        const float a_odd  = FP16_VKQ ? __half2float(__float2half_rn(sAlpha[i_base + 2])) : sAlpha[i_base + 2];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float v = o_acc[j][l] * ((l & 2) ? a_odd : a_even);
                o_acc[j][l] = FP16_VKQ ? __half2float(__float2half_rn(v)) : v;
            }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            half2 a[4];
            *reinterpret_cast<uint4 *>(a) = *reinterpret_cast<const uint4 *>(&sP[a_row_lane][ks * 4]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 b[4];
                *reinterpret_cast<uint4 *>(b) = *reinterpret_cast<const uint4 *>(&sVt[warp * 32 + j * 8 + b_row_lane][ks * 4]);
                fa_mma_m8n8k4_k8(o_acc[j], a, b);
                if constexpr (FP16_VKQ) {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        o_acc[j][l] = __half2float(__float2half_rn(o_acc[j][l]));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid < 32 && (q_block + tid) < T) {
        const float l = sL[tid];
        LSE[(int64_t)h * T + q_block + tid] = (l > 0.0f) ? (sM[tid] + logf(l)) : -1e30f;
    }
    const float inv_even = (sL[i_base]     > 0.0f) ? (1.0f / sL[i_base])     : 0.0f;
    const float inv_odd  = (sL[i_base + 2] > 0.0f) ? (1.0f / sL[i_base + 2]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int qr = i_base + (l & 2);
            const int dc = warp * 32 + j * 8 + j_base + (l & 5);
            if ((q_block + qr) < T && dc < 128) {
                const float inv_l = (l & 2) ? inv_odd : inv_even;
                O[((int64_t)(q_block + qr) * H + h) * 128 + dc] = o_acc[j][l] * inv_l;
            }
        }
    }
#elif VOLTA_FA_SM80
    // Ampere / Hopper / Blackwell (sm_80..sm_121) Tensor-Core WMMA <16,16,16> FlashAttention forward!
    // BQ=32, BK=32, Hd=128, 4 warps = 128 threads, 41.8 KB SMEM (occ=2!), O(log N) lazy O-rescale!
    using namespace nvcuda;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int q_block = blockIdx.x * 32;
    const int h = blockIdx.y;
    if (h >= H || q_block >= T) return;

    const int h_kv = h / (H / H_kv);
    const int q_min_pos = s_pos + q_block;
    const int q_max_pos = s_pos + min(T - 1, q_block + 31);
    const int kv_start  = (window > 0) ? max(0, q_min_pos - window + 1) : 0;
    const int kv_end    = min(L_kv, q_max_pos + 1);

    // WMMA load/store_matrix_sync require 256-bit (32 B) aligned tile pointers!
    __shared__ __align__(32) half2 sQ[32][68];
    __shared__ __align__(32) half2 sKV[32][68];
    __shared__ __align__(32) float sO[32][132];
    __shared__ __align__(32) float sS[32][36];
    __shared__ __align__(32) half  sP[32][40];
    __shared__ float sM[32];
    __shared__ float sL[32];
    __shared__ float sAlpha[32];
    __shared__ int   sNeedRescale;

    fa_load_Rx128_to_h2<half, 32, 128>(sQ, Q, q_block, T, h, H, tid);
    if (tid < 32) {
        sM[tid] = -1.0e30f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    __syncthreads();

    const half * Q_h  = reinterpret_cast<const half *>(&sQ[0][0]);
    const half * KV_h = reinterpret_cast<const half *>(&sKV[0][0]);
    const int w_q = warp >> 1; // 0..1 (rows 0..15 or 16..31)
    const int w_k = warp & 1;  // 0..1 (cols 0..15 or 16..31 for S; d 0..63 or 64..127 for O)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(o_frag[j], 0.0f);

    const int r_row = tid >> 2;        // 0..31
    const int c_sub = (tid & 3) * 8;   // 0, 8, 16, 24

    for (int kv_base = kv_start; kv_base < kv_end; kv_base += 32) {
        if constexpr (IS_Q4_1) {
            fa_load_32x128_q4_1_to_h2<128>(sKV, reinterpret_cast<const volta_block_q4_1 *>(K_cache), kv_base, kv_end, h_kv, H_kv, tid);
        } else {
            fa_load_Rx128_to_h2<half, 32, 128>(sKV, reinterpret_cast<const half *>(K_cache), kv_base, kv_end, h_kv, H_kv, tid);
        }
        if (tid == 0) sNeedRescale = 0;
        __syncthreads();

        // 1. S[16,16] = Q[w_q*16..+15, 0..127] @ K[w_k*16..+15, 0..127]^T
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        #pragma unroll
        for (int d0 = 0; d0 < 128; d0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
            wmma::load_matrix_sync(a_f, Q_h  + (w_q * 16) * 136 + d0, 136);
            wmma::load_matrix_sync(b_f, KV_h + (w_k * 16) * 136 + d0, 136);
            wmma::mma_sync(s_frag, a_f, b_f, s_frag);
        }
        wmma::store_matrix_sync(&sS[w_q * 16][w_k * 16], s_frag, 36, wmma::mem_row_major);
        __syncthreads();

        // 2. Exact FP32 online softmax (4 lanes per Q-row, 8 K-cols per lane) + load V into sKV!
        const int qr = q_block + r_row;
        const int qpos = s_pos + qr;
        float sc[8];
        float local_m = -1.0e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kpos = kv_base + c_sub + j;
            const bool valid = (qr < T) && (kpos < kv_end) && (kpos <= qpos) && (window == 0 || (qpos - kpos) < window);
            const float v = valid ? (sS[r_row][c_sub + j] * scale) : -1.0e30f;
            sc[j] = v;
            if (v > local_m) local_m = v;
        }
        local_m = fmaxf(local_m, __shfl_xor_sync(0xFFFFFFFFu, local_m, 1));
        local_m = fmaxf(local_m, __shfl_xor_sync(0xFFFFFFFFu, local_m, 2));

        const float m_prev = sM[r_row];
        const float m_new  = fmaxf(m_prev, local_m);
        const bool has_any = (m_new > -1.0e20f);
        const float alpha  = (m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f;

        float local_l = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float p = (has_any && sc[j] > -1.0e20f) ? expf(sc[j] - m_new) : 0.0f;
            sP[r_row][c_sub + j] = __float2half_rn(p);
            local_l += p;
        }
        local_l += __shfl_xor_sync(0xFFFFFFFFu, local_l, 1);
        local_l += __shfl_xor_sync(0xFFFFFFFFu, local_l, 2);
        __syncwarp(); // all 4 quad lanes have read sM[r_row] before lane 0 overwrites it

        if ((tid & 3) == 0) {
            sM[r_row] = m_new;
            sL[r_row] = sL[r_row] * alpha + local_l;
            sAlpha[r_row] = alpha;
            if (m_prev > -1.0e20f && m_new > m_prev) sNeedRescale = 1;
        }

        // Load V tile into sKV (sS is no longer needed; sKV is free after S matmul!)
        if constexpr (IS_Q4_1) {
            fa_load_32x128_q4_1_to_h2<128>(sKV, reinterpret_cast<const volta_block_q4_1 *>(V_cache), kv_base, kv_end, h_kv, H_kv, tid);
        } else {
            fa_load_Rx128_to_h2<half, 32, 128>(sKV, reinterpret_cast<const half *>(V_cache), kv_base, kv_end, h_kv, H_kv, tid);
        }
        __syncthreads();

        // 3. Lazy O-rescale (triggered only O(log N) times across 65K context!)
        if (sNeedRescale) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::store_matrix_sync(&sO[w_q * 16][w_k * 64 + j * 16], o_frag[j], 132, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx = tid; idx < 32 * 128; idx += 128) {
                const int r = idx >> 7;
                const int d = idx & 127;
                sO[r][d] *= sAlpha[r];
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(o_frag[j], &sO[w_q * 16][w_k * 64 + j * 16], 132, wmma::mem_row_major);
            }
        }

        // 4. O[w_q*16..+15, w_k*64..+63] += P[w_q*16..+15, 0..31] @ V[0..31, w_k*64..+63]
        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_f;
            wmma::load_matrix_sync(p_f, &sP[w_q * 16][k0], 40);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_f;
                wmma::load_matrix_sync(v_f, KV_h + k0 * 136 + (w_k * 64 + j * 16), 136);
                wmma::mma_sync(o_frag[j], p_f, v_f, o_frag[j]);
            }
        }
        __syncthreads();
    }

    // Store O and LSE
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(&sO[w_q * 16][w_k * 64 + j * 16], o_frag[j], 132, wmma::mem_row_major);
    }
    __syncthreads();
    if (tid < 32) {
        const int qr = q_block + tid;
        if (qr < T) {
            LSE[(int64_t)h * T + qr] = (sL[tid] > 0.0f) ? (sM[tid] + logf(sL[tid])) : -INFINITY;
        }
    }
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        const int r = idx >> 7;
        const int d = idx & 127;
        const int qr = q_block + r;
        if (qr < T) {
            const float inv_l = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
            O[((int64_t)qr * H + h) * 128 + d] = sO[r][d] * inv_l;
        }
    }
#else
    // Portable exact FP32/FP16 FlashAttention forward (works on sm_75!)
    // 128 threads = 4 warps per block; each warp handles 8 query rows; lane 0..31 holds 4 Hd=128 elems.
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_block = blockIdx.x * 32;
    const int h = blockIdx.y;
    if (h >= H || q_block >= T) return;

    const int h_kv = h / (H / H_kv);
    const int q_min_pos = s_pos + q_block;
    const int q_max_pos = s_pos + min(T - 1, q_block + 31);
    const int kv_start  = (window > 0) ? max(0, q_min_pos - window + 1) : 0;
    const int kv_end    = min(L_kv, q_max_pos + 1);

    __shared__ float sm_k[16][128];
    __shared__ float sm_v[16][128];

    auto load_kv_16 = [&](int kv_base) {
        if constexpr (IS_Q4_1) {
            // 16 rows * 4 blocks = 64 blocks; first 64 threads each dequantize 1 block_q4_1 (32 elems)
            if (tid < 64) {
                const int r = tid >> 2;
                const int blk = tid & 3;
                const int gr = kv_base + r;
                const int c0 = blk * 32;
                if (gr < kv_end) {
                    const volta_block_q4_1 * bk = reinterpret_cast<const volta_block_q4_1 *>(K_cache) + ((int64_t)gr * H_kv + h_kv) * 4 + blk;
                    const volta_block_q4_1 * bv = reinterpret_cast<const volta_block_q4_1 *>(V_cache) + ((int64_t)gr * H_kv + h_kv) * 4 + blk;
                    const float dk = __half2float(__low2half(bk->dm));
                    const float mk = __half2float(__high2half(bk->dm));
                    const float dv = __half2float(__low2half(bv->dm));
                    const float mv = __half2float(__high2half(bv->dm));
                    #pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t qk = bk->qs[b];
                        const uint8_t qv = bv->qs[b];
                        sm_k[r][c0 + b]      = dk * (float)(qk & 0x0Fu) + mk;
                        sm_k[r][c0 + 16 + b] = dk * (float)(qk >> 4)    + mk;
                        sm_v[r][c0 + b]      = dv * (float)(qv & 0x0Fu) + mv;
                        sm_v[r][c0 + 16 + b] = dv * (float)(qv >> 4)    + mv;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) { sm_k[r][c0 + j] = 0.0f; sm_v[r][c0 + j] = 0.0f; }
                }
            }
        } else {
            const half * kh = reinterpret_cast<const half *>(K_cache);
            const half * vh = reinterpret_cast<const half *>(V_cache);
            for (int idx = tid; idx < 16 * 128; idx += 128) {
                const int r = idx >> 7;
                const int d = idx & 127;
                const int gr = kv_base + r;
                if (gr < kv_end) {
                    const int64_t off = ((int64_t)gr * H_kv + h_kv) * 128 + d;
                    sm_k[r][d] = __half2float(__ldg(kh + off));
                    sm_v[r][d] = __half2float(__ldg(vh + off));
                } else {
                    sm_k[r][d] = 0.0f;
                    sm_v[r][d] = 0.0f;
                }
            }
        }
    };

    float qv[8][4], ov[8][4];
    float m_max[8], l_sum[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int qr = q_block + warp * 8 + u;
        m_max[u] = -INFINITY;
        l_sum[u] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ov[u][i] = 0.0f;
            qv[u][i] = (qr < T) ? __half2float(__ldg(Q + ((int64_t)qr * H + h) * 128 + lane * 4 + i)) : 0.0f;
        }
    }

    for (int kv_base = kv_start; kv_base < kv_end; kv_base += 16) {
        load_kv_16(kv_base);
        __syncthreads();
        const int n_k = min(16, kv_end - kv_base);
        for (int u = 0; u < 8; ++u) {
            const int qr = q_block + warp * 8 + u;
            if (qr >= T) continue;
            const int qpos = s_pos + qr;
            for (int r = 0; r < n_k; ++r) {
                const int kpos = kv_base + r;
                if (kpos > qpos || (window > 0 && (qpos - kpos) >= window)) continue;
                float dot = qv[u][0] * sm_k[r][lane * 4 + 0]
                          + qv[u][1] * sm_k[r][lane * 4 + 1]
                          + qv[u][2] * sm_k[r][lane * 4 + 2]
                          + qv[u][3] * sm_k[r][lane * 4 + 3];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                dot *= scale;
                const float m_new = fmaxf(m_max[u], dot);
                const float e_old = (m_max[u] == -INFINITY) ? 0.0f : expf(m_max[u] - m_new);
                const float e_cur = expf(dot - m_new);
                l_sum[u] = l_sum[u] * e_old + e_cur;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ov[u][i] = ov[u][i] * e_old + e_cur * sm_v[r][lane * 4 + i];
                }
                m_max[u] = m_new;
            }
        }
        __syncthreads();
    }

    for (int u = 0; u < 8; ++u) {
        const int qr = q_block + warp * 8 + u;
        if (qr >= T) continue;
        const float inv_l = (l_sum[u] > 0.0f) ? (1.0f / l_sum[u]) : 0.0f;
        float * dst_o = O + ((int64_t)qr * H + h) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = ov[u][i] * inv_l;
        if (lane == 0) LSE[(int64_t)h * T + qr] = (l_sum[u] > 0.0f) ? (m_max[u] + logf(l_sum[u])) : -INFINITY;
    }
#endif
}

// ---------------------------------------------------------------------------
// 2. Prep D[h, t] = dot(dO[t, h, :], O[t, h, :])
// ---------------------------------------------------------------------------
__global__ void volta_fattn_bwd_prep_d_kernel(
    const float * __restrict__ O,
    const float * __restrict__ dO,
    float * __restrict__ D,
    int T, int H)
{
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total = T * H;
    if (row >= total) return;
    const int lane = threadIdx.x & 31;
    const int t = row / H;
    const int h = row - t * H;
    const float4 * o4  = reinterpret_cast<const float4 *>(O  + (int64_t)row * 128);
    const float4 * do4 = reinterpret_cast<const float4 *>(dO + (int64_t)row * 128);
    const float4 ov  = o4[lane];
    const float4 dov = do4[lane];
    float s = ov.x * dov.x + ov.y * dov.y + ov.z * dov.z + ov.w * dov.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) D[(int64_t)h * T + t] = s;
}

// ---------------------------------------------------------------------------
// 3. Backward dQ Kernel v4 (ZERO TRANSPOSE via native Volta m8n8k4.row.row!)
//    - BQ=32, BK=32, 4 warps = 128 thr, ONLY 37,632 B SMEM (occ=2, 0 spills!)
//    - Eliminates sKt[128][20] AND fa_transpose AND 1 __syncthreads() per tile!
//    - Interleaves dP = dO@V^T and S = Q@K^T (2x HMMA ILP) -> ONLY 2 barriers/tile!
// ---------------------------------------------------------------------------
template <bool IS_Q4_1>
__global__ void __launch_bounds__(128, 2)
volta_fattn_bwd_dq_v3_kernel(
    const half * __restrict__ Q,
    const void * __restrict__ K_cache,
    const void * __restrict__ V_cache,
    const float * __restrict__ dO,
    const float * __restrict__ LSE,
    const float * __restrict__ D,
    float * __restrict__ dQ,
    int T, int L_kv, int s_pos,
    int H, int H_kv, int window,
    float scale)
{
#if VOLTA_FA_SM70
    const int q_block = blockIdx.x * 32;
    const int h       = blockIdx.y;
    const int gqa     = H / H_kv;
    const int h_kv    = h / gqa;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ half2 sQ[32][68];        //  8,704 B
    __shared__ half2 sdO[32][68];       //  8,704 B
    __shared__ half2 sK[32][68];        //  8,704 B
    __shared__ half2 sV[32][68];        //  8,704 B
    __shared__ half2 sdS[32][20];       //  2,560 B
    __shared__ float sLSE[32];
    __shared__ float sD[32];
    // Total SMEM = 37,632 B (36.75 KiB -> occ=2, ONLY 2 barriers per 32 keys!)

    fa_load_Rx128_to_h2<half,  32, 128>(sQ,  Q,  q_block, T, h, H, tid);
    fa_load_Rx128_to_h2<float, 32, 128>(sdO, dO, q_block, T, h, H, tid);
    if (tid < 32) {
        const int gq = q_block + tid;
        sLSE[tid] = (gq < T) ? LSE[(int64_t)h * T + gq] : 0.0f;
        sD[tid]   = (gq < T) ? D[(int64_t)h * T + gq]   : 0.0f;
    }
    __syncthreads();

    const int q_pos_min = s_pos + q_block;
    const int q_pos_max = s_pos + min(T - 1, q_block + 31);
    const int kv_start  = (window > 0) ? max(0, (q_pos_min - window + 1) & ~31) : 0;
    const int kv_end    = min(L_kv, q_pos_max + 1);

    const int a_row_lane = fa_r_in_warp(lane);
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int b_rr_k     = lane & 3;
    const int b_rr_c2    = (lane >> 4) * 2; // 0 or 2 half2 (4 half cols)
    const int i_base     = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base     = (lane & 2);

    const float lse_e  = sLSE[i_base],     lse_o  = sLSE[i_base + 2];
    const float d_e    = sD[i_base],       d_o    = sD[i_base + 2];
    const int   qpos_e = s_pos + q_block + i_base;
    const int   qpos_o = s_pos + q_block + i_base + 2;
    const bool  qval_e = (q_block + i_base) < T;
    const bool  qval_o = (q_block + i_base + 2) < T;

    float dq_acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) dq_acc[j][l] = 0.0f;

    for (int k_block = kv_start; k_block < kv_end; k_block += 32) {
        // 1. Load K AND V together -> Barrier #1
        if constexpr (IS_Q4_1) {
            fa_load_32x128_q4_1_to_h2<128>(sK, reinterpret_cast<const volta_block_q4_1 *>(K_cache), k_block, L_kv, h_kv, H_kv, tid);
            fa_load_32x128_q4_1_to_h2<128>(sV, reinterpret_cast<const volta_block_q4_1 *>(V_cache), k_block, L_kv, h_kv, H_kv, tid);
        } else {
            fa_load_Rx128_to_h2<half, 32, 128>(sK, reinterpret_cast<const half *>(K_cache), k_block, L_kv, h_kv, H_kv, tid);
            fa_load_Rx128_to_h2<half, 32, 128>(sV, reinterpret_cast<const half *>(V_cache), k_block, L_kv, h_kv, H_kv, tid);
        }
        __syncthreads();

        // 2. Interleaved dP = dO@V^T and S = Q@K^T (2x HMMA ILP!)
        float dp_acc[8] = {0,0,0,0,0,0,0,0};
        float s_acc[8]  = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            half2 a_do[4], b_v[4], a_q[4], b_k[4];
            *reinterpret_cast<uint4 *>(a_do) = *reinterpret_cast<const uint4 *>(&sdO[a_row_lane][kd * 4]);
            *reinterpret_cast<uint4 *>(b_v)  = *reinterpret_cast<const uint4 *>(&sV[warp * 8 + b_row_lane][kd * 4]);
            *reinterpret_cast<uint4 *>(a_q)  = *reinterpret_cast<const uint4 *>(&sQ[a_row_lane][kd * 4]);
            *reinterpret_cast<uint4 *>(b_k)  = *reinterpret_cast<const uint4 *>(&sK[warp * 8 + b_row_lane][kd * 4]);
            fa_mma_m8n8k4_k8(dp_acc, a_do, b_v);
            fa_mma_m8n8k4_k8(s_acc,  a_q,  b_k);
        }

        // Direct half2 dS packing into sdS[32][20] -> Barrier #2
        auto calc_ds = [&](int l, int qpos, bool qval, float lse_v, float d_v, int kc) -> float {
            const int k_pos = k_block + kc;
            if (qval && k_pos < L_kv && k_pos <= qpos && (window <= 0 || (qpos - k_pos) < window)) {
                const float p = __expf(s_acc[l] * scale - lse_v);
                return p * (dp_acc[l] - d_v) * scale;
            }
            return 0.0f;
        };
        const int kc0 = warp * 8 + j_base;
        const int kc4 = kc0 + 4;
        sdS[i_base    ][kc0 >> 1] = __floats2half2_rn(calc_ds(0, qpos_e, qval_e, lse_e, d_e, kc0),
                                                      calc_ds(1, qpos_e, qval_e, lse_e, d_e, kc0 + 1));
        sdS[i_base + 2][kc0 >> 1] = __floats2half2_rn(calc_ds(2, qpos_o, qval_o, lse_o, d_o, kc0),
                                                      calc_ds(3, qpos_o, qval_o, lse_o, d_o, kc0 + 1));
        sdS[i_base    ][kc4 >> 1] = __floats2half2_rn(calc_ds(4, qpos_e, qval_e, lse_e, d_e, kc4),
                                                      calc_ds(5, qpos_e, qval_e, lse_e, d_e, kc4 + 1));
        sdS[i_base + 2][kc4 >> 1] = __floats2half2_rn(calc_ds(6, qpos_o, qval_o, lse_o, d_o, kc4),
                                                      calc_ds(7, qpos_o, qval_o, lse_o, d_o, kc4 + 1));
        __syncthreads();

        // 3. dQ[32, 128] += dS[32, 32] @ K[32, 128] DIRECTLY via m8n8k4.row.row (ZERO transpose!)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            half2 a[4];
            *reinterpret_cast<uint4 *>(a) = *reinterpret_cast<const uint4 *>(&sdS[a_row_lane][ks * 4]);
            const int k0 = ks * 8 + b_rr_k;
            const int k4 = k0 + 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d_h2 = warp * 16 + j * 4 + b_rr_c2;
                half2 b[4];
                *reinterpret_cast<uint2 *>(&b[0]) = *reinterpret_cast<const uint2 *>(&sK[k0][d_h2]);
                *reinterpret_cast<uint2 *>(&b[2]) = *reinterpret_cast<const uint2 *>(&sK[k4][d_h2]);
                fa_mma_m8n8k4_rr_k8(dq_acc[j], a, b);
            }
        }
        __syncthreads();
    }

    // Write dQ[T, H, 128]
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int qr = i_base + (l & 2);
            const int dc = warp * 32 + j * 8 + j_base + (l & 5);
            if ((q_block + qr) < T && dc < 128) {
                dQ[((int64_t)(q_block + qr) * H + h) * 128 + dc] = dq_acc[j][l];
            }
        }
    }
#elif VOLTA_FA_SM80
    // Ampere / Hopper / Blackwell (sm_80..sm_121) Tensor-Core WMMA <16,16,16> FlashAttention bwd dQ!
    // BQ=32, BK=32, Hd=128, 4 warps = 128 threads, 46.8 KB SMEM (occ=2!), supports F16 & on-the-fly Q4_1!
    using namespace nvcuda;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int q_block = blockIdx.x * 32;
    const int h = blockIdx.y;
    if (h >= H || q_block >= T) return;

    const int h_kv = h / (H / H_kv);
    const int q_min_pos = s_pos + q_block;
    const int q_max_pos = s_pos + min(T - 1, q_block + 31);
    const int kv_start  = (window > 0) ? max(0, q_min_pos - window + 1) : 0;
    const int kv_end    = min(L_kv, q_max_pos + 1);

    union dq_smem_u {
        struct {
            half2 sQ[32][68];
            half2 sDO[32][68];
            half2 sK[32][68];
            half2 sV[32][68];
            float sS[32][36];
            float sDP[32][36];
            half  sDS[32][40];
        } t;
        float sOut[32][132];
    };
    __shared__ __align__(32) dq_smem_u sm;
    __shared__ float sLSE[32];
    __shared__ float sD[32];

    fa_load_Rx128_to_h2<half,  32, 128>(sm.t.sQ,  Q,  q_block, T, h, H, tid);
    fa_load_Rx128_to_h2<float, 32, 128>(sm.t.sDO, dO, q_block, T, h, H, tid);
    if (tid < 32) {
        const int qr = q_block + tid;
        sLSE[tid] = (qr < T) ? LSE[(int64_t)h * T + qr] : 0.0f;
        sD[tid]   = (qr < T) ? D[(int64_t)h * T + qr]   : 0.0f;
    }
    __syncthreads();

    const half * Q_h  = reinterpret_cast<const half *>(&sm.t.sQ[0][0]);
    const half * DO_h = reinterpret_cast<const half *>(&sm.t.sDO[0][0]);
    const half * K_h  = reinterpret_cast<const half *>(&sm.t.sK[0][0]);
    const half * V_h  = reinterpret_cast<const half *>(&sm.t.sV[0][0]);
    const int w_q = warp >> 1;
    const int w_k = warp & 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dq_frag[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(dq_frag[j], 0.0f);

    const int r_row = tid >> 2;
    const int c_sub = (tid & 3) * 8;

    for (int kv_base = kv_start; kv_base < kv_end; kv_base += 32) {
        if constexpr (IS_Q4_1) {
            fa_load_32x128_q4_1_to_h2<128>(sm.t.sK, reinterpret_cast<const volta_block_q4_1 *>(K_cache), kv_base, kv_end, h_kv, H_kv, tid);
            fa_load_32x128_q4_1_to_h2<128>(sm.t.sV, reinterpret_cast<const volta_block_q4_1 *>(V_cache), kv_base, kv_end, h_kv, H_kv, tid);
        } else {
            fa_load_Rx128_to_h2<half, 32, 128>(sm.t.sK, reinterpret_cast<const half *>(K_cache), kv_base, kv_end, h_kv, H_kv, tid);
            fa_load_Rx128_to_h2<half, 32, 128>(sm.t.sV, reinterpret_cast<const half *>(V_cache), kv_base, kv_end, h_kv, H_kv, tid);
        }
        __syncthreads();

        // S = Q @ K^T and dP = dO @ V^T
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_f, dp_f;
        wmma::fill_fragment(s_f, 0.0f);
        wmma::fill_fragment(dp_f, 0.0f);
        #pragma unroll
        for (int d0 = 0; d0 < 128; d0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa_f, doa_f;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb_f, vb_f;
            wmma::load_matrix_sync(qa_f,  Q_h  + (w_q * 16) * 136 + d0, 136);
            wmma::load_matrix_sync(kb_f,  K_h  + (w_k * 16) * 136 + d0, 136);
            wmma::mma_sync(s_f, qa_f, kb_f, s_f);
            wmma::load_matrix_sync(doa_f, DO_h + (w_q * 16) * 136 + d0, 136);
            wmma::load_matrix_sync(vb_f,  V_h  + (w_k * 16) * 136 + d0, 136);
            wmma::mma_sync(dp_f, doa_f, vb_f, dp_f);
        }
        wmma::store_matrix_sync(&sm.t.sS[w_q * 16][w_k * 16],  s_f,  36, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm.t.sDP[w_q * 16][w_k * 16], dp_f, 36, wmma::mem_row_major);
        __syncthreads();

        // Compute dS[32, 32] in FP32 -> half
        const int qr = q_block + r_row;
        const int qpos = s_pos + qr;
        const float lse_v = sLSE[r_row];
        const float d_v   = sD[r_row];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kpos = kv_base + c_sub + j;
            const bool valid = (qr < T) && (kpos < kv_end) && (kpos <= qpos) && (window == 0 || (qpos - kpos) < window);
            float ds = 0.0f;
            if (valid) {
                const float p = expf(sm.t.sS[r_row][c_sub + j] * scale - lse_v);
                ds = p * (sm.t.sDP[r_row][c_sub + j] - d_v) * scale;
            }
            sm.t.sDS[r_row][c_sub + j] = __float2half_rn(ds);
        }
        __syncthreads();

        // dQ += dS @ K
        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> ds_f;
            wmma::load_matrix_sync(ds_f, &sm.t.sDS[w_q * 16][k0], 40);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> k_f;
                wmma::load_matrix_sync(k_f, K_h + k0 * 136 + (w_k * 64 + j * 16), 136);
                wmma::mma_sync(dq_frag[j], ds_f, k_f, dq_frag[j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(&sm.sOut[w_q * 16][w_k * 64 + j * 16], dq_frag[j], 132, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        const int r = idx >> 7;
        const int d = idx & 127;
        const int qr = q_block + r;
        if (qr < T) {
            dQ[((int64_t)qr * H + h) * 128 + d] = sm.sOut[r][d];
        }
    }
#else
    // Portable exact FP32 FlashAttention backward dQ (sm_75!)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_block = blockIdx.x * 32;
    const int h = blockIdx.y;
    if (h >= H || q_block >= T) return;

    const int h_kv = h / (H / H_kv);
    const int q_min_pos = s_pos + q_block;
    const int q_max_pos = s_pos + min(T - 1, q_block + 31);
    const int kv_start  = (window > 0) ? max(0, q_min_pos - window + 1) : 0;
    const int kv_end    = min(L_kv, q_max_pos + 1);

    __shared__ float sm_k[16][128];
    __shared__ float sm_v[16][128];

    auto load_kv_16 = [&](int kv_base) {
        if constexpr (IS_Q4_1) {
            if (tid < 64) {
                const int r = tid >> 2;
                const int blk = tid & 3;
                const int gr = kv_base + r;
                const int c0 = blk * 32;
                if (gr < kv_end) {
                    const volta_block_q4_1 * bk = reinterpret_cast<const volta_block_q4_1 *>(K_cache) + ((int64_t)gr * H_kv + h_kv) * 4 + blk;
                    const volta_block_q4_1 * bv = reinterpret_cast<const volta_block_q4_1 *>(V_cache) + ((int64_t)gr * H_kv + h_kv) * 4 + blk;
                    const float dk = __half2float(__low2half(bk->dm));
                    const float mk = __half2float(__high2half(bk->dm));
                    const float dv = __half2float(__low2half(bv->dm));
                    const float mv = __half2float(__high2half(bv->dm));
                    #pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t qk = bk->qs[b];
                        const uint8_t qv = bv->qs[b];
                        sm_k[r][c0 + b]      = dk * (float)(qk & 0x0Fu) + mk;
                        sm_k[r][c0 + 16 + b] = dk * (float)(qk >> 4)    + mk;
                        sm_v[r][c0 + b]      = dv * (float)(qv & 0x0Fu) + mv;
                        sm_v[r][c0 + 16 + b] = dv * (float)(qv >> 4)    + mv;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) { sm_k[r][c0 + j] = 0.0f; sm_v[r][c0 + j] = 0.0f; }
                }
            }
        } else {
            const half * kh = reinterpret_cast<const half *>(K_cache);
            const half * vh = reinterpret_cast<const half *>(V_cache);
            for (int idx = tid; idx < 16 * 128; idx += 128) {
                const int r = idx >> 7;
                const int d = idx & 127;
                const int gr = kv_base + r;
                if (gr < kv_end) {
                    const int64_t off = ((int64_t)gr * H_kv + h_kv) * 128 + d;
                    sm_k[r][d] = __half2float(__ldg(kh + off));
                    sm_v[r][d] = __half2float(__ldg(vh + off));
                } else {
                    sm_k[r][d] = 0.0f;
                    sm_v[r][d] = 0.0f;
                }
            }
        }
    };

    float qv[8][4], dov[8][4], dqv[8][4];
    float lse_r[8], d_r[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int qr = q_block + warp * 8 + u;
        lse_r[u] = (qr < T) ? LSE[(int64_t)h * T + qr] : 0.0f;
        d_r[u]   = (qr < T) ? D[(int64_t)h * T + qr]   : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dqv[u][i] = 0.0f;
            if (qr < T) {
                const int64_t off = ((int64_t)qr * H + h) * 128 + lane * 4 + i;
                qv[u][i]  = __half2float(__ldg(Q + off));
                dov[u][i] = __ldg(dO + off);
            } else {
                qv[u][i] = 0.0f;
                dov[u][i] = 0.0f;
            }
        }
    }

    for (int kv_base = kv_start; kv_base < kv_end; kv_base += 16) {
        load_kv_16(kv_base);
        __syncthreads();
        const int n_k = min(16, kv_end - kv_base);
        for (int u = 0; u < 8; ++u) {
            const int qr = q_block + warp * 8 + u;
            if (qr >= T) continue;
            const int qpos = s_pos + qr;
            for (int r = 0; r < n_k; ++r) {
                const int kpos = kv_base + r;
                if (kpos > qpos || (window > 0 && (qpos - kpos) >= window)) continue;
                float dot = qv[u][0] * sm_k[r][lane * 4 + 0]
                          + qv[u][1] * sm_k[r][lane * 4 + 1]
                          + qv[u][2] * sm_k[r][lane * 4 + 2]
                          + qv[u][3] * sm_k[r][lane * 4 + 3];
                float dp  = dov[u][0] * sm_v[r][lane * 4 + 0]
                          + dov[u][1] * sm_v[r][lane * 4 + 1]
                          + dov[u][2] * sm_v[r][lane * 4 + 2]
                          + dov[u][3] * sm_v[r][lane * 4 + 3];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    dp  += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
                }
                const float p  = expf(dot * scale - lse_r[u]);
                const float ds = p * (dp - d_r[u]) * scale;
                #pragma unroll
                for (int i = 0; i < 4; ++i) dqv[u][i] = fmaf(ds, sm_k[r][lane * 4 + i], dqv[u][i]);
            }
        }
        __syncthreads();
    }

    for (int u = 0; u < 8; ++u) {
        const int qr = q_block + warp * 8 + u;
        if (qr >= T) continue;
        float * dst = dQ + ((int64_t)qr * H + h) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = dqv[u][i];
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. Backward dK_leg, dV_leg v4 (ZERO TRANSPOSE via native Volta m8n8k4.row.row!)
//    - Eliminates sT[128][20] (-10,240 B SMEM -> 40,192 B, occ=2!)
//    - Loads Q and dO together, interleaves dP^T & S^T (2x HMMA ILP!)
//    - Computes dV += P^T@dO and dK += dS^T@Q directly via row.row -> ONLY 2 barriers/tile!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2)
volta_fattn_bwd_dkv_leg_kernel(
    const half * __restrict__ Q,
    const half * __restrict__ K_leg,
    const half * __restrict__ V_leg,
    const float * __restrict__ dO,
    const float * __restrict__ LSE,
    const float * __restrict__ D,
    float * __restrict__ dK_leg,
    float * __restrict__ dV_leg,
    int T, int s_pos,
    int H, int H_kv, int window,
    int gqa_splits,
    float scale)
{
#if VOLTA_FA_SM70
    const int k_block = blockIdx.x * 32;
    const int h_kv    = blockIdx.y;
    const int sp      = blockIdx.z;
    const int gqa     = H / H_kv;
    const int h_per   = (gqa + gqa_splits - 1) / gqa_splits;
    const int h_start = h_kv * gqa + sp * h_per;
    const int h_end   = min((h_kv + 1) * gqa, h_start + h_per);
    if (h_start >= h_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ half2 sK[32][68];          // 8,704 B
    __shared__ half2 sV[32][68];          // 8,704 B
    __shared__ half2 sQ[32][68];          // 8,704 B
    __shared__ half2 sdO[32][68];         // 8,704 B
    __shared__ half2 sPT[32][20];         // 2,560 B
    __shared__ half2 sdST[32][20];        // 2,560 B
    __shared__ float sLSE[32];
    __shared__ float sD[32];
    // Total SMEM = 40,192 B (39.25 KiB -> occ=2, ONLY 2 barriers per tile, 0 transposes!)

    fa_load_Rx128_to_h2<half, 32, 128>(sK, K_leg, k_block, T, h_kv, H_kv, tid);
    fa_load_Rx128_to_h2<half, 32, 128>(sV, V_leg, k_block, T, h_kv, H_kv, tid);
    __syncthreads();

    const int a_row_lane = fa_r_in_warp(lane);
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int b_rr_q     = lane & 3;
    const int b_rr_c2    = (lane >> 4) * 2;
    const int i_base     = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base     = (lane & 2);

    float dk_acc[4][8];
    float dv_acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            dk_acc[j][l] = 0.0f;
            dv_acc[j][l] = 0.0f;
        }

    const int q_start = k_block;
    const int q_end   = (window > 0) ? min(T, k_block + 31 + window) : T;
    const int kpos_e  = s_pos + k_block + i_base;
    const int kpos_o  = s_pos + k_block + i_base + 2;
    const bool kval_e = (k_block + i_base) < T;
    const bool kval_o = (k_block + i_base + 2) < T;

    for (int h = h_start; h < h_end; ++h) {
        for (int q_block = q_start; q_block < q_end; q_block += 32) {
            // 1. Load dO AND Q together -> Barrier #1
            fa_load_Rx128_to_h2<float, 32, 128>(sdO, dO, q_block, T, h, H, tid);
            fa_load_Rx128_to_h2<half,  32, 128>(sQ,  Q,  q_block, T, h, H, tid);
            if (tid < 32) {
                const int gq = q_block + tid;
                sLSE[tid] = (gq < T) ? LSE[(int64_t)h * T + gq] : 0.0f;
                sD[tid]   = (gq < T) ? D[(int64_t)h * T + gq]   : 0.0f;
            }
            __syncthreads();

            // 2. Interleaved dP^T = V@dO^T and S^T = K@Q^T (2x HMMA ILP!)
            float dpt_acc[8] = {0,0,0,0,0,0,0,0};
            float st_acc[8]  = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kd = 0; kd < 16; ++kd) {
                half2 a_v[4], b_do[4], a_k[4], b_q[4];
                *reinterpret_cast<uint4 *>(a_v)  = *reinterpret_cast<const uint4 *>(&sV[a_row_lane][kd * 4]);
                *reinterpret_cast<uint4 *>(b_do) = *reinterpret_cast<const uint4 *>(&sdO[warp * 8 + b_row_lane][kd * 4]);
                *reinterpret_cast<uint4 *>(a_k)  = *reinterpret_cast<const uint4 *>(&sK[a_row_lane][kd * 4]);
                *reinterpret_cast<uint4 *>(b_q)  = *reinterpret_cast<const uint4 *>(&sQ[warp * 8 + b_row_lane][kd * 4]);
                fa_mma_m8n8k4_k8(dpt_acc, a_v, b_do);
                fa_mma_m8n8k4_k8(st_acc,  a_k, b_q);
            }

            // Direct half2 packing of BOTH sPT and sdST -> Barrier #2
            auto pack_pt_dst = [&](int l0, int l1, int kpos, bool kval, int kr, int qc0) {
                float p0 = 0.0f, p1 = 0.0f, ds0 = 0.0f, ds1 = 0.0f;
                const int qp0 = s_pos + q_block + qc0;
                const int qp1 = qp0 + 1;
                if (kval && (q_block + qc0) < T && kpos <= qp0 && (window <= 0 || (qp0 - kpos) < window)) {
                    p0  = __expf(st_acc[l0] * scale - sLSE[qc0]);
                    ds0 = p0 * (dpt_acc[l0] - sD[qc0]) * scale;
                }
                if (kval && (q_block + qc0 + 1) < T && kpos <= qp1 && (window <= 0 || (qp1 - kpos) < window)) {
                    p1  = __expf(st_acc[l1] * scale - sLSE[qc0 + 1]);
                    ds1 = p1 * (dpt_acc[l1] - sD[qc0 + 1]) * scale;
                }
                sPT[kr][qc0 >> 1]  = __floats2half2_rn(p0, p1);
                sdST[kr][qc0 >> 1] = __floats2half2_rn(ds0, ds1);
            };
            const int qc0 = warp * 8 + j_base;
            pack_pt_dst(0, 1, kpos_e, kval_e, i_base,     qc0);
            pack_pt_dst(2, 3, kpos_o, kval_o, i_base + 2, qc0);
            pack_pt_dst(4, 5, kpos_e, kval_e, i_base,     qc0 + 4);
            pack_pt_dst(6, 7, kpos_o, kval_o, i_base + 2, qc0 + 4);
            __syncthreads();

            // 3. Interleaved dV += P^T@dO and dK += dS^T@Q directly via row.row (ZERO transpose!)
            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                half2 a_pt[4], a_ds[4];
                *reinterpret_cast<uint4 *>(a_pt) = *reinterpret_cast<const uint4 *>(&sPT[a_row_lane][qs * 4]);
                *reinterpret_cast<uint4 *>(a_ds) = *reinterpret_cast<const uint4 *>(&sdST[a_row_lane][qs * 4]);
                const int q0 = qs * 8 + b_rr_q;
                const int q4 = q0 + 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d_h2 = warp * 16 + j * 4 + b_rr_c2;
                    half2 b_do[4], b_q[4];
                    *reinterpret_cast<uint2 *>(&b_do[0]) = *reinterpret_cast<const uint2 *>(&sdO[q0][d_h2]);
                    *reinterpret_cast<uint2 *>(&b_do[2]) = *reinterpret_cast<const uint2 *>(&sdO[q4][d_h2]);
                    *reinterpret_cast<uint2 *>(&b_q[0])  = *reinterpret_cast<const uint2 *>(&sQ[q0][d_h2]);
                    *reinterpret_cast<uint2 *>(&b_q[2])  = *reinterpret_cast<const uint2 *>(&sQ[q4][d_h2]);
                    fa_mma_m8n8k4_rr_k8(dv_acc[j], a_pt, b_do);
                    fa_mma_m8n8k4_rr_k8(dk_acc[j], a_ds, b_q);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int kr = i_base + (l & 2);
            const int dc = warp * 32 + j * 8 + j_base + (l & 5);
            if ((k_block + kr) < T && dc < 128) {
                const int64_t off = ((int64_t)(k_block + kr) * H_kv + h_kv) * 128 + dc;
                if (gqa_splits == 1) {
                    dK_leg[off] = dk_acc[j][l];
                    dV_leg[off] = dv_acc[j][l];
                } else {
                    atomicAdd(&dK_leg[off], dk_acc[j][l]);
                    atomicAdd(&dV_leg[off], dv_acc[j][l]);
                }
            }
        }
    }
#elif VOLTA_FA_SM80
    // Ampere / Hopper / Blackwell (sm_80..sm_121) Tensor-Core WMMA <16,16,16> FlashAttention bwd dK/dV!
    // BK=32, BQ=32, Hd=128, 4 warps = 128 threads, 44.3 KB SMEM (occ=2!)
    using namespace nvcuda;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int k_block = blockIdx.x * 32;
    const int h_kv = blockIdx.y;
    const int split_id = blockIdx.z;
    if (h_kv >= H_kv || k_block >= T) return;

    const int gqa = H / H_kv;
    const int h_per_split = (gqa + gqa_splits - 1) / gqa_splits;
    const int h0 = h_kv * gqa + split_id * h_per_split;
    const int h1 = min(h_kv * gqa + gqa, h0 + h_per_split);

    union dkv_smem_u {
        struct {
            half2 sK[32][68];
            half2 sV[32][68];
            half2 sQ[32][68];
            half2 sDO[32][68];
            union {
                struct { float sST[32][36]; float sDPT[32][36]; } f;
                struct { half  sPT[32][40]; half  sDST[32][40]; } h;
            } u;
        } t;
        float sOut[32][132];
    };
    __shared__ __align__(32) dkv_smem_u sm;
    __shared__ float sLSE[32];
    __shared__ float sD[32];

    fa_load_Rx128_to_h2<half, 32, 128>(sm.t.sK, K_leg, k_block, T, h_kv, H_kv, tid);
    fa_load_Rx128_to_h2<half, 32, 128>(sm.t.sV, V_leg, k_block, T, h_kv, H_kv, tid);
    __syncthreads();

    const half * K_h  = reinterpret_cast<const half *>(&sm.t.sK[0][0]);
    const half * V_h  = reinterpret_cast<const half *>(&sm.t.sV[0][0]);
    const half * Q_h  = reinterpret_cast<const half *>(&sm.t.sQ[0][0]);
    const half * DO_h = reinterpret_cast<const half *>(&sm.t.sDO[0][0]);
    const int w_k = warp >> 1;
    const int w_q = warp & 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dk_frag[4], dv_frag[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::fill_fragment(dk_frag[j], 0.0f);
        wmma::fill_fragment(dv_frag[j], 0.0f);
    }

    const int q_start = k_block;
    const int q_end   = (window > 0) ? min(T, k_block + 31 + window) : T;
    const int r_row   = tid >> 2;
    const int c_sub   = (tid & 3) * 8;

    for (int h = h0; h < h1; ++h) {
        for (int qb = q_start; qb < q_end; qb += 32) {
            fa_load_Rx128_to_h2<half,  32, 128>(sm.t.sQ,  Q,  qb, q_end, h, H, tid);
            fa_load_Rx128_to_h2<float, 32, 128>(sm.t.sDO, dO, qb, q_end, h, H, tid);
            if (tid < 32) {
                const int qr = qb + tid;
                sLSE[tid] = (qr < q_end) ? LSE[(int64_t)h * T + qr] : 0.0f;
                sD[tid]   = (qr < q_end) ? D[(int64_t)h * T + qr]   : 0.0f;
            }
            __syncthreads();

            // S^T = K @ Q^T and dP^T = V @ dO^T
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> st_f, dpt_f;
            wmma::fill_fragment(st_f, 0.0f);
            wmma::fill_fragment(dpt_f, 0.0f);
            #pragma unroll
            for (int d0 = 0; d0 < 128; d0 += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> ka_f, va_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> qb_f, dob_f;
                wmma::load_matrix_sync(ka_f,  K_h  + (w_k * 16) * 136 + d0, 136);
                wmma::load_matrix_sync(qb_f,  Q_h  + (w_q * 16) * 136 + d0, 136);
                wmma::mma_sync(st_f, ka_f, qb_f, st_f);
                wmma::load_matrix_sync(va_f,  V_h  + (w_k * 16) * 136 + d0, 136);
                wmma::load_matrix_sync(dob_f, DO_h + (w_q * 16) * 136 + d0, 136);
                wmma::mma_sync(dpt_f, va_f, dob_f, dpt_f);
            }
            wmma::store_matrix_sync(&sm.t.u.f.sST[w_k * 16][w_q * 16],  st_f,  36, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm.t.u.f.sDPT[w_k * 16][w_q * 16], dpt_f, 36, wmma::mem_row_major);
            __syncthreads();

            // Read sST & sDPT into registers, sync, then write sPT & sDST into aliased u.h
            const int kr = k_block + r_row;
            const int kpos = s_pos + kr;
            half p_reg[8], ds_reg[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qr = qb + c_sub + j;
                const int qpos = s_pos + qr;
                const bool valid = (kr < T) && (qr < q_end) && (kpos <= qpos) && (window == 0 || (qpos - kpos) < window);
                float pv = 0.0f, dsv = 0.0f;
                if (valid) {
                    pv  = expf(sm.t.u.f.sST[r_row][c_sub + j] * scale - sLSE[c_sub + j]);
                    dsv = pv * (sm.t.u.f.sDPT[r_row][c_sub + j] - sD[c_sub + j]) * scale;
                }
                p_reg[j]  = __float2half_rn(pv);
                ds_reg[j] = __float2half_rn(dsv);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sm.t.u.h.sPT[r_row][c_sub + j]  = p_reg[j];
                sm.t.u.h.sDST[r_row][c_sub + j] = ds_reg[j];
            }
            __syncthreads();

            // dV += P^T @ dO and dK += dS^T @ Q
            #pragma unroll
            for (int q0 = 0; q0 < 32; q0 += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pt_f, dst_f;
                wmma::load_matrix_sync(pt_f,  &sm.t.u.h.sPT[w_k * 16][q0],  40);
                wmma::load_matrix_sync(dst_f, &sm.t.u.h.sDST[w_k * 16][q0], 40);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> do_f, q_f;
                    wmma::load_matrix_sync(do_f, DO_h + q0 * 136 + (w_q * 64 + j * 16), 136);
                    wmma::mma_sync(dv_frag[j], pt_f, do_f, dv_frag[j]);
                    wmma::load_matrix_sync(q_f,  Q_h  + q0 * 136 + (w_q * 64 + j * 16), 136);
                    wmma::mma_sync(dk_frag[j], dst_f, q_f, dk_frag[j]);
                }
            }
            __syncthreads();
        }
    }

    // Store dK_leg via aliased sm.sOut
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(&sm.sOut[w_k * 16][w_q * 64 + j * 16], dk_frag[j], 132, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        const int r = idx >> 7;
        const int d = idx & 127;
        const int kr = k_block + r;
        if (kr < T) {
            const int64_t off = ((int64_t)kr * H_kv + h_kv) * 128 + d;
            if (gqa_splits == 1) dK_leg[off] = sm.sOut[r][d];
            else atomicAdd(&dK_leg[off], sm.sOut[r][d]);
        }
    }
    __syncthreads();

    // Store dV_leg via aliased sm.sOut
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(&sm.sOut[w_k * 16][w_q * 64 + j * 16], dv_frag[j], 132, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        const int r = idx >> 7;
        const int d = idx & 127;
        const int kr = k_block + r;
        if (kr < T) {
            const int64_t off = ((int64_t)kr * H_kv + h_kv) * 128 + d;
            if (gqa_splits == 1) dV_leg[off] = sm.sOut[r][d];
            else atomicAdd(&dV_leg[off], sm.sOut[r][d]);
        }
    }
#else
    // Portable exact FP32 FlashAttention backward dK_leg, dV_leg (sm_75!)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_block = blockIdx.x * 32;
    const int h_kv = blockIdx.y;
    const int split_id = blockIdx.z;
    if (h_kv >= H_kv || k_block >= T) return;

    const int gqa = H / H_kv;
    const int h_per_split = (gqa + gqa_splits - 1) / gqa_splits;
    const int h0 = h_kv * gqa + split_id * h_per_split;
    const int h1 = min(h_kv * gqa + gqa, h0 + h_per_split);

    float kv[8][4], vv[8][4], dkv[8][4], dvv[8][4];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int kr = k_block + warp * 8 + u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dkv[u][i] = 0.0f;
            dvv[u][i] = 0.0f;
            if (kr < T) {
                const int64_t off = ((int64_t)kr * H_kv + h_kv) * 128 + lane * 4 + i;
                kv[u][i] = __half2float(__ldg(K_leg + off));
                vv[u][i] = __half2float(__ldg(V_leg + off));
            } else {
                kv[u][i] = 0.0f;
                vv[u][i] = 0.0f;
            }
        }
    }

    __shared__ float sm_q[16][128];
    __shared__ float sm_do[16][128];
    __shared__ float sm_lse[16];
    __shared__ float sm_d[16];

    const int q_start = k_block;
    const int q_end   = (window > 0) ? min(T, k_block + 31 + window) : T;

    for (int h = h0; h < h1; ++h) {
        for (int qb = q_start; qb < q_end; qb += 16) {
            const int n_q = min(16, q_end - qb);
            for (int idx = tid; idx < 16 * 128; idx += 128) {
                const int r = idx >> 7;
                const int d = idx & 127;
                const int qr = qb + r;
                if (qr < q_end) {
                    const int64_t off = ((int64_t)qr * H + h) * 128 + d;
                    sm_q[r][d]  = __half2float(__ldg(Q + off));
                    sm_do[r][d] = __ldg(dO + off);
                } else {
                    sm_q[r][d]  = 0.0f;
                    sm_do[r][d] = 0.0f;
                }
            }
            if (tid < 16) {
                const int qr = qb + tid;
                sm_lse[tid] = (qr < q_end) ? LSE[(int64_t)h * T + qr] : 0.0f;
                sm_d[tid]   = (qr < q_end) ? D[(int64_t)h * T + qr]   : 0.0f;
            }
            __syncthreads();

            for (int u = 0; u < 8; ++u) {
                const int kr = k_block + warp * 8 + u;
                if (kr >= T) continue;
                const int kpos = s_pos + kr;
                for (int r = 0; r < n_q; ++r) {
                    const int qr = qb + r;
                    const int qpos = s_pos + qr;
                    if (kpos > qpos || (window > 0 && (qpos - kpos) >= window)) continue;
                    float dot = kv[u][0] * sm_q[r][lane * 4 + 0]
                              + kv[u][1] * sm_q[r][lane * 4 + 1]
                              + kv[u][2] * sm_q[r][lane * 4 + 2]
                              + kv[u][3] * sm_q[r][lane * 4 + 3];
                    float dp  = vv[u][0] * sm_do[r][lane * 4 + 0]
                              + vv[u][1] * sm_do[r][lane * 4 + 1]
                              + vv[u][2] * sm_do[r][lane * 4 + 2]
                              + vv[u][3] * sm_do[r][lane * 4 + 3];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        dp  += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
                    }
                    const float p  = expf(dot * scale - sm_lse[r]);
                    const float ds = p * (dp - sm_d[r]) * scale;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dvv[u][i] = fmaf(p,  sm_do[r][lane * 4 + i], dvv[u][i]);
                        dkv[u][i] = fmaf(ds, sm_q[r][lane * 4 + i],  dkv[u][i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int u = 0; u < 8; ++u) {
        const int kr = k_block + warp * 8 + u;
        if (kr >= T) continue;
        const int64_t base = ((int64_t)kr * H_kv + h_kv) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (gqa_splits == 1) {
                dK_leg[base + i] = dkv[u][i];
                dV_leg[base + i] = dvv[u][i];
            } else {
                atomicAdd(&dK_leg[base + i], dkv[u][i]);
                atomicAdd(&dV_leg[base + i], dvv[u][i]);
            }
        }
    }
#endif
}

static __global__ void volta_quantize_f32_to_q4_1_kernel(
    const float * __restrict__ src,
    volta_block_q4_1 * __restrict__ dst,
    int64_t n_blocks)
{
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) return;
    const float * x = src + ib * 32;
    float vmin = 3.402823466e+38f;
    float vmax = -3.402823466e+38f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    vmin = fminf(fmaxf(vmin, -65504.0f), 65504.0f);
    vmax = fminf(fmaxf(vmax, -65504.0f), 65504.0f);
    const float d = fminf(fmaxf((vmax - vmin) * (1.0f / 15.0f), 0.0f), 65504.0f);
    const half d_h = __float2half_rn(d);
    const half m_h = __float2half_rn(vmin);
    const float d_eff = __half2float(d_h);
    const float m_eff = __half2float(m_h);
    const float id = (d_eff > 0.0f) ? __fdiv_rn(1.0f, d_eff) : 0.0f;

    volta_block_q4_1 out;
    out.dm = __halves2half2(d_h, m_h);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float x0 = fminf(fmaxf((x[j]      - m_eff) * id, 0.0f), 15.0f);
        const float x1 = fminf(fmaxf((x[j + 16] - m_eff) * id, 0.0f), 15.0f);
        const uint8_t q0 = (uint8_t)min(15, max(0, (int)floorf(x0 + 0.5f)));
        const uint8_t q1 = (uint8_t)min(15, max(0, (int)floorf(x1 + 0.5f)));
        out.qs[j] = (uint8_t)(q0 | (q1 << 4));
    }
    dst[ib] = out;
}

static __global__ void volta_dequantize_q4_1_to_f16_kernel(
    const volta_block_q4_1 * __restrict__ src,
    half * __restrict__ dst,
    int64_t n_blocks)
{
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) return;
    const volta_block_q4_1 b = src[ib];
    const float d = __half2float(__low2half(b.dm));
    const float m = __half2float(__high2half(b.dm));
    half * y = dst + ib * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = b.qs[j];
        const float v0 = fminf(fmaxf(d * (float)(q & 0x0Fu) + m, -65504.0f), 65504.0f);
        const float v1 = fminf(fmaxf(d * (float)(q >> 4)    + m, -65504.0f), 65504.0f);
        y[j]      = __float2half_rn(v0);
        y[j + 16] = __float2half_rn(v1);
    }
}

void volta_quantize_f32_to_q4_1(
    const float * src, volta_block_q4_1 * dst, int64_t n_blocks, cudaStream_t stream)
{
    if (n_blocks <= 0) return;
    volta_quantize_f32_to_q4_1_kernel<<<(int)((n_blocks + 255) / 256), 256, 0, stream>>>(src, dst, n_blocks);
}

void volta_dequantize_q4_1_to_f16(
    const volta_block_q4_1 * src, half * dst, int64_t n_blocks, cudaStream_t stream)
{
    if (n_blocks <= 0) return;
    volta_dequantize_q4_1_to_f16_kernel<<<(int)((n_blocks + 255) / 256), 256, 0, stream>>>(src, dst, n_blocks);
}

static void set_fattn_smem_carveout() {
    static std::atomic<bool> done{false};
    if (done.load(std::memory_order_acquire)) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (done.load(std::memory_order_relaxed)) return;
    auto set_c = [](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    set_c(volta_fattn_fwd_lse_kernel<false, false>);
    set_c(volta_fattn_fwd_lse_kernel<false, true>);
    set_c(volta_fattn_fwd_lse_kernel<true, false>);
    set_c(volta_fattn_fwd_lse_kernel<true, true>);
    set_c(volta_fattn_bwd_dq_v3_kernel<false>);
    set_c(volta_fattn_bwd_dq_v3_kernel<true>);
    set_c(volta_fattn_bwd_dkv_leg_kernel);
    done.store(true, std::memory_order_release);
}

static inline bool volta_fa_fp16_vkq_enabled(bool req) {
    if (!req) return false;
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_FA_FP16_VKQ");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0;
}

void volta_fattn_f16_fwd_lse(
    const half * Q, const half * K_cache, const half * V_cache,
    float * O, float * LSE, int T, int L_kv, int s_pos,
    int H, int H_kv, int window, float scale, cudaStream_t stream, bool fp16_vkq)
{
    if (T <= 0 || H <= 0) return;
    set_fattn_smem_carveout();
    dim3 grid((T + 31) / 32, H, 1);
    if (volta_fa_fp16_vkq_enabled(fp16_vkq)) {
        volta_fattn_fwd_lse_kernel<false, true><<<grid, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, LSE, T, L_kv, s_pos, H, H_kv, window, scale);
    } else {
        volta_fattn_fwd_lse_kernel<false, false><<<grid, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, LSE, T, L_kv, s_pos, H, H_kv, window, scale);
    }
}

void volta_fattn_q4_1_fwd_lse(
    const half * Q, const volta_block_q4_1 * K_cache, const volta_block_q4_1 * V_cache,
    float * O, float * LSE, int T, int L_kv, int s_pos,
    int H, int H_kv, int window, float scale, cudaStream_t stream, bool fp16_vkq)
{
    if (T <= 0 || H <= 0) return;
    set_fattn_smem_carveout();
    dim3 grid((T + 31) / 32, H, 1);
    if (volta_fa_fp16_vkq_enabled(fp16_vkq)) {
        volta_fattn_fwd_lse_kernel<true, true><<<grid, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, LSE, T, L_kv, s_pos, H, H_kv, window, scale);
    } else {
        volta_fattn_fwd_lse_kernel<true, false><<<grid, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, LSE, T, L_kv, s_pos, H, H_kv, window, scale);
    }
}

void volta_fattn_bwd_prep_d(
    const float * O, const float * dO, float * D, int T, int H, cudaStream_t stream)
{
    const int total = T * H;
    if (total <= 0) return;
    const int warps_per_blk = 8;
    const int blocks = (total + warps_per_blk - 1) / warps_per_blk;
    volta_fattn_bwd_prep_d_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(O, dO, D, T, H);
}

void volta_fattn_f16_bwd_dq(
    const half * Q, const half * K_cache, const half * V_cache,
    const float * dO, const float * LSE, const float * D, float * dQ,
    int T, int L_kv, int s_pos, int H, int H_kv, int window, float scale, cudaStream_t stream)
{
    if (T <= 0 || H <= 0) return;
    set_fattn_smem_carveout();
    dim3 grid((T + 31) / 32, H, 1);
    volta_fattn_bwd_dq_v3_kernel<false><<<grid, 128, 0, stream>>>(
        Q, K_cache, V_cache, dO, LSE, D, dQ, T, L_kv, s_pos, H, H_kv, window, scale);
}

void volta_fattn_q4_1_bwd_dq(
    const half * Q, const volta_block_q4_1 * K_cache, const volta_block_q4_1 * V_cache,
    const float * dO, const float * LSE, const float * D, float * dQ,
    int T, int L_kv, int s_pos, int H, int H_kv, int window, float scale, cudaStream_t stream)
{
    if (T <= 0 || H <= 0) return;
    set_fattn_smem_carveout();
    dim3 grid((T + 31) / 32, H, 1);
    volta_fattn_bwd_dq_v3_kernel<true><<<grid, 128, 0, stream>>>(
        Q, K_cache, V_cache, dO, LSE, D, dQ, T, L_kv, s_pos, H, H_kv, window, scale);
}

void volta_fattn_bwd_dkv_leg(
    const half * Q, const half * K_leg, const half * V_leg,
    const float * dO, const float * LSE, const float * D,
    float * dK_leg, float * dV_leg,
    int T, int s_pos, int H, int H_kv, int window, float scale, cudaStream_t stream)
{
    if (T <= 0 || H <= 0 || H_kv <= 0) return;
    set_fattn_smem_carveout();
    const int gqa = H / H_kv;
    const int k_tiles = (T + 31) / 32;
    int gqa_splits = 1;
    if (gqa >= 8 && k_tiles * H_kv < 128) gqa_splits = 8;
    else if (gqa >= 4 && k_tiles * H_kv < 128) gqa_splits = 4;
    if (gqa_splits > 1) {
        const size_t bytes = (size_t)T * (size_t)H_kv * 128 * sizeof(float);
        cudaMemsetAsync(dK_leg, 0, bytes, stream);
        cudaMemsetAsync(dV_leg, 0, bytes, stream);
    }
    dim3 grid(k_tiles, H_kv, gqa_splits);
    volta_fattn_bwd_dkv_leg_kernel<<<grid, 128, 0, stream>>>(
        Q, K_leg, V_leg, dO, LSE, D, dK_leg, dV_leg, T, s_pos, H, H_kv, window, gqa_splits, scale);
}
