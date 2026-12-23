#include "volta-rl-bwd-fattn.cuh"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define VOLTA_FA_SM70 1
#else
#define VOLTA_FA_SM70 0
#endif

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
            const float l0 = (float)((v >>  0) & 0xFu) * d + m;
            const float l1 = (float)((v >>  8) & 0xFu) * d + m;
            const float l2 = (float)((v >> 16) & 0xFu) * d + m;
            const float l3 = (float)((v >> 24) & 0xFu) * d + m;
            const float h0 = (float)((v >>  4) & 0xFu) * d + m;
            const float h1 = (float)((v >> 12) & 0xFu) * d + m;
            const float h2 = (float)((v >> 20) & 0xFu) * d + m;
            const float h3 = (float)((v >> 28) & 0xFu) * d + m;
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
template <bool IS_Q4_1>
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

        const float a_even = sAlpha[i_base];
        const float a_odd  = sAlpha[i_base + 2];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l)
                o_acc[j][l] *= (l & 2) ? a_odd : a_even;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            half2 a[4];
            *reinterpret_cast<uint4 *>(a) = *reinterpret_cast<const uint4 *>(&sP[a_row_lane][ks * 4]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 b[4];
                *reinterpret_cast<uint4 *>(b) = *reinterpret_cast<const uint4 *>(&sVt[warp * 32 + j * 8 + b_row_lane][ks * 4]);
                fa_mma_m8n8k4_k8(o_acc[j], a, b);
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
#else
    (void)Q; (void)K_cache; (void)V_cache; (void)O; (void)LSE;
    (void)T; (void)L_kv; (void)s_pos; (void)H; (void)H_kv; (void)window; (void)scale;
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
#else
    (void)Q; (void)K_cache; (void)V_cache; (void)dO; (void)LSE; (void)D; (void)dQ;
    (void)T; (void)L_kv; (void)s_pos; (void)H; (void)H_kv; (void)window; (void)scale;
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
#else
    (void)Q; (void)K_leg; (void)V_leg; (void)dO; (void)LSE; (void)D;
    (void)dK_leg; (void)dV_leg; (void)T; (void)s_pos; (void)H; (void)H_kv;
    (void)window; (void)gqa_splits; (void)scale;
#endif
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
    set_c(volta_fattn_fwd_lse_kernel<false>);
    set_c(volta_fattn_fwd_lse_kernel<true>);
    set_c(volta_fattn_bwd_dq_v3_kernel<false>);
    set_c(volta_fattn_bwd_dq_v3_kernel<true>);
    set_c(volta_fattn_bwd_dkv_leg_kernel);
    done.store(true, std::memory_order_release);
}

void volta_fattn_f16_fwd_lse(
    const half * Q, const half * K_cache, const half * V_cache,
    float * O, float * LSE, int T, int L_kv, int s_pos,
    int H, int H_kv, int window, float scale, cudaStream_t stream)
{
    if (T <= 0 || H <= 0) return;
    set_fattn_smem_carveout();
    dim3 grid((T + 31) / 32, H, 1);
    volta_fattn_fwd_lse_kernel<false><<<grid, 128, 0, stream>>>(
        Q, K_cache, V_cache, O, LSE, T, L_kv, s_pos, H, H_kv, window, scale);
}

void volta_fattn_q4_1_fwd_lse(
    const half * Q, const volta_block_q4_1 * K_cache, const volta_block_q4_1 * V_cache,
    float * O, float * LSE, int T, int L_kv, int s_pos,
    int H, int H_kv, int window, float scale, cudaStream_t stream)
{
    if (T <= 0 || H <= 0) return;
    set_fattn_smem_carveout();
    dim3 grid((T + 31) / 32, H, 1);
    volta_fattn_fwd_lse_kernel<true><<<grid, 128, 0, stream>>>(
        Q, K_cache, V_cache, O, LSE, T, L_kv, s_pos, H, H_kv, window, scale);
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
