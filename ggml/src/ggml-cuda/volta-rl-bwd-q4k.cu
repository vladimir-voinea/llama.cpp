#include "volta-rl-bwd-q4k.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define VOLTA_RL_SM70 1
#else
#define VOLTA_RL_SM70 0
#endif

static constexpr int QK_K_BWD = 256;

#if VOLTA_RL_SM70

__device__ __forceinline__ int bwd_r_in_warp(int lane) {
    return (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 3);
}

template <int IL>
__device__ __forceinline__ void bwd_q4k_scale_min_reg(
    uint4 hdr, uint8_t & sl, uint8_t & ml, uint8_t & sh, uint8_t & mh)
{
    if constexpr (IL == 0) {
        sl = (uint8_t)( hdr.y        & 63u);
        ml = (uint8_t)( hdr.z        & 63u);
        sh = (uint8_t)((hdr.y >>  8) & 63u);
        mh = (uint8_t)((hdr.z >>  8) & 63u);
    } else if constexpr (IL == 1) {
        sl = (uint8_t)((hdr.y >> 16) & 63u);
        ml = (uint8_t)((hdr.z >> 16) & 63u);
        sh = (uint8_t)((hdr.y >> 24) & 63u);
        mh = (uint8_t)((hdr.z >> 24) & 63u);
    } else if constexpr (IL == 2) {
        sl = (uint8_t)(( hdr.w        & 0xFu) | (((hdr.y >>  6) & 0x3u) << 4));
        ml = (uint8_t)(((hdr.w >>  4) & 0xFu) | (((hdr.z >>  6) & 0x3u) << 4));
        sh = (uint8_t)(((hdr.w >>  8) & 0xFu) | (((hdr.y >> 14) & 0x3u) << 4));
        mh = (uint8_t)(((hdr.w >> 12) & 0xFu) | (((hdr.z >> 14) & 0x3u) << 4));
    } else {
        sl = (uint8_t)(((hdr.w >> 16) & 0xFu) | (((hdr.y >> 22) & 0x3u) << 4));
        ml = (uint8_t)(((hdr.w >> 20) & 0xFu) | (((hdr.z >> 22) & 0x3u) << 4));
        sh = (uint8_t)(((hdr.w >> 24) & 0xFu) | (((hdr.y >> 30) & 0x3u) << 4));
        mh = (uint8_t)(((hdr.w >> 28) & 0xFu) | (((hdr.z >> 30) & 0x3u) << 4));
    }
}

__device__ __forceinline__ void bwd_q4k_scale_min_dyn(
    int il, uint4 hdr, uint8_t & sl, uint8_t & ml, uint8_t & sh, uint8_t & mh)
{
    if (il == 0)      bwd_q4k_scale_min_reg<0>(hdr, sl, ml, sh, mh);
    else if (il == 1) bwd_q4k_scale_min_reg<1>(hdr, sl, ml, sh, mh);
    else if (il == 2) bwd_q4k_scale_min_reg<2>(hdr, sl, ml, sh, mh);
    else              bwd_q4k_scale_min_reg<3>(hdr, sl, ml, sh, mh);
}

__device__ __forceinline__ half2 bwd_q4k_dq_pair(uint32_t v, uint32_t sel, half2 d_vec, half2 nm_vec) {
    const uint32_t bits = __byte_perm(v, 0x64u, sel);
    const half2 hv = __hadd2(*reinterpret_cast<const half2 *>(&bits), __float2half2_rn(-1024.0f));
    return __hfma2(hv, d_vec, nm_vec);
}

__device__ __forceinline__ void bwd_q4k_unpack_u64_a4(
    uint32_t w0, uint32_t w1, int shift, half2 d_vec, half2 nm_vec, half2 a[4])
{
    const uint32_t mask = shift ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
    const uint32_t v0 = w0 & mask;
    const uint32_t v1 = w1 & mask;
    const half2 d_eff = shift ? __hmul2(d_vec, __float2half2_rn(0.0625f)) : d_vec;
    a[0] = bwd_q4k_dq_pair(v0, 0x4140, d_eff, nm_vec);
    a[1] = bwd_q4k_dq_pair(v0, 0x4342, d_eff, nm_vec);
    a[2] = bwd_q4k_dq_pair(v1, 0x4140, d_eff, nm_vec);
    a[3] = bwd_q4k_dq_pair(v1, 0x4342, d_eff, nm_vec);
}

// Native Volta sm_70 mma.sync.aligned.m8n8k4.row.row (A=dY[32,8] row-major, B=W[8,8] row-major -> C=dX[32,8])
__device__ __forceinline__ void bwd_mma_m8n8k4_rr_k8(float d[8], const half2 a[4], const half2 b[4]) {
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

template <typename DYType> struct dy_reg_pack;
template <> struct dy_reg_pack<half>  { uint4  u0, u1; };
template <> struct dy_reg_pack<float> { float4 f0, f1, f2, f3; };

#endif // VOLTA_RL_SM70

// ---------------------------------------------------------------------------
// Kernel v4: Zero-Transpose Native Volta m8n8k4.row.row Q4_K Backward dX
//   Computes dX[T, K] = dY[T, M] @ W[M, K] directly on in-place tile_q4k_r32!
//   - Ws[2][32][68] (17,408 B): W unpacked directly via 2 STS.128/warp (ZERO shfl_xor!)
//   - Bs[2][128][20](20,480 B): dY loaded via 2 LDG.128/thread (latency-hidden!)
//   - Total SMEM = 37,888 B (37.0 KiB) -> occ=2 blocks/SM on V100!
//   - Coalesced float2 row-major epilogue writes directly to dX[t, k]!
// ---------------------------------------------------------------------------
template <typename DYType, int USE_SPLIT_M, int ADD_TO_OUT>
__global__ void __launch_bounds__(256, 2)
volta_q4k_bwd_dx_rr_128x128_kernel(
    const volta_tile_q4k_r32 * __restrict__ W,
    const DYType * __restrict__ dY,
    float * __restrict__ dX,
    int T, int M, int K, int nb_row, int m_tiles_per_split)
{
#if VOLTA_RL_SM70
    const int n_m_tiles = M >> 5;
    const int mt_start  = USE_SPLIT_M ? ((int)blockIdx.z * m_tiles_per_split) : 0;
    const int mt_end    = USE_SPLIT_M ? min(n_m_tiles, mt_start + m_tiles_per_split) : n_m_tiles;
    if (mt_start >= mt_end) return;

    __shared__ half2 Bs[2][128][20];   // 20,480 B: dY[t_loc, m_loc]
    __shared__ half2 Ws[2][32][68];    // 17,408 B: W[m_loc, k_loc] (0-conflict STS.128!)

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;

    const int k_tile  = blockIdx.x;
    const int sb      = k_tile >> 1;
    const int k_half  = k_tile & 1;
    const int k_block = k_tile << 7;
    const int t_block = blockIdx.y << 7;
    const int t_valid = max(0, min(128, T - t_block));

    if (t_valid < 128) {
        const int tot_z = (128 - t_valid) * 4;
        for (int idx = tid; idx < tot_z; idx += 256) {
            const int tl = t_valid + (idx >> 2);
            const int mf = idx & 3;
            *reinterpret_cast<uint4 *>(&Bs[0][tl][mf * 4]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&Bs[1][tl][mf * 4]) = make_uint4(0, 0, 0, 0);
        }
    }

    // 8 warps collaborate to unpack 32 m-rows x 128 k-cols -> 16 k-cols (8 half2 = 2 uint4) per warp!
    const int w_il    = k_half * 2 + (warp_id >> 2);
    const int w_sub   = (warp_id >> 1) & 1;
    const int w_qhalf = warp_id & 1;
    const int w_k_h2  = ((warp_id >> 2) << 5) + (w_sub << 4) + (w_qhalf << 3); // 0..56 step 8 (half2)
    const int m_loc   = bwd_r_in_warp(lane);

    // dY tile load: 128 rows x 32 cols -> 2 uint4 (FP16) or 4 float4 (FP32) per thread
    const int dy_tl = tid >> 1;
    const int dy_m0 = (tid & 1) << 4;
    const int dy_c2 = (tid & 1) << 3;
    const bool dy_valid = (dy_tl < t_valid);
    const DYType * dy_row_ptr = dY + (int64_t)(t_block + dy_tl) * M + dy_m0;

    auto issue_dY = [&](int mt, dy_reg_pack<DYType> & reg) {
        if (!dy_valid) return;
        const DYType * p = dy_row_ptr + (mt << 5);
        if constexpr (std::is_same_v<DYType, half>) {
            reg.u0 = __ldg(reinterpret_cast<const uint4 *>(p + 0));
            reg.u1 = __ldg(reinterpret_cast<const uint4 *>(p + 8));
        } else {
            reg.f0 = __ldg(reinterpret_cast<const float4 *>(p +  0));
            reg.f1 = __ldg(reinterpret_cast<const float4 *>(p +  4));
            reg.f2 = __ldg(reinterpret_cast<const float4 *>(p +  8));
            reg.f3 = __ldg(reinterpret_cast<const float4 *>(p + 12));
        }
    };

    auto store_dY = [&](int stage, const dy_reg_pack<DYType> & reg) {
        if (!dy_valid) return;
        if constexpr (std::is_same_v<DYType, half>) {
            *reinterpret_cast<uint4 *>(&Bs[stage][dy_tl][dy_c2 + 0]) = reg.u0;
            *reinterpret_cast<uint4 *>(&Bs[stage][dy_tl][dy_c2 + 4]) = reg.u1;
        } else {
            Bs[stage][dy_tl][dy_c2 + 0] = __floats2half2_rn(reg.f0.x, reg.f0.y);
            Bs[stage][dy_tl][dy_c2 + 1] = __floats2half2_rn(reg.f0.z, reg.f0.w);
            Bs[stage][dy_tl][dy_c2 + 2] = __floats2half2_rn(reg.f1.x, reg.f1.y);
            Bs[stage][dy_tl][dy_c2 + 3] = __floats2half2_rn(reg.f1.z, reg.f1.w);
            Bs[stage][dy_tl][dy_c2 + 4] = __floats2half2_rn(reg.f2.x, reg.f2.y);
            Bs[stage][dy_tl][dy_c2 + 5] = __floats2half2_rn(reg.f2.z, reg.f2.w);
            Bs[stage][dy_tl][dy_c2 + 6] = __floats2half2_rn(reg.f3.x, reg.f3.y);
            Bs[stage][dy_tl][dy_c2 + 7] = __floats2half2_rn(reg.f3.z, reg.f3.w);
        }
    };

    // Direct 2x STS.128 W unpack — ZERO shfl_xor, ZERO transpose, ZERO bank conflicts!
    auto store_W_tile = [&](int stage, uint4 hdr, uint4 q) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
        const float dall = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        uint8_t sl, ml, sh, mh;
        bwd_q4k_scale_min_dyn(w_il, hdr, sl, ml, sh, mh);
        const half2 dv  = w_sub ? __float2half2_rn(dall * sh) : __float2half2_rn(dall * sl);
        const half2 nmv = w_sub ? __float2half2_rn(-dmin * mh) : __float2half2_rn(-dmin * ml);
        half2 a0[4], a1[4];
        bwd_q4k_unpack_u64_a4(q.x, q.y, w_sub * 4, dv, nmv, a0);
        bwd_q4k_unpack_u64_a4(q.z, q.w, w_sub * 4, dv, nmv, a1);
        *reinterpret_cast<uint4 *>(&Ws[stage][m_loc][w_k_h2 + 0]) = *reinterpret_cast<const uint4 *>(a0);
        *reinterpret_cast<uint4 *>(&Ws[stage][m_loc][w_k_h2 + 4]) = *reinterpret_cast<const uint4 *>(a1);
    };

    // Warp output tile: wt in [0..1] (64 T-rows/warp), wk in [0..3] (32 K-cols/warp)
    const int wt = warp_id & 1;
    const int wk = warp_id >> 1;
    const int a_row_lane = bwd_r_in_warp(lane);
    const int b_rr_m     = lane & 3;
    const int b_rr_k2    = wk * 16 + (lane >> 4) * 2;

    float acc[2][4][8];
    #pragma unroll
    for (int ts = 0; ts < 2; ++ts)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[ts][j][l] = 0.0f;

    uint4 hdr_reg = __ldg(&W[(int64_t)mt_start * nb_row + sb].hdr[lane]);
    uint4 q_reg   = __ldg(&W[(int64_t)mt_start * nb_row + sb].q[w_il][w_qhalf][lane]);
    dy_reg_pack<DYType> dy_reg{};
    issue_dY(mt_start, dy_reg);
    store_dY(0, dy_reg);
    store_W_tile(0, hdr_reg, q_reg);
    __syncthreads();

    auto compute_mslice = [&](int stage, int ms) {
        const int mb = ms * 4;
        const int m0 = ms * 8 + b_rr_m;
        const int m4 = m0 + 4;
        half2 a0[4], a1[4];
        *reinterpret_cast<uint4 *>(a0) = *reinterpret_cast<const uint4 *>(&Bs[stage][wt * 64 +  0 + a_row_lane][mb]);
        *reinterpret_cast<uint4 *>(a1) = *reinterpret_cast<const uint4 *>(&Bs[stage][wt * 64 + 32 + a_row_lane][mb]);
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint2 *>(&b_cur[0]) = *reinterpret_cast<const uint2 *>(&Ws[stage][m0][b_rr_k2]);
        *reinterpret_cast<uint2 *>(&b_cur[2]) = *reinterpret_cast<const uint2 *>(&Ws[stage][m4][b_rr_k2]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < 3) {
                const int kh = b_rr_k2 + (j + 1) * 4;
                *reinterpret_cast<uint2 *>(&b_nxt[0]) = *reinterpret_cast<const uint2 *>(&Ws[stage][m0][kh]);
                *reinterpret_cast<uint2 *>(&b_nxt[2]) = *reinterpret_cast<const uint2 *>(&Ws[stage][m4][kh]);
            }
            bwd_mma_m8n8k4_rr_k8(acc[0][j], a0, b_cur);
            bwd_mma_m8n8k4_rr_k8(acc[1][j], a1, b_cur);
            if (j < 3) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) b_cur[r] = b_nxt[r];
            }
        }
    };

    int stage = 0;
    for (int mt = mt_start; mt < mt_end; ++mt) {
        const bool has_next = (mt + 1 < mt_end);
        const int nmt = mt + 1;

        if (has_next) {
            issue_dY(nmt, dy_reg);
            hdr_reg = __ldg(&W[(int64_t)nmt * nb_row + sb].hdr[lane]);
            q_reg   = __ldg(&W[(int64_t)nmt * nb_row + sb].q[w_il][w_qhalf][lane]);
        }

        compute_mslice(stage, 0);
        compute_mslice(stage, 1);
        compute_mslice(stage, 2);
        compute_mslice(stage, 3);

        if (has_next) {
            store_dY(stage ^ 1, dy_reg);
            store_W_tile(stage ^ 1, hdr_reg, q_reg);
            __syncthreads();
            stage ^= 1;
        }
    }

    // Coalesced float2 row-major epilogue: dX[t, k] (adjacent l=0,1 / 2,3 / 4,5 / 6,7 are adjacent k!)
    float * out_base = USE_SPLIT_M ? (dX + (int64_t)blockIdx.z * T * K) : dX;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base = (lane & 2);
    #pragma unroll
    for (int t_sub = 0; t_sub < 2; ++t_sub) {
        const int t0 = t_block + (wt * 2 + t_sub) * 32 + i_base;
        const int t2 = t0 + 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k0 = k_block + wk * 32 + j * 8 + j_base;
            const int k4 = k0 + 4;
            if (t0 < T && k0 + 1 < K) {
                float2 * p0 = reinterpret_cast<float2 *>(out_base + (int64_t)t0 * K + k0);
                float2 v0 = make_float2(acc[t_sub][j][0], acc[t_sub][j][1]);
                if constexpr (ADD_TO_OUT && !USE_SPLIT_M) { float2 c = *p0; v0.x += c.x; v0.y += c.y; }
                *p0 = v0;
                float2 * p4 = reinterpret_cast<float2 *>(out_base + (int64_t)t0 * K + k4);
                float2 v4 = make_float2(acc[t_sub][j][4], acc[t_sub][j][5]);
                if constexpr (ADD_TO_OUT && !USE_SPLIT_M) { float2 c = *p4; v4.x += c.x; v4.y += c.y; }
                *p4 = v4;
            }
            if (t2 < T && k0 + 1 < K) {
                float2 * p2 = reinterpret_cast<float2 *>(out_base + (int64_t)t2 * K + k0);
                float2 v2 = make_float2(acc[t_sub][j][2], acc[t_sub][j][3]);
                if constexpr (ADD_TO_OUT && !USE_SPLIT_M) { float2 c = *p2; v2.x += c.x; v2.y += c.y; }
                *p2 = v2;
                float2 * p6 = reinterpret_cast<float2 *>(out_base + (int64_t)t2 * K + k4);
                float2 v6 = make_float2(acc[t_sub][j][6], acc[t_sub][j][7]);
                if constexpr (ADD_TO_OUT && !USE_SPLIT_M) { float2 c = *p6; v6.x += c.x; v6.y += c.y; }
                *p6 = v6;
            }
        }
    }
#else
    (void)W; (void)dY; (void)dX; (void)T; (void)M; (void)K; (void)nb_row; (void)m_tiles_per_split;
#endif
}

template <int ADD_TO_OUT>
__global__ void volta_q4k_bwd_dx_reduce_f4_kernel(
    const float * __restrict__ ws,
    float * __restrict__ dst,
    int64_t tot4,
    int split_m)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot4) return;
    const float4 * ws4 = reinterpret_cast<const float4 *>(ws);
    float4 * dst4 = reinterpret_cast<float4 *>(dst);
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sp = 0; sp < split_m; ++sp) {
        const float4 v = __ldg(ws4 + (int64_t)sp * tot4 + i);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if constexpr (ADD_TO_OUT) {
        const float4 cur = dst4[i];
        s.x += cur.x; s.y += cur.y; s.z += cur.z; s.w += cur.w;
    }
    dst4[i] = s;
}

static void set_bwd_dx_smem_carveout() {
    static std::atomic<bool> done{false};
    if (done.load(std::memory_order_acquire)) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (done.load(std::memory_order_relaxed)) return;
    auto set_c = [](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    set_c(volta_q4k_bwd_dx_rr_128x128_kernel<half,  0, 0>);
    set_c(volta_q4k_bwd_dx_rr_128x128_kernel<half,  0, 1>);
    set_c(volta_q4k_bwd_dx_rr_128x128_kernel<half,  1, 0>);
    set_c(volta_q4k_bwd_dx_rr_128x128_kernel<float, 0, 0>);
    set_c(volta_q4k_bwd_dx_rr_128x128_kernel<float, 0, 1>);
    set_c(volta_q4k_bwd_dx_rr_128x128_kernel<float, 1, 0>);
    done.store(true, std::memory_order_release);
}

static int pick_bwd_split_m(int T, int M, int K, int & out_mt_per_split) {
    const int n_m_tiles = M >> 5;
    const int gx = K >> 7;
    const int gy = (T + 127) >> 7;
    const int base_blocks = gx * gy;
    // Choose split_m maximizing wave efficiency on 80 SMs * occ 2 = 160 slots/wave
    int best_sp = 1;
    if (base_blocks < 320 && n_m_tiles >= 64) {
        const size_t one_bytes = (size_t)T * (size_t)K * sizeof(float);
        int best_eff = (100 * base_blocks) / (((base_blocks + 159) / 160) * 160);
        for (int sp = 2; sp <= 6; ++sp) {
            if (n_m_tiles / sp < 16) break;
            if ((size_t)sp * one_bytes > 64ull * 1024ull * 1024ull) break;
            const int tot_b = base_blocks * sp;
            const int waves = (tot_b + 159) / 160;
            const int eff = (100 * tot_b) / (waves * 160);
            if (eff > best_eff + 5 || (best_sp == 1 && tot_b >= 300 && eff >= 85)) {
                best_eff = eff;
                best_sp = sp;
            }
        }
    }
    out_mt_per_split = (n_m_tiles + best_sp - 1) / best_sp;
    return (n_m_tiles + out_mt_per_split - 1) / out_mt_per_split;
}

size_t volta_q4k_bwd_dx_workspace_floats(int T, int M, int K, int * out_split_m) {
    int mt_sp = 0;
    const int sm = pick_bwd_split_m(T, M, K, mt_sp);
    if (out_split_m) *out_split_m = sm;
    return (sm > 1) ? ((size_t)sm * (size_t)T * (size_t)K) : 0;
}

template <typename DYType>
static void launch_volta_q4k_bwd_dx(
    const volta_tile_q4k_r32 * W_repacked,
    const DYType * dY,
    float * dX,
    float * workspace,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream)
{
    set_bwd_dx_smem_carveout();
    const int nb_row = K / QK_K_BWD;
    const int gx = K >> 7;
    const int gy = (T + 127) >> 7;
    int mt_sp = 0;
    int split_m = (workspace != nullptr) ? pick_bwd_split_m(T, M, K, mt_sp) : 1;
    if (split_m <= 1) {
        mt_sp = M >> 5;
        if (add_to_out) {
            volta_q4k_bwd_dx_rr_128x128_kernel<DYType, 0, 1><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                W_repacked, dY, dX, T, M, K, nb_row, mt_sp);
        } else {
            volta_q4k_bwd_dx_rr_128x128_kernel<DYType, 0, 0><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                W_repacked, dY, dX, T, M, K, nb_row, mt_sp);
        }
    } else {
        volta_q4k_bwd_dx_rr_128x128_kernel<DYType, 1, 0><<<dim3(gx, gy, split_m), 256, 0, stream>>>(
            W_repacked, dY, workspace, T, M, K, nb_row, mt_sp);
        const int64_t tot4 = ((int64_t)T * (int64_t)K) >> 2;
        const int blocks = (int)((tot4 + 255) / 256);
        if (add_to_out) {
            volta_q4k_bwd_dx_reduce_f4_kernel<1><<<blocks, 256, 0, stream>>>(workspace, dX, tot4, split_m);
        } else {
            volta_q4k_bwd_dx_reduce_f4_kernel<0><<<blocks, 256, 0, stream>>>(workspace, dX, tot4, split_m);
        }
    }
}

void volta_q4k_bwd_dx_f16(
    const volta_tile_q4k_r32 * W_repacked,
    const half * dY,
    float * dX,
    float * workspace,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream)
{
    launch_volta_q4k_bwd_dx<half>(W_repacked, dY, dX, workspace, T, M, K, add_to_out, stream);
}

void volta_q4k_bwd_dx_f32(
    const volta_tile_q4k_r32 * W_repacked,
    const float * dY,
    float * dX,
    float * workspace,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream)
{
    launch_volta_q4k_bwd_dx<float>(W_repacked, dY, dX, workspace, T, M, K, add_to_out, stream);
}

// ===========================================================================
// Ampere / Hopper / Blackwell (cc >= 800, e.g. sm_120 G4) Raw block_q4_K
// High-Throughput Tensor-Core Forward & Backward (Zero Weight Repack!)
// ===========================================================================

struct sm80_block_q4_K {
    half2   dm;           // super-block scale d (low) & min dmin (high)
    uint8_t scales[12];   // 8 x 6-bit scales + 8 x 6-bit mins
    uint8_t qs[128];      // 256 x 4-bit quants
};
static_assert(sizeof(sm80_block_q4_K) == 144, "sm80_block_q4_K size mismatch");

// Exact GGML block_q4_K -> row-major FP16 [mc, K] (1 block of 256 threads per super-block)
static __global__ void sm80_dequant_block_q4k_to_f16_kernel(
    const sm80_block_q4_K * __restrict__ W,
    half * __restrict__ out,
    int mc, int K, int nb_row)
{
    const int row = blockIdx.y;
    const int sb  = blockIdx.x;
    if (row >= mc || sb >= nb_row) return;
    const int tid = threadIdx.x; // 0..255
    const sm80_block_q4_K * b = W + (int64_t)row * nb_row + sb;
    const float dall = __half2float(__low2half(b->dm));
    const float dmin = __half2float(__high2half(b->dm));

    const int il  = tid >> 6;        // 0..3
    const int rem = tid & 63;        // 0..63
    const int hi  = rem >> 5;        // 0 -> low nibble (0..31), 1 -> high nibble (32..63)
    const int l   = rem & 31;        // 0..31
    const int j   = il * 2 + hi;     // 0..7

    uint8_t sc, mn;
    if (j < 4) {
        sc = b->scales[j] & 63;
        mn = b->scales[j + 4] & 63;
    } else {
        sc = (b->scales[j + 4] & 0xF) | ((b->scales[j - 4] >> 6) << 4);
        mn = (b->scales[j + 4] >>  4) | ((b->scales[j - 0] >> 6) << 4);
    }
    const uint8_t qbyte = b->qs[il * 32 + l];
    const int qv = hi ? (qbyte >> 4) : (qbyte & 0xF);
    const float val = (float)qv * (dall * (float)sc) - (dmin * (float)mn);
    out[(int64_t)row * K + sb * 256 + tid] = __float2half_rn(val);
}

void sm80_q4k_fwd_f16(
    cublasHandle_t handle,
    const void * W_q4k_raw,
    const half * X_f16,
    float * Y_f32,
    half * W_f16_buf,
    size_t W_f16_buf_elems,
    int M, int T, int K,
    cudaStream_t stream)
{
    if (!W_q4k_raw || !X_f16 || !Y_f32 || !W_f16_buf || M <= 0 || T <= 0 || K <= 0) return;
    const int nb_row = K / QK_K_BWD;
    const auto * W_blk = reinterpret_cast<const sm80_block_q4_K *>(W_q4k_raw);
    int chunk_m = (int)std::min<size_t>((size_t)M, std::max<size_t>(1, W_f16_buf_elems / (size_t)K));
    chunk_m = std::min(chunk_m, 65535);
    const float one = 1.0f, zero = 0.0f;

    for (int m0 = 0; m0 < M; m0 += chunk_m) {
        const int mc = std::min(chunk_m, M - m0);
        sm80_dequant_block_q4k_to_f16_kernel<<<dim3(nb_row, mc), 256, 0, stream>>>(
            W_blk + (int64_t)m0 * nb_row, W_f16_buf, mc, K, nb_row);
        // Row-major Y[T, M] -> col-major [M, T] (ldc = M); W_chunk[mc, K] -> col-major [K, mc] (lda = K)
        const cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            mc, T, K,
            &one,
            W_f16_buf, CUDA_R_16F, K,
            X_f16,     CUDA_R_16F, K,
            &zero,
            Y_f32 + m0, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cuBLAS error (%d) at sm80_q4k_fwd_f16 (M=%d T=%d K=%d m0=%d) last_cuda='%s'\n",
                    (int)st, M, T, K, m0, cudaGetErrorString(cudaGetLastError()));
        }
    }
}

void sm80_q4k_bwd_dx_f16(
    cublasHandle_t handle,
    const void * W_q4k_raw,
    const half * dY_f16,
    float * dX_f32,
    half * W_f16_buf,
    size_t W_f16_buf_elems,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream)
{
    if (!W_q4k_raw || !dY_f16 || !dX_f32 || !W_f16_buf || M <= 0 || T <= 0 || K <= 0) return;
    const int nb_row = K / QK_K_BWD;
    const auto * W_blk = reinterpret_cast<const sm80_block_q4_K *>(W_q4k_raw);
    int chunk_m = (int)std::min<size_t>((size_t)M, std::max<size_t>(1, W_f16_buf_elems / (size_t)K));
    chunk_m = std::min(chunk_m, 65535);
    const float one = 1.0f;

    for (int m0 = 0; m0 < M; m0 += chunk_m) {
        const int mc = std::min(chunk_m, M - m0);
        sm80_dequant_block_q4k_to_f16_kernel<<<dim3(nb_row, mc), 256, 0, stream>>>(
            W_blk + (int64_t)m0 * nb_row, W_f16_buf, mc, K, nb_row);
        // Row-major dX[T, K] += dY[T, M] @ W[M, K] -> col-major dX[K, T] += W_chunk[K, mc] @ dY_chunk[mc, T]
        const float beta = (add_to_out || m0 > 0) ? 1.0f : 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            K, T, mc,
            &one,
            W_f16_buf,   CUDA_R_16F, K,
            dY_f16 + m0, CUDA_R_16F, M,
            &beta,
            dX_f32,      CUDA_R_32F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cuBLAS error (%d) at sm80_q4k_bwd_dx_f16 (T=%d M=%d K=%d m0=%d) last_cuda='%s'\n",
                    (int)st, T, M, K, m0, cudaGetErrorString(cudaGetLastError()));
        }
    }
}
