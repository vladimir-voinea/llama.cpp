#include "fattn-volta-q4_1.cuh"
#include "fattn-common.cuh"

#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
static __device__ __forceinline__ half2 volta_fattn_dq_pair_f16(uint32_t pair_bits, half2 d_vec, half2 m_vec) {
    uint32_t bits;
    asm("or.b32 %0, %1, 0x64006400;" : "=r"(bits) : "r"(pair_bits));
    half2 hv = __hadd2(*reinterpret_cast<const half2 *>(&bits), __float2half2_rn(-1024.0f));
    return __hfma2(hv, d_vec, m_vec);
}

static __device__ __forceinline__ uint32_t volta_fattn_dq_pair_u32(uint32_t pair_bits, half2 d_vec, half2 m_vec) {
    uint32_t bits;
    asm("or.b32 %0, %1, 0x64006400;" : "=r"(bits) : "r"(pair_bits));
    half2 hv = __hadd2(*reinterpret_cast<const half2 *>(&bits), __float2half2_rn(-1024.0f));
    half2 res = __hfma2(hv, d_vec, m_vec);
    return *reinterpret_cast<const uint32_t *>(&res);
}

static __device__ __forceinline__ void volta_fattn_dq_store_q4_1_half(
        half2 * dst_row, const int half_b, const half2 dm, const uint32_t w0, const uint32_t w1) {
    const half2 d_vec = __low2half2(dm);
    const half2 m_vec = __high2half2(dm);
    const uint32_t l0 = w0 & 0x0F0F0F0Fu, l1 = w1 & 0x0F0F0F0Fu;
    const uint32_t h0 = (w0 >> 4) & 0x0F0F0F0Fu, h1 = (w1 >> 4) & 0x0F0F0F0Fu;
    const uint4 out_l = make_uint4(
        volta_fattn_dq_pair_u32(__byte_perm(l0, 0, 0x4140), d_vec, m_vec),
        volta_fattn_dq_pair_u32(__byte_perm(l0, 0, 0x4342), d_vec, m_vec),
        volta_fattn_dq_pair_u32(__byte_perm(l1, 0, 0x4140), d_vec, m_vec),
        volta_fattn_dq_pair_u32(__byte_perm(l1, 0, 0x4342), d_vec, m_vec));
    const uint4 out_h = make_uint4(
        volta_fattn_dq_pair_u32(__byte_perm(h0, 0, 0x4140), d_vec, m_vec),
        volta_fattn_dq_pair_u32(__byte_perm(h0, 0, 0x4342), d_vec, m_vec),
        volta_fattn_dq_pair_u32(__byte_perm(h1, 0, 0x4140), d_vec, m_vec),
        volta_fattn_dq_pair_u32(__byte_perm(h1, 0, 0x4342), d_vec, m_vec));
    *reinterpret_cast<uint4 *>(dst_row + half_b * 4)     = out_l;
    *reinterpret_cast<uint4 *>(dst_row + 8 + half_b * 4) = out_h;
}
#endif

// Must be declared BEFORE #include "fattn-mma-f16.cuh" so flash_attn_load_tile picks it up.
template <int nwarps, int stride_tile, bool use_cp_async, bool oob_check, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<32, nwarps, 64, 128, stride_tile, use_cp_async, oob_check, false, KV_indirection, use_swizzle, block_q4_1, half2> {
    static __device__ __forceinline__ void load(
            const block_q4_1 * const __restrict__ KV,
            half2 * const __restrict__ tile_KV,
            const int D2,
            const int stride_KV,
            const int k_VKQ_0,
            const int i_sup,
            const int32_t * const __restrict__ indices) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
        GGML_UNUSED_VARS(D2, indices);
        // 8 threads per 128-elem row (4 blocks x 2 threads/block) -> uint4 STS.128 & 2x fewer dm loads!
        constexpr int rows_per_iter = nwarps * 4;
        const int tid      = threadIdx.y * 32 + threadIdx.x;
        const int r0       = tid >> 3;
        const int t_in_row = tid & 7;
        const int ib       = t_in_row >> 1; // 0..3
        const int half_b   = t_in_row & 1;  // 0 or 1

        if constexpr (!oob_check && nwarps == 4) {
            // 4-row register prefetch for 128-thread occ=2 Volta Q4_1 kernel
            const int64_t row0 = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + r0),      0) : (k_VKQ_0 + r0);
            const int64_t row1 = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + r0 + 16), 0) : (k_VKQ_0 + r0 + 16);
            const block_q4_1 * blk0 = KV + row0 * stride_KV + ib;
            const block_q4_1 * blk1 = KV + row1 * stride_KV + ib;
            const half2    dm0 = __ldg(&blk0->dm);
            const uint32_t * qp0 = reinterpret_cast<const uint32_t *>(blk0->qs) + half_b * 2;
            const uint32_t w0_0 = __ldg(qp0 + 0), w1_0 = __ldg(qp0 + 1);
            const half2    dm1 = __ldg(&blk1->dm);
            const uint32_t * qp1 = reinterpret_cast<const uint32_t *>(blk1->qs) + half_b * 2;
            const uint32_t w0_1 = __ldg(qp1 + 0), w1_1 = __ldg(qp1 + 1);
            const int64_t row2 = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + r0 + 32), 0) : (k_VKQ_0 + r0 + 32);
            const int64_t row3 = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + r0 + 48), 0) : (k_VKQ_0 + r0 + 48);
            const block_q4_1 * blk2 = KV + row2 * stride_KV + ib;
            const block_q4_1 * blk3 = KV + row3 * stride_KV + ib;
            const half2    dm2 = __ldg(&blk2->dm);
            const uint32_t * qp2 = reinterpret_cast<const uint32_t *>(blk2->qs) + half_b * 2;
            const uint32_t w0_2 = __ldg(qp2 + 0), w1_2 = __ldg(qp2 + 1);
            const half2    dm3 = __ldg(&blk3->dm);
            const uint32_t * qp3 = reinterpret_cast<const uint32_t *>(blk3->qs) + half_b * 2;
            const uint32_t w0_3 = __ldg(qp3 + 0), w1_3 = __ldg(qp3 + 1);
            volta_fattn_dq_store_q4_1_half(tile_KV + r0        * stride_tile + ib * 16, half_b, dm0, w0_0, w1_0);
            volta_fattn_dq_store_q4_1_half(tile_KV + (r0 + 16) * stride_tile + ib * 16, half_b, dm1, w0_1, w1_1);
            volta_fattn_dq_store_q4_1_half(tile_KV + (r0 + 32) * stride_tile + ib * 16, half_b, dm2, w0_2, w1_2);
            volta_fattn_dq_store_q4_1_half(tile_KV + (r0 + 48) * stride_tile + ib * 16, half_b, dm3, w0_3, w1_3);
        } else if constexpr (!oob_check && nwarps == 8) {
            // 2-stage register prefetch: issue ALL 64 rows (2x32) of __ldg before ALU dequant for 2x MLP.
            const int64_t row0 = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + r0),      0) : (k_VKQ_0 + r0);
            const int64_t row1 = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + r0 + 32), 0) : (k_VKQ_0 + r0 + 32);
            const block_q4_1 * blk0 = KV + row0 * stride_KV + ib;
            const block_q4_1 * blk1 = KV + row1 * stride_KV + ib;
            const half2    dm0 = __ldg(&blk0->dm);
            const uint32_t * qp0 = reinterpret_cast<const uint32_t *>(blk0->qs) + half_b * 2;
            const uint32_t w0_0 = __ldg(qp0 + 0);
            const uint32_t w1_0 = __ldg(qp0 + 1);
            const half2    dm1 = __ldg(&blk1->dm);
            const uint32_t * qp1 = reinterpret_cast<const uint32_t *>(blk1->qs) + half_b * 2;
            const uint32_t w0_1 = __ldg(qp1 + 0);
            const uint32_t w1_1 = __ldg(qp1 + 1);
            volta_fattn_dq_store_q4_1_half(tile_KV + r0        * stride_tile + ib * 16, half_b, dm0, w0_0, w1_0);
            volta_fattn_dq_store_q4_1_half(tile_KV + (r0 + 32) * stride_tile + ib * 16, half_b, dm1, w0_1, w1_1);
        } else {
#pragma unroll
            for (int i0 = 0; i0 < 64; i0 += rows_per_iter) {
                const int i = i0 + r0;
                half2 * dst_row = tile_KV + i * stride_tile + ib * 16;
                if (!oob_check || i < i_sup) {
                    const int64_t row_i = (KV_indirection && indices) ? max(__ldg(indices + k_VKQ_0 + i), 0) : (k_VKQ_0 + i);
                    const block_q4_1 * blk = KV + row_i * stride_KV + ib;
                    const half2 dm = __ldg(&blk->dm);
                    const half2 d_vec = __low2half2(dm);
                    const half2 m_vec = __high2half2(dm);
                    const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs) + half_b * 2;
                    const uint32_t w0 = __ldg(qp + 0);
                    const uint32_t w1 = __ldg(qp + 1);
                    const uint32_t l0 = w0 & 0x0F0F0F0Fu, l1 = w1 & 0x0F0F0F0Fu;
                    const uint32_t h0 = (w0 >> 4) & 0x0F0F0F0Fu, h1 = (w1 >> 4) & 0x0F0F0F0Fu;
                    half2 ol[4], oh[4];
                    ol[0] = volta_fattn_dq_pair_f16(__byte_perm(l0, 0, 0x4140), d_vec, m_vec);
                    ol[1] = volta_fattn_dq_pair_f16(__byte_perm(l0, 0, 0x4342), d_vec, m_vec);
                    ol[2] = volta_fattn_dq_pair_f16(__byte_perm(l1, 0, 0x4140), d_vec, m_vec);
                    ol[3] = volta_fattn_dq_pair_f16(__byte_perm(l1, 0, 0x4342), d_vec, m_vec);
                    oh[0] = volta_fattn_dq_pair_f16(__byte_perm(h0, 0, 0x4140), d_vec, m_vec);
                    oh[1] = volta_fattn_dq_pair_f16(__byte_perm(h0, 0, 0x4342), d_vec, m_vec);
                    oh[2] = volta_fattn_dq_pair_f16(__byte_perm(h1, 0, 0x4140), d_vec, m_vec);
                    oh[3] = volta_fattn_dq_pair_f16(__byte_perm(h1, 0, 0x4342), d_vec, m_vec);
                    *reinterpret_cast<uint4 *>(dst_row + half_b * 4)     = *reinterpret_cast<const uint4 *>(ol);
                    *reinterpret_cast<uint4 *>(dst_row + 8 + half_b * 4) = *reinterpret_cast<const uint4 *>(oh);
                } else {
                    *reinterpret_cast<uint4 *>(dst_row + half_b * 4)     = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(dst_row + 8 + half_b * 4) = make_uint4(0, 0, 0, 0);
                }
            }
        }
#else
        GGML_UNUSED_VARS(KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices);
        NO_DEVICE_CODE;
#endif
    }
};

#include "fattn-mma-f16.cuh"

bool ggml_cuda_fattn_mma_volta_q4_1_supported(int cc, const ggml_tensor * dst) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = std::getenv("VOLTA_FATTN_Q4_1");
        enabled = (e && e[0] == '0') ? 0 : 1;
    }
    if (!enabled) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (Q->ne[0] != 128 || V->ne[0] != 128) {
        return false;
    }
    if (K->type != GGML_TYPE_Q4_1 || V->type != GGML_TYPE_Q4_1) {
        return false;
    }
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    if (!ggml_is_contiguously_allocated(K) || !ggml_is_contiguously_allocated(V)) {
        return false;
    }
    if (cc == GGML_CUDA_CC_VOLTA) {
        return true;
    }
    if (cc >= GGML_CUDA_CC_AMPERE) {
        // SM80+ / SM120 Blackwell in-place Q4_1 active-tile kernel: accept ONLY shapes handled directly
        // by sm80_fattn_custom_kernel<block_q4_1> so need_f16_K/V = false is 100% guaranteed!
        const ggml_tensor * mask    = dst->src[3];
        const ggml_tensor * sinks   = dst->src[4];
        const ggml_tensor * kv_rows = dst->src[5];
        if (sinks != nullptr) return false;
        const int n_seq = (int) Q->ne[3];
        if (n_seq < 1 || !ggml_is_contiguous(dst)) return false;
        if (K->ne[0] != 128) return false;
        if (K->ne[2] <= 0 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0) return false;
        const int gqa = (int)(Q->ne[2] / K->ne[2]);
        if (gqa != 16 && gqa != 4) return false;
        if ((K->ne[3] != 1 && K->ne[3] != n_seq) || (V->ne[3] != 1 && V->ne[3] != n_seq)) return false;
        if (Q->ne[1] < 1 || Q->ne[1] > 2048) return false;
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != n_seq))) return false;
        if (kv_rows && (kv_rows->ne[1] != 1 && kv_rows->ne[1] != n_seq)) return false;
        float max_bias = 0.0f, logit_softcap = 0.0f;
        std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
        std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
        if (max_bias != 0.0f || logit_softcap != 0.0f) return false;
        if (Q->nb[1] % sizeof(float) != 0 || Q->nb[2] % sizeof(float) != 0 || Q->nb[3] % sizeof(float) != 0) return false;
        if (K->nb[1] % sizeof(block_q4_1) != 0 || K->nb[2] % sizeof(block_q4_1) != 0 || K->nb[3] % sizeof(block_q4_1) != 0) return false;
        if (V->nb[1] % sizeof(block_q4_1) != 0 || V->nb[2] % sizeof(block_q4_1) != 0 || V->nb[3] % sizeof(block_q4_1) != 0) return false;
        if (mask && (mask->nb[1] % sizeof(half2) != 0 || mask->nb[3] % sizeof(half) != 0)) return false;
        if (kv_rows && kv_rows->nb[1] % sizeof(int32_t) != 0) return false;
        return true;
    }
    return false;
}

static int volta_q4_1_get_ncols2(const ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    std::memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    const int64_t n_kv_eff = dst->src[5] ? dst->src[5]->ne[0] : K->ne[1];
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv_eff % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    if (!use_gqa_opt) {
        return 1;
    }
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    static int en_16 = -1;
    if (en_16 < 0) {
        const char * e = std::getenv("VOLTA_FATTN_NCOLS2_16");
        en_16 = (e && e[0] == '0') ? 0 : 1;
    }
    const int ncols2_max = en_16 ? 16 : 8;
    int ncols2 = 1;
    while (gqa_ratio % (2 * ncols2) == 0 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}


static __device__ __forceinline__ int vf_swz_u4(int row, int col_u4) {
    return col_u4 ^ (row & 7);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
static __device__ __forceinline__ float vf_fast_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

struct VfQ41Raw {
    half2 dm;
    uint32_t w0, w1, w2, w3;
};

static __device__ __forceinline__ void vf_prefetch_q4_1_128t(
        const block_q4_1 * __restrict__ KV,
        const int32_t * __restrict__ kv_rows,
        int64_t row_stride_blks,
        int kv0, int kv_valid, int tid,
        VfQ41Raw & raw) {
    const int row = tid >> 2;
    const int ib  = tid & 3;
    if (row < kv_valid) {
        const int64_t r_kv = kv_rows ? max(__ldg(kv_rows + kv0 + row), 0) : (int64_t)(kv0 + row);
        const block_q4_1 * blk = KV + r_kv * row_stride_blks + ib;
        raw.dm = __ldg(&blk->dm);
        const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs);
        raw.w0 = __ldg(qp + 0);
        raw.w1 = __ldg(qp + 1);
        raw.w2 = __ldg(qp + 2);
        raw.w3 = __ldg(qp + 3);
    } else {
        raw.dm = __float2half2_rn(0.0f);
        raw.w0 = raw.w1 = raw.w2 = raw.w3 = 0;
    }
}

static __device__ __forceinline__ half2 vf_dq_prmt(uint32_t v, uint32_t sel, half2 dv, half2 mv) {
    const uint32_t bits = __byte_perm(v, 0x64u, sel);
    return __hfma2(__hadd2(*reinterpret_cast<const half2 *>(&bits), __float2half2_rn(-1024.0f)), dv, mv);
}

static __device__ __forceinline__ void vf_dequant_store_chunk(
        const VfQ41Raw & raw, half2 * dst_smem, int tid, int chunk) {
    const int row = tid >> 2;
    const int ib  = tid & 3;
    half2 dv = __low2half2(raw.dm);
    const half2 mv = __high2half2(raw.dm);
    uint4 * dst_row = reinterpret_cast<uint4 *>(dst_smem + row * 64);

    uint32_t a, b;
    if (chunk == 0)      { a = raw.w0 & 0x0F0F0F0Fu; b = raw.w1 & 0x0F0F0F0Fu; }
    else if (chunk == 1) { a = raw.w2 & 0x0F0F0F0Fu; b = raw.w3 & 0x0F0F0F0Fu; }
    else if (chunk == 2) { a = (raw.w0 >> 4) & 0x0F0F0F0Fu; b = (raw.w1 >> 4) & 0x0F0F0F0Fu; }
    else                 { a = (raw.w2 >> 4) & 0x0F0F0F0Fu; b = (raw.w3 >> 4) & 0x0F0F0F0Fu; }

    half2 o[4];
    o[0] = vf_dq_prmt(a, 0x4140, dv, mv);
    o[1] = vf_dq_prmt(a, 0x4342, dv, mv);
    o[2] = vf_dq_prmt(b, 0x4140, dv, mv);
    o[3] = vf_dq_prmt(b, 0x4342, dv, mv);
    dst_row[vf_swz_u4(row, ib * 4 + chunk)] = *reinterpret_cast<const uint4 *>(o);
}

struct Sm80F16Raw {
    uint4 c[4];
};

static __device__ __forceinline__ void sm80_prefetch_f16_128t(
        const half * __restrict__ KV,
        const int32_t * __restrict__ kv_rows,
        int64_t row_stride_h,
        int kv0, int kv_valid, int tid,
        Sm80F16Raw & raw) {
    const int row = tid >> 2;
    const int ib  = tid & 3;
    if (row < kv_valid) {
        const int64_t r_kv = kv_rows ? max(__ldg(kv_rows + kv0 + row), 0) : (int64_t)(kv0 + row);
        const uint4 * src = reinterpret_cast<const uint4 *>(KV + r_kv * row_stride_h + ib * 32);
        raw.c[0] = __ldg(src + 0);
        raw.c[1] = __ldg(src + 1);
        raw.c[2] = __ldg(src + 2);
        raw.c[3] = __ldg(src + 3);
    } else {
        raw.c[0] = raw.c[1] = raw.c[2] = raw.c[3] = make_uint4(0, 0, 0, 0);
    }
}

static __device__ __forceinline__ void sm80_store_f16_chunk(
        const Sm80F16Raw & raw, half2 * dst_smem, int tid, int chunk) {
    const int row = tid >> 2;
    const int ib  = tid & 3;
    uint4 * dst_row = reinterpret_cast<uint4 *>(dst_smem + row * 64);
    dst_row[vf_swz_u4(row, ib * 4 + chunk)] = raw.c[chunk];
}
#endif

// ============================================================================
// Custom zero-spill double-buffered Volta HMMA.884 Q4_1 FlashAttention (v7b)
// BM=128 (8 tokens x 16 GQA heads), BK=32, D=128, 4 warps (128 thr), occ=2
// 48.000 KiB SMEM, 0 stack spills, interleaved Q4_1 dequant, 1-load fast mask,
// rescale-skip + overflow-proof FP16 O_acc.
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
static __device__ __forceinline__ void vf_mma_m8n8k4_row_col_k8_f32(float d[8], const half2 a[4], const half2 b[4]) {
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

static __device__ __forceinline__ void vf_mma_m8n8k4_row_row_f16(half2 d[4], const half2 a[2], const half2 b[2]) {
    int * di = reinterpret_cast<int *>(d);
    const int * ai = reinterpret_cast<const int *>(a);
    const int * bi = reinterpret_cast<const int *>(b);
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f16.f16.f16.f16 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6,%7}, {%0,%1,%2,%3};\n"
        : "+r"(di[0]), "+r"(di[1]), "+r"(di[2]), "+r"(di[3])
        : "r"(ai[0]), "r"(ai[1]), "r"(bi[0]), "r"(bi[1]));
}
#endif

static constexpr int FATTN_MASK_CACHE_SLOTS = 4;

struct volta_fattn_q4_1_mask_cache_t {
    static constexpr size_t PREALLOC_TILES_SM70 = 128ull * 16384ull; // 8 MiB (V100)
    static constexpr size_t PREALLOC_TILES_SM80 = 256ull * 16384ull; // 16 MiB (SM80+/SM120)
    static constexpr size_t PREALLOC_COUNTS     = 512ull;
    int32_t * d_tiles  = nullptr;
    int32_t * d_counts = nullptr;
    size_t    cap_tiles  = 0;
    size_t    cap_counts = 0;
    const void * last_mask = nullptr;
    int64_t      last_m_s1 = 0;
    int64_t      last_m_s3 = 0;
    int          last_N    = 0;
    int          last_n_kv = 0;
    int          last_n_seq = 0;
    int          last_toks_per_block = 0;
    uint64_t     last_use  = 0;
};
static volta_fattn_q4_1_mask_cache_t g_volta_fattn_mask_cache[GGML_CUDA_MAX_DEVICES][FATTN_MASK_CACHE_SLOTS];
static uint64_t g_volta_fattn_mask_clock[GGML_CUDA_MAX_DEVICES] = {};

void ggml_cuda_volta_fattn_q4_1_reset_mask_cache(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        for (int s = 0; s < FATTN_MASK_CACHE_SLOTS; ++s) {
            g_volta_fattn_mask_cache[device][s].last_mask = nullptr;
        }
    }
}

void ggml_cuda_volta_fattn_q4_1_free_mask_cache(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        for (int s = 0; s < FATTN_MASK_CACHE_SLOTS; ++s) {
            auto & mc = g_volta_fattn_mask_cache[device][s];
            if (mc.d_tiles)  { cudaFree(mc.d_tiles);  mc.d_tiles  = nullptr; }
            if (mc.d_counts) { cudaFree(mc.d_counts); mc.d_counts = nullptr; }
            mc.cap_tiles  = 0;
            mc.cap_counts = 0;
            mc.last_mask  = nullptr;
            mc.last_use   = 0;
        }
    }
}

static __global__ void __launch_bounds__(256)
volta_fattn_q4_1_compact_tiles_kernel(
        const half * __restrict__ mask,
        int32_t * __restrict__ active_tiles,
        int32_t * __restrict__ active_counts,
        int64_t m_s1, int64_t m_s3,
        int N, int n_kv, int n_kv_tiles, int max_tiles_stride, int toks_per_block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const int tblock = blockIdx.x;
    const int seq    = blockIdx.y;
    const int tb_idx = seq * (int)gridDim.x + tblock;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int hw_id  = tid >> 4;        // 0..15
    const int c2     = (tid & 15) * 2;  // 0, 2, ..., 30

    const int tok_base = tblock * toks_per_block;
    const int n_tok_tb = max(0, min(toks_per_block, N - tok_base));
    const half * mask_seq = mask + (int64_t)seq * m_s3;
    int32_t * out_tiles = active_tiles + (int64_t)tb_idx * max_tiles_stride;

    __shared__ int s_out_count;
    __shared__ int s_hw_valid[16];
    if (tid == 0) {
        s_out_count = 0;
    }
    __syncthreads();

    for (int base_tile = 0; base_tile < n_kv_tiles; base_tile += 16) {
        const int tile = base_tile + hw_id;
        bool any_unmasked = false;
        if (tile < n_kv_tiles && n_tok_tb > 0) {
            const int col = tile * 32 + c2;
            if (col < n_kv) {
                const bool has_col1 = (col + 1 < n_kv);
                for (int t = 0; t < n_tok_tb; ++t) {
                    const half2 mh = __ldg(reinterpret_cast<const half2 *>(mask_seq + (int64_t)(tok_base + t) * m_s1 + col));
                    const uint32_t bits = *reinterpret_cast<const uint32_t *>(&mh);
                    const bool m0 = ((bits & 0xFFFFu) == 0xFC00u);
                    const bool m1 = !has_col1 || ((bits >> 16) == 0xFC00u);
                    if (!(m0 && m1)) {
                        any_unmasked = true;
                        break;
                    }
                }
            }
        }

        const uint32_t b = __ballot_sync(0xffffffffu, any_unmasked);
        if (lane == 0)  s_hw_valid[warp * 2 + 0] = ((b & 0x0000FFFFu) != 0u) ? 1 : 0;
        if (lane == 16) s_hw_valid[warp * 2 + 1] = ((b & 0xFFFF0000u) != 0u) ? 1 : 0;
        __syncthreads();

        if (tid < 32) {
            const int base_out = s_out_count;
            const bool v = (tid < 16) && (s_hw_valid[tid] != 0);
            const uint32_t m16 = __ballot_sync(0xffffffffu, v) & 0x0000FFFFu;
            if (tid < 16 && v) {
                const int off = __popc(m16 & ((1u << tid) - 1u));
                out_tiles[base_out + off] = base_tile + tid;
            }
            __syncwarp();
            if (tid == 0) {
                s_out_count = base_out + __popc(m16);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        active_counts[tb_idx] = s_out_count;
    }
#else
    GGML_UNUSED_VARS(mask, active_tiles, active_counts, m_s1, m_s3, N, n_kv, n_kv_tiles, max_tiles_stride, toks_per_block);
#endif
}

// Helper to fetch or build compacted active 32-token tile lists per (seq, tblock) with 4-slot LRU mask cache
static void fattn_get_or_compact_active_tiles(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mask,
        int64_t m_s1, int64_t m_s3,
        int N, int n_kv, int n_seq, int n_tblocks, int toks_per_block,
        ggml_cuda_pool_alloc<int32_t> & pool_tiles,
        ggml_cuda_pool_alloc<int32_t> & pool_counts,
        int32_t * & d_act_tiles,
        int32_t * & d_act_counts) {
    const int dev        = ctx.device;
    const int n_kv_tiles = (n_kv + 31) / 32;
    const size_t need_tiles  = (size_t)n_seq * n_tblocks * n_kv_tiles;
    const size_t need_counts = (size_t)n_seq * n_tblocks;
    cudaStream_t stream = ctx.stream();
    bool reused = false;

    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && stream == ctx.stream(dev, 0)) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
        const int cc = ggml_cuda_info().devices[dev].cc;
        const size_t prealloc_tiles = (cc >= GGML_CUDA_CC_AMPERE)
            ? volta_fattn_q4_1_mask_cache_t::PREALLOC_TILES_SM80
            : volta_fattn_q4_1_mask_cache_t::PREALLOC_TILES_SM70;

        int hit = -1;
        for (int s = 0; s < FATTN_MASK_CACHE_SLOTS; ++s) {
            auto & mc = g_volta_fattn_mask_cache[dev][s];
            if (mc.d_tiles != nullptr && mc.cap_tiles >= need_tiles && mc.cap_counts >= need_counts &&
                    mc.last_mask == mask->data && mc.last_m_s1 == m_s1 && mc.last_m_s3 == m_s3 &&
                    mc.last_N == N && mc.last_n_kv == n_kv && mc.last_n_seq == n_seq &&
                    mc.last_toks_per_block == toks_per_block) {
                hit = s;
                break;
            }
        }
        if (hit >= 0) {
            auto & mc = g_volta_fattn_mask_cache[dev][hit];
            mc.last_use  = ++g_volta_fattn_mask_clock[dev];
            d_act_tiles  = mc.d_tiles;
            d_act_counts = mc.d_counts;
            reused = true;
        } else {
            // Pick an empty slot (preferring one already large enough), else LRU
            int pick = -1;
            for (int s = 0; s < FATTN_MASK_CACHE_SLOTS; ++s) {
                auto & mc = g_volta_fattn_mask_cache[dev][s];
                if (mc.last_mask == nullptr && mc.d_tiles != nullptr && mc.cap_tiles >= need_tiles && mc.cap_counts >= need_counts) {
                    pick = s;
                    break;
                }
            }
            if (pick < 0 && !capturing) {
                for (int s = 0; s < FATTN_MASK_CACHE_SLOTS; ++s) {
                    if (g_volta_fattn_mask_cache[dev][s].last_mask == nullptr) {
                        pick = s;
                        break;
                    }
                }
            }
            if (pick < 0) {
                uint64_t best_u = UINT64_MAX;
                for (int s = 0; s < FATTN_MASK_CACHE_SLOTS; ++s) {
                    auto & mc = g_volta_fattn_mask_cache[dev][s];
                    if (capturing && (mc.d_tiles == nullptr || mc.cap_tiles < need_tiles || mc.cap_counts < need_counts)) {
                        continue;
                    }
                    if (mc.last_use < best_u) {
                        best_u = mc.last_use;
                        pick = s;
                    }
                }
            }
            if (pick >= 0) {
                auto & mc = g_volta_fattn_mask_cache[dev][pick];
                if (!capturing && (mc.d_tiles == nullptr || mc.cap_tiles < need_tiles || mc.cap_counts < need_counts)) {
                    if (mc.d_tiles)  CUDA_CHECK(cudaFree(mc.d_tiles));
                    if (mc.d_counts) CUDA_CHECK(cudaFree(mc.d_counts));
                    mc.cap_tiles  = std::max(need_tiles,  prealloc_tiles);
                    mc.cap_counts = std::max(need_counts, volta_fattn_q4_1_mask_cache_t::PREALLOC_COUNTS);
                    CUDA_CHECK(cudaMalloc(&mc.d_tiles,  mc.cap_tiles  * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&mc.d_counts, mc.cap_counts * sizeof(int32_t)));
                }
                if (mc.d_tiles != nullptr && mc.cap_tiles >= need_tiles && mc.cap_counts >= need_counts) {
                    mc.last_mask           = mask->data;
                    mc.last_m_s1           = m_s1;
                    mc.last_m_s3           = m_s3;
                    mc.last_N              = N;
                    mc.last_n_kv           = n_kv;
                    mc.last_n_seq          = n_seq;
                    mc.last_toks_per_block = toks_per_block;
                    mc.last_use            = ++g_volta_fattn_mask_clock[dev];
                    d_act_tiles  = mc.d_tiles;
                    d_act_counts = mc.d_counts;
                }
            }
        }
    }

    if (d_act_tiles == nullptr) {
        pool_tiles.alloc(ctx.pool(), need_tiles);
        pool_counts.alloc(ctx.pool(), need_counts);
        d_act_tiles  = pool_tiles.get();
        d_act_counts = pool_counts.get();
    }
    if (!reused) {
        volta_fattn_q4_1_compact_tiles_kernel<<<dim3(n_tblocks, n_seq), 256, 0, stream>>>(
            (const half *) mask->data, d_act_tiles, d_act_counts,
            m_s1, m_s3, N, n_kv, n_kv_tiles, n_kv_tiles, toks_per_block);
        CUDA_CHECK(cudaGetLastError());
    }
}

// ============================================================================
// SM80+ / SM120 Blackwell Active-Tile Compacted In-Place Q4_1 & F16 FlashAttn
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + ldmatrix.x4 / x4.trans
// Full FP32 O_acc, zero spills, double-buffered Q4_1/F16 software pipeline,
// GQA=16 (BM=128, 8 tok/block, 48 KiB SMEM, occ=2) & GQA=4 (BM=64, 16 tok/block, 32 KiB SMEM, occ=2).
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
static __device__ __forceinline__ uint32_t sm80_cvta_shared_u32(const void * ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ void sm80_ldmatrix_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

static __device__ __forceinline__ void sm80_ldmatrix_x4_trans(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

static __device__ __forceinline__ void sm80_mma_m16n8k16_f32(
        float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}
#endif

template <typename KV_T, int GQA, int M_TILES, bool USE_ACTIVE_TILES>
static __global__ void __launch_bounds__(128, 2)
sm80_fattn_custom_kernel(
        const float * __restrict__ Q,
        const KV_T  * __restrict__ K,
        const KV_T  * __restrict__ V,
        const half  * __restrict__ mask,
        const int32_t * __restrict__ kv_rows,
        const int32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_counts,
        int max_tiles_stride,
        float  * __restrict__ O_part,
        float2 * __restrict__ ML_part,
        int64_t q_s1, int64_t q_s2, int64_t q_s3,
        int64_t k_s1, int64_t k_s2, int64_t k_s3,
        int64_t v_s1, int64_t v_s2, int64_t v_s3,
        int64_t m_s1, int64_t m_s3, int64_t r_s1,
        int N, int n_kv, int n_head_q, int n_head_kv, int n_splits, int kv_per_split, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int BM             = M_TILES * 64;   // 128 (GQA=16) or 64 (GQA=4)
    constexpr int TOKS_PER_BLOCK = BM / GQA;       // 8 (GQA=16) or 16 (GQA=4)
    constexpr float LOG2E        = 1.44269504088896340736f;
    constexpr bool IS_Q4_1       = std::is_same<KV_T, block_q4_1>::value;

    extern __shared__ half2 smem[];
    half2 * Qs   = smem;                 // [BM][64] = 32 KiB (BM=128) or 16 KiB (BM=64)
    half2 * KVs0 = smem + BM * 64;       // [32][64] =  8 KiB (K)
    half2 * KVs1 = KVs0 + 2048;          // [32][64] =  8 KiB (V)

    const int tid        = threadIdx.x;
    const int lane       = tid & 31;
    const int warp_id    = tid >> 5;
    const int groupID    = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;     // 0..3
    const int split_id   = blockIdx.x;
    const int tblock     = blockIdx.y;
    const int seq        = blockIdx.z / n_head_kv;
    const int hkv        = blockIdx.z % n_head_kv;

    const int tok_base = tblock * TOKS_PER_BLOCK;
    const int hq_base  = hkv * GQA;

    const int32_t * my_tiles = nullptr;
    int t_cur = 0, t_end = 0;
    int kv_start = 0, kv_end = 0;
    if constexpr (USE_ACTIVE_TILES) {
        const int tb_idx = seq * (int)gridDim.y + tblock;
        const int n_act  = active_counts[tb_idx];
        const int tiles_per_split = (n_act > 0) ? ((n_act + n_splits - 1) / n_splits) : 0;
        t_cur = split_id * tiles_per_split;
        t_end = min(n_act, t_cur + tiles_per_split);
        if (t_cur >= t_end) {
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                #pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    const int row_o = warp_id * (M_TILES * 16) + m * 16 + hr * 8 + groupID;
                    const int tok_o = tok_base + row_o / GQA;
                    const int hq_o  = hq_base  + row_o % GQA;
                    if (tok_o < N) {
                        const int64_t row_global = ((int64_t)seq * N + tok_o) * n_head_q + hq_o;
                        if (ML_part == nullptr) {
                            float2 * op2 = reinterpret_cast<float2 *>(O_part + row_global * 128);
                            #pragma unroll
                            for (int jt = 0; jt < 16; ++jt) {
                                op2[jt * 4 + tid_in_grp] = make_float2(0.0f, 0.0f);
                            }
                        } else if (tid_in_grp == 0) {
                            ML_part[row_global * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
                        }
                    }
                }
            }
            return;
        }
        my_tiles = active_tiles + (int64_t)tb_idx * max_tiles_stride;
        kv_end   = n_kv;
    } else {
        kv_start = split_id * kv_per_split;
        kv_end   = min(n_kv, kv_start + kv_per_split);
        if (kv_start >= kv_end) {
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                #pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    const int row_o = warp_id * (M_TILES * 16) + m * 16 + hr * 8 + groupID;
                    const int tok_o = tok_base + row_o / GQA;
                    const int hq_o  = hq_base  + row_o % GQA;
                    if (tok_o < N && ML_part != nullptr && tid_in_grp == 0) {
                        const int64_t row_global = ((int64_t)seq * N + tok_o) * n_head_q + hq_o;
                        ML_part[row_global * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
                    }
                }
            }
            return;
        }
    }

    Q       = Q + (int64_t)seq * q_s3;
    K       = K + (int64_t)seq * k_s3;
    V       = V + (int64_t)seq * v_s3;
    if (mask)    mask    = mask    + (int64_t)seq * m_s3;
    if (kv_rows) kv_rows = kv_rows + (int64_t)seq * r_s1;

    const float scale_log2 = scale * LOG2E;

    // Cooperative load of Q[BM, 128] scaled by scale*LOG2E into swizzled Qs
    for (int idx = tid; idx < BM * 16; idx += 128) {
        const int row    = idx >> 4;
        const int col_u4 = idx & 15;
        const int t      = row / GQA;
        const int h      = row % GQA;
        const int tok    = tok_base + t;
        half2 out[4];
        if (tok < N) {
            const float * qp = Q + (int64_t)tok * q_s1 + (int64_t)(hq_base + h) * q_s2 + col_u4 * 8;
            const float4 q0 = __ldg(reinterpret_cast<const float4 *>(qp + 0));
            const float4 q1 = __ldg(reinterpret_cast<const float4 *>(qp + 4));
            out[0] = __floats2half2_rn(q0.x * scale_log2, q0.y * scale_log2);
            out[1] = __floats2half2_rn(q0.z * scale_log2, q0.w * scale_log2);
            out[2] = __floats2half2_rn(q1.x * scale_log2, q1.y * scale_log2);
            out[3] = __floats2half2_rn(q1.z * scale_log2, q1.w * scale_log2);
        } else {
            out[0] = out[1] = out[2] = out[3] = __float2half2_rn(0.0f);
        }
        reinterpret_cast<uint4 *>(Qs + row * 64)[vf_swz_u4(row, col_u4)] = *reinterpret_cast<const uint4 *>(out);
    }

    // Precompute per-row mask pointers for this thread's owned rows
    const half * my_mask_row[M_TILES][2];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row_o = warp_id * (M_TILES * 16) + m * 16 + hr * 8 + groupID;
            const int tok_o = tok_base + row_o / GQA;
            my_mask_row[m][hr] = (mask != nullptr && tok_o < N) ? (mask + (int64_t)tok_o * m_s1) : nullptr;
        }
    }
    // Fast coalesced 1-load mask lane setup for GQA==16 (M_TILES==2: 2 tokens/warp)
    const int ml_tok16     = tok_base + warp_id * 2 + (lane >> 4);
    const int ml_col16     = (lane & 15) * 2;
    const half * ml_row16  = (GQA == 16 && mask != nullptr && ml_tok16 < N) ? (mask + (int64_t)ml_tok16 * m_s1) : nullptr;

    float m_row[M_TILES][2];
    float l_row[M_TILES][2];
    float O_acc[M_TILES][16][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        m_row[m][0] = -INFINITY; m_row[m][1] = -INFINITY;
        l_row[m][0] = 0.0f;      l_row[m][1] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int l = 0; l < 4; ++l) O_acc[m][j][l] = 0.0f;
    }

    const KV_T * K_h = K + (int64_t)hkv * k_s2;
    const KV_T * V_h = V + (int64_t)hkv * v_s2;

    using RawT = typename std::conditional<IS_Q4_1, VfQ41Raw, Sm80F16Raw>::type;
    RawT k_raw, v_raw;

    auto prefetch_kv = [&](const KV_T * ptr, int64_t stride, int kv_pos, int valid, RawT & dst_raw) {
        if constexpr (IS_Q4_1) {
            vf_prefetch_q4_1_128t(ptr, kv_rows, stride, kv_pos, valid, tid, dst_raw);
        } else {
            sm80_prefetch_f16_128t(ptr, kv_rows, stride, kv_pos, valid, tid, dst_raw);
        }
    };
    auto store_kv_chunk = [&](const RawT & src_raw, half2 * dst_smem, int ch) {
        if constexpr (IS_Q4_1) {
            vf_dequant_store_chunk(src_raw, dst_smem, tid, ch);
        } else {
            sm80_store_f16_chunk(src_raw, dst_smem, tid, ch);
        }
    };

    int kv0 = USE_ACTIVE_TILES ? (my_tiles[t_cur] * 32) : kv_start;
    if ((USE_ACTIVE_TILES && t_cur < t_end) || (!USE_ACTIVE_TILES && kv0 < kv_end)) {
        const int first_valid = USE_ACTIVE_TILES ? min(32, n_kv - kv0) : min(32, kv_end - kv0);
        prefetch_kv(K_h, k_s1, kv0, first_valid, k_raw);
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) store_kv_chunk(k_raw, KVs0, ch);
        __syncthreads();
    }

    const int q_lane_row_off = lane & 15;
    const int q_lane_col_hi  = lane >> 4;
    const int k_lane_row_off = ((lane >> 4) * 8) + (lane & 7);
    const int k_lane_col_hi  = (lane >> 3) & 1;

    while (USE_ACTIVE_TILES ? (t_cur < t_end) : (kv0 < kv_end)) {
        const int kv_valid = USE_ACTIVE_TILES ? min(32, n_kv - kv0) : min(32, kv_end - kv0);
        const bool has_next_tile = USE_ACTIVE_TILES ? (t_cur + 1 < t_end) : (kv0 + 32 < kv_end);
        const int kv_next = has_next_tile ? (USE_ACTIVE_TILES ? (my_tiles[t_cur + 1] * 32) : (kv0 + 32)) : kv_end;

        prefetch_kv(V_h, v_s1, kv0, kv_valid, v_raw);

        float S[M_TILES][4][4];
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int l = 0; l < 4; ++l) S[m][nt][l] = 0.0f;

        // Q[BM, 128] @ K[32, 128]^T using mma.m16n8k16 + ldmatrix.x4 (8 K-steps of 16)
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa[M_TILES][4];
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                const int qr = warp_id * (M_TILES * 16) + m * 16 + q_lane_row_off;
                const int qc = ks * 2 + q_lane_col_hi;
                const uint32_t qaddr = sm80_cvta_shared_u32(
                    reinterpret_cast<const uint4 *>(Qs + qr * 64) + vf_swz_u4(qr, qc));
                sm80_ldmatrix_x4(qa[m][0], qa[m][1], qa[m][2], qa[m][3], qaddr);
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int kr = np * 16 + k_lane_row_off;
                const int kc = ks * 2 + k_lane_col_hi;
                const uint32_t kaddr = sm80_cvta_shared_u32(
                    reinterpret_cast<const uint4 *>(KVs0 + kr * 64) + vf_swz_u4(kr, kc));
                uint32_t kb[4];
                sm80_ldmatrix_x4(kb[0], kb[1], kb[2], kb[3], kaddr);
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    sm80_mma_m16n8k16_f32(S[m][np * 2 + 0], qa[m], &kb[0]);
                    sm80_mma_m16n8k16_f32(S[m][np * 2 + 1], qa[m], &kb[2]);
                }
            }
            if ((ks & 1) == 1) {
                store_kv_chunk(v_raw, KVs1, ks >> 1);
            }
        }

        if (has_next_tile) {
            const int next_valid = USE_ACTIVE_TILES ? min(32, n_kv - kv_next) : min(32, kv_end - kv_next);
            prefetch_kv(K_h, k_s1, kv_next, next_valid, k_raw);
        }

        // Apply mask (in log2 domain) & compute row-wise tile maxima
        const int mask_limit = USE_ACTIVE_TILES ? n_kv : kv_end;
        if (mask != nullptr) {
            if constexpr (GQA == 16) {
                uint32_t m_bits = 0xFC00FC00u;
                if (ml_row16 != nullptr && (kv0 + ml_col16) < mask_limit) {
                    half2 mh = __ldg(reinterpret_cast<const half2 *>(ml_row16 + kv0 + ml_col16));
                    m_bits = *reinterpret_cast<const uint32_t *>(&mh);
                    if (kv0 + ml_col16 + 1 >= mask_limit) {
                        m_bits = (m_bits & 0x0000FFFFu) | 0xFC000000u;
                    }
                }
                if (!__all_sync(0xffffffffu, (m_bits & 0x7FFF7FFFu) == 0u)) {
                    #pragma unroll
                    for (int m = 0; m < M_TILES; ++m) {
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const uint32_t b = __shfl_sync(0xffffffffu, m_bits, m * 16 + nt * 4 + tid_in_grp);
                            const float2 fm = __half22float2(*reinterpret_cast<const half2 *>(&b));
                            const float m0 = fm.x * LOG2E;
                            const float m1 = fm.y * LOG2E;
                            S[m][nt][0] += m0; S[m][nt][1] += m1;
                            S[m][nt][2] += m0; S[m][nt][3] += m1;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int col = kv0 + nt * 8 + tid_in_grp * 2;
                        #pragma unroll
                        for (int hr = 0; hr < 2; ++hr) {
                            float m0 = -INFINITY, m1 = -INFINITY;
                            if (my_mask_row[m][hr] != nullptr && col < mask_limit) {
                                const half2 mh = __ldg(reinterpret_cast<const half2 *>(my_mask_row[m][hr] + col));
                                const float2 fm = __half22float2(mh);
                                m0 = fm.x * LOG2E;
                                m1 = (col + 1 < mask_limit) ? (fm.y * LOG2E) : -INFINITY;
                            }
                            S[m][nt][hr * 2 + 0] += m0;
                            S[m][nt][hr * 2 + 1] += m1;
                        }
                    }
                }
            }
        } else if (kv_valid < 32) {
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + tid_in_grp * 2;
                    if (c0 + 0 >= kv_valid) { S[m][nt][0] = -INFINITY; S[m][nt][2] = -INFINITY; }
                    if (c0 + 1 >= kv_valid) { S[m][nt][1] = -INFINITY; S[m][nt][3] = -INFINITY; }
                }
            }
        }

        float m_cur[M_TILES][2];
        bool any_valid_row = false;
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            float mc0 = -INFINITY, mc1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mc0 = fmaxf(mc0, fmaxf(S[m][nt][0], S[m][nt][1]));
                mc1 = fmaxf(mc1, fmaxf(S[m][nt][2], S[m][nt][3]));
            }
            mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, 1));
            mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, 2));
            mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, 1));
            mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, 2));
            m_cur[m][0] = mc0;
            m_cur[m][1] = mc1;
            any_valid_row = any_valid_row || (mc0 > -1e30f) || (mc1 > -1e30f);
        }

        __syncthreads(); // KVs1 (V) is now completely populated

        if (__any_sync(0xffffffffu, any_valid_row)) {
            uint32_t P_frag[M_TILES][2][4]; // [m][kt=0..1][4 regs of half2]
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                const float m_new0 = fmaxf(m_row[m][0], m_cur[m][0]);
                const float m_new1 = fmaxf(m_row[m][1], m_cur[m][1]);
                const bool need_rs = __any_sync(0xffffffffu,
                    (m_new0 > m_row[m][0] && l_row[m][0] > 0.0f) ||
                    (m_new1 > m_row[m][1] && l_row[m][1] > 0.0f));
                float a0 = 1.0f, a1 = 1.0f;
                if (need_rs) {
                    a0 = (l_row[m][0] == 0.0f || m_new0 <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(m_row[m][0] - m_new0, -126.0f));
                    a1 = (l_row[m][1] == 0.0f || m_new1 <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(m_row[m][1] - m_new1, -126.0f));
                    #pragma unroll
                    for (int jt = 0; jt < 16; ++jt) {
                        O_acc[m][jt][0] *= a0;
                        O_acc[m][jt][1] *= a0;
                        O_acc[m][jt][2] *= a1;
                        O_acc[m][jt][3] *= a1;
                    }
                }
                float lc0 = 0.0f, lc1 = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int nt0 = kt * 2 + 0;
                    const int nt1 = kt * 2 + 1;
                    const float p00 = (m_new0 <= -1e30f || S[m][nt0][0] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt0][0] - m_new0, -126.0f));
                    const float p01 = (m_new0 <= -1e30f || S[m][nt0][1] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt0][1] - m_new0, -126.0f));
                    const float p02 = (m_new1 <= -1e30f || S[m][nt0][2] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt0][2] - m_new1, -126.0f));
                    const float p03 = (m_new1 <= -1e30f || S[m][nt0][3] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt0][3] - m_new1, -126.0f));
                    const float p10 = (m_new0 <= -1e30f || S[m][nt1][0] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt1][0] - m_new0, -126.0f));
                    const float p11 = (m_new0 <= -1e30f || S[m][nt1][1] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt1][1] - m_new0, -126.0f));
                    const float p12 = (m_new1 <= -1e30f || S[m][nt1][2] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt1][2] - m_new1, -126.0f));
                    const float p13 = (m_new1 <= -1e30f || S[m][nt1][3] <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(S[m][nt1][3] - m_new1, -126.0f));
                    lc0 += (p00 + p01) + (p10 + p11);
                    lc1 += (p02 + p03) + (p12 + p13);
                    const half2 h0 = __floats2half2_rn(p00, p01);
                    const half2 h1 = __floats2half2_rn(p02, p03);
                    const half2 h2 = __floats2half2_rn(p10, p11);
                    const half2 h3 = __floats2half2_rn(p12, p13);
                    P_frag[m][kt][0] = *reinterpret_cast<const uint32_t *>(&h0);
                    P_frag[m][kt][1] = *reinterpret_cast<const uint32_t *>(&h1);
                    P_frag[m][kt][2] = *reinterpret_cast<const uint32_t *>(&h2);
                    P_frag[m][kt][3] = *reinterpret_cast<const uint32_t *>(&h3);
                }
                lc0 += __shfl_xor_sync(0xffffffffu, lc0, 1);
                lc0 += __shfl_xor_sync(0xffffffffu, lc0, 2);
                lc1 += __shfl_xor_sync(0xffffffffu, lc1, 1);
                lc1 += __shfl_xor_sync(0xffffffffu, lc1, 2);
                l_row[m][0] = l_row[m][0] * a0 + lc0;
                l_row[m][1] = l_row[m][1] * a1 + lc1;
                m_row[m][0] = m_new0;
                m_row[m][1] = m_new1;
            }

            // P[BM, 32] @ V[32, 128] using ldmatrix.x4.trans + mma.m16n8k16 (interleaving next K store!)
            #pragma unroll
            for (int jt = 0; jt < 16; ++jt) {
                const uint32_t vaddr = sm80_cvta_shared_u32(
                    reinterpret_cast<const uint4 *>(KVs1 + lane * 64) + vf_swz_u4(lane, jt));
                uint32_t vb[4];
                sm80_ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], vaddr);
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    sm80_mma_m16n8k16_f32(O_acc[m][jt], P_frag[m][0], &vb[0]);
                    sm80_mma_m16n8k16_f32(O_acc[m][jt], P_frag[m][1], &vb[2]);
                }
                if (has_next_tile && (jt & 3) == 3) {
                    store_kv_chunk(k_raw, KVs0, jt >> 2);
                }
            }
        } else if (has_next_tile) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) store_kv_chunk(k_raw, KVs0, ch);
        }

        __syncthreads();
        if constexpr (USE_ACTIVE_TILES) {
            ++t_cur;
        }
        kv0 = kv_next;
    }

    // Write final O_acc (or Split-K partial O_part + ML_part)
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row_o = warp_id * (M_TILES * 16) + m * 16 + hr * 8 + groupID;
            const int tok_o = tok_base + row_o / GQA;
            const int hq_o  = hq_base  + row_o % GQA;
            if (tok_o < N) {
                const int64_t row_global = ((int64_t)seq * N + tok_o) * n_head_q + hq_o;
                if (ML_part == nullptr) {
                    const float l_val = l_row[m][hr];
                    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                    float2 * op2 = reinterpret_cast<float2 *>(O_part + row_global * 128);
                    #pragma unroll
                    for (int jt = 0; jt < 16; ++jt) {
                        op2[jt * 4 + tid_in_grp] = make_float2(
                            O_acc[m][jt][hr * 2 + 0] * inv_l,
                            O_acc[m][jt][hr * 2 + 1] * inv_l);
                    }
                } else {
                    const int64_t base_idx = row_global * n_splits + split_id;
                    float2 * op2 = reinterpret_cast<float2 *>(O_part + base_idx * 128);
                    #pragma unroll
                    for (int jt = 0; jt < 16; ++jt) {
                        op2[jt * 4 + tid_in_grp] = make_float2(
                            O_acc[m][jt][hr * 2 + 0],
                            O_acc[m][jt][hr * 2 + 1]);
                    }
                    if (tid_in_grp == 0) {
                        ML_part[base_idx] = make_float2(m_row[m][hr], l_row[m][hr]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, kv_rows, active_tiles, active_counts, max_tiles_stride, O_part, ML_part,
        q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
        N, n_kv, n_head_q, n_head_kv, n_splits, kv_per_split, scale);
    NO_DEVICE_CODE;
#endif
}

template <bool USE_ACTIVE_TILES>
static __global__ void __launch_bounds__(128, 2)
volta_fattn_q4_1_custom_kernel(
        const float * __restrict__ Q,
        const block_q4_1 * __restrict__ K,
        const block_q4_1 * __restrict__ V,
        const half * __restrict__ mask,
        const int32_t * __restrict__ kv_rows,
        const int32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_counts,
        int max_tiles_stride,
        float * __restrict__ O_part,
        float2 * __restrict__ ML_part,
        int64_t q_s1, int64_t q_s2, int64_t q_s3,
        int64_t k_s1, int64_t k_s2, int64_t k_s3,
        int64_t v_s1, int64_t v_s2, int64_t v_s3,
        int64_t m_s1, int64_t m_s3, int64_t r_s1,
        int N, int n_kv, int n_splits, int kv_per_split, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int HEADS_Q = 32;
    constexpr int GQA     = 16;
    constexpr float LOG2E = 1.44269504088896340736f;

    extern __shared__ half2 smem[];
    half2 * Qs   = smem;                 // [128][64] = 32 KiB
    half2 * KVs0 = smem + 8192;          // [32][64]  =  8 KiB (K)
    half2 * KVs1 = smem + 8192 + 2048;   // [32][64]  =  8 KiB (V)

    const int tid      = threadIdx.x;
    const int lane     = tid & 31;
    const int warp_id  = tid >> 5;
    const int split_id = blockIdx.x;
    const int tblock   = blockIdx.y;
    const int seq      = blockIdx.z >> 1;
    const int hkv      = blockIdx.z & 1;

    const int tok_base = tblock * 8;
    const int hq_base  = hkv * GQA;
    const int r_a      = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 3);
    const int r_b      = ((lane >> 4) * 4) + (lane & 3);
    const int i_base   = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base   = (lane & 2);

    const int32_t * my_tiles = nullptr;
    int t_cur = 0, t_end = 0;
    int kv_start = 0, kv_end = 0;
    if constexpr (USE_ACTIVE_TILES) {
        const int tb_idx = seq * (int)gridDim.y + tblock;
        const int n_act  = active_counts[tb_idx];
        const int tiles_per_split = (n_act > 0) ? ((n_act + n_splits - 1) / n_splits) : 0;
        t_cur = split_id * tiles_per_split;
        t_end = min(n_act, t_cur + tiles_per_split);
        if (t_cur >= t_end) {
            const int row_o = warp_id * 32 + r_a;
            const int tok_o = tok_base + (row_o >> 4);
            const int hq_o  = hq_base  + (row_o & 15);
            if (tok_o < N) {
                const int64_t row_global = ((int64_t)seq * N + tok_o) * HEADS_Q + hq_o;
                if (ML_part == nullptr) {
                    float4 * op4 = reinterpret_cast<float4 *>(O_part + row_global * 128);
                    #pragma unroll
                    for (int jt = 0; jt < 16; ++jt) {
                        op4[jt * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        op4[jt * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                } else {
                    ML_part[row_global * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
                }
            }
            return;
        }
        my_tiles = active_tiles + (int64_t)tb_idx * max_tiles_stride;
        kv_end   = n_kv;
    } else {
        kv_start = split_id * kv_per_split;
        kv_end   = min(n_kv, kv_start + kv_per_split);
        if (kv_start >= kv_end) {
            const int row_o = warp_id * 32 + r_a;
            const int tok_o = tok_base + (row_o >> 4);
            const int hq_o  = hq_base  + (row_o & 15);
            if (tok_o < N && ML_part != nullptr) {
                const int64_t row_global = ((int64_t)seq * N + tok_o) * HEADS_Q + hq_o;
                ML_part[row_global * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
            }
            return;
        }
    }

    Q       = Q + (int64_t)seq * q_s3;
    K       = K + (int64_t)seq * k_s3;
    V       = V + (int64_t)seq * v_s3;
    if (mask)    mask    = mask    + (int64_t)seq * m_s3;
    if (kv_rows) kv_rows = kv_rows + (int64_t)seq * r_s1;

    const float scale_log2 = scale * LOG2E;

    for (int idx = tid; idx < 128 * 16; idx += 128) {
        const int row    = idx >> 4;
        const int col_u4 = idx & 15;
        const int t = row >> 4;
        const int h = row & 15;
        const int tok = tok_base + t;
        half2 out[4];
        if (tok < N) {
            const float * qp = Q + (int64_t)tok * q_s1 + (int64_t)(hq_base + h) * q_s2 + col_u4 * 8;
            const float4 q0 = __ldg(reinterpret_cast<const float4 *>(qp + 0));
            const float4 q1 = __ldg(reinterpret_cast<const float4 *>(qp + 4));
            out[0] = __floats2half2_rn(q0.x * scale_log2, q0.y * scale_log2);
            out[1] = __floats2half2_rn(q0.z * scale_log2, q0.w * scale_log2);
            out[2] = __floats2half2_rn(q1.x * scale_log2, q1.y * scale_log2);
            out[3] = __floats2half2_rn(q1.z * scale_log2, q1.w * scale_log2);
        } else {
            out[0] = out[1] = out[2] = out[3] = __float2half2_rn(0.0f);
        }
        reinterpret_cast<uint4 *>(Qs + row * 64)[vf_swz_u4(row, col_u4)] = *reinterpret_cast<const uint4 *>(out);
    }

    const int q_row_a    = warp_id * 32 + r_a;
    const int ml_tok     = tok_base + warp_id * 2 + (lane >> 4);
    const int ml_col     = (lane & 15) * 2;
    const half * ml_row  = (mask != nullptr && ml_tok < N) ? (mask + (int64_t)ml_tok * m_s1) : nullptr;
    const int my_tok_off = (i_base >> 4) * 16;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    half2 O_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        #pragma unroll
        for (int l = 0; l < 4; ++l) O_acc[j][l] = __float2half2_rn(0.0f);

    const block_q4_1 * K_h = K + (int64_t)hkv * k_s2;
    const block_q4_1 * V_h = V + (int64_t)hkv * v_s2;

    const int v_k_lane = (lane & 3);
    const int d_sub    = (lane >> 4);
    const bool is_hi   = (lane & 2) != 0;

    VfQ41Raw k_raw, v_raw;
    int kv0 = USE_ACTIVE_TILES ? (my_tiles[t_cur] * 32) : kv_start;
    if ((USE_ACTIVE_TILES && t_cur < t_end) || (!USE_ACTIVE_TILES && kv0 < kv_end)) {
        const int first_valid = USE_ACTIVE_TILES ? min(32, n_kv - kv0) : min(32, kv_end - kv0);
        vf_prefetch_q4_1_128t(K_h, kv_rows, k_s1, kv0, first_valid, tid, k_raw);
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) vf_dequant_store_chunk(k_raw, KVs0, tid, ch);
        __syncthreads();
    }

    while (USE_ACTIVE_TILES ? (t_cur < t_end) : (kv0 < kv_end)) {
        const int kv_valid = USE_ACTIVE_TILES ? min(32, n_kv - kv0) : min(32, kv_end - kv0);
        const bool has_next_tile = USE_ACTIVE_TILES ? (t_cur + 1 < t_end) : (kv0 + 32 < kv_end);
        const int kv_next = has_next_tile ? (USE_ACTIVE_TILES ? (my_tiles[t_cur + 1] * 32) : (kv0 + 32)) : kv_end;

        vf_prefetch_q4_1_128t(V_h, kv_rows, v_s1, kv0, kv_valid, tid, v_raw);

        float S[4][8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int l = 0; l < 8; ++l) S[nt][l] = 0.0f;

        {
            const uint4 * Qs_row = reinterpret_cast<const uint4 *>(Qs + q_row_a * 64);
            const uint4 * K_row0 = reinterpret_cast<const uint4 *>(KVs0 + (0  + r_b) * 64);
            const uint4 * K_row1 = reinterpret_cast<const uint4 *>(KVs0 + (8  + r_b) * 64);
            const uint4 * K_row2 = reinterpret_cast<const uint4 *>(KVs0 + (16 + r_b) * 64);
            const uint4 * K_row3 = reinterpret_cast<const uint4 *>(KVs0 + (24 + r_b) * 64);
            const int k_swz_m = r_b & 7;
            const int q_swz_m = q_row_a & 7;
            half2 qa_c[4], qa_n[4], kb0[4], kb1[4];
            *reinterpret_cast<uint4 *>(qa_c) = Qs_row[0 ^ q_swz_m];
            *reinterpret_cast<uint4 *>(kb0)  = K_row0[0 ^ k_swz_m];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int sc = c ^ k_swz_m;
                *reinterpret_cast<uint4 *>(kb1) = K_row1[sc];
                vf_mma_m8n8k4_row_col_k8_f32(S[0], qa_c, kb0);
                *reinterpret_cast<uint4 *>(kb0) = K_row2[sc];
                vf_mma_m8n8k4_row_col_k8_f32(S[1], qa_c, kb1);
                *reinterpret_cast<uint4 *>(kb1) = K_row3[sc];
                vf_mma_m8n8k4_row_col_k8_f32(S[2], qa_c, kb0);
                if (c + 1 < 16) {
                    *reinterpret_cast<uint4 *>(qa_n) = Qs_row[(c + 1) ^ q_swz_m];
                    *reinterpret_cast<uint4 *>(kb0)  = K_row0[(c + 1) ^ k_swz_m];
                }
                vf_mma_m8n8k4_row_col_k8_f32(S[3], qa_c, kb1);
                if (c + 1 < 16) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) qa_c[t] = qa_n[t];
                }
                if ((c & 3) == 3) {
                    vf_dequant_store_chunk(v_raw, KVs1, tid, c >> 2);
                }
            }
        }

        if (has_next_tile) {
            const int next_valid = USE_ACTIVE_TILES ? min(32, n_kv - kv_next) : min(32, kv_end - kv_next);
            vf_prefetch_q4_1_128t(K_h, kv_rows, k_s1, kv_next, next_valid, tid, k_raw);
        }

        float m_cur0 = -INFINITY, m_cur1 = -INFINITY;
        const int mask_limit = USE_ACTIVE_TILES ? n_kv : kv_end;
        if (mask != nullptr) {
            uint32_t m_bits = 0xFC00FC00u;
            if (ml_row != nullptr && (kv0 + ml_col) < mask_limit) {
                half2 mh = __ldg(reinterpret_cast<const half2 *>(ml_row + kv0 + ml_col));
                m_bits = *reinterpret_cast<const uint32_t *>(&mh);
                if (kv0 + ml_col + 1 >= mask_limit) {
                    m_bits = (m_bits & 0x0000FFFFu) | 0xFC000000u;
                }
            }
            if (!__all_sync(0xffffffffu, (m_bits & 0x7FFF7FFFu) == 0u)) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int src_a = my_tok_off + nt * 4 + (j_base >> 1);
                    const int src_b = src_a + 2;
                    const uint32_t ba = __shfl_sync(0xffffffffu, m_bits, src_a);
                    const uint32_t bb = __shfl_sync(0xffffffffu, m_bits, src_b);
                    const float2 fa = __half22float2(*reinterpret_cast<const half2 *>(&ba));
                    const float2 fb = __half22float2(*reinterpret_cast<const half2 *>(&bb));
                    const float ma0 = fa.x * LOG2E, ma1 = fa.y * LOG2E;
                    const float mb0 = fb.x * LOG2E, mb1 = fb.y * LOG2E;
                    S[nt][0] += ma0; S[nt][1] += ma1; S[nt][4] += mb0; S[nt][5] += mb1;
                    S[nt][2] += ma0; S[nt][3] += ma1; S[nt][6] += mb0; S[nt][7] += mb1;
                }
            }
        } else if (kv_valid < 32) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + j_base;
                if (c0 + 0 >= kv_valid) { S[nt][0] = -INFINITY; S[nt][2] = -INFINITY; }
                if (c0 + 1 >= kv_valid) { S[nt][1] = -INFINITY; S[nt][3] = -INFINITY; }
                if (c0 + 4 >= kv_valid) { S[nt][4] = -INFINITY; S[nt][6] = -INFINITY; }
                if (c0 + 5 >= kv_valid) { S[nt][5] = -INFINITY; S[nt][7] = -INFINITY; }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            m_cur0 = fmaxf(m_cur0, fmaxf(fmaxf(S[nt][0], S[nt][1]), fmaxf(S[nt][4], S[nt][5])));
            m_cur1 = fmaxf(m_cur1, fmaxf(fmaxf(S[nt][2], S[nt][3]), fmaxf(S[nt][6], S[nt][7])));
        }
        m_cur0 = fmaxf(m_cur0, __shfl_xor_sync(0xffffffffu, m_cur0, 2));
        m_cur1 = fmaxf(m_cur1, __shfl_xor_sync(0xffffffffu, m_cur1, 2));

        __syncthreads();

        if (__any_sync(0xffffffffu, m_cur0 > -1e30f || m_cur1 > -1e30f)) {
            float m_new0 = fmaxf(m_row[0], m_cur0);
            float m_new1 = fmaxf(m_row[1], m_cur1);
            // Overflow-proof guard for FP16 O_acc at 200K-360K KV: bump m_new by +12 when l_row > 2048
            if (l_row[0] > 2048.0f) m_new0 = fmaxf(m_new0, m_row[0] + 12.0f);
            if (l_row[1] > 2048.0f) m_new1 = fmaxf(m_new1, m_row[1] + 12.0f);
            const bool need_rescale = __any_sync(0xffffffffu, (m_new0 > m_row[0] && l_row[0] > 0.0f) || (m_new1 > m_row[1] && l_row[1] > 0.0f));
            float alpha0 = 1.0f, alpha1 = 1.0f;
            if (need_rescale) {
                alpha0 = (l_row[0] == 0.0f || m_new0 <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(m_row[0] - m_new0, -126.0f));
                alpha1 = (l_row[1] == 0.0f || m_new1 <= -1e30f) ? 0.0f : vf_fast_ex2(fmaxf(m_row[1] - m_new1, -126.0f));
                const half2 a_h2 = __float2half2_rn(is_hi ? alpha1 : alpha0);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    O_acc[j][0] = __hmul2(O_acc[j][0], a_h2);
                    O_acc[j][1] = __hmul2(O_acc[j][1], a_h2);
                    O_acc[j][2] = __hmul2(O_acc[j][2], a_h2);
                    O_acc[j][3] = __hmul2(O_acc[j][3], a_h2);
                }
            }

            const float mn0 = (m_new0 <= -1e30f) ? 0.0f : m_new0;
            const float mn1 = (m_new1 <= -1e30f) ? 0.0f : m_new1;
            float l_cur0 = 0.0f, l_cur1 = 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = vf_fast_ex2(fmaxf(S[nt][0] - mn0, -126.0f));
                S[nt][1] = vf_fast_ex2(fmaxf(S[nt][1] - mn0, -126.0f));
                S[nt][4] = vf_fast_ex2(fmaxf(S[nt][4] - mn0, -126.0f));
                S[nt][5] = vf_fast_ex2(fmaxf(S[nt][5] - mn0, -126.0f));
                S[nt][2] = vf_fast_ex2(fmaxf(S[nt][2] - mn1, -126.0f));
                S[nt][3] = vf_fast_ex2(fmaxf(S[nt][3] - mn1, -126.0f));
                S[nt][6] = vf_fast_ex2(fmaxf(S[nt][6] - mn1, -126.0f));
                S[nt][7] = vf_fast_ex2(fmaxf(S[nt][7] - mn1, -126.0f));
                l_cur0 += (S[nt][0] + S[nt][1]) + (S[nt][4] + S[nt][5]);
                l_cur1 += (S[nt][2] + S[nt][3]) + (S[nt][6] + S[nt][7]);

                half2 pa0[2], pa1[2];
                {
                    half2 p_self = is_hi ? __floats2half2_rn(S[nt][2], S[nt][3]) : __floats2half2_rn(S[nt][0], S[nt][1]);
                    half2 p_peer = __shfl_xor_sync(0xffffffffu, is_hi ? __floats2half2_rn(S[nt][0], S[nt][1]) : __floats2half2_rn(S[nt][2], S[nt][3]), 2);
                    pa0[0] = is_hi ? p_peer : p_self;
                    pa0[1] = is_hi ? p_self : p_peer;
                }
                {
                    half2 p_self = is_hi ? __floats2half2_rn(S[nt][6], S[nt][7]) : __floats2half2_rn(S[nt][4], S[nt][5]);
                    half2 p_peer = __shfl_xor_sync(0xffffffffu, is_hi ? __floats2half2_rn(S[nt][4], S[nt][5]) : __floats2half2_rn(S[nt][6], S[nt][7]), 2);
                    pa1[0] = is_hi ? p_peer : p_self;
                    pa1[1] = is_hi ? p_self : p_peer;
                }

                if (has_next_tile) {
                    vf_dequant_store_chunk(k_raw, KVs0, tid, nt);
                }

                const int v_row0 = nt * 8 + v_k_lane;
                const int v_row1 = nt * 8 + 4 + v_k_lane;
                const uint2 * v_ptr0 = reinterpret_cast<const uint2 *>(KVs1 + v_row0 * 64);
                const uint2 * v_ptr1 = reinterpret_cast<const uint2 *>(KVs1 + v_row1 * 64);
                const int s0 = v_row0 & 7, s1 = v_row1 & 7;
                half2 vb0_c[2], vb1_c[2], vb0_n[2], vb1_n[2];
                *reinterpret_cast<uint2 *>(vb0_c) = v_ptr0[((0 ^ s0) << 1) + d_sub];
                *reinterpret_cast<uint2 *>(vb1_c) = v_ptr1[((0 ^ s1) << 1) + d_sub];
                #pragma unroll
                for (int jt = 0; jt < 16; ++jt) {
                    if (jt + 1 < 16) {
                        *reinterpret_cast<uint2 *>(vb0_n) = v_ptr0[(((jt + 1) ^ s0) << 1) + d_sub];
                        *reinterpret_cast<uint2 *>(vb1_n) = v_ptr1[(((jt + 1) ^ s1) << 1) + d_sub];
                    }
                    vf_mma_m8n8k4_row_row_f16(O_acc[jt], pa0, vb0_c);
                    vf_mma_m8n8k4_row_row_f16(O_acc[jt], pa1, vb1_c);
                    if (jt + 1 < 16) {
                        vb0_c[0] = vb0_n[0]; vb0_c[1] = vb0_n[1];
                        vb1_c[0] = vb1_n[0]; vb1_c[1] = vb1_n[1];
                    }
                }
            }

            l_cur0 += __shfl_xor_sync(0xffffffffu, l_cur0, 2);
            l_cur1 += __shfl_xor_sync(0xffffffffu, l_cur1, 2);
            l_row[0] = l_row[0] * alpha0 + l_cur0;
            l_row[1] = l_row[1] * alpha1 + l_cur1;
            m_row[0] = m_new0;
            m_row[1] = m_new1;
        } else if (has_next_tile) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) vf_dequant_store_chunk(k_raw, KVs0, tid, ch);
        }

        __syncthreads();
        if constexpr (USE_ACTIVE_TILES) {
            ++t_cur;
        }
        kv0 = kv_next;
    }

    const int row_o = warp_id * 32 + r_a;
    const int tok_o = tok_base + (row_o >> 4);
    const int hq_o  = hq_base  + (row_o & 15);
    if (tok_o < N) {
        const int64_t row_global = ((int64_t)seq * N + tok_o) * HEADS_Q + hq_o;
        if (ML_part == nullptr) {
            const float l_val = is_hi ? l_row[1] : l_row[0];
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            float4 * op4 = reinterpret_cast<float4 *>(O_part + row_global * 128);
            #pragma unroll
            for (int jt = 0; jt < 16; ++jt) {
                const float2 f0 = __half22float2(O_acc[jt][0]);
                const float2 f1 = __half22float2(O_acc[jt][1]);
                const float2 f2 = __half22float2(O_acc[jt][2]);
                const float2 f3 = __half22float2(O_acc[jt][3]);
                op4[jt * 2 + 0] = make_float4(f0.x * inv_l, f0.y * inv_l, f1.x * inv_l, f1.y * inv_l);
                op4[jt * 2 + 1] = make_float4(f2.x * inv_l, f2.y * inv_l, f3.x * inv_l, f3.y * inv_l);
            }
        } else {
            const int64_t base_idx = row_global * n_splits + split_id;
            float4 * op4 = reinterpret_cast<float4 *>(O_part + base_idx * 128);
            #pragma unroll
            for (int jt = 0; jt < 16; ++jt) {
                const float2 f0 = __half22float2(O_acc[jt][0]);
                const float2 f1 = __half22float2(O_acc[jt][1]);
                const float2 f2 = __half22float2(O_acc[jt][2]);
                const float2 f3 = __half22float2(O_acc[jt][3]);
                op4[jt * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                op4[jt * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
            ML_part[base_idx] = is_hi ? make_float2(m_row[1], l_row[1]) : make_float2(m_row[0], l_row[0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, kv_rows, active_tiles, active_counts, max_tiles_stride, O_part, ML_part, q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1, N, n_kv, n_splits, kv_per_split, scale);
    NO_DEVICE_CODE;
#endif
}

static __global__ void volta_fattn_q4_1_custom_combine(
        const float * __restrict__ O_part,
        const float2 * __restrict__ ML_part,
        float * __restrict__ O_out,
        int N, int n_head_q, int n_splits) {
    const int seq = blockIdx.z;
    const int tok = blockIdx.y;
    const int hq  = blockIdx.x;
    const int d   = threadIdx.x;
    const int64_t row_global = ((int64_t)seq * N + tok) * n_head_q + hq;
    const int64_t base = row_global * n_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ML_part[base + s];
        if (ml.y > 0.0f) m_max = fmaxf(m_max, ml.x);
    }
    float l_sum = 0.0f, o_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ML_part[base + s];
        if (ml.y > 0.0f) {
            const float w = exp2f(ml.x - m_max);
            l_sum += ml.y * w;
            o_sum += O_part[(base + s) * 128 + d] * w;
        }
    }
    O_out[row_global * 128 + d] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}

template <typename KV_T>
static bool sm80_fattn_try_custom(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool require_long_mask) {
    constexpr bool IS_Q4_1 = std::is_same<KV_T, block_q4_1>::value;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE) return false;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (sinks != nullptr) return false;
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) return false;
    const int n_seq = (int) Q->ne[3];
    if (n_seq < 1 || !ggml_is_contiguous(dst)) return false;
    if (Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128) return false;
    if (K->ne[2] <= 0 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0) return false;
    const int n_head_q  = (int) Q->ne[2];
    const int n_head_kv = (int) K->ne[2];
    const int gqa       = n_head_q / n_head_kv;
    if (gqa != 16 && gqa != 4) return false;
    if ((K->ne[3] != 1 && K->ne[3] != n_seq) || (V->ne[3] != 1 && V->ne[3] != n_seq)) return false;
    if (Q->ne[1] < 1 || Q->ne[1] > 2048) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != n_seq))) return false;
    if (kv_rows && (kv_rows->ne[1] != 1 && kv_rows->ne[1] != n_seq)) return false;

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;

    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (n_kv <= 0) return false;
    if (require_long_mask && (mask == nullptr || n_kv < 4096)) return false;

    if (Q->nb[1] % sizeof(float) != 0 || Q->nb[2] % sizeof(float) != 0 || Q->nb[3] % sizeof(float) != 0) return false;
    if (K->nb[1] % sizeof(KV_T)  != 0 || K->nb[2] % sizeof(KV_T)  != 0 || K->nb[3] % sizeof(KV_T)  != 0) return false;
    if (V->nb[1] % sizeof(KV_T)  != 0 || V->nb[2] % sizeof(KV_T)  != 0 || V->nb[3] % sizeof(KV_T)  != 0) return false;
    if (mask && (mask->nb[1] % sizeof(half2) != 0 || mask->nb[3] % sizeof(half) != 0)) return false;
    if (kv_rows && kv_rows->nb[1] % sizeof(int32_t) != 0) return false;

    const int N              = (int) Q->ne[1];
    const int toks_per_block = (gqa == 16) ? 8 : 16;
    const int n_tblocks      = (N + toks_per_block - 1) / toks_per_block;
    const int nsm            = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_groups       = n_tblocks * n_seq * n_head_kv;
    int n_splits             = (n_groups >= 2 * nsm) ? 1 : std::max(1, (2 * nsm) / n_groups);
    const int max_splits_cap = IS_Q4_1 ? 64 : 8;
    n_splits                 = std::min(n_splits, max_splits_cap);
    n_splits                 = std::min(n_splits, std::max(1, (int)(n_kv / 256)));
    const int kv_per         = (((int)n_kv + n_splits - 1) / n_splits + 31) & ~31;
    n_splits                 = std::max(1, ((int)n_kv + kv_per - 1) / kv_per);

    const int64_t q_s1 = Q->nb[1] / sizeof(float);
    const int64_t q_s2 = Q->nb[2] / sizeof(float);
    const int64_t q_s3 = (Q->ne[3] > 1) ? (Q->nb[3] / sizeof(float)) : 0;
    const int64_t k_s1 = K->nb[1] / sizeof(KV_T);
    const int64_t k_s2 = K->nb[2] / sizeof(KV_T);
    const int64_t k_s3 = (K->ne[3] > 1) ? (K->nb[3] / sizeof(KV_T)) : 0;
    const int64_t v_s1 = V->nb[1] / sizeof(KV_T);
    const int64_t v_s2 = V->nb[2] / sizeof(KV_T);
    const int64_t v_s3 = (V->ne[3] > 1) ? (V->nb[3] / sizeof(KV_T)) : 0;
    const int64_t m_s1 = mask ? (mask->nb[1] / sizeof(half)) : 0;
    const int64_t m_s3 = (mask && mask->ne[3] > 1) ? (mask->nb[3] / sizeof(half)) : 0;
    const int64_t r_s1 = (kv_rows && kv_rows->ne[1] > 1) ? (kv_rows->nb[1] / sizeof(int32_t)) : 0;

    cudaStream_t stream    = ctx.stream();
    const int smem_bytes   = (gqa == 16) ? 49152 : 32768;
    ggml_cuda_pool & pool  = ctx.pool();

    const bool use_active_tiles = (mask != nullptr) && (n_kv >= 1024);
    const int  n_kv_tiles       = ((int)n_kv + 31) / 32;
    int32_t * d_act_tiles  = nullptr;
    int32_t * d_act_counts = nullptr;
    ggml_cuda_pool_alloc<int32_t> pool_tiles;
    ggml_cuda_pool_alloc<int32_t> pool_counts;

    if (use_active_tiles) {
        fattn_get_or_compact_active_tiles(
            ctx, mask, m_s1, m_s3, N, (int)n_kv, n_seq, n_tblocks, toks_per_block,
            pool_tiles, pool_counts, d_act_tiles, d_act_counts);
    }

    auto launch = [&](float * O_buf, float2 * ML_buf) {
        const dim3 grid(n_splits, n_tblocks, n_seq * n_head_kv);
        if (gqa == 16) {
            if (use_active_tiles) {
                sm80_fattn_custom_kernel<KV_T, 16, 2, true><<<grid, 128, smem_bytes, stream>>>(
                    (const float *) Q->data, (const KV_T *) K->data, (const KV_T *) V->data,
                    (const half *) mask->data, kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                    d_act_tiles, d_act_counts, n_kv_tiles, O_buf, ML_buf,
                    q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                    N, (int)n_kv, n_head_q, n_head_kv, n_splits, kv_per, scale);
            } else {
                sm80_fattn_custom_kernel<KV_T, 16, 2, false><<<grid, 128, smem_bytes, stream>>>(
                    (const float *) Q->data, (const KV_T *) K->data, (const KV_T *) V->data,
                    mask ? (const half *) mask->data : nullptr, kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                    nullptr, nullptr, 0, O_buf, ML_buf,
                    q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                    N, (int)n_kv, n_head_q, n_head_kv, n_splits, kv_per, scale);
            }
        } else {
            if (use_active_tiles) {
                sm80_fattn_custom_kernel<KV_T, 4, 1, true><<<grid, 128, smem_bytes, stream>>>(
                    (const float *) Q->data, (const KV_T *) K->data, (const KV_T *) V->data,
                    (const half *) mask->data, kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                    d_act_tiles, d_act_counts, n_kv_tiles, O_buf, ML_buf,
                    q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                    N, (int)n_kv, n_head_q, n_head_kv, n_splits, kv_per, scale);
            } else {
                sm80_fattn_custom_kernel<KV_T, 4, 1, false><<<grid, 128, smem_bytes, stream>>>(
                    (const float *) Q->data, (const KV_T *) K->data, (const KV_T *) V->data,
                    mask ? (const half *) mask->data : nullptr, kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                    nullptr, nullptr, 0, O_buf, ML_buf,
                    q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                    N, (int)n_kv, n_head_q, n_head_kv, n_splits, kv_per, scale);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    };

    if (n_splits == 1) {
        launch((float *) dst->data, nullptr);
    } else {
        ggml_cuda_pool_alloc<float>  O_part(pool, (size_t)n_seq * N * n_head_q * n_splits * 128);
        ggml_cuda_pool_alloc<float2> ML_part(pool, (size_t)n_seq * N * n_head_q * n_splits);
        launch(O_part.ptr, ML_part.ptr);
        volta_fattn_q4_1_custom_combine<<<dim3(n_head_q, N, n_seq), 128, 0, stream>>>(
            O_part.ptr, ML_part.ptr, (float *) dst->data, N, n_head_q, n_splits);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

bool ggml_cuda_fattn_mma_sm80_f16_try_active(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = std::getenv("SM80_FATTN_F16_ACTIVE");
        enabled = (e && e[0] == '0') ? 0 : 1;
    }
    if (!enabled) return false;
    return sm80_fattn_try_custom<half>(ctx, dst, /*require_long_mask=*/false);
}

static bool volta_fattn_q4_1_try_custom(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = std::getenv("VOLTA_FATTN_CUSTOM");
        enabled = (e && e[0] == '0') ? 0 : 1;
    }
    if (!enabled) return false;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (sinks != nullptr) return false;
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) return false;
    const int n_seq = (int) Q->ne[3];
    if (n_seq < 1 || !ggml_is_contiguous(dst)) return false;
    if (Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128) return false;
    if (Q->ne[2] != 32  || K->ne[2] != 2   || V->ne[2] != 2)   return false;
    if ((K->ne[3] != 1 && K->ne[3] != n_seq) || (V->ne[3] != 1 && V->ne[3] != n_seq)) return false;
    if (Q->ne[1] < 2    || Q->ne[1] > 1024)                    return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != n_seq))) return false;
    if (kv_rows && (kv_rows->ne[1] != 1 && kv_rows->ne[1] != n_seq)) return false;

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;

    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (n_kv < 4096) return false;

    if (Q->nb[1] % sizeof(float) != 0 || Q->nb[2] % sizeof(float) != 0 || Q->nb[3] % sizeof(float) != 0) return false;
    if (K->nb[1] % sizeof(block_q4_1) != 0 || K->nb[2] % sizeof(block_q4_1) != 0 || K->nb[3] % sizeof(block_q4_1) != 0) return false;
    if (V->nb[1] % sizeof(block_q4_1) != 0 || V->nb[2] % sizeof(block_q4_1) != 0 || V->nb[3] % sizeof(block_q4_1) != 0) return false;
    if (mask && (mask->nb[1] % sizeof(half2) != 0 || mask->nb[3] % sizeof(half) != 0)) return false;
    if (kv_rows && kv_rows->nb[1] % sizeof(int32_t) != 0) return false;

    const int N         = (int) Q->ne[1];
    const int n_tblocks = (N + 7) / 8;
    const int nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int n_groups  = n_tblocks * n_seq * 2;
    int n_splits        = (n_groups >= 2 * nsm) ? 1 : std::max(1, (2 * nsm) / n_groups);
    n_splits            = std::min(n_splits, std::max(1, (int)(n_kv / 256)));
    const int kv_per    = (((int)n_kv + n_splits - 1) / n_splits + 31) & ~31;
    n_splits            = ((int)n_kv + kv_per - 1) / kv_per;

    const int64_t q_s1 = Q->nb[1] / sizeof(float);
    const int64_t q_s2 = Q->nb[2] / sizeof(float);
    const int64_t q_s3 = (Q->ne[3] > 1) ? (Q->nb[3] / sizeof(float)) : 0;
    const int64_t k_s1 = K->nb[1] / sizeof(block_q4_1);
    const int64_t k_s2 = K->nb[2] / sizeof(block_q4_1);
    const int64_t k_s3 = (K->ne[3] > 1) ? (K->nb[3] / sizeof(block_q4_1)) : 0;
    const int64_t v_s1 = V->nb[1] / sizeof(block_q4_1);
    const int64_t v_s2 = V->nb[2] / sizeof(block_q4_1);
    const int64_t v_s3 = (V->ne[3] > 1) ? (V->nb[3] / sizeof(block_q4_1)) : 0;
    const int64_t m_s1 = mask ? (mask->nb[1] / sizeof(half)) : 0;
    const int64_t m_s3 = (mask && mask->ne[3] > 1) ? (mask->nb[3] / sizeof(half)) : 0;
    const int64_t r_s1 = (kv_rows && kv_rows->ne[1] > 1) ? (kv_rows->nb[1] / sizeof(int32_t)) : 0;

    cudaStream_t stream   = ctx.stream();
    constexpr int smem_bytes = 49152;
    ggml_cuda_pool & pool = ctx.pool();

    const bool use_active_tiles = (mask != nullptr);
    const int  n_kv_tiles       = ((int)n_kv + 31) / 32;
    int32_t * d_act_tiles  = nullptr;
    int32_t * d_act_counts = nullptr;
    ggml_cuda_pool_alloc<int32_t> pool_tiles;
    ggml_cuda_pool_alloc<int32_t> pool_counts;

    if (use_active_tiles) {
        fattn_get_or_compact_active_tiles(
            ctx, mask, m_s1, m_s3, N, (int)n_kv, n_seq, n_tblocks, 8,
            pool_tiles, pool_counts, d_act_tiles, d_act_counts);
    }

    if (n_splits == 1) {
        if (use_active_tiles) {
            volta_fattn_q4_1_custom_kernel<true><<<dim3(1, n_tblocks, n_seq * 2), 128, smem_bytes, stream>>>(
                (const float *) Q->data,
                (const block_q4_1 *) K->data,
                (const block_q4_1 *) V->data,
                (const half *) mask->data,
                kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                d_act_tiles, d_act_counts, n_kv_tiles,
                (float *) dst->data, nullptr,
                q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                N, (int)n_kv, 1, kv_per, scale);
        } else {
            volta_fattn_q4_1_custom_kernel<false><<<dim3(1, n_tblocks, n_seq * 2), 128, smem_bytes, stream>>>(
                (const float *) Q->data,
                (const block_q4_1 *) K->data,
                (const block_q4_1 *) V->data,
                mask ? (const half *) mask->data : nullptr,
                kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                nullptr, nullptr, 0,
                (float *) dst->data, nullptr,
                q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                N, (int)n_kv, 1, kv_per, scale);
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        ggml_cuda_pool_alloc<float>  O_part(pool, (size_t)n_seq * N * 32 * n_splits * 128);
        ggml_cuda_pool_alloc<float2> ML_part(pool, (size_t)n_seq * N * 32 * n_splits);
        if (use_active_tiles) {
            volta_fattn_q4_1_custom_kernel<true><<<dim3(n_splits, n_tblocks, n_seq * 2), 128, smem_bytes, stream>>>(
                (const float *) Q->data,
                (const block_q4_1 *) K->data,
                (const block_q4_1 *) V->data,
                (const half *) mask->data,
                kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                d_act_tiles, d_act_counts, n_kv_tiles,
                O_part.ptr, ML_part.ptr,
                q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                N, (int)n_kv, n_splits, kv_per, scale);
        } else {
            volta_fattn_q4_1_custom_kernel<false><<<dim3(n_splits, n_tblocks, n_seq * 2), 128, smem_bytes, stream>>>(
                (const float *) Q->data,
                (const block_q4_1 *) K->data,
                (const block_q4_1 *) V->data,
                mask ? (const half *) mask->data : nullptr,
                kv_rows ? (const int32_t *) kv_rows->data : nullptr,
                nullptr, nullptr, 0,
                O_part.ptr, ML_part.ptr,
                q_s1, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s1, m_s3, r_s1,
                N, (int)n_kv, n_splits, kv_per, scale);
        }
        CUDA_CHECK(cudaGetLastError());

        volta_fattn_q4_1_custom_combine<<<dim3(32, N, n_seq), 128, 0, stream>>>(
            O_part.ptr, ML_part.ptr, (float *) dst->data, N, 32, n_splits);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

void ggml_cuda_flash_attn_ext_mma_f16_volta_q4_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_AMPERE) {
        const bool ok = sm80_fattn_try_custom<block_q4_1>(ctx, dst, /*require_long_mask=*/false);
        GGML_ASSERT(ok && "sm80_fattn_try_custom<block_q4_1> failed after supported check");
        return;
    }
    if (volta_fattn_q4_1_try_custom(ctx, dst)) {
        return;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int64_t n_kv_cols  = mask ? mask->ne[0] : K->ne[1];
    const int ncols2 = volta_q4_1_get_ncols2(dst);
    switch (ncols2) {
        case 16: {
            static int en_128 = -1;
            if (en_128 < 0) {
                const char * e = std::getenv("VOLTA_FATTN_NCOLS_128");
                en_128 = (e && e[0] == '0') ? 0 : 1;
            }
            if (Q->ne[1] <= 32 / 16) {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 2, 16, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            } else if (Q->ne[1] <= 64 / 16 || n_kv_cols < 4096 || !en_128) {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 4, 16, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 8, 16, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            }
            break;
        }
        case 8:
            if (Q->ne[1] <= 32 / 8) {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 4, 8, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 8, 8, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            }
            break;
        case 4:
            if (Q->ne[1] <= 32 / 4) {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 8, 4, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 16, 4, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            }
            break;
        case 2:
            if (Q->ne[1] <= 32 / 2) {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 16, 2, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 32, 2, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            }
            break;
        default:
            if (Q->ne[1] <= 32) {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 32, 1, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 64, 1, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, false>(ctx, dst);
            }
            break;
    }
}
