#include "ggml-backend-impl.h"
#include "mmq-volta-q4k.cuh"
#include "fattn-volta-q4_1.cuh"
#include "convert.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_bf16.h>
#endif
#include <mutex>
#include <type_traits>
#include <unordered_map>

// ---------------------------------------------------------------------------
// Config & thread-safe zero-extra-VRAM in-place repack registry
// ---------------------------------------------------------------------------

struct volta_q4k_config {
    int repack;
    int n_min;
    int n_max;
};

static inline volta_q4k_config get_volta_q4k_config() {
    static volta_q4k_config cfg = {-1, -1, -1};
    if (cfg.repack < 0) {
        const char * s_rp  = std::getenv("VOLTA_Q4K_REPACK");
        const char * s_min = std::getenv("VOLTA_Q4K_N_MIN");
        const char * s_max = std::getenv("VOLTA_Q4K_N_MAX");
        int rp = (s_rp && s_rp[0] == '0') ? 0 : 1;
        int nmin = s_min ? std::atoi(s_min) : (rp ? 1 : 8);
        int nmax = s_max ? std::atoi(s_max) : (rp ? 512 : 96);
        if (nmin < 1) nmin = 1;
        if (nmax < 0) nmax = 0;
        cfg.repack = rp;
        cfg.n_min  = nmin;
        cfg.n_max  = nmax;
    }
    return cfg;
}

struct volta_q4k_repacked_entry {
    const void * ptr;
    size_t nbytes;
    int M;
    int nb_row;
};

static std::mutex g_repack_mutex;
static std::unordered_map<const void *, volta_q4k_repacked_entry> g_repacked_map;
static std::atomic<size_t> g_repacked_count{0};

struct volta_bf16_f16_entry {
    const void * ptr;
    size_t nbytes;
};
static std::mutex g_bf16_mutex;
static std::unordered_map<const void *, volta_bf16_f16_entry> g_bf16_f16_map;
static std::atomic<size_t> g_bf16_f16_count{0};

struct volta_b16_cache_t {
    half * buf = nullptr;
    size_t cap = 0;
    half * small_buf = nullptr; // fixed never-freed buffer for CUDA-graph-safe N<=64 sharing
    static constexpr size_t SMALL_CAP = 64ull * 33280ull;
    const ggml_tensor * last_src1 = nullptr;
    const void * last_data = nullptr;
    size_t last_bytes = 0;
    int last_N = 0;
    int last_K = 0;
    bool last_is_small = false;
};
static volta_b16_cache_t g_b16_cache[GGML_CUDA_MAX_DEVICES];

void ggml_cuda_volta_q4k_reset_b16_cache(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        g_b16_cache[device].last_src1 = nullptr;
        g_b16_cache[device].last_data = nullptr;
        g_b16_cache[device].last_bytes = 0;
    }
    ggml_cuda_volta_fattn_q4_1_reset_mask_cache(device);
}

void ggml_cuda_volta_q4k_invalidate_b16_ptr(int device, const void * dst_data) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES && dst_data != nullptr &&
            g_b16_cache[device].last_data == dst_data) {
        g_b16_cache[device].last_src1 = nullptr;
        g_b16_cache[device].last_data = nullptr;
        g_b16_cache[device].last_bytes = 0;
    }
}

const half * ggml_cuda_volta_q4k_lookup_small_b16(int device, const void * src1_tensor, const void * src1_data, int N, int K) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || src1_tensor == nullptr || src1_data == nullptr) {
        return nullptr;
    }
    const volta_b16_cache_t & cache = g_b16_cache[device];
    if (cache.last_is_small && cache.small_buf != nullptr &&
            cache.last_src1 == src1_tensor && cache.last_data == src1_data &&
            cache.last_N == N && cache.last_K == K) {
        return cache.small_buf;
    }
    return nullptr;
}

const half * ggml_cuda_volta_q4k_lookup_b16(int device, cudaStream_t stream, const void * src1_tensor, const void * src1_data, int N, int K) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || src1_tensor == nullptr || src1_data == nullptr) {
        return nullptr;
    }
    const volta_b16_cache_t & cache = g_b16_cache[device];
    if (cache.last_src1 != src1_tensor || cache.last_data != src1_data || cache.last_N != N || cache.last_K != K) {
        return nullptr;
    }
    if (cache.last_is_small) {
        return cache.small_buf;
    }
    if (cache.buf != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
        if (!capturing) {
            return cache.buf;
        }
    }
    return nullptr;
}

bool ggml_cuda_volta_bf16_is_f16(const void * ptr) {
    if (g_bf16_f16_count.load(std::memory_order_relaxed) == 0 || ptr == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_bf16_mutex);
    return g_bf16_f16_map.find(ptr) != g_bf16_f16_map.end();
}

void ggml_cuda_volta_q4k_invalidate_range(const void * ptr, size_t nbytes) {
    if (ptr == nullptr || nbytes == 0) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t hi = lo + nbytes;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (g_b16_cache[d].last_data != nullptr) {
            const uintptr_t elo = reinterpret_cast<uintptr_t>(g_b16_cache[d].last_data);
            const uintptr_t ehi = elo + g_b16_cache[d].last_bytes;
            if (elo < hi && ehi > lo) {
                g_b16_cache[d].last_src1 = nullptr;
                g_b16_cache[d].last_data = nullptr;
                g_b16_cache[d].last_bytes = 0;
            }
        }
    }
    if (g_repacked_count.load(std::memory_order_relaxed) != 0) {
        std::lock_guard<std::mutex> lock(g_repack_mutex);
        for (auto it = g_repacked_map.begin(); it != g_repacked_map.end(); ) {
            const uintptr_t elo = reinterpret_cast<uintptr_t>(it->second.ptr);
            const uintptr_t ehi = elo + it->second.nbytes;
            if (elo < hi && ehi > lo) {
                it = g_repacked_map.erase(it);
            } else {
                ++it;
            }
        }
        g_repacked_count.store(g_repacked_map.size(), std::memory_order_relaxed);
    }
    if (g_bf16_f16_count.load(std::memory_order_relaxed) != 0) {
        std::lock_guard<std::mutex> lock(g_bf16_mutex);
        for (auto it = g_bf16_f16_map.begin(); it != g_bf16_f16_map.end(); ) {
            const uintptr_t elo = reinterpret_cast<uintptr_t>(it->second.ptr);
            const uintptr_t ehi = elo + it->second.nbytes;
            if (elo < hi && ehi > lo) {
                it = g_bf16_f16_map.erase(it);
            } else {
                ++it;
            }
        }
        g_bf16_f16_count.store(g_bf16_f16_map.size(), std::memory_order_relaxed);
    }
}

bool ggml_cuda_volta_q4k_is_repacked(const void * ptr, int * out_M, int * out_nb_row) {
    if (g_repacked_count.load(std::memory_order_relaxed) == 0 || ptr == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_repack_mutex);
    auto it = g_repacked_map.find(ptr);
    if (it == g_repacked_map.end()) {
        return false;
    }
    if (out_M) *out_M = it->second.M;
    if (out_nb_row) *out_nb_row = it->second.nb_row;
    return true;
}

bool ggml_cuda_volta_q4k_can_repack(const ggml_tensor * src0, int cc) {
    const auto cfg = get_volta_q4k_config();
    if (!cfg.repack || cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->view_src != nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K || src0->ne[0] % QK_K != 0 || src0->ne[1] % 32 != 0 ||
            src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0)) {
        return false;
    }
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    // Never repack embedding tables consumed by GET_ROWS
    if (std::strncmp(src0->name, "token_embd", 10) == 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_should_use_volta_q4k(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    int cc)
{
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#else
    if (cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (src0->ne[0] % QK_K != 0 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const auto cfg = get_volta_q4k_config();
    if (ggml_cuda_volta_q4k_is_repacked(src0->data, nullptr, nullptr)) {
        return N >= 1 && N <= cfg.n_max;
    }
    if (ggml_cuda_volta_q4k_can_repack(src0, cc)) {
        return N >= cfg.n_min && N <= cfg.n_max;
    }
    return N >= 8 && N <= cfg.n_max;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// 144 B/block -> exact 4,608 B per 32-row x 1-superblock tile (128-byte aligned, 0 extra VRAM)
struct __align__(128) tile_q4k_r32 {
    uint4 hdr[32];
    uint4 q[4][2][32];
};
static_assert(sizeof(tile_q4k_r32) == 32 * sizeof(block_q4_K), "tile_q4k_r32 size mismatch");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
__device__ __forceinline__ int volta_q4k_r_in_warp(int lane) {
    return (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 3);
}

// Pure-register scale/min unpacker for compile-time il=0..3 (eliminates s_pack[3] stack frame!)
template <int IL>
__device__ __forceinline__ void volta_q4k_get_scale_min_reg(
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

__device__ __forceinline__ void volta_q4k_get_scale_min_dyn(
    int il, uint4 hdr, uint8_t & sl, uint8_t & ml, uint8_t & sh, uint8_t & mh)
{
    if (il == 0)      volta_q4k_get_scale_min_reg<0>(hdr, sl, ml, sh, mh);
    else if (il == 1) volta_q4k_get_scale_min_reg<1>(hdr, sl, ml, sh, mh);
    else if (il == 2) volta_q4k_get_scale_min_reg<2>(hdr, sl, ml, sh, mh);
    else              volta_q4k_get_scale_min_reg<3>(hdr, sl, ml, sh, mh);
}

__device__ __forceinline__ void volta_q4k_get_scale_min(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ half2 volta_q4k_dq_pair_prmt(uint32_t v, uint32_t sel, half2 d_vec, half2 nm_vec) {
    const uint32_t bits = __byte_perm(v, 0x64u, sel);
    const half2 hv = __hadd2(*reinterpret_cast<const half2 *>(&bits), __float2half2_rn(-1024.0f));
    return __hfma2(hv, d_vec, nm_vec);
}

__device__ __forceinline__ void volta_q4k_unpack_u64_a4(
    uint32_t w0, uint32_t w1, int shift, half2 d_vec, half2 nm_vec, half2 a[4])
{
    const uint32_t mask = shift ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
    const uint32_t v0 = w0 & mask;
    const uint32_t v1 = w1 & mask;
    const half2 d_eff = shift ? __hmul2(d_vec, __float2half2_rn(0.0625f)) : d_vec;
    a[0] = volta_q4k_dq_pair_prmt(v0, 0x4140, d_eff, nm_vec);
    a[1] = volta_q4k_dq_pair_prmt(v0, 0x4342, d_eff, nm_vec);
    a[2] = volta_q4k_dq_pair_prmt(v1, 0x4140, d_eff, nm_vec);
    a[3] = volta_q4k_dq_pair_prmt(v1, 0x4342, d_eff, nm_vec);
}

__device__ __forceinline__ void volta_mma_m8n8k4_k8(float d[8], const half2 a[4], const half2 b[4]) {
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
#endif

// ---------------------------------------------------------------------------
// Repack kernel: chunked r32 tile transform (exact 144 B -> 144 B)
// ---------------------------------------------------------------------------
__global__ void volta_q4k_repack_r32_kernel(
    const block_q4_K * __restrict__ src,
    tile_q4k_r32 * __restrict__ dst,
    int nb_row)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int m_tile = blockIdx.x;
    const int sb = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = m_tile * 32 + volta_q4k_r_in_warp(lane);
    const block_q4_K * blk = src + (int64_t)row * nb_row + sb;
    tile_q4k_r32 * t = dst + (int64_t)m_tile * nb_row + sb;
    t->hdr[lane] = *reinterpret_cast<const uint4 *>(blk);
    const uint4 * qs = reinterpret_cast<const uint4 *>(blk->qs);
    #pragma unroll
    for (int il = 0; il < 4; ++il) {
        t->q[il][0][lane] = qs[il * 2 + 0];
        t->q[il][1][lane] = qs[il * 2 + 1];
    }
#else
    GGML_UNUSED_VARS(src, dst, nb_row);
#endif
}

// ---------------------------------------------------------------------------
// Repacked Dequant Q4_K -> F16 / F32 (for N > VOLTA_Q4K_N_MAX cuBLAS fallback)
// 4 warps = 128 threads/block, 1 warp per (m_tile, sb) tile, SMEM-transposed coalesced writes
// ---------------------------------------------------------------------------
__global__ void fast_dequant_q4_K_repacked_f16_volta(
    const tile_q4k_r32 * __restrict__ src,
    half * __restrict__ y,
    int M_tiles,
    int K,
    int nb_row)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    __shared__ half2 s_out[4][32][20];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * 4 + warp_id;
    const int n_tiles_total = M_tiles * nb_row;
    if (tile_idx >= n_tiles_total) return;

    const int m_tile = tile_idx / nb_row;
    const int sb     = tile_idx - m_tile * nb_row;
    const tile_q4k_r32 * t = src + tile_idx;
    const uint4 hdr = __ldg(&t->hdr[lane]);
    const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
    const float dall = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));

    const int r     = volta_q4k_r_in_warp(lane);
    const int wr_r0 = lane >> 2;         // 0..7
    const int wr_c  = (lane & 3) * 4;    // 0, 4, 8, 12 (half2 offset)
    const int64_t row_base = (int64_t)m_tile * 32;
    const int64_t k_sb     = (int64_t)sb * QK_K;

    #pragma unroll
    for (int il = 0; il < 4; ++il) {
        uint8_t sl, ml, sh, mh;
        volta_q4k_get_scale_min_dyn(il, hdr, sl, ml, sh, mh);
        const half2 dl = __float2half2_rn(dall * sl), nml = __float2half2_rn(-dmin * ml);
        const half2 dh = __float2half2_rn(dall * sh), nmh = __float2half2_rn(-dmin * mh);
        const uint4 q0 = __ldg(&t->q[il][0][lane]);
        const uint4 q1 = __ldg(&t->q[il][1][lane]);
        half2 a0[4], a1[4];

        // Low nibbles: il*64 + 0..31
        volta_q4k_unpack_u64_a4(q0.x, q0.y, 0, dl, nml, a0);
        volta_q4k_unpack_u64_a4(q0.z, q0.w, 0, dl, nml, a1);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][ 0]) = *reinterpret_cast<const uint4 *>(a0);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][ 4]) = *reinterpret_cast<const uint4 *>(a1);
        volta_q4k_unpack_u64_a4(q1.x, q1.y, 0, dl, nml, a0);
        volta_q4k_unpack_u64_a4(q1.z, q1.w, 0, dl, nml, a1);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][ 8]) = *reinterpret_cast<const uint4 *>(a0);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][12]) = *reinterpret_cast<const uint4 *>(a1);
        __syncwarp();
        #pragma unroll
        for (int rr = 0; rr < 32; rr += 8) {
            half * dst_p = y + (row_base + rr + wr_r0) * K + k_sb + il * 64 + wr_c * 2;
            *reinterpret_cast<uint4 *>(dst_p) = *reinterpret_cast<const uint4 *>(&s_out[warp_id][rr + wr_r0][wr_c]);
        }
        __syncwarp();

        // High nibbles: il*64 + 32..63
        volta_q4k_unpack_u64_a4(q0.x, q0.y, 4, dh, nmh, a0);
        volta_q4k_unpack_u64_a4(q0.z, q0.w, 4, dh, nmh, a1);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][ 0]) = *reinterpret_cast<const uint4 *>(a0);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][ 4]) = *reinterpret_cast<const uint4 *>(a1);
        volta_q4k_unpack_u64_a4(q1.x, q1.y, 4, dh, nmh, a0);
        volta_q4k_unpack_u64_a4(q1.z, q1.w, 4, dh, nmh, a1);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][ 8]) = *reinterpret_cast<const uint4 *>(a0);
        *reinterpret_cast<uint4 *>(&s_out[warp_id][r][12]) = *reinterpret_cast<const uint4 *>(a1);
        __syncwarp();
        #pragma unroll
        for (int rr = 0; rr < 32; rr += 8) {
            half * dst_p = y + (row_base + rr + wr_r0) * K + k_sb + il * 64 + 32 + wr_c * 2;
            *reinterpret_cast<uint4 *>(dst_p) = *reinterpret_cast<const uint4 *>(&s_out[warp_id][rr + wr_r0][wr_c]);
        }
        __syncwarp();
    }
#else
    GGML_UNUSED_VARS(src, y, M_tiles, K, nb_row);
#endif
}

__global__ void fast_dequant_q4_K_repacked_f32_volta(
    const tile_q4k_r32 * __restrict__ src,
    float * __restrict__ y,
    int M_tiles,
    int K,
    int nb_row)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    __shared__ float s_out[4][32][20];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * 4 + warp_id;
    const int n_tiles_total = M_tiles * nb_row;
    if (tile_idx >= n_tiles_total) return;

    const int m_tile = tile_idx / nb_row;
    const int sb     = tile_idx - m_tile * nb_row;
    const tile_q4k_r32 * t = src + tile_idx;
    const uint4 hdr = __ldg(&t->hdr[lane]);
    const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
    const float dall = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));

    const int r     = volta_q4k_r_in_warp(lane);
    const int wr_r0 = lane >> 2;
    const int wr_c  = (lane & 3) * 4;    // 0, 4, 8, 12 (float offset)
    const int64_t row_base = (int64_t)m_tile * 32;
    const int64_t k_sb     = (int64_t)sb * QK_K;

    auto write_16 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int shift, float d_v, float nm_v, int k_off) {
        const uint32_t ws[4] = {w0, w1, w2, w3};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = shift ? (ws[i] >> 4) : ws[i];
            const float4 f = make_float4(
                d_v * (float)((v      ) & 0xFu) + nm_v,
                d_v * (float)((v >>  8) & 0xFu) + nm_v,
                d_v * (float)((v >> 16) & 0xFu) + nm_v,
                d_v * (float)((v >> 24) & 0xFu) + nm_v);
            *reinterpret_cast<float4 *>(&s_out[warp_id][r][i * 4]) = f;
        }
        __syncwarp();
        #pragma unroll
        for (int rr = 0; rr < 32; rr += 8) {
            float * dst_p = y + (row_base + rr + wr_r0) * K + k_sb + k_off + wr_c;
            *reinterpret_cast<float4 *>(dst_p) = *reinterpret_cast<const float4 *>(&s_out[warp_id][rr + wr_r0][wr_c]);
        }
        __syncwarp();
    };

    #pragma unroll
    for (int il = 0; il < 4; ++il) {
        uint8_t sl, ml, sh, mh;
        volta_q4k_get_scale_min_dyn(il, hdr, sl, ml, sh, mh);
        const float dl = dall * sl, nml = -dmin * ml;
        const float dh = dall * sh, nmh = -dmin * mh;
        const uint4 q0 = __ldg(&t->q[il][0][lane]);
        const uint4 q1 = __ldg(&t->q[il][1][lane]);
        write_16(q0.x, q0.y, q0.z, q0.w, 0, dl, nml, il * 64 +  0);
        write_16(q1.x, q1.y, q1.z, q1.w, 0, dl, nml, il * 64 + 16);
        write_16(q0.x, q0.y, q0.z, q0.w, 4, dh, nmh, il * 64 + 32);
        write_16(q1.x, q1.y, q1.z, q1.w, 4, dh, nmh, il * 64 + 48);
    }
#else
    GGML_UNUSED_VARS(src, y, M_tiles, K, nb_row);
#endif
}

bool ggml_cuda_volta_q4k_dequant_repacked_f16(
    const void * vx,
    half * y,
    int64_t k,
    cudaStream_t stream)
{
    int M = 0, nb_row = 0;
    if (!ggml_cuda_volta_q4k_is_repacked(vx, &M, &nb_row)) {
        return false;
    }
    const int K = nb_row * QK_K;
    if (k != (int64_t)M * K) {
        return false;
    }
    const int M_tiles = M / 32;
    const int grid = (M_tiles * nb_row + 3) / 4;
    if (grid > 0) {
        fast_dequant_q4_K_repacked_f16_volta<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const tile_q4k_r32 *>(vx), y, M_tiles, K, nb_row);
    }
    return true;
}

bool ggml_cuda_volta_q4k_dequant_repacked_f32(
    const void * vx,
    float * y,
    int64_t k,
    cudaStream_t stream)
{
    int M = 0, nb_row = 0;
    if (!ggml_cuda_volta_q4k_is_repacked(vx, &M, &nb_row)) {
        return false;
    }
    const int K = nb_row * QK_K;
    if (k != (int64_t)M * K) {
        return false;
    }
    const int M_tiles = M / 32;
    const int grid = (M_tiles * nb_row + 3) / 4;
    if (grid > 0) {
        fast_dequant_q4_K_repacked_f32_volta<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const tile_q4k_r32 *>(vx), y, M_tiles, K, nb_row);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Kernel 1: Repacked Q4_K dp4a GEMV (N == 1) with double-buffered SMEM-Q8 + split-K
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
static __device__ __forceinline__ float ld_cg_f32(const float * p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
static __device__ __forceinline__ float4 ld_cg_f4(const float4 * p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

template <int NTHR, int BM>
__device__ __forceinline__ void volta_fused_sk_reduce_tile(
    float * __restrict__ ws,
    float * __restrict__ C_out,
    uint32_t * __restrict__ sem,
    int tile_id,
    int actual_sk,
    int M, int N,
    int m_block, int n_block, int n_valid, int tid)
{
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        const uint32_t old = atomicAdd(&sem[tile_id], 1u);
        const int last = (old == (uint32_t)(actual_sk - 1)) ? 1 : 0;
        if (last) {
            sem[tile_id] = 0u;
        }
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    const int m_count = min(BM, M - m_block);
    const int64_t tot = (int64_t)M * N;
    if ((M & 3) == 0 && (m_block & 3) == 0 && (m_count & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(ws) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(C_out) & 15) == 0) {
        const int m4_cnt = m_count >> 2;
        const int64_t tot4 = tot >> 2;
        const int64_t M4 = M >> 2;
        const int64_t m4_base = m_block >> 2;
        const int total_items = m4_cnt * n_valid;
        const float4 * ws4 = reinterpret_cast<const float4 *>(ws);
        float4 * c4 = reinterpret_cast<float4 *>(C_out);
        for (int idx = tid; idx < total_items; idx += NTHR) {
            const int n_loc = idx / m4_cnt;
            const int m4    = idx - n_loc * m4_cnt;
            const int64_t off4 = (int64_t)(n_block + n_loc) * M4 + m4_base + m4;
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < actual_sk; ++k) {
                float4 v = ld_cg_f4(&ws4[(int64_t)k * tot4 + off4]);
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            c4[off4] = s;
        }
    } else {
        const int total_items = m_count * n_valid;
        for (int idx = tid; idx < total_items; idx += NTHR) {
            const int n_loc = idx / m_count;
            const int m_loc = idx - n_loc * m_count;
            const int64_t off = (int64_t)(n_block + n_loc) * M + m_block + m_loc;
            float s = 0.0f;
            for (int k = 0; k < actual_sk; ++k) {
                s += ld_cg_f32(&ws[(int64_t)k * tot + off]);
            }
            C_out[off] = s;
        }
    }
}
#endif

__global__ void volta_bf16_to_f16_inplace_v4_kernel(uint2 * __restrict__ data, int64_t n4) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        uint2 in = data[i];
        uint16_t b[4], h[4];
        std::memcpy(b, &in, 8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat16 bf;
            std::memcpy(&bf, &b[k], 2);
            __half hf = __float2half_rn(__bfloat162float(bf));
            std::memcpy(&h[k], &hf, 2);
        }
        uint2 out;
        std::memcpy(&out, h, 8);
        data[i] = out;
    }
}

__global__ void volta_bf16_to_f16_inplace_scalar_kernel(uint16_t * __restrict__ data, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        __nv_bfloat16 bf;
        std::memcpy(&bf, &data[i], 2);
        __half hf = __float2half_rn(__bfloat162float(bf));
        uint16_t u;
        std::memcpy(&u, &hf, 2);
        data[i] = u;
    }
}

template <typename BType, int WARPS_M, int USE_SPLIT_K>
__global__ void __launch_bounds__(WARPS_M * 32, 8)
volta_q4k_repacked_dp4a_gemv_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const BType * __restrict__ B,
    float * __restrict__ C,
    int M, int K, int nb_row, int n_sb_per_split,
    float * __restrict__ C_out = nullptr,
    uint32_t * __restrict__ sem = nullptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int m_block = blockIdx.x * WARPS_M * 32;
    const int m_tile = blockIdx.x * WARPS_M + warp_id;
    const int split_id = (USE_SPLIT_K != 0) ? blockIdx.y : 0;
    const int sb_start = (USE_SPLIT_K != 0) ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = (USE_SPLIT_K != 0) ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    __shared__ int32_t sBq[2][8][8];
    __shared__ float   sBd[2][8];
    __shared__ float   sBsum[2][8];

    const bool valid_m = (m_tile < (M / 32));
    const tile_q4k_r32 * tbase = A + (int64_t)m_tile * nb_row;

    auto quantize_B_sb = [&](int stage, int sb) {
        const int kb = sb * QK_K;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = warp_id + p * 4;
            const int off = kb + j * 32 + lane;
            float v;
            if constexpr (std::is_same_v<BType, half>) {
                v = __half2float(__ldg(B + off));
            } else {
                v = __ldg(B + off);
            }
            float amax = fabsf(v);
            float sum  = v;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                sum += __shfl_xor_sync(0xffffffffu, sum, mask);
            }
            const float d_b   = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qv = __float2int_rn(v * inv_d);
            const uint32_t b0 = (uint32_t)(qv & 0xFF);
            const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
            if ((lane & 3) == 0) {
                sBq[stage][j][lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            if (lane == 0) {
                sBd[stage][j]   = d_b;
                sBsum[stage][j] = sum;
            }
        }
    };

    float acc = 0.0f;
    int stage = 0;
    quantize_B_sb(0, sb_start);
    __syncthreads();

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const bool has_next = (sb + 1 < sb_end);
        if (has_next) {
            quantize_B_sb(stage ^ 1, sb + 1);
        }
        if (valid_m) {
            const tile_q4k_r32 * t = tbase + sb;
            const uint4 hdr = __ldg(&t->hdr[lane]);
            const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
            const float dall = __half2float(__low2half(dm));
            const float dmin = __half2float(__high2half(dm));

            auto do_il = [&](auto IL_tag) {
                constexpr int il = decltype(IL_tag)::value;
                uint8_t sl, ml, sh, mh;
                volta_q4k_get_scale_min_reg<il>(hdr, sl, ml, sh, mh);
                const uint4 q0 = __ldg(&t->q[il][0][lane]);
                const uint4 q1 = __ldg(&t->q[il][1][lane]);
                const int32_t * bl = sBq[stage][2 * il + 0];
                const int32_t * bh = sBq[stage][2 * il + 1];

                int isum_lo = 0;
                isum_lo = __dp4a((int)(q0.x & 0x0F0F0F0Fu), bl[0], isum_lo);
                isum_lo = __dp4a((int)(q0.y & 0x0F0F0F0Fu), bl[1], isum_lo);
                isum_lo = __dp4a((int)(q0.z & 0x0F0F0F0Fu), bl[2], isum_lo);
                isum_lo = __dp4a((int)(q0.w & 0x0F0F0F0Fu), bl[3], isum_lo);
                isum_lo = __dp4a((int)(q1.x & 0x0F0F0F0Fu), bl[4], isum_lo);
                isum_lo = __dp4a((int)(q1.y & 0x0F0F0F0Fu), bl[5], isum_lo);
                isum_lo = __dp4a((int)(q1.z & 0x0F0F0F0Fu), bl[6], isum_lo);
                isum_lo = __dp4a((int)(q1.w & 0x0F0F0F0Fu), bl[7], isum_lo);

                int isum_hi = 0;
                isum_hi = __dp4a((int)((q0.x >> 4) & 0x0F0F0F0Fu), bh[0], isum_hi);
                isum_hi = __dp4a((int)((q0.y >> 4) & 0x0F0F0F0Fu), bh[1], isum_hi);
                isum_hi = __dp4a((int)((q0.z >> 4) & 0x0F0F0F0Fu), bh[2], isum_hi);
                isum_hi = __dp4a((int)((q0.w >> 4) & 0x0F0F0F0Fu), bh[3], isum_hi);
                isum_hi = __dp4a((int)((q1.x >> 4) & 0x0F0F0F0Fu), bh[4], isum_hi);
                isum_hi = __dp4a((int)((q1.y >> 4) & 0x0F0F0F0Fu), bh[5], isum_hi);
                isum_hi = __dp4a((int)((q1.z >> 4) & 0x0F0F0F0Fu), bh[6], isum_hi);
                isum_hi = __dp4a((int)((q1.w >> 4) & 0x0F0F0F0Fu), bh[7], isum_hi);

                acc += (dall * (float)sl) * (sBd[stage][2 * il + 0] * (float)isum_lo) - (dmin * (float)ml) * sBsum[stage][2 * il + 0];
                acc += (dall * (float)sh) * (sBd[stage][2 * il + 1] * (float)isum_hi) - (dmin * (float)mh) * sBsum[stage][2 * il + 1];
            };
            do_il(std::integral_constant<int, 0>{});
            do_il(std::integral_constant<int, 1>{});
            do_il(std::integral_constant<int, 2>{});
            do_il(std::integral_constant<int, 3>{});
        }
        if (has_next) {
            __syncthreads();
            stage ^= 1;
        }
    }

    if (valid_m) {
        const int row = m_tile * 32 + volta_q4k_r_in_warp(lane);
        if constexpr (USE_SPLIT_K == 2) {
            atomicAdd(&C[row], acc);
        } else {
            float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * M) : C;
            out_base[row] = acc;
        }
    }
    if constexpr (USE_SPLIT_K == 3) {
        volta_fused_sk_reduce_tile<WARPS_M * 32, WARPS_M * 32>(
            C, C_out, sem, blockIdx.x, gridDim.y, M, 1, m_block, 0, 1, tid);
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, K, nb_row, n_sb_per_split, C_out, sem);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Repacked Q4_K x (F32->F16 or F16) HMMA.884 (0 weight SMEM, double-buffered Bs)
// ---------------------------------------------------------------------------
template <typename BType, int WARPS_M, int WARPS_N, int WTILES_N, int USE_SPLIT_K, int MIN_BLK, int PREFETCH_Q = 0, bool PIPE_B = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLK)
volta_q4k_repacked_hmma_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const BType * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split,
    float * __restrict__ C_out = nullptr,
    uint32_t * __restrict__ sem = nullptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int NWARPS = WARPS_M * WARPS_N;
    constexpr int BN_W = WTILES_N * 8;
    constexpr int BN = WARPS_N * BN_W;
    constexpr int BS_STRIDE = 32 + 4;
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int wm = warp_id % WARPS_M;
    const int wn = warp_id / WARPS_M;
    const int m_block = blockIdx.x * WARPS_M * 32;
    const int m_tile = blockIdx.x * WARPS_M + wm;
    const int n_block = blockIdx.y * BN;
    const int split_id = (USE_SPLIT_K != 0) ? blockIdx.z : 0;
    const int sb_start = (USE_SPLIT_K != 0) ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = (USE_SPLIT_K != 0) ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    __shared__ half2 Bs[2][BN][BS_STRIDE];
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const bool valid_m = (m_tile < (M / 32));
    const tile_q4k_r32 * tbase = A + (int64_t)m_tile * nb_row;

    float acc[WTILES_N][8];
    #pragma unroll
    for (int j = 0; j < WTILES_N; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l)
            acc[j][l] = 0.0f;

    const int n_valid = max(0, min(BN, N - n_block));
    if (n_valid < BN) {
        const int total_zero = (BN - n_valid) * 16;
        for (int idx = tid; idx < total_zero; idx += NWARPS * 32) {
            const int n_loc = n_valid + (idx >> 4);
            const int k_f4  = idx & 15;
            Bs[0][n_loc][k_f4 * 2 + 0] = __float2half2_rn(0.0f);
            Bs[0][n_loc][k_f4 * 2 + 1] = __float2half2_rn(0.0f);
            Bs[1][n_loc][k_f4 * 2 + 0] = __float2half2_rn(0.0f);
            Bs[1][n_loc][k_f4 * 2 + 1] = __float2half2_rn(0.0f);
        }
    }
    const int valid_q4 = n_valid * 16;
    const int valid_u4 = n_valid * 8;
    auto load_B_chunk = [&](int stage, int sb, int il) {
        const int k_base = sb * QK_K + il * 64;
        if constexpr (std::is_same_v<BType, half>) {
            for (int idx = tid; idx < valid_u4; idx += NWARPS * 32) {
                const int n_loc = idx >> 3;
                const int k_u4  = idx & 7;
                const int n = n_block + n_loc;
                *reinterpret_cast<uint4 *>(&Bs[stage][n_loc][k_u4 * 4]) =
                    __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)n * K + k_base + k_u4 * 8));
            }
        } else {
            for (int idx = tid; idx < valid_q4; idx += NWARPS * 32) {
                const int n_loc = idx >> 4;
                const int k_f4  = idx & 15;
                const int n = n_block + n_loc;
                const float4 v = __ldg(reinterpret_cast<const float4 *>(B + (int64_t)n * K + k_base + k_f4 * 4));
                Bs[stage][n_loc][k_f4 * 2 + 0] = __floats2half2_rn(v.x, v.y);
                Bs[stage][n_loc][k_f4 * 2 + 1] = __floats2half2_rn(v.z, v.w);
            }
        }
    };

    auto mma_pair_pipe = [&](int stage, uint32_t w0, uint32_t w1, int b_col, int shift, half2 d_v, half2 nm_v) {
        half2 a[4];
        volta_q4k_unpack_u64_a4(w0, w1, shift, d_v, nm_v, a);
        const int nb_base = wn * BN_W + b_row_lane;
        if constexpr (PIPE_B && WTILES_N >= 2) {
            half2 b_cur[4], b_nxt[4];
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][nb_base][b_col]);
            #pragma unroll
            for (int j = 0; j < WTILES_N; ++j) {
                if (j + 1 < WTILES_N) {
                    *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][nb_base + (j + 1) * 8][b_col]);
                }
                volta_mma_m8n8k4_k8(acc[j], a, b_cur);
                if (j + 1 < WTILES_N) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t];
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < WTILES_N; ++j) {
                half2 b[4];
                *reinterpret_cast<uint4 *>(b) = *reinterpret_cast<const uint4 *>(&Bs[stage][nb_base + j * 8][b_col]);
                volta_mma_m8n8k4_k8(acc[j], a, b);
            }
        }
    };

    load_B_chunk(0, sb_start, 0);
    uint4 hdr_cur = make_uint4(0, 0, 0, 0);
    uint4 q0_cur = make_uint4(0, 0, 0, 0), q1_cur = make_uint4(0, 0, 0, 0);
    if (valid_m) {
        hdr_cur = __ldg(&tbase[sb_start].hdr[lane]);
        if constexpr (PREFETCH_Q) {
            q0_cur = __ldg(&tbase[sb_start].q[0][0][lane]);
            q1_cur = __ldg(&tbase[sb_start].q[0][1][lane]);
        }
    }
    __syncthreads();

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < sb_end);
        uint4 hdr_next = hdr_cur;

        auto do_il = [&](auto IL_tag) {
            constexpr int il = decltype(IL_tag)::value;
            const int stage = il & 1;
            const int next_stage = stage ^ 1;
            const bool has_next = (il < 3) || has_next_sb;
            const int next_sb = (il < 3) ? sb : (sb + 1);
            const int next_il = (il + 1) & 3;

            uint4 q0_use, q1_use;
            uint4 q0_next = make_uint4(0, 0, 0, 0), q1_next = make_uint4(0, 0, 0, 0);
            if constexpr (PREFETCH_Q) {
                q0_use = q0_cur;
                q1_use = q1_cur;
            } else if (valid_m) {
                q0_use = __ldg(&tbase[sb].q[il][0][lane]);
                q1_use = __ldg(&tbase[sb].q[il][1][lane]);
            } else {
                q0_use = make_uint4(0, 0, 0, 0);
                q1_use = make_uint4(0, 0, 0, 0);
            }

            if (has_next) {
                load_B_chunk(next_stage, next_sb, next_il);
                if (valid_m) {
                    if (il == 3) hdr_next = __ldg(&tbase[next_sb].hdr[lane]);
                    if constexpr (PREFETCH_Q) {
                        q0_next = __ldg(&tbase[next_sb].q[next_il][0][lane]);
                        q1_next = __ldg(&tbase[next_sb].q[next_il][1][lane]);
                    }
                }
            }

            uint8_t sl, ml, sh, mh;
            volta_q4k_get_scale_min_reg<il>(hdr_cur, sl, ml, sh, mh);
            const half2 dl = __float2half2_rn(dall * sl), nml = __float2half2_rn(-dmin * ml);
            const half2 dh = __float2half2_rn(dall * sh), nmh = __float2half2_rn(-dmin * mh);

            mma_pair_pipe(stage, q0_use.x, q0_use.y,  0, 0, dl, nml);
            mma_pair_pipe(stage, q0_use.z, q0_use.w,  4, 0, dl, nml);
            mma_pair_pipe(stage, q1_use.x, q1_use.y,  8, 0, dl, nml);
            mma_pair_pipe(stage, q1_use.z, q1_use.w, 12, 0, dl, nml);
            mma_pair_pipe(stage, q0_use.x, q0_use.y, 16, 4, dh, nmh);
            mma_pair_pipe(stage, q0_use.z, q0_use.w, 20, 4, dh, nmh);
            mma_pair_pipe(stage, q1_use.x, q1_use.y, 24, 4, dh, nmh);
            mma_pair_pipe(stage, q1_use.z, q1_use.w, 28, 4, dh, nmh);

            if (has_next) {
                __syncthreads();
                if constexpr (PREFETCH_Q) {
                    q0_cur = q0_next;
                    q1_cur = q1_next;
                }
            }
        };
        do_il(std::integral_constant<int, 0>{});
        do_il(std::integral_constant<int, 1>{});
        do_il(std::integral_constant<int, 2>{});
        do_il(std::integral_constant<int, 3>{});
        if (has_next_sb) hdr_cur = hdr_next;
    }

    if (valid_m) {
        const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
        const int j_base = (lane & 2);
        if constexpr (USE_SPLIT_K == 2) {
            #pragma unroll
            for (int j = 0; j < WTILES_N; ++j) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int m = m_tile * 32 + i_base + (l & 2);
                    const int n = n_block + wn * BN_W + j * 8 + j_base + (l & 5);
                    if (m < M && n < N) {
                        atomicAdd(&C[(int64_t)n * M + m], acc[j][l]);
                    }
                }
            }
        } else {
            float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * N * M) : C;
            #pragma unroll
            for (int j = 0; j < WTILES_N; ++j) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int m = m_tile * 32 + i_base + (l & 2);
                    const int n = n_block + wn * BN_W + j * 8 + j_base + (l & 5);
                    if (m < M && n < N) {
                        out_base[(int64_t)n * M + m] = acc[j][l];
                    }
                }
            }
        }
    }
    if constexpr (USE_SPLIT_K == 3) {
        volta_fused_sk_reduce_tile<NWARPS * 32, WARPS_M * 32>(
            C, C_out, sem, blockIdx.y * gridDim.x + blockIdx.x, gridDim.z,
            M, N, m_block, n_block, n_valid, tid);
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split, C_out, sem);
#endif
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Kernel 2b (Iter 41): Zero-spill BK=128 + pipeA for N=2..32 (GEMM, SwiGLU, and 3/4-way Multi-MM)
//   Recomputes blockIdx.z after the K-loop so USE_SPLIT_K=1 compiles with 0 bytes stack/spills
//   for ALL WT=1..4! Drops spilling USE_SPLIT_K=3 (semaphore) in favor of 3.5us float4 reduce_sk.
// ---------------------------------------------------------------------------
template <int WT, int MB, int USE_SPLIT_K>
__global__ void __launch_bounds__(128, MB)
volta_q4k_repacked_hmma_bk128_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const half * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int BN = WT * 8;
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int m_tile = blockIdx.x * 4 + warp_id;
    int sb_cur = (USE_SPLIT_K != 0) ? ((int)blockIdx.z * n_sb_per_split) : 0;
    const int sb_end = (USE_SPLIT_K != 0) ? min(nb_row, sb_cur + n_sb_per_split) : nb_row;
    if (sb_cur >= sb_end) return;

    __shared__ half2 Bs[2][BN][68];
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const bool valid_m = (m_tile < (M >> 5));
    const tile_q4k_r32 * tbase = A + (int64_t)m_tile * nb_row;

    float acc[WT][8];
    #pragma unroll
    for (int j = 0; j < WT; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[j][l] = 0.0f;

    const int n_valid = max(0, min(BN, N));
    if (n_valid < BN) {
        for (int idx = tid; idx < (BN - n_valid) * 16; idx += 128) {
            const int n_loc = n_valid + (idx >> 4);
            const int k_u4  = idx & 15;
            *reinterpret_cast<uint4 *>(&Bs[0][n_loc][k_u4 * 4]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&Bs[1][n_loc][k_u4 * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
    const int valid_u4 = n_valid * 8;
    auto load_B64 = [&](int stage, int sb, int il, int col_off) {
        const int k_base = sb * QK_K + il * 64;
        for (int idx = tid; idx < valid_u4; idx += 128) {
            const int n_loc = idx >> 3;
            const int k_u4  = idx & 7;
            *reinterpret_cast<uint4 *>(&Bs[stage][n_loc][col_off + k_u4 * 4]) =
                __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)n_loc * K + k_base + k_u4 * 8));
        }
    };
    auto mma_and_unpack_next = [&](int stage, int b_col, const half2 (&a_cur)[4],
                                   uint32_t nv0, uint32_t nv1, half2 ndv, half2 nnmv, half2 (&a_nxt)[4]) {
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][b_row_lane][b_col]);
        if constexpr (WT == 1) {
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else if constexpr (WT == 2) {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else if constexpr (WT == 3) {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][16 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[2], a_cur, b_cur);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][16 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][24 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[2], a_cur, b_cur);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[3], a_cur, b_nxt);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        }
    };
    auto mma_only = [&](int stage, int b_col, const half2 (&a_cur)[4]) {
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][b_row_lane][b_col]);
        #pragma unroll
        for (int j = 0; j < WT; ++j) {
            if (j + 1 < WT) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][(j + 1) * 8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[j], a_cur, b_cur);
            if (j + 1 < WT) { for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t]; }
        }
    };
    auto run_il_64 = [&](int stage, int col_off, const uint4 & q0, const uint4 & q1, half2 dl, half2 nml, half2 dh, half2 nmh) {
        const uint32_t l0 = q0.x & 0x0F0F0F0Fu, l1 = q0.y & 0x0F0F0F0Fu, l2 = q0.z & 0x0F0F0F0Fu, l3 = q0.w & 0x0F0F0F0Fu;
        const uint32_t l4 = q1.x & 0x0F0F0F0Fu, l5 = q1.y & 0x0F0F0F0Fu, l6 = q1.z & 0x0F0F0F0Fu, l7 = q1.w & 0x0F0F0F0Fu;
        const uint32_t h0 = q0.x & 0xF0F0F0F0u, h1 = q0.y & 0xF0F0F0F0u, h2 = q0.z & 0xF0F0F0F0u, h3 = q0.w & 0xF0F0F0F0u;
        const uint32_t h4 = q1.x & 0xF0F0F0F0u, h5 = q1.y & 0xF0F0F0F0u, h6 = q1.z & 0xF0F0F0F0u, h7 = q1.w & 0xF0F0F0F0u;
        half2 a0[4], a1[4];
        a0[0] = volta_q4k_dq_pair_prmt(l0, 0x4140, dl, nml);
        a0[1] = volta_q4k_dq_pair_prmt(l0, 0x4342, dl, nml);
        a0[2] = volta_q4k_dq_pair_prmt(l1, 0x4140, dl, nml);
        a0[3] = volta_q4k_dq_pair_prmt(l1, 0x4342, dl, nml);
        mma_and_unpack_next(stage, col_off +  0, a0, l2, l3, dl, nml, a1);
        mma_and_unpack_next(stage, col_off +  4, a1, l4, l5, dl, nml, a0);
        mma_and_unpack_next(stage, col_off +  8, a0, l6, l7, dl, nml, a1);
        mma_and_unpack_next(stage, col_off + 12, a1, h0, h1, dh, nmh, a0);
        mma_and_unpack_next(stage, col_off + 16, a0, h2, h3, dh, nmh, a1);
        mma_and_unpack_next(stage, col_off + 20, a1, h4, h5, dh, nmh, a0);
        mma_and_unpack_next(stage, col_off + 24, a0, h6, h7, dh, nmh, a1);
        mma_only           (stage, col_off + 28, a1);
    };

    load_B64(0, sb_cur, 0,  0);
    load_B64(0, sb_cur, 1, 32);
    uint4 hdr_cur = valid_m ? __ldg(&tbase[sb_cur].hdr[lane]) : make_uint4(0, 0, 0, 0);
    uint4 q0_cur  = valid_m ? __ldg(&tbase[sb_cur].q[0][0][lane]) : make_uint4(0, 0, 0, 0);
    uint4 q1_cur  = valid_m ? __ldg(&tbase[sb_cur].q[0][1][lane]) : make_uint4(0, 0, 0, 0);
    __syncthreads();
    int stage = 0;

    for (int sb = sb_cur; sb < sb_end; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < sb_end);
        uint4 hdr_next = hdr_cur;
        {
            const int ns = stage ^ 1;
            load_B64(ns, sb, 2, 0); load_B64(ns, sb, 3, 32);
            if (valid_m) {
                const uint4 q0_1 = __ldg(&tbase[sb].q[1][0][lane]), q1_1 = __ldg(&tbase[sb].q[1][1][lane]);
                uint8_t sl, ml, sh, mh;
                volta_q4k_get_scale_min_reg<0>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage,  0, q0_cur, q1_cur, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
                q0_cur = __ldg(&tbase[sb].q[2][0][lane]); q1_cur = __ldg(&tbase[sb].q[2][1][lane]);
                volta_q4k_get_scale_min_reg<1>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage, 32, q0_1, q1_1, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            }
            __syncthreads(); stage = ns;
        }
        {
            const int ns = stage ^ 1;
            if (has_next_sb) { load_B64(ns, sb + 1, 0, 0); load_B64(ns, sb + 1, 1, 32); }
            if (valid_m) {
                const uint4 q0_3 = __ldg(&tbase[sb].q[3][0][lane]), q1_3 = __ldg(&tbase[sb].q[3][1][lane]);
                uint8_t sl, ml, sh, mh;
                volta_q4k_get_scale_min_reg<2>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage,  0, q0_cur, q1_cur, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
                if (has_next_sb) {
                    hdr_next = __ldg(&tbase[sb + 1].hdr[lane]);
                    q0_cur   = __ldg(&tbase[sb + 1].q[0][0][lane]);
                    q1_cur   = __ldg(&tbase[sb + 1].q[0][1][lane]);
                }
                volta_q4k_get_scale_min_reg<3>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage, 32, q0_3, q1_3, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            }
            if (has_next_sb) { __syncthreads(); stage = ns; }
        }
        hdr_cur = hdr_next;
    }

    if (valid_m) {
        const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
        const int j_base = (lane & 2);
        if constexpr (USE_SPLIT_K == 2) {
            #pragma unroll
            for (int j = 0; j < WT; ++j)
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int m = m_tile * 32 + i_base + (l & 2);
                    const int n = j * 8 + j_base + (l & 5);
                    if (m < M && n < N) atomicAdd(&C[(int64_t)n * M + m], acc[j][l]);
                }
        } else {
            float * out_base = (USE_SPLIT_K != 0) ? (C + (int64_t)blockIdx.z * N * M) : C;
            #pragma unroll
            for (int j = 0; j < WT; ++j)
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int m = m_tile * 32 + i_base + (l & 2);
                    const int n = j * 8 + j_base + (l & 5);
                    if (m < M && n < N) out_base[(int64_t)n * M + m] = acc[j][l];
                }
        }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split);
#endif
}

// 3/4-way fused multi-MM (e.g. Q+K+V+Gate or Q+K+V sharing one input B) into flat ws[sk, N, M_tot]
// All M0,M1,M2,M3 must be multiples of 128 (M3 may be 0 for 3-way fusion). Zero spills!
template <int WT, int MB>
__global__ void __launch_bounds__(128, MB)
volta_q4k_repacked_hmma_bk128_multi4_kernel(
    const tile_q4k_r32 * __restrict__ A0,
    const tile_q4k_r32 * __restrict__ A1,
    const tile_q4k_r32 * __restrict__ A2,
    const tile_q4k_r32 * __restrict__ A3,
    const half * __restrict__ B,
    float * __restrict__ ws,
    int M0, int M1, int M2, int M3,
    int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int BN = WT * 8;
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int bx = blockIdx.x;
    const int b0 = M0 >> 7, b1 = b0 + (M1 >> 7), b2 = b1 + (M2 >> 7);
    const tile_q4k_r32 * A_sel;
    int m_tile_loc;
    if (bx < b0)      { A_sel = A0; m_tile_loc = bx * 4 + warp_id; }
    else if (bx < b1) { A_sel = A1; m_tile_loc = (bx - b0) * 4 + warp_id; }
    else if (bx < b2) { A_sel = A2; m_tile_loc = (bx - b1) * 4 + warp_id; }
    else              { A_sel = A3; m_tile_loc = (bx - b2) * 4 + warp_id; }

    const int sb_cur = (int)blockIdx.z * n_sb_per_split;
    const int sb_end = min(nb_row, sb_cur + n_sb_per_split);
    if (sb_cur >= sb_end) return;

    __shared__ half2 Bs[2][BN][68];
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const tile_q4k_r32 * tbase = A_sel + (int64_t)m_tile_loc * nb_row;

    float acc[WT][8];
    #pragma unroll
    for (int j = 0; j < WT; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[j][l] = 0.0f;

    const int n_valid = max(0, min(BN, N));
    if (n_valid < BN) {
        for (int idx = tid; idx < (BN - n_valid) * 16; idx += 128) {
            const int n_loc = n_valid + (idx >> 4), k_u4 = idx & 15;
            *reinterpret_cast<uint4 *>(&Bs[0][n_loc][k_u4 * 4]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&Bs[1][n_loc][k_u4 * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
    const int valid_u4 = n_valid * 8;
    auto load_B64 = [&](int stage, int sb, int il, int col_off) {
        const int k_base = sb * QK_K + il * 64;
        for (int idx = tid; idx < valid_u4; idx += 128) {
            const int n_loc = idx >> 3, k_u4 = idx & 7;
            *reinterpret_cast<uint4 *>(&Bs[stage][n_loc][col_off + k_u4 * 4]) =
                __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)n_loc * K + k_base + k_u4 * 8));
        }
    };
    auto mma_and_unpack_next = [&](int stage, int b_col, const half2 (&a_cur)[4],
                                   uint32_t nv0, uint32_t nv1, half2 ndv, half2 nnmv, half2 (&a_nxt)[4]) {
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][b_row_lane][b_col]);
        if constexpr (WT == 1) {
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else if constexpr (WT == 2) {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else if constexpr (WT == 3) {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][16 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[2], a_cur, b_cur);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][16 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][24 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[2], a_cur, b_cur);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[3], a_cur, b_nxt);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        }
    };
    auto mma_only = [&](int stage, int b_col, const half2 (&a_cur)[4]) {
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][b_row_lane][b_col]);
        #pragma unroll
        for (int j = 0; j < WT; ++j) {
            if (j + 1 < WT) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][(j + 1) * 8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[j], a_cur, b_cur);
            if (j + 1 < WT) { for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t]; }
        }
    };
    auto run_il_64 = [&](int stage, int col_off, const uint4 & q0, const uint4 & q1, half2 dl, half2 nml, half2 dh, half2 nmh) {
        const uint32_t l0 = q0.x & 0x0F0F0F0Fu, l1 = q0.y & 0x0F0F0F0Fu, l2 = q0.z & 0x0F0F0F0Fu, l3 = q0.w & 0x0F0F0F0Fu;
        const uint32_t l4 = q1.x & 0x0F0F0F0Fu, l5 = q1.y & 0x0F0F0F0Fu, l6 = q1.z & 0x0F0F0F0Fu, l7 = q1.w & 0x0F0F0F0Fu;
        const uint32_t h0 = q0.x & 0xF0F0F0F0u, h1 = q0.y & 0xF0F0F0F0u, h2 = q0.z & 0xF0F0F0F0u, h3 = q0.w & 0xF0F0F0F0u;
        const uint32_t h4 = q1.x & 0xF0F0F0F0u, h5 = q1.y & 0xF0F0F0F0u, h6 = q1.z & 0xF0F0F0F0u, h7 = q1.w & 0xF0F0F0F0u;
        half2 a0[4], a1[4];
        a0[0] = volta_q4k_dq_pair_prmt(l0, 0x4140, dl, nml);
        a0[1] = volta_q4k_dq_pair_prmt(l0, 0x4342, dl, nml);
        a0[2] = volta_q4k_dq_pair_prmt(l1, 0x4140, dl, nml);
        a0[3] = volta_q4k_dq_pair_prmt(l1, 0x4342, dl, nml);
        mma_and_unpack_next(stage, col_off +  0, a0, l2, l3, dl, nml, a1);
        mma_and_unpack_next(stage, col_off +  4, a1, l4, l5, dl, nml, a0);
        mma_and_unpack_next(stage, col_off +  8, a0, l6, l7, dl, nml, a1);
        mma_and_unpack_next(stage, col_off + 12, a1, h0, h1, dh, nmh, a0);
        mma_and_unpack_next(stage, col_off + 16, a0, h2, h3, dh, nmh, a1);
        mma_and_unpack_next(stage, col_off + 20, a1, h4, h5, dh, nmh, a0);
        mma_and_unpack_next(stage, col_off + 24, a0, h6, h7, dh, nmh, a1);
        mma_only           (stage, col_off + 28, a1);
    };

    load_B64(0, sb_cur, 0,  0);
    load_B64(0, sb_cur, 1, 32);
    uint4 hdr_cur = __ldg(&tbase[sb_cur].hdr[lane]);
    uint4 q0_cur  = __ldg(&tbase[sb_cur].q[0][0][lane]);
    uint4 q1_cur  = __ldg(&tbase[sb_cur].q[0][1][lane]);
    __syncthreads();
    int stage = 0;

    for (int sb = sb_cur; sb < sb_end; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < sb_end);
        uint4 hdr_next = hdr_cur;
        {
            const int ns = stage ^ 1;
            load_B64(ns, sb, 2, 0); load_B64(ns, sb, 3, 32);
            const uint4 q0_1 = __ldg(&tbase[sb].q[1][0][lane]), q1_1 = __ldg(&tbase[sb].q[1][1][lane]);
            uint8_t sl, ml, sh, mh;
            volta_q4k_get_scale_min_reg<0>(hdr_cur, sl, ml, sh, mh);
            run_il_64(stage,  0, q0_cur, q1_cur, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            q0_cur = __ldg(&tbase[sb].q[2][0][lane]); q1_cur = __ldg(&tbase[sb].q[2][1][lane]);
            volta_q4k_get_scale_min_reg<1>(hdr_cur, sl, ml, sh, mh);
            run_il_64(stage, 32, q0_1, q1_1, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            __syncthreads(); stage = ns;
        }
        {
            const int ns = stage ^ 1;
            if (has_next_sb) { load_B64(ns, sb + 1, 0, 0); load_B64(ns, sb + 1, 1, 32); }
            const uint4 q0_3 = __ldg(&tbase[sb].q[3][0][lane]), q1_3 = __ldg(&tbase[sb].q[3][1][lane]);
            uint8_t sl, ml, sh, mh;
            volta_q4k_get_scale_min_reg<2>(hdr_cur, sl, ml, sh, mh);
            run_il_64(stage,  0, q0_cur, q1_cur, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            if (has_next_sb) {
                hdr_next = __ldg(&tbase[sb + 1].hdr[lane]);
                q0_cur   = __ldg(&tbase[sb + 1].q[0][0][lane]);
                q1_cur   = __ldg(&tbase[sb + 1].q[0][1][lane]);
            }
            volta_q4k_get_scale_min_reg<3>(hdr_cur, sl, ml, sh, mh);
            run_il_64(stage, 32, q0_3, q1_3, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            if (has_next_sb) { __syncthreads(); stage = ns; }
        }
        hdr_cur = hdr_next;
    }

    const int M_tot = M0 + M1 + M2 + M3;
    const int m_tile_glob = blockIdx.x * 4 + warp_id;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base = (lane & 2);
    float * out_base = ws + (int64_t)blockIdx.z * N * M_tot;
    #pragma unroll
    for (int j = 0; j < WT; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = m_tile_glob * 32 + i_base + (l & 2);
            const int n = j * 8 + j_base + (l & 5);
            if (n < N) out_base[(int64_t)n * M_tot + m] = acc[j][l];
        }
#else
    GGML_UNUSED_VARS(A0, A1, A2, A3, B, ws, M0, M1, M2, M3, N, K, nb_row, n_sb_per_split);
#endif
}

__global__ void volta_q4k_reduce_sk_multi4_f4_kernel(
    const float * __restrict__ ws,
    float * __restrict__ C0,
    float * __restrict__ C1,
    float * __restrict__ C2,
    float * __restrict__ C3,
    int M0, int M1, int M2, int M3, int N, int sk)
{
    const int M_tot4 = (M0 + M1 + M2 + M3) >> 2;
    const int64_t tot4 = (int64_t)N * M_tot4;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot4) return;
    const float4 * ws4 = reinterpret_cast<const float4 *>(ws);
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < sk; ++k) {
        const float4 v = ws4[(int64_t)k * tot4 + idx];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int n  = (int)(idx / M_tot4);
    const int m4 = (int)(idx - (int64_t)n * M_tot4);
    const int m0_4 = M0 >> 2;
    const int m1_4 = m0_4 + (M1 >> 2);
    const int m2_4 = m1_4 + (M2 >> 2);
    if (m4 < m0_4)      reinterpret_cast<float4 *>(C0)[(int64_t)n * (M0 >> 2) + m4] = s;
    else if (m4 < m1_4) reinterpret_cast<float4 *>(C1)[(int64_t)n * (M1 >> 2) + (m4 - m0_4)] = s;
    else if (m4 < m2_4) reinterpret_cast<float4 *>(C2)[(int64_t)n * (M2 >> 2) + (m4 - m1_4)] = s;
    else                reinterpret_cast<float4 *>(C3)[(int64_t)n * (M3 >> 2) + (m4 - m2_4)] = s;
}

template <int WT, int MB>
__global__ void __launch_bounds__(128, MB)
volta_q4k_repacked_hmma_swiglu_bk128_kernel(
    const tile_q4k_r32 * __restrict__ A_gate,
    const tile_q4k_r32 * __restrict__ A_up,
    const half * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int BN = WT * 8;
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int wm = warp_id & 1, is_up = (warp_id >> 1) & 1;
    const int m_tile = blockIdx.x * 2 + wm;
    const bool valid_m = (m_tile < (M >> 5));
    const tile_q4k_r32 * tbase = (is_up ? A_up : A_gate) + (int64_t)m_tile * nb_row;
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    __shared__ half2 Bs[2][BN][68];
    float acc[WT][8];
    #pragma unroll
    for (int j = 0; j < WT; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[j][l] = 0.0f;

    const int n_valid = max(0, min(BN, N));
    if (n_valid < BN) {
        for (int idx = tid; idx < (BN - n_valid) * 16; idx += 128) {
            const int n_loc = n_valid + (idx >> 4), k_u4 = idx & 15;
            *reinterpret_cast<uint4 *>(&Bs[0][n_loc][k_u4 * 4]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&Bs[1][n_loc][k_u4 * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
    const int valid_u4 = n_valid * 8;
    auto load_B64 = [&](int stage, int sb, int il, int col_off) {
        const int k_base = sb * QK_K + il * 64;
        for (int idx = tid; idx < valid_u4; idx += 128) {
            const int n_loc = idx >> 3, k_u4 = idx & 7;
            *reinterpret_cast<uint4 *>(&Bs[stage][n_loc][col_off + k_u4 * 4]) =
                __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)n_loc * K + k_base + k_u4 * 8));
        }
    };
    auto mma_and_unpack_next = [&](int stage, int b_col, const half2 (&a_cur)[4],
                                   uint32_t nv0, uint32_t nv1, half2 ndv, half2 nnmv, half2 (&a_nxt)[4]) {
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][b_row_lane][b_col]);
        if constexpr (WT == 1) {
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else if constexpr (WT == 2) {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else if constexpr (WT == 3) {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][16 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[2], a_cur, b_cur);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        } else {
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[0], a_cur, b_cur);
            a_nxt[0] = volta_q4k_dq_pair_prmt(nv0, 0x4140, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][16 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[1], a_cur, b_nxt);
            a_nxt[1] = volta_q4k_dq_pair_prmt(nv0, 0x4342, ndv, nnmv);
            *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][24 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[2], a_cur, b_cur);
            a_nxt[2] = volta_q4k_dq_pair_prmt(nv1, 0x4140, ndv, nnmv);
            volta_mma_m8n8k4_k8(acc[3], a_cur, b_nxt);
            a_nxt[3] = volta_q4k_dq_pair_prmt(nv1, 0x4342, ndv, nnmv);
        }
    };
    auto mma_only = [&](int stage, int b_col, const half2 (&a_cur)[4]) {
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][b_row_lane][b_col]);
        #pragma unroll
        for (int j = 0; j < WT; ++j) {
            if (j + 1 < WT) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][(j + 1) * 8 + b_row_lane][b_col]);
            volta_mma_m8n8k4_k8(acc[j], a_cur, b_cur);
            if (j + 1 < WT) { for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t]; }
        }
    };
    auto run_il_64 = [&](int stage, int col_off, const uint4 & q0, const uint4 & q1, half2 dl, half2 nml, half2 dh, half2 nmh) {
        const uint32_t l0 = q0.x & 0x0F0F0F0Fu, l1 = q0.y & 0x0F0F0F0Fu, l2 = q0.z & 0x0F0F0F0Fu, l3 = q0.w & 0x0F0F0F0Fu;
        const uint32_t l4 = q1.x & 0x0F0F0F0Fu, l5 = q1.y & 0x0F0F0F0Fu, l6 = q1.z & 0x0F0F0F0Fu, l7 = q1.w & 0x0F0F0F0Fu;
        const uint32_t h0 = q0.x & 0xF0F0F0F0u, h1 = q0.y & 0xF0F0F0F0u, h2 = q0.z & 0xF0F0F0F0u, h3 = q0.w & 0xF0F0F0F0u;
        const uint32_t h4 = q1.x & 0xF0F0F0F0u, h5 = q1.y & 0xF0F0F0F0u, h6 = q1.z & 0xF0F0F0F0u, h7 = q1.w & 0xF0F0F0F0u;
        half2 a0[4], a1[4];
        a0[0] = volta_q4k_dq_pair_prmt(l0, 0x4140, dl, nml);
        a0[1] = volta_q4k_dq_pair_prmt(l0, 0x4342, dl, nml);
        a0[2] = volta_q4k_dq_pair_prmt(l1, 0x4140, dl, nml);
        a0[3] = volta_q4k_dq_pair_prmt(l1, 0x4342, dl, nml);
        mma_and_unpack_next(stage, col_off +  0, a0, l2, l3, dl, nml, a1);
        mma_and_unpack_next(stage, col_off +  4, a1, l4, l5, dl, nml, a0);
        mma_and_unpack_next(stage, col_off +  8, a0, l6, l7, dl, nml, a1);
        mma_and_unpack_next(stage, col_off + 12, a1, h0, h1, dh, nmh, a0);
        mma_and_unpack_next(stage, col_off + 16, a0, h2, h3, dh, nmh, a1);
        mma_and_unpack_next(stage, col_off + 20, a1, h4, h5, dh, nmh, a0);
        mma_and_unpack_next(stage, col_off + 24, a0, h6, h7, dh, nmh, a1);
        mma_only           (stage, col_off + 28, a1);
    };

    load_B64(0, 0, 0,  0);
    load_B64(0, 0, 1, 32);
    uint4 hdr_cur = valid_m ? __ldg(&tbase[0].hdr[lane]) : make_uint4(0, 0, 0, 0);
    uint4 q0_cur  = valid_m ? __ldg(&tbase[0].q[0][0][lane]) : make_uint4(0, 0, 0, 0);
    uint4 q1_cur  = valid_m ? __ldg(&tbase[0].q[0][1][lane]) : make_uint4(0, 0, 0, 0);
    __syncthreads();
    int stage = 0;

    for (int sb = 0; sb < nb_row; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < nb_row);
        uint4 hdr_next = hdr_cur;
        {
            const int ns = stage ^ 1;
            load_B64(ns, sb, 2, 0); load_B64(ns, sb, 3, 32);
            if (valid_m) {
                const uint4 q0_1 = __ldg(&tbase[sb].q[1][0][lane]), q1_1 = __ldg(&tbase[sb].q[1][1][lane]);
                uint8_t sl, ml, sh, mh;
                volta_q4k_get_scale_min_reg<0>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage,  0, q0_cur, q1_cur, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
                q0_cur = __ldg(&tbase[sb].q[2][0][lane]); q1_cur = __ldg(&tbase[sb].q[2][1][lane]);
                volta_q4k_get_scale_min_reg<1>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage, 32, q0_1, q1_1, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            }
            __syncthreads(); stage = ns;
        }
        {
            const int ns = stage ^ 1;
            if (has_next_sb) { load_B64(ns, sb + 1, 0, 0); load_B64(ns, sb + 1, 1, 32); }
            if (valid_m) {
                const uint4 q0_3 = __ldg(&tbase[sb].q[3][0][lane]), q1_3 = __ldg(&tbase[sb].q[3][1][lane]);
                uint8_t sl, ml, sh, mh;
                volta_q4k_get_scale_min_reg<2>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage,  0, q0_cur, q1_cur, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
                if (has_next_sb) {
                    hdr_next = __ldg(&tbase[sb + 1].hdr[lane]);
                    q0_cur   = __ldg(&tbase[sb + 1].q[0][0][lane]);
                    q1_cur   = __ldg(&tbase[sb + 1].q[0][1][lane]);
                }
                volta_q4k_get_scale_min_reg<3>(hdr_cur, sl, ml, sh, mh);
                run_il_64(stage, 32, q0_3, q1_3, __float2half2_rn(dall*sl), __float2half2_rn(-dmin*ml), __float2half2_rn(dall*sh*0.0625f), __float2half2_rn(-dmin*mh));
            }
            if (has_next_sb) { __syncthreads(); stage = ns; }
        }
        hdr_cur = hdr_next;
    }

    __syncthreads();
    float * smem_up = reinterpret_cast<float *>(Bs);
    if (is_up) {
        #pragma unroll
        for (int j = 0; j < WT; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l)
                smem_up[((wm * WT + j) * 32 + lane) * 8 + l] = acc[j][l];
    }
    __syncthreads();
    if (!is_up && valid_m) {
        const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
        const int j_base = (lane & 2);
        #pragma unroll
        for (int j = 0; j < WT; ++j) {
            const float * u = &smem_up[((wm * WT + j) * 32 + lane) * 8];
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = m_tile * 32 + i_base + (l & 2);
                const int n = j * 8 + j_base + (l & 5);
                if (m < M && n < N) {
                    const float g = acc[j][l];
                    C[(int64_t)n * M + m] = (g / (1.0f + __expf(-g))) * u[l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_gate, A_up, B, C, M, N, K, nb_row);
#endif
}

static void set_bk128_smem_carveout(int dev) {
    static std::atomic<uint32_t> done_mask{0};
    const uint32_t bit = 1u << (dev & 31);
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0) return;
    auto set_g = [](auto fn) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    };
    set_g(volta_q4k_repacked_hmma_bk128_kernel<1, 8, 0>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<1, 8, 1>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<1, 8, 2>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<2, 6, 0>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<2, 6, 1>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<2, 6, 2>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<3, 5, 0>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<3, 5, 1>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<3, 5, 2>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<4, 5, 0>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<4, 5, 1>);
    set_g(volta_q4k_repacked_hmma_bk128_kernel<4, 5, 2>);
    set_g(volta_q4k_repacked_hmma_bk128_multi4_kernel<1, 8>);
    set_g(volta_q4k_repacked_hmma_bk128_multi4_kernel<2, 6>);
    set_g(volta_q4k_repacked_hmma_bk128_multi4_kernel<3, 5>);
    set_g(volta_q4k_repacked_hmma_bk128_multi4_kernel<4, 4>);
    set_g(volta_q4k_repacked_hmma_swiglu_bk128_kernel<1, 8>);
    set_g(volta_q4k_repacked_hmma_swiglu_bk128_kernel<2, 6>);
    set_g(volta_q4k_repacked_hmma_swiglu_bk128_kernel<3, 5>);
    set_g(volta_q4k_repacked_hmma_swiglu_bk128_kernel<4, 4>);
    done_mask.fetch_or(bit, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// Kernel 3: Zero-conflict software-pipelined 128x128x32 + Split-K Prefill HMMA.884
//   As[2][4][4][32] (16,384 B, 0 bank conflicts) + Bs[2][128][20] (20,480 B) = 36,864 B
//   2 blocks/SM on Volta w/ cudaSharedmemCarveoutMaxShared (96 KB SMEM/SM)
// ---------------------------------------------------------------------------
template <typename BType, int MIN_BLK, int USE_SPLIT_K>
__global__ void __launch_bounds__(256, MIN_BLK)
volta_q4k_prefill_128x128_v2_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const BType * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int split_id = USE_SPLIT_K ? blockIdx.z : 0;
    const int sb_start = USE_SPLIT_K ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = USE_SPLIT_K ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    __shared__ uint4 As[2][4][4][32];
    __shared__ half2 Bs[2][128][20];

    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int mt = warp_id & 3;
    const int q_half = warp_id >> 2;
    const int m_tile_load = blockIdx.x * 4 + mt;
    const bool valid_m_load = (m_tile_load < (M / 32));
    const tile_q4k_r32 * tbase_mt = A + (int64_t)m_tile_load * nb_row;
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int n_block = blockIdx.y * 128;
    const int n_valid = max(0, min(128, N - n_block));

    if (n_valid < 128) {
        const int tot_z = (128 - n_valid) * 8;
        for (int idx = tid; idx < tot_z; idx += 256) {
            const int nl = n_valid + (idx >> 3), kf = idx & 7;
            Bs[0][nl][kf * 2 + 0] = __float2half2_rn(0.0f); Bs[0][nl][kf * 2 + 1] = __float2half2_rn(0.0f);
            Bs[1][nl][kf * 2 + 0] = __float2half2_rn(0.0f); Bs[1][nl][kf * 2 + 1] = __float2half2_rn(0.0f);
        }
    }
    const int valid_f4 = n_valid * 8;

    auto issue_B_pair = [&](int p0, int sb, int il, int sub, float4 & v0, float4 & v1) {
        const int k_base = sb * QK_K + il * 64 + sub * 32;
        const int i0 = tid + p0 * 256;
        const int i1 = tid + (p0 + 1) * 256;
        if constexpr (std::is_same_v<BType, half>) {
            if (i0 < valid_f4) {
                const uint2 h = __ldg(reinterpret_cast<const uint2 *>(B + (int64_t)(n_block + (i0 >> 3)) * K + k_base + (i0 & 7) * 4));
                std::memcpy(&v0.x, &h.x, 4); std::memcpy(&v0.y, &h.y, 4);
            }
            if (i1 < valid_f4) {
                const uint2 h = __ldg(reinterpret_cast<const uint2 *>(B + (int64_t)(n_block + (i1 >> 3)) * K + k_base + (i1 & 7) * 4));
                std::memcpy(&v1.x, &h.x, 4); std::memcpy(&v1.y, &h.y, 4);
            }
        } else {
            if (i0 < valid_f4) v0 = __ldg(reinterpret_cast<const float4 *>(B + (int64_t)(n_block + (i0 >> 3)) * K + k_base + (i0 & 7) * 4));
            if (i1 < valid_f4) v1 = __ldg(reinterpret_cast<const float4 *>(B + (int64_t)(n_block + (i1 >> 3)) * K + k_base + (i1 & 7) * 4));
        }
    };
    auto store_B_pair = [&](int stage, int p0, const float4 & v0, const float4 & v1) {
        const int i0 = tid + p0 * 256;
        const int i1 = tid + (p0 + 1) * 256;
        if constexpr (std::is_same_v<BType, half>) {
            if (i0 < valid_f4) {
                const int nl = i0 >> 3, kf = i0 & 7;
                uint2 o; std::memcpy(&o.x, &v0.x, 4); std::memcpy(&o.y, &v0.y, 4); *reinterpret_cast<uint2 *>(&Bs[stage][nl][kf * 2]) = o;
            }
            if (i1 < valid_f4) {
                const int nl = i1 >> 3, kf = i1 & 7;
                uint2 o; std::memcpy(&o.x, &v1.x, 4); std::memcpy(&o.y, &v1.y, 4); *reinterpret_cast<uint2 *>(&Bs[stage][nl][kf * 2]) = o;
            }
        } else {
            if (i0 < valid_f4) {
                const int nl = i0 >> 3, kf = i0 & 7;
                Bs[stage][nl][kf * 2 + 0] = __floats2half2_rn(v0.x, v0.y);
                Bs[stage][nl][kf * 2 + 1] = __floats2half2_rn(v0.z, v0.w);
            }
            if (i1 < valid_f4) {
                const int nl = i1 >> 3, kf = i1 & 7;
                Bs[stage][nl][kf * 2 + 0] = __floats2half2_rn(v1.x, v1.y);
                Bs[stage][nl][kf * 2 + 1] = __floats2half2_rn(v1.z, v1.w);
            }
        }
    };

    auto store_A = [&](int stage, int il, int sub, uint4 hdr, uint4 q) {
        if (!valid_m_load) {
            As[stage][mt][q_half * 2 + 0][lane] = make_uint4(0,0,0,0);
            As[stage][mt][q_half * 2 + 1][lane] = make_uint4(0,0,0,0);
            return;
        }
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        uint8_t sl, ml, sh, mh;
        volta_q4k_get_scale_min_dyn(il, hdr, sl, ml, sh, mh);
        const half2 dv  = sub ? __float2half2_rn(dall * sh) : __float2half2_rn(dall * sl);
        const half2 nmv = sub ? __float2half2_rn(-dmin * mh) : __float2half2_rn(-dmin * ml);
        half2 a0[4], a1[4];
        volta_q4k_unpack_u64_a4(q.x, q.y, sub * 4, dv, nmv, a0);
        volta_q4k_unpack_u64_a4(q.z, q.w, sub * 4, dv, nmv, a1);
        As[stage][mt][q_half * 2 + 0][lane] = *reinterpret_cast<const uint4 *>(a0);
        As[stage][mt][q_half * 2 + 1][lane] = *reinterpret_cast<const uint4 *>(a1);
    };

    const int wm = warp_id & 1, wn = warp_id >> 1;
    float acc[2][4][8];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[m][j][l] = 0.0f;

    uint4 hdr_reg = make_uint4(0,0,0,0), q_reg = make_uint4(0,0,0,0);
    float4 bv0 = make_float4(0,0,0,0), bv1 = make_float4(0,0,0,0);

    if (valid_m_load) {
        hdr_reg = __ldg(&tbase_mt[sb_start].hdr[lane]);
        q_reg   = __ldg(&tbase_mt[sb_start].q[0][q_half][lane]);
    }
    issue_B_pair(0, sb_start, 0, 0, bv0, bv1);
    store_B_pair(0, 0, bv0, bv1);
    issue_B_pair(2, sb_start, 0, 0, bv0, bv1);
    store_B_pair(0, 2, bv0, bv1);
    store_A(0, 0, 0, hdr_reg, q_reg);
    __syncthreads();

    auto compute_kslice = [&](int stage, int ks) {
        half2 a0[4], a1[4];
        *reinterpret_cast<uint4 *>(a0) = As[stage][wm * 2 + 0][ks][lane];
        *reinterpret_cast<uint4 *>(a1) = As[stage][wm * 2 + 1][ks][lane];
        const int kb = ks * 4;
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + b_row_lane][kb]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < 3) {
                *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + (j + 1) * 8 + b_row_lane][kb]);
            }
            volta_mma_m8n8k4_k8(acc[0][j], a0, b_cur);
            volta_mma_m8n8k4_k8(acc[1][j], a1, b_cur);
            if (j < 3) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t];
            }
        }
    };

    const int n_steps = (sb_end - sb_start) * 8;
    int stage = 0;
    for (int step = 0; step < n_steps; ++step) {
        const bool has_next = (step + 1 < n_steps);
        const int nsb  = sb_start + ((step + 1) >> 3);
        const int nil  = ((step + 1) >> 1) & 3;
        const int nsub = (step + 1) & 1;

        if (has_next) {
            issue_B_pair(0, nsb, nil, nsub, bv0, bv1);
            if (valid_m_load && nsub == 0) {
                if (nil == 0) hdr_reg = __ldg(&tbase_mt[nsb].hdr[lane]);
                q_reg = __ldg(&tbase_mt[nsb].q[nil][q_half][lane]);
            }
        }

        compute_kslice(stage, 0);
        compute_kslice(stage, 1);

        if (has_next) {
            store_B_pair(stage ^ 1, 0, bv0, bv1);
            issue_B_pair(2, nsb, nil, nsub, bv0, bv1);
        }

        compute_kslice(stage, 2);
        compute_kslice(stage, 3);

        if (has_next) {
            store_B_pair(stage ^ 1, 2, bv0, bv1);
            store_A(stage ^ 1, nil, nsub, hdr_reg, q_reg);
            __syncthreads();
            stage ^= 1;
        }
    }

    float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * N * M) : C;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base = (lane & 2);
    #pragma unroll
    for (int m_sub = 0; m_sub < 2; ++m_sub) {
        const int row_off = (blockIdx.x * 4 + wm * 2 + m_sub) * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = row_off + i_base + (l & 2);
                const int n = n_block + wn * 32 + j * 8 + j_base + (l & 5);
                if (m < M && n < N) out_base[(int64_t)n * M + m] = acc[m_sub][j][l];
            }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split);
#endif
}


// ---------------------------------------------------------------------------
// Kernel 3b (Iter 9): Prefill v3 — Pre-converted F16 B (uint4 LDG.128) + outer sb/il
//   v3_128x64x32  (128 thr, 3 blk/SM, 0 spills, 26,624 B SMEM)
//   v3_256x128x32 (256 thr, 1 blk/SM, 0 spills, 53,248 B dynamic SMEM, up to 78.7 TF)
// ---------------------------------------------------------------------------
__global__ void volta_f32_to_f16_vec4_kernel(
    const float * __restrict__ src,
    half * __restrict__ dst,
    int64_t n4)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(src) + i);
        const half2 h0 = __floats2half2_rn(v.x, v.y);
        const half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 o;
        std::memcpy(&o.x, &h0, 4);
        std::memcpy(&o.y, &h1, 4);
        reinterpret_cast<uint2 *>(dst)[i] = o;
    }
}

__global__ void volta_f32_to_f16_scalar_kernel(
    const float * __restrict__ src,
    half * __restrict__ dst,
    int64_t n)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half_rn(__ldg(src + i));
    }
}

template <int MIN_BLK, int USE_SPLIT_K>
__global__ void __launch_bounds__(128, MIN_BLK)
volta_q4k_prefill_v3_128x64x32_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const half * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int split_id = USE_SPLIT_K ? blockIdx.z : 0;
    const int sb_start = USE_SPLIT_K ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = USE_SPLIT_K ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    __shared__ uint4 As[2][4][4][32];
    __shared__ half2 Bs[2][64][20];

    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int mt = warp_id;
    const int m_tile_load = blockIdx.x * 4 + mt;
    const bool valid_m_load = (m_tile_load < (M / 32));
    const tile_q4k_r32 * tbase_mt = A + (int64_t)m_tile_load * nb_row;
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int n_block = blockIdx.y * 64;
    const int n_valid = max(0, min(64, N - n_block));

    const int b_nl0 = tid >> 2;
    const int b_nl1 = b_nl0 + 32;
    const int b_kf  = tid & 3;
    const int b_kc  = b_kf * 4;
    const int b_kh  = b_kf * 8;

    if (n_valid < 64) {
        if (b_nl0 >= n_valid) { *reinterpret_cast<uint4 *>(&Bs[0][b_nl0][b_kc]) = make_uint4(0,0,0,0); *reinterpret_cast<uint4 *>(&Bs[1][b_nl0][b_kc]) = make_uint4(0,0,0,0); }
        if (b_nl1 >= n_valid) { *reinterpret_cast<uint4 *>(&Bs[0][b_nl1][b_kc]) = make_uint4(0,0,0,0); *reinterpret_cast<uint4 *>(&Bs[1][b_nl1][b_kc]) = make_uint4(0,0,0,0); }
    }

    auto load_B_u4 = [&](int sb, int il, int sub, uint4 & b0, uint4 & b1) {
        const int kb = sb * QK_K + il * 64 + sub * 32 + b_kh;
        if (b_nl0 < n_valid) b0 = __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)(n_block + b_nl0) * K + kb));
        if (b_nl1 < n_valid) b1 = __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)(n_block + b_nl1) * K + kb));
    };
    auto store_B_u4 = [&](int stage, const uint4 & b0, const uint4 & b1) {
        if (b_nl0 < n_valid) *reinterpret_cast<uint4 *>(&Bs[stage][b_nl0][b_kc]) = b0;
        if (b_nl1 < n_valid) *reinterpret_cast<uint4 *>(&Bs[stage][b_nl1][b_kc]) = b1;
    };
    auto store_A = [&](int stage, int shift, half2 dv, half2 nmv, uint4 q0, uint4 q1) {
        if (!valid_m_load) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) As[stage][mt][k][lane] = make_uint4(0,0,0,0);
            return;
        }
        half2 a[4];
        volta_q4k_unpack_u64_a4(q0.x, q0.y, shift, dv, nmv, a); As[stage][mt][0][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q0.z, q0.w, shift, dv, nmv, a); As[stage][mt][1][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q1.x, q1.y, shift, dv, nmv, a); As[stage][mt][2][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q1.z, q1.w, shift, dv, nmv, a); As[stage][mt][3][lane] = *reinterpret_cast<const uint4 *>(a);
    };

    const int wm = warp_id & 1, wn = warp_id >> 1;
    float acc[2][4][8];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[m][j][l] = 0.0f;

    auto compute_kslice = [&](int stage, int ks) {
        half2 a0[4], a1[4];
        *reinterpret_cast<uint4 *>(a0) = As[stage][wm * 2 + 0][ks][lane];
        *reinterpret_cast<uint4 *>(a1) = As[stage][wm * 2 + 1][ks][lane];
        const int kb = ks * 4;
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + b_row_lane][kb]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < 3) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + (j + 1) * 8 + b_row_lane][kb]);
            volta_mma_m8n8k4_k8(acc[0][j], a0, b_cur);
            volta_mma_m8n8k4_k8(acc[1][j], a1, b_cur);
            if (j < 3) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t];
            }
        }
    };

    uint4 bv0 = make_uint4(0,0,0,0), bv1 = make_uint4(0,0,0,0);
    uint4 hdr_cur = make_uint4(0,0,0,0), q0_cur = make_uint4(0,0,0,0), q1_cur = make_uint4(0,0,0,0);
    load_B_u4(sb_start, 0, 0, bv0, bv1);
    if (valid_m_load) {
        hdr_cur = __ldg(&tbase_mt[sb_start].hdr[lane]);
        q0_cur  = __ldg(&tbase_mt[sb_start].q[0][0][lane]);
        q1_cur  = __ldg(&tbase_mt[sb_start].q[0][1][lane]);
    }
    store_B_u4(0, bv0, bv1);
    {
        half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        uint8_t sl, ml, sh, mh; volta_q4k_get_scale_min_reg<0>(hdr_cur, sl, ml, sh, mh);
        store_A(0, 0, __float2half2_rn(__half2float(__low2half(dm)) * sl),
                      __float2half2_rn(-__half2float(__high2half(dm)) * ml), q0_cur, q1_cur);
    }
    __syncthreads();

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < sb_end);
        uint4 hdr_next = hdr_cur;
        auto do_il = [&](auto IL_tag) {
            constexpr int il = decltype(IL_tag)::value;
            uint8_t sl, ml, sh, mh; volta_q4k_get_scale_min_reg<il>(hdr_cur, sl, ml, sh, mh);
            const half2 dh = __float2half2_rn(dall * sh), nmh = __float2half2_rn(-dmin * mh);
            load_B_u4(sb, il, 1, bv0, bv1);
            compute_kslice(0, 0); compute_kslice(0, 1);
            store_B_u4(1, bv0, bv1);
            compute_kslice(0, 2); compute_kslice(0, 3);
            store_A(1, 4, dh, nmh, q0_cur, q1_cur);
            __syncthreads();
            const bool has_next = (il < 3) || has_next_sb;
            if (has_next) {
                const int nsb = (il < 3) ? sb : (sb + 1), nil = (il + 1) & 3;
                load_B_u4(nsb, nil, 0, bv0, bv1);
                if (valid_m_load) {
                    if (il == 3) hdr_next = __ldg(&tbase_mt[nsb].hdr[lane]);
                    q0_cur = __ldg(&tbase_mt[nsb].q[nil][0][lane]);
                    q1_cur = __ldg(&tbase_mt[nsb].q[nil][1][lane]);
                }
            }
            compute_kslice(1, 0); compute_kslice(1, 1);
            if (has_next) store_B_u4(0, bv0, bv1);
            compute_kslice(1, 2); compute_kslice(1, 3);
            if (has_next) {
                const int nil = (il + 1) & 3;
                float d_n = dall, m_n = dmin; uint4 h_n = hdr_cur;
                if (il == 3) {
                    half2 dmn = *reinterpret_cast<const half2 *>(&hdr_next.x);
                    d_n = __half2float(__low2half(dmn)); m_n = __half2float(__high2half(dmn)); h_n = hdr_next;
                }
                uint8_t sln, mln, shn, mhn; volta_q4k_get_scale_min_reg<nil>(h_n, sln, mln, shn, mhn);
                store_A(0, 0, __float2half2_rn(d_n * sln), __float2half2_rn(-m_n * mln), q0_cur, q1_cur);
                __syncthreads();
            }
        };
        do_il(std::integral_constant<int,0>{});
        do_il(std::integral_constant<int,1>{});
        do_il(std::integral_constant<int,2>{});
        do_il(std::integral_constant<int,3>{});
        if (has_next_sb) hdr_cur = hdr_next;
    }

    float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * N * M) : C;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1), j_base = (lane & 2);
    #pragma unroll
    for (int m_sub = 0; m_sub < 2; ++m_sub) {
        const int row_off = (blockIdx.x * 4 + wm * 2 + m_sub) * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = row_off + i_base + (l & 2);
                const int n = n_block + wn * 32 + j * 8 + j_base + (l & 5);
                if (m < M && n < N) out_base[(int64_t)n * M + m] = acc[m_sub][j][l];
            }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split);
#endif
}

template <int USE_SPLIT_K>
__global__ void __launch_bounds__(256, 1)
volta_q4k_prefill_v3_256x128x32_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const half * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int split_id = USE_SPLIT_K ? blockIdx.z : 0;
    const int sb_start = USE_SPLIT_K ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = USE_SPLIT_K ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    extern __shared__ uint8_t smem_dyn[];
    auto As = reinterpret_cast<uint4 (*)[8][4][32]>(smem_dyn);
    auto Bs = reinterpret_cast<half2 (*)[128][20]>(smem_dyn + 2 * 8 * 4 * 32 * sizeof(uint4));

    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int mt = warp_id;
    const int m_tile_load = blockIdx.x * 8 + mt;
    const bool valid_m_load = (m_tile_load < (M / 32));
    const tile_q4k_r32 * tbase_mt = A + (int64_t)m_tile_load * nb_row;
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int n_block = blockIdx.y * 128;
    const int n_valid = max(0, min(128, N - n_block));

    const int b_nl0 = tid >> 2, b_nl1 = b_nl0 + 64, b_kf = tid & 3, b_kc = b_kf * 4, b_kh = b_kf * 8;
    if (n_valid < 128) {
        if (b_nl0 >= n_valid) { *reinterpret_cast<uint4 *>(&Bs[0][b_nl0][b_kc]) = make_uint4(0,0,0,0); *reinterpret_cast<uint4 *>(&Bs[1][b_nl0][b_kc]) = make_uint4(0,0,0,0); }
        if (b_nl1 >= n_valid) { *reinterpret_cast<uint4 *>(&Bs[0][b_nl1][b_kc]) = make_uint4(0,0,0,0); *reinterpret_cast<uint4 *>(&Bs[1][b_nl1][b_kc]) = make_uint4(0,0,0,0); }
    }
    auto load_B_u4 = [&](int sb, int il, int sub, uint4 & b0, uint4 & b1) {
        const int kb = sb * QK_K + il * 64 + sub * 32 + b_kh;
        if (b_nl0 < n_valid) b0 = __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)(n_block + b_nl0) * K + kb));
        if (b_nl1 < n_valid) b1 = __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)(n_block + b_nl1) * K + kb));
    };
    auto store_B_u4 = [&](int stage, const uint4 & b0, const uint4 & b1) {
        if (b_nl0 < n_valid) *reinterpret_cast<uint4 *>(&Bs[stage][b_nl0][b_kc]) = b0;
        if (b_nl1 < n_valid) *reinterpret_cast<uint4 *>(&Bs[stage][b_nl1][b_kc]) = b1;
    };
    auto store_A = [&](int stage, int shift, half2 dv, half2 nmv, uint4 q0, uint4 q1) {
        if (!valid_m_load) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) As[stage][mt][k][lane] = make_uint4(0,0,0,0);
            return;
        }
        half2 a[4];
        volta_q4k_unpack_u64_a4(q0.x, q0.y, shift, dv, nmv, a); As[stage][mt][0][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q0.z, q0.w, shift, dv, nmv, a); As[stage][mt][1][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q1.x, q1.y, shift, dv, nmv, a); As[stage][mt][2][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q1.z, q1.w, shift, dv, nmv, a); As[stage][mt][3][lane] = *reinterpret_cast<const uint4 *>(a);
    };

    const int wm = warp_id & 1, wn = warp_id >> 1;
    float acc[4][4][8];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[m][j][l] = 0.0f;

    auto compute_kslice = [&](int stage, int ks) {
        half2 a0[4], a1[4], a2[4], a3[4];
        *reinterpret_cast<uint4 *>(a0) = As[stage][wm * 4 + 0][ks][lane];
        *reinterpret_cast<uint4 *>(a1) = As[stage][wm * 4 + 1][ks][lane];
        *reinterpret_cast<uint4 *>(a2) = As[stage][wm * 4 + 2][ks][lane];
        *reinterpret_cast<uint4 *>(a3) = As[stage][wm * 4 + 3][ks][lane];
        const int kb = ks * 4;
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + b_row_lane][kb]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < 3) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + (j + 1) * 8 + b_row_lane][kb]);
            volta_mma_m8n8k4_k8(acc[0][j], a0, b_cur);
            volta_mma_m8n8k4_k8(acc[1][j], a1, b_cur);
            volta_mma_m8n8k4_k8(acc[2][j], a2, b_cur);
            volta_mma_m8n8k4_k8(acc[3][j], a3, b_cur);
            if (j < 3) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t];
            }
        }
    };

    uint4 bv0 = make_uint4(0,0,0,0), bv1 = make_uint4(0,0,0,0);
    uint4 hdr_cur = make_uint4(0,0,0,0), q0_cur = make_uint4(0,0,0,0), q1_cur = make_uint4(0,0,0,0);
    load_B_u4(sb_start, 0, 0, bv0, bv1);
    if (valid_m_load) {
        hdr_cur = __ldg(&tbase_mt[sb_start].hdr[lane]);
        q0_cur  = __ldg(&tbase_mt[sb_start].q[0][0][lane]);
        q1_cur  = __ldg(&tbase_mt[sb_start].q[0][1][lane]);
    }
    store_B_u4(0, bv0, bv1);
    {
        half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        uint8_t sl, ml, sh, mh; volta_q4k_get_scale_min_reg<0>(hdr_cur, sl, ml, sh, mh);
        store_A(0, 0, __float2half2_rn(__half2float(__low2half(dm)) * sl),
                      __float2half2_rn(-__half2float(__high2half(dm)) * ml), q0_cur, q1_cur);
    }
    __syncthreads();

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < sb_end);
        uint4 hdr_next = hdr_cur;
        auto do_il = [&](auto IL_tag) {
            constexpr int il = decltype(IL_tag)::value;
            uint8_t sl, ml, sh, mh; volta_q4k_get_scale_min_reg<il>(hdr_cur, sl, ml, sh, mh);
            const half2 dh = __float2half2_rn(dall * sh), nmh = __float2half2_rn(-dmin * mh);
            load_B_u4(sb, il, 1, bv0, bv1);
            compute_kslice(0, 0); compute_kslice(0, 1);
            store_B_u4(1, bv0, bv1);
            compute_kslice(0, 2); compute_kslice(0, 3);
            store_A(1, 4, dh, nmh, q0_cur, q1_cur);
            __syncthreads();
            const bool has_next = (il < 3) || has_next_sb;
            if (has_next) {
                const int nsb = (il < 3) ? sb : (sb + 1), nil = (il + 1) & 3;
                load_B_u4(nsb, nil, 0, bv0, bv1);
                if (valid_m_load) {
                    if (il == 3) hdr_next = __ldg(&tbase_mt[nsb].hdr[lane]);
                    q0_cur = __ldg(&tbase_mt[nsb].q[nil][0][lane]);
                    q1_cur = __ldg(&tbase_mt[nsb].q[nil][1][lane]);
                }
            }
            compute_kslice(1, 0); compute_kslice(1, 1);
            if (has_next) store_B_u4(0, bv0, bv1);
            compute_kslice(1, 2); compute_kslice(1, 3);
            if (has_next) {
                const int nil = (il + 1) & 3;
                float d_n = dall, m_n = dmin; uint4 h_n = hdr_cur;
                if (il == 3) {
                    half2 dmn = *reinterpret_cast<const half2 *>(&hdr_next.x);
                    d_n = __half2float(__low2half(dmn)); m_n = __half2float(__high2half(dmn)); h_n = hdr_next;
                }
                uint8_t sln, mln, shn, mhn; volta_q4k_get_scale_min_reg<nil>(h_n, sln, mln, shn, mhn);
                store_A(0, 0, __float2half2_rn(d_n * sln), __float2half2_rn(-m_n * mln), q0_cur, q1_cur);
                __syncthreads();
            }
        };
        do_il(std::integral_constant<int,0>{});
        do_il(std::integral_constant<int,1>{});
        do_il(std::integral_constant<int,2>{});
        do_il(std::integral_constant<int,3>{});
        if (has_next_sb) hdr_cur = hdr_next;
    }

    float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * N * M) : C;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1), j_base = (lane & 2);
    #pragma unroll
    for (int m_sub = 0; m_sub < 4; ++m_sub) {
        const int row_off = (blockIdx.x * 8 + wm * 4 + m_sub) * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = row_off + i_base + (l & 2);
                const int n = n_block + wn * 32 + j * 8 + j_base + (l & 5);
                if (m < M && n < N) out_base[(int64_t)n * M + m] = acc[m_sub][j][l];
            }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split);
#endif
}

template <int USE_SPLIT_K>
__global__ void __launch_bounds__(256, 1)
volta_q4k_v3_256x64x32_kernel(
    const tile_q4k_r32 * __restrict__ A,
    const half * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int split_id = USE_SPLIT_K ? blockIdx.z : 0;
    const int sb_start = USE_SPLIT_K ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = USE_SPLIT_K ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    extern __shared__ uint8_t smem_dyn[];
    auto As = reinterpret_cast<uint4 (*)[8][4][32]>(smem_dyn);
    auto Bs = reinterpret_cast<half2 (*)[64][20]>(smem_dyn + 2 * 8 * 4 * 32 * sizeof(uint4));

    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int mt = warp_id;
    const int m_tile_load = blockIdx.x * 8 + mt;
    const bool valid_m_load = (m_tile_load < (M / 32));
    const tile_q4k_r32 * tbase_mt = A + (int64_t)m_tile_load * nb_row;
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const int n_block = blockIdx.y * 64;
    const int n_valid = max(0, min(64, N - n_block));

    const int b_nl = tid >> 2, b_kf = tid & 3, b_kc = b_kf * 4, b_kh = b_kf * 8;
    if (b_nl >= n_valid) {
        *reinterpret_cast<uint4 *>(&Bs[0][b_nl][b_kc]) = make_uint4(0,0,0,0);
        *reinterpret_cast<uint4 *>(&Bs[1][b_nl][b_kc]) = make_uint4(0,0,0,0);
    }
    auto load_B_u4 = [&](int sb, int il, int sub, uint4 & b0) {
        const int kb = sb * QK_K + il * 64 + sub * 32 + b_kh;
        if (b_nl < n_valid) b0 = __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)(n_block + b_nl) * K + kb));
    };
    auto store_B_u4 = [&](int stage, const uint4 & b0) {
        if (b_nl < n_valid) *reinterpret_cast<uint4 *>(&Bs[stage][b_nl][b_kc]) = b0;
    };
    auto store_A = [&](int stage, int shift, half2 dv, half2 nmv, uint4 q0, uint4 q1) {
        if (!valid_m_load) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) As[stage][mt][k][lane] = make_uint4(0,0,0,0);
            return;
        }
        half2 a[4];
        volta_q4k_unpack_u64_a4(q0.x, q0.y, shift, dv, nmv, a); As[stage][mt][0][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q0.z, q0.w, shift, dv, nmv, a); As[stage][mt][1][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q1.x, q1.y, shift, dv, nmv, a); As[stage][mt][2][lane] = *reinterpret_cast<const uint4 *>(a);
        volta_q4k_unpack_u64_a4(q1.z, q1.w, shift, dv, nmv, a); As[stage][mt][3][lane] = *reinterpret_cast<const uint4 *>(a);
    };

    const int wm = warp_id >> 1, wn = warp_id & 1;
    float acc[2][4][8];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[m][j][l] = 0.0f;

    auto compute_kslice = [&](int stage, int ks) {
        half2 a0[4], a1[4];
        *reinterpret_cast<uint4 *>(a0) = As[stage][wm * 2 + 0][ks][lane];
        *reinterpret_cast<uint4 *>(a1) = As[stage][wm * 2 + 1][ks][lane];
        const int kb = ks * 4;
        half2 b_cur[4], b_nxt[4];
        *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + b_row_lane][kb]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < 3) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][wn * 32 + (j + 1) * 8 + b_row_lane][kb]);
            volta_mma_m8n8k4_k8(acc[0][j], a0, b_cur);
            volta_mma_m8n8k4_k8(acc[1][j], a1, b_cur);
            if (j < 3) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t];
            }
        }
    };

    uint4 bv0 = make_uint4(0,0,0,0);
    uint4 hdr_cur = make_uint4(0,0,0,0), q0_cur = make_uint4(0,0,0,0), q1_cur = make_uint4(0,0,0,0);
    load_B_u4(sb_start, 0, 0, bv0);
    if (valid_m_load) {
        hdr_cur = __ldg(&tbase_mt[sb_start].hdr[lane]);
        q0_cur  = __ldg(&tbase_mt[sb_start].q[0][0][lane]);
        q1_cur  = __ldg(&tbase_mt[sb_start].q[0][1][lane]);
    }
    store_B_u4(0, bv0);
    {
        half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        uint8_t sl, ml, sh, mh; volta_q4k_get_scale_min_reg<0>(hdr_cur, sl, ml, sh, mh);
        store_A(0, 0, __float2half2_rn(__half2float(__low2half(dm)) * sl),
                      __float2half2_rn(-__half2float(__high2half(dm)) * ml), q0_cur, q1_cur);
    }
    __syncthreads();

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < sb_end);
        uint4 hdr_next = hdr_cur;
        auto do_il = [&](auto IL_tag) {
            constexpr int il = decltype(IL_tag)::value;
            uint8_t sl, ml, sh, mh; volta_q4k_get_scale_min_reg<il>(hdr_cur, sl, ml, sh, mh);
            const half2 dh = __float2half2_rn(dall * sh), nmh = __float2half2_rn(-dmin * mh);
            load_B_u4(sb, il, 1, bv0);
            compute_kslice(0, 0); compute_kslice(0, 1);
            store_B_u4(1, bv0);
            compute_kslice(0, 2); compute_kslice(0, 3);
            store_A(1, 4, dh, nmh, q0_cur, q1_cur);
            __syncthreads();
            const bool has_next = (il < 3) || has_next_sb;
            if (has_next) {
                const int nsb = (il < 3) ? sb : (sb + 1), nil = (il + 1) & 3;
                load_B_u4(nsb, nil, 0, bv0);
                if (valid_m_load) {
                    if (il == 3) hdr_next = __ldg(&tbase_mt[nsb].hdr[lane]);
                    q0_cur = __ldg(&tbase_mt[nsb].q[nil][0][lane]);
                    q1_cur = __ldg(&tbase_mt[nsb].q[nil][1][lane]);
                }
            }
            compute_kslice(1, 0); compute_kslice(1, 1);
            if (has_next) store_B_u4(0, bv0);
            compute_kslice(1, 2); compute_kslice(1, 3);
            if (has_next) {
                const int nil = (il + 1) & 3;
                float d_n = dall, m_n = dmin; uint4 h_n = hdr_cur;
                if (il == 3) {
                    half2 dmn = *reinterpret_cast<const half2 *>(&hdr_next.x);
                    d_n = __half2float(__low2half(dmn)); m_n = __half2float(__high2half(dmn)); h_n = hdr_next;
                }
                uint8_t sln, mln, shn, mhn; volta_q4k_get_scale_min_reg<nil>(h_n, sln, mln, shn, mhn);
                store_A(0, 0, __float2half2_rn(d_n * sln), __float2half2_rn(-m_n * mln), q0_cur, q1_cur);
                __syncthreads();
            }
        };
        do_il(std::integral_constant<int,0>{});
        do_il(std::integral_constant<int,1>{});
        do_il(std::integral_constant<int,2>{});
        do_il(std::integral_constant<int,3>{});
        if (has_next_sb) hdr_cur = hdr_next;
    }

    float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * N * M) : C;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1), j_base = (lane & 2);
    #pragma unroll
    for (int m_sub = 0; m_sub < 2; ++m_sub) {
        const int row_off = (blockIdx.x * 8 + wm * 2 + m_sub) * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = row_off + i_base + (l & 2);
                const int n = n_block + wn * 32 + j * 8 + j_base + (l & 5);
                if (m < M && n < N) out_base[(int64_t)n * M + m] = acc[m_sub][j][l];
            }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split);
#endif
}

static inline bool volta_q4k_prefill_v3_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_Q4K_PREFILL_V3");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0;
}

static inline void set_prefill_smem_carveout(int dev) {
    static bool done[GGML_CUDA_MAX_DEVICES] = {false};
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && !done[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_128x128_v2_kernel<float, 2, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_128x128_v2_kernel<float, 2, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_128x128_v2_kernel<half,  2, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_128x128_v2_kernel<half,  2, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_v3_128x64x32_kernel<3, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_v3_128x64x32_kernel<3, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_v3_256x64x32_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_v3_256x64x32_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_v3_256x64x32_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 43008));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_v3_256x64x32_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 43008));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_v3_256x128x32_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_v3_256x128x32_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_v3_256x128x32_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 53248));
        CUDA_CHECK(cudaFuncSetAttribute(volta_q4k_prefill_v3_256x128x32_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 53248));
        done[dev] = true;
    }
}

// ---------------------------------------------------------------------------
// Fallback unrepacked kernel (for token_embd / non-repackable / VOLTA_Q4K_REPACK=0)
// ---------------------------------------------------------------------------
template <typename BType, int NWARPS, int NTILES_N, int USE_SPLIT_K, int MIN_BLK>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLK)
volta_q4k_coal_hmma_f16_kernel(
    const block_q4_K * __restrict__ A,
    const BType * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row, int n_sb_per_split)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int BM = NWARPS * 32;
    constexpr int BN = NTILES_N * 8;
    constexpr int BS_STRIDE = 128 + 4;
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int m_block = blockIdx.x * BM, n_block = blockIdx.y * BN;
    const int split_id = USE_SPLIT_K ? blockIdx.z : 0;
    const int sb_start = USE_SPLIT_K ? (split_id * n_sb_per_split) : 0;
    const int sb_end   = USE_SPLIT_K ? min(nb_row, sb_start + n_sb_per_split) : nb_row;
    if (sb_start >= sb_end) return;

    __shared__ uint4 s_qs[BM][9];
    __shared__ uint4 s_hdr[BM];
    __shared__ half2 Bs[BN][BS_STRIDE];

    const int local_row = warp_id * 32 + volta_q4k_r_in_warp(lane);
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);

    float acc[NTILES_N][8];
    #pragma unroll
    for (int j = 0; j < NTILES_N; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l)
            acc[j][l] = 0.0f;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int col_u4 = lane & 7;
        #pragma unroll
        for (int r0 = 0; r0 < 32; r0 += 4) {
            const int lr = warp_id * 32 + r0 + (lane >> 3);
            const int gr = m_block + lr;
            if (gr < M) {
                const block_q4_K * blk = A + (int64_t)gr * nb_row + sb;
                s_qs[lr][col_u4] = reinterpret_cast<const uint4 *>(blk->qs)[col_u4];
                if (col_u4 == 0) {
                    s_hdr[lr] = *reinterpret_cast<const uint4 *>(blk);
                }
            } else {
                s_qs[lr][col_u4] = make_uint4(0, 0, 0, 0);
                if (col_u4 == 0) {
                    s_hdr[lr] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        constexpr int total_u4 = (BN * QK_K) / 8;
        for (int idx = tid; idx < total_u4; idx += NWARPS * 32) {
            const int n_loc = idx >> 5;
            const int k_h2 = (idx & 31) << 2;
            const int n = n_block + n_loc;
            if (n < N) {
                if constexpr (std::is_same_v<BType, half>) {
                    *reinterpret_cast<uint4 *>(&Bs[n_loc][k_h2]) =
                        *reinterpret_cast<const uint4 *>(B + (int64_t)n * K + sb * QK_K + k_h2 * 2);
                } else {
                    const float * bp = B + (int64_t)n * K + sb * QK_K + k_h2 * 2;
                    const float4 v0 = *reinterpret_cast<const float4 *>(bp);
                    const float4 v1 = *reinterpret_cast<const float4 *>(bp + 4);
                    Bs[n_loc][k_h2 + 0] = __floats2half2_rn(v0.x, v0.y);
                    Bs[n_loc][k_h2 + 1] = __floats2half2_rn(v0.z, v0.w);
                    Bs[n_loc][k_h2 + 2] = __floats2half2_rn(v1.x, v1.y);
                    Bs[n_loc][k_h2 + 3] = __floats2half2_rn(v1.z, v1.w);
                }
            } else {
                *reinterpret_cast<uint4 *>(&Bs[n_loc][k_h2]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const uint4 hdr = s_hdr[local_row];
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
        const float dall = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));

        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint4 q0 = s_qs[local_row][il * 2 + 0];
            const uint4 q1 = s_qs[local_row][il * 2 + 1];
            uint8_t sl, ml, sh, mh;
            volta_q4k_get_scale_min_dyn(il, hdr, sl, ml, sh, mh);
            const half2 dl  = __float2half2_rn(dall * sl);
            const half2 nml = __float2half2_rn(-dmin * ml);
            const half2 dh  = __float2half2_rn(dall * sh);
            const half2 nmh = __float2half2_rn(-dmin * mh);
            const int kb = il * 32;

            auto mma_pair = [&](uint32_t w0, uint32_t w1, int b_col, int shift, half2 d_v, half2 nm_v) {
                half2 a[4];
                volta_q4k_unpack_u64_a4(w0, w1, shift, d_v, nm_v, a);
                #pragma unroll
                for (int j = 0; j < NTILES_N; ++j) {
                    half2 b[4];
                    *reinterpret_cast<uint4 *>(b) = *reinterpret_cast<const uint4 *>(&Bs[j * 8 + b_row_lane][kb + b_col]);
                    volta_mma_m8n8k4_k8(acc[j], a, b);
                }
            };
            mma_pair(q0.x, q0.y,  0, 0, dl, nml);
            mma_pair(q0.z, q0.w,  4, 0, dl, nml);
            mma_pair(q1.x, q1.y,  8, 0, dl, nml);
            mma_pair(q1.z, q1.w, 12, 0, dl, nml);
            mma_pair(q0.x, q0.y, 16, 4, dh, nmh);
            mma_pair(q0.z, q0.w, 20, 4, dh, nmh);
            mma_pair(q1.x, q1.y, 24, 4, dh, nmh);
            mma_pair(q1.z, q1.w, 28, 4, dh, nmh);
        }
        __syncthreads();
    }

    float * out_base = USE_SPLIT_K ? (C + (int64_t)split_id * N * M) : C;
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1);
    const int j_base = (lane & 2);
    #pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = m_block + warp_id * 32 + i_base + (l & 2);
            const int n = n_block + j * 8 + j_base + (l & 5);
            if (m < M && n < N) {
                out_base[(int64_t)n * M + m] = acc[j][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, nb_row, n_sb_per_split);
#endif
}

__global__ void volta_q4k_reduce_sk_kernel(
    const float * __restrict__ ws,
    float * __restrict__ C,
    int64_t total,
    int sk)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float s = 0.0f;
        for (int k = 0; k < sk; ++k) {
            s += ws[(int64_t)k * total + i];
        }
        C[i] = s;
    }
}

__global__ void volta_q4k_reduce_sk_f4_kernel(
    const float * __restrict__ ws,
    float * __restrict__ C,
    int64_t total4,
    int sk)
{
    int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 < total4) {
        const float4 * ws4 = reinterpret_cast<const float4 *>(ws);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < sk; ++k) {
            float4 v = __ldg(&ws4[(int64_t)k * total4 + i4]);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        reinterpret_cast<float4 *>(C)[i4] = s;
    }
}

static inline void launch_volta_q4k_reduce_sk(const float * ws, float * C, int64_t tot, int sk, cudaStream_t stream) {
    if ((tot & 3) == 0 && (reinterpret_cast<uintptr_t>(ws) & 15) == 0 && (reinterpret_cast<uintptr_t>(C) & 15) == 0) {
        const int64_t tot4 = tot >> 2;
        volta_q4k_reduce_sk_f4_kernel<<<(int)((tot4 + 255) / 256), 256, 0, stream>>>(ws, C, tot4, sk);
    } else {
        volta_q4k_reduce_sk_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(ws, C, tot, sk);
    }
}

static bool ensure_repacked(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, cudaStream_t stream) {
    if (ggml_cuda_volta_q4k_is_repacked(src0->data, nullptr, nullptr)) {
        return true;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_volta_q4k_can_repack(src0, cc)) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    const int M = (int)src0->ne[1];
    const int nb_row = (int)(src0->ne[0] / QK_K);
    const int n_tiles = M / 32;
    const size_t tile_bytes = (size_t)nb_row * sizeof(tile_q4k_r32);
    const size_t total_bytes = (size_t)n_tiles * tile_bytes;

    // Limit transient scratch to <= 16 MiB
    int chunk_tiles = (int)((16ull * 1024 * 1024) / tile_bytes);
    if (chunk_tiles < 1) chunk_tiles = 1;
    if (chunk_tiles > n_tiles) chunk_tiles = n_tiles;

    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), (size_t)chunk_tiles * tile_bytes);
    uint8_t * base_ptr = reinterpret_cast<uint8_t *>(src0->data);

    for (int t0 = 0; t0 < n_tiles; t0 += chunk_tiles) {
        const int ct = (t0 + chunk_tiles <= n_tiles) ? chunk_tiles : (n_tiles - t0);
        const size_t off = (size_t)t0 * tile_bytes;
        const size_t sz  = (size_t)ct * tile_bytes;
        volta_q4k_repack_r32_kernel<<<dim3(ct, nb_row), 32, 0, stream>>>(
            reinterpret_cast<const block_q4_K *>(base_ptr + off),
            reinterpret_cast<tile_q4k_r32 *>(scratch.get()),
            nb_row);
        CUDA_CHECK(cudaMemcpyAsync(base_ptr + off, scratch.get(), sz, cudaMemcpyDeviceToDevice, stream));
    }

    {
        std::lock_guard<std::mutex> lock(g_repack_mutex);
        g_repacked_map[src0->data] = volta_q4k_repacked_entry{src0->data, total_bytes, M, nb_row};
        g_repacked_count.store(g_repacked_map.size(), std::memory_order_relaxed);
    }
    return true;
}

static inline bool volta_q4k_atomic_sk_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_Q4K_ATOMIC_SK");
        en = (e && e[0] == '1') ? 1 : 0;
    }
    return en != 0;
}

static inline bool volta_q4k_fused_sk_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_Q4K_FUSED_SK");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0;
}

static inline bool volta_rl_exact_k_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_RL_EXACT_K");
        en = (e && e[0] == '1') ? 1 : 0;
    }
    return en != 0;
}

static inline bool volta_q4k_b16_cache_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_Q4K_B16_CACHE");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0;
}

static constexpr int VOLTA_SK_SEM_CAP = 65536;
static std::mutex g_sk_sem_mutex;
static uint32_t * g_sk_sem[GGML_CUDA_MAX_DEVICES] = {nullptr};

static uint32_t * get_sk_sem(int dev, cudaStream_t stream) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return nullptr;
    if (g_sk_sem[dev] != nullptr) return g_sk_sem[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_sk_sem_mutex);
    if (g_sk_sem[dev] != nullptr) return g_sk_sem[dev];
    uint32_t * p = nullptr;
    if (cudaMalloc(&p, VOLTA_SK_SEM_CAP * sizeof(uint32_t)) != cudaSuccess || p == nullptr) {
        return nullptr;
    }
    CUDA_CHECK(cudaMemset(p, 0, VOLTA_SK_SEM_CAP * sizeof(uint32_t)));
    g_sk_sem[dev] = p;
    return p;
}

// Calibrated to bench_volta_sk_sweep (33 shapes, 27/33 exact, fixes lm_head +37% & ffn_gu +28% over-splitting)
static inline int pick_sk_v2(int gm, int gn, int nb_row, int M, int N, int slots_per_wave, int & out_sp) {
    const int base = gm * gn;
    if (base >= 2 * slots_per_wave) {
        out_sp = nb_row;
        return 1;
    }
    constexpr float alpha = 1.5f;
    constexpr float beta  = 0.2f;
    constexpr float lam   = 0.85f;
    const int max_sk = (M <= 512) ? nb_row : (nb_row < 16 ? nb_row : 16);
    int best_sk = 1;
    int best_sp = nb_row;
    float best_cost = (float)(((base + slots_per_wave - 1) / slots_per_wave)) * ((float)nb_row + alpha);
    int prev_actual = 1;
    for (int sk = 2; sk <= max_sk; ++sk) {
        const int sp = (nb_row + sk - 1) / sk;
        const int actual_sk = (nb_row + sp - 1) / sp;
        if (actual_sk <= prev_actual) {
            continue;
        }
        prev_actual = actual_sk;
        if ((size_t)actual_sk * (size_t)M * (size_t)N * sizeof(float) > 32ull * 1024 * 1024) {
            continue;
        }
        const int total_blocks = base * actual_sk;
        const int w_int = (total_blocks + slots_per_wave - 1) / slots_per_wave;
        const float w_frac = (float)total_blocks / (float)slots_per_wave;
        const float cost = (lam * (float)w_int + (1.0f - lam) * w_frac) * ((float)sp + alpha) + beta * (float)actual_sk;
        if (cost < best_cost) {
            best_cost = cost;
            best_sk = actual_sk;
            best_sp = sp;
        }
    }
    out_sp = best_sp;
    return best_sk;
}

static inline int pick_sk(int gm, int gn, int nb_row, int slots_per_wave, int & out_sp) {
    return pick_sk_v2(gm, gn, nb_row, 1, 1, slots_per_wave, out_sp);
}

template <typename BType>
static void dispatch_volta_q4k_repacked(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src1,
    const tile_q4k_r32 * dAR,
    const BType * dB,
    float * dC,
    int M, int N, int K, int nb_row,
    cudaStream_t stream)
{
    const int64_t tot = (int64_t)M * N;
    int sp = nb_row;
    const int gm = (M + 127) / 128;
    const bool use_atom = volta_q4k_atomic_sk_enabled();
    const bool use_fused = volta_q4k_fused_sk_enabled();
    uint32_t * sem = get_sk_sem(ctx.device, stream);

    const bool exact_k = volta_rl_exact_k_enabled();
    if (N == 1 && !std::is_same_v<BType, half>) {
        const int actual_sk = exact_k ? 1 : pick_sk_v2(gm, 1, nb_row, M, N, 640, sp);
        if (actual_sk == 1) {
            volta_q4k_repacked_dp4a_gemv_kernel<BType, 4, 0><<<gm, 128, 0, stream>>>(
                dAR, dB, dC, M, K, nb_row, nb_row);
        } else if (use_atom) {
            CUDA_CHECK(cudaMemsetAsync(dC, 0, tot * sizeof(float), stream));
            volta_q4k_repacked_dp4a_gemv_kernel<BType, 4, 2><<<dim3(gm, actual_sk), 128, 0, stream>>>(
                dAR, dB, dC, M, K, nb_row, sp);
        } else if (use_fused && sem != nullptr && gm <= VOLTA_SK_SEM_CAP && (M & 3) == 0) {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_repacked_dp4a_gemv_kernel<BType, 4, 3><<<dim3(gm, actual_sk), 128, 0, stream>>>(
                dAR, dB, ws.get(), M, K, nb_row, sp, dC, sem);
        } else {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_repacked_dp4a_gemv_kernel<BType, 4, 1><<<dim3(gm, actual_sk), 128, 0, stream>>>(
                dAR, dB, ws.get(), M, K, nb_row, sp);
            launch_volta_q4k_reduce_sk(ws.get(), dC, tot, actual_sk, stream);
        }
        return;
    }

    auto launch_hmma = [&](auto wm_t, auto wn_t, auto wt_t, auto mb_t, auto pq_t, auto pb_t, int gn, int slots, bool allow_fused) {
        constexpr int WM = decltype(wm_t)::value;
        constexpr int WN = decltype(wn_t)::value;
        constexpr int WT = decltype(wt_t)::value;
        constexpr int MB = decltype(mb_t)::value;
        constexpr int PQ = decltype(pq_t)::value;
        constexpr bool PB = decltype(pb_t)::value;
        constexpr int NTHR = WM * WN * 32;
        const int actual_sk = exact_k ? 1 : pick_sk_v2(gm, gn, nb_row, M, N, slots, sp);
        if (actual_sk == 1) {
            volta_q4k_repacked_hmma_kernel<BType, WM, WN, WT, 0, MB, PQ, PB><<<dim3(gm, gn), NTHR, 0, stream>>>(
                dAR, dB, dC, M, N, K, nb_row, nb_row);
        } else if (use_atom) {
            CUDA_CHECK(cudaMemsetAsync(dC, 0, tot * sizeof(float), stream));
            volta_q4k_repacked_hmma_kernel<BType, WM, WN, WT, 2, MB, PQ, PB><<<dim3(gm, gn, actual_sk), NTHR, 0, stream>>>(
                dAR, dB, dC, M, N, K, nb_row, sp);
        } else if (allow_fused && use_fused && sem != nullptr && (gm * gn) <= VOLTA_SK_SEM_CAP && (M & 3) == 0) {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_repacked_hmma_kernel<BType, WM, WN, WT, 3, MB, PQ, PB><<<dim3(gm, gn, actual_sk), NTHR, 0, stream>>>(
                dAR, dB, ws.get(), M, N, K, nb_row, sp, dC, sem);
        } else {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_repacked_hmma_kernel<BType, WM, WN, WT, 1, MB, PQ, PB><<<dim3(gm, gn, actual_sk), NTHR, 0, stream>>>(
                dAR, dB, ws.get(), M, N, K, nb_row, sp);
            launch_volta_q4k_reduce_sk(ws.get(), dC, tot, actual_sk, stream);
        }
    };

    const bool hmma_fused_ok = (M >= 4096 && N >= 24 && N <= 48);
    auto launch_bk128 = [&](auto wt_t, auto mb_t, int slots) {
        if constexpr (std::is_same_v<BType, half>) {
            constexpr int WT = decltype(wt_t)::value;
            constexpr int MB = decltype(mb_t)::value;
            set_bk128_smem_carveout(ctx.device);
            const int actual_sk = exact_k ? 1 : pick_sk_v2(gm, 1, nb_row, M, N, slots, sp);
            if (actual_sk == 1) {
                volta_q4k_repacked_hmma_bk128_kernel<WT, MB, 0><<<dim3(gm, 1), 128, 0, stream>>>(
                    dAR, dB, dC, M, N, K, nb_row, nb_row);
            } else if (use_atom) {
                CUDA_CHECK(cudaMemsetAsync(dC, 0, tot * sizeof(float), stream));
                volta_q4k_repacked_hmma_bk128_kernel<WT, MB, 2><<<dim3(gm, 1, actual_sk), 128, 0, stream>>>(
                    dAR, dB, dC, M, N, K, nb_row, sp);
            } else {
                ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
                volta_q4k_repacked_hmma_bk128_kernel<WT, MB, 1><<<dim3(gm, 1, actual_sk), 128, 0, stream>>>(
                    dAR, dB, ws.get(), M, N, K, nb_row, sp);
                launch_volta_q4k_reduce_sk(ws.get(), dC, tot, actual_sk, stream);
            }
        }
    };

    if (N <= 8) {
        if constexpr (std::is_same_v<BType, half>) {
            launch_bk128(std::integral_constant<int,1>{}, std::integral_constant<int,8>{}, 640);
        } else {
            launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,1>{},
                        std::integral_constant<int,6>{}, std::integral_constant<int,0>{}, std::false_type{}, 1, 480, false);
        }
    } else if (N <= 16) {
        if constexpr (std::is_same_v<BType, half>) {
            launch_bk128(std::integral_constant<int,2>{}, std::integral_constant<int,6>{}, 480);
        } else {
            launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,2>{},
                        std::integral_constant<int,6>{}, std::integral_constant<int,0>{}, std::false_type{}, 1, 480, false);
        }
    } else if (N <= 24) {
        if constexpr (std::is_same_v<BType, half>) {
            launch_bk128(std::integral_constant<int,3>{}, std::integral_constant<int,5>{}, 400);
        } else {
            launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,3>{},
                        std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::false_type{}, 1, 320, hmma_fused_ok);
        }
    } else if (N <= 32) {
        if constexpr (std::is_same_v<BType, half>) {
            launch_bk128(std::integral_constant<int,4>{}, std::integral_constant<int,5>{}, 320);
        } else {
            launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,4>{},
                        std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::true_type{}, 1, 320, hmma_fused_ok);
        }
    } else if (N <= 64) {
        static const int n64_mode = []() {
            const char * e = std::getenv("VOLTA_Q4K_N64_MODE");
            return e ? std::atoi(e) : 0;
        }();
        if constexpr (std::is_same_v<BType, half>) {
            if (n64_mode == 1 && (M % 32) == 0) {
                set_prefill_smem_carveout(ctx.device);
                int best_sp = nb_row;
                const int best_sk = exact_k ? 1 : pick_sk_v2(gm, 1, nb_row, M, N, 240, best_sp);
                if (best_sk == 1) {
                    volta_q4k_prefill_v3_128x64x32_kernel<3, 0><<<dim3(gm, 1), 128, 0, stream>>>(
                        dAR, dB, dC, M, N, K, nb_row, nb_row);
                } else {
                    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)best_sk * tot);
                    volta_q4k_prefill_v3_128x64x32_kernel<3, 1><<<dim3(gm, 1, best_sk), 128, 0, stream>>>(
                        dAR, dB, ws.get(), M, N, K, nb_row, best_sp);
                    launch_volta_q4k_reduce_sk(ws.get(), dC, tot, best_sk, stream);
                }
                return;
            }
        }
        if (n64_mode == 2) {
            if (N <= 48) {
                launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,3>{},
                            std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{}, 1, 160, hmma_fused_ok);
            } else {
                launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,4>{},
                            std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{}, 1, 160, false);
            }
        } else if (N <= 48) {
            launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,3>{},
                        std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{}, 1, 160, hmma_fused_ok);
        } else {
            launch_hmma(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,4>{},
                        std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{}, 1, 160, false);
        }
    } else {
        set_prefill_smem_carveout(ctx.device);
        auto pick_sk_p = [&](int gm_p, int gn_p, int slots, int & out_sp) -> int {
            int best_sk = 1, best_sp = nb_row;
            if (exact_k) {
                out_sp = nb_row;
                return 1;
            }
            const int base_blocks = gm_p * gn_p;
            const int sk_cap = (M <= 512) ? 6 : 3;
            const int sp_min = (M <= 512) ? 4 : 8;
            if (base_blocks < slots * 3) {
                float best_cost = (float)(((base_blocks + slots - 1) / slots) * nb_row);
                for (int sk = 2; sk <= sk_cap; ++sk) {
                    const int sp_c = (nb_row + sk - 1) / sk;
                    const int act  = (nb_row + sp_c - 1) / sp_c;
                    if (act != sk || sp_c < sp_min) continue;
                    if ((size_t)act * tot * sizeof(float) > 64ull * 1024 * 1024) continue;
                    const int waves = (base_blocks * act + slots - 1) / slots;
                    const float cost = (float)(waves * sp_c) + 1.5f;
                    if (cost < best_cost) { best_cost = cost; best_sk = act; best_sp = sp_c; }
                }
            }
            out_sp = best_sp;
            return best_sk;
        };
        if (volta_q4k_prefill_v3_enabled()) {
            const half * dBh = nullptr;
            ggml_cuda_pool_alloc<half> b_half_buf;
            if constexpr (std::is_same_v<BType, half>) {
                dBh = dB;
            } else {
                const int64_t nk = (int64_t)N * K;
                constexpr size_t B16_CACHE_MAX_ELEMS = 16777216ull;
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
                if (volta_q4k_b16_cache_enabled() && !capturing && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES &&
                        (size_t)nk <= B16_CACHE_MAX_ELEMS) {
                    volta_b16_cache_t & cache = g_b16_cache[ctx.device];
                    if (!cache.last_is_small && cache.buf != nullptr && cache.last_src1 == src1 && cache.last_data == dB &&
                            cache.last_N == N && cache.last_K == K) {
                        dBh = cache.buf;
                    } else {
                        if (cache.cap < (size_t)nk) {
                            if (cache.buf != nullptr) CUDA_CHECK(cudaFree(cache.buf));
                            cache.buf = nullptr;
                            cache.cap = 0;
                            CUDA_CHECK(cudaMalloc(&cache.buf, (size_t)nk * sizeof(half)));
                            cache.cap = (size_t)nk;
                        }
                        if ((nk & 3) == 0 && (reinterpret_cast<uintptr_t>(dB) & 15) == 0) {
                            const int64_t n4 = nk >> 2;
                            volta_f32_to_f16_vec4_kernel<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(dB, cache.buf, n4);
                        } else {
                            volta_f32_to_f16_scalar_kernel<<<(int)((nk + 255) / 256), 256, 0, stream>>>(dB, cache.buf, nk);
                        }
                        cache.last_src1  = src1;
                        cache.last_data  = dB;
                        cache.last_bytes = (size_t)nk * sizeof(float);
                        cache.last_N        = N;
                        cache.last_K        = K;
                        cache.last_is_small = false;
                        dBh = cache.buf;
                    }
                } else {
                    b_half_buf.alloc(ctx.pool(), (size_t)nk);
                    if ((nk & 3) == 0 && (reinterpret_cast<uintptr_t>(dB) & 15) == 0) {
                        const int64_t n4 = nk >> 2;
                        volta_f32_to_f16_vec4_kernel<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(dB, b_half_buf.get(), n4);
                    } else {
                        volta_f32_to_f16_scalar_kernel<<<(int)((nk + 255) / 256), 256, 0, stream>>>(dB, b_half_buf.get(), nk);
                    }
                    dBh = b_half_buf.get();
                }
            }
            const bool force_64 = (M <= 512) || (N <= 256 && M <= 6656 && K <= 6656);
            const int n_tail = (N > 128) ? (N % 128) : 0;
            const bool split_n = !force_64 && (N > 128) && (n_tail > 0) && (n_tail <= 64);
            if (force_64) {
                const int gn64 = (N + 63) / 64;
                int best_sp = nb_row;
                const int best_sk = pick_sk_p(gm, gn64, 240, best_sp);
                if (best_sk == 1) {
                    volta_q4k_prefill_v3_128x64x32_kernel<3, 0><<<dim3(gm, gn64), 128, 0, stream>>>(
                        dAR, dBh, dC, M, N, K, nb_row, nb_row);
                } else {
                    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)best_sk * tot);
                    volta_q4k_prefill_v3_128x64x32_kernel<3, 1><<<dim3(gm, gn64, best_sk), 128, 0, stream>>>(
                        dAR, dBh, ws.get(), M, N, K, nb_row, best_sp);
                    launch_volta_q4k_reduce_sk(ws.get(), dC, tot, best_sk, stream);
                }
            } else if (split_n) {
                // Hybrid split-N: run 77 TFLOPS 256x128x32 on N_main = (N/128)*128, and 128x64x32 ONLY on tail 1..64 cols!
                const int N_main = N - n_tail;
                const int64_t tot_main = (int64_t)M * N_main;
                const int gm256 = (M + 255) / 256;
                const int gn128 = N_main / 128;
                int best_sp_m = nb_row;
                const int best_sk_m = pick_sk_p(gm256, gn128, 80, best_sp_m);
                if (best_sk_m == 1) {
                    volta_q4k_prefill_v3_256x128x32_kernel<0><<<dim3(gm256, gn128), 256, 53248, stream>>>(
                        dAR, dBh, dC, M, N_main, K, nb_row, nb_row);
                } else {
                    ggml_cuda_pool_alloc<float> ws_m(ctx.pool(), (size_t)best_sk_m * tot_main);
                    volta_q4k_prefill_v3_256x128x32_kernel<1><<<dim3(gm256, gn128, best_sk_m), 256, 53248, stream>>>(
                        dAR, dBh, ws_m.get(), M, N_main, K, nb_row, best_sp_m);
                    launch_volta_q4k_reduce_sk(ws_m.get(), dC, tot_main, best_sk_m, stream);
                }
                const half * dBh_tail = dBh + (size_t)N_main * K;
                float * dC_tail = dC + (size_t)N_main * M;
                const int64_t tot_tail = (int64_t)M * n_tail;
                int best_sp_t = nb_row;
                const int best_sk_t = pick_sk_p(gm, 1, 240, best_sp_t);
                if (best_sk_t == 1) {
                    volta_q4k_prefill_v3_128x64x32_kernel<3, 0><<<dim3(gm, 1), 128, 0, stream>>>(
                        dAR, dBh_tail, dC_tail, M, n_tail, K, nb_row, nb_row);
                } else {
                    ggml_cuda_pool_alloc<float> ws_t(ctx.pool(), (size_t)best_sk_t * tot_tail);
                    volta_q4k_prefill_v3_128x64x32_kernel<3, 1><<<dim3(gm, 1, best_sk_t), 128, 0, stream>>>(
                        dAR, dBh_tail, ws_t.get(), M, n_tail, K, nb_row, best_sp_t);
                    launch_volta_q4k_reduce_sk(ws_t.get(), dC_tail, tot_tail, best_sk_t, stream);
                }
            } else {
                const int gm256 = (M + 255) / 256;
                const int gn128 = (N + 127) / 128;
                int best_sp = nb_row;
                const int best_sk = pick_sk_p(gm256, gn128, 80, best_sp);
                if (best_sk == 1) {
                    volta_q4k_prefill_v3_256x128x32_kernel<0><<<dim3(gm256, gn128), 256, 53248, stream>>>(
                        dAR, dBh, dC, M, N, K, nb_row, nb_row);
                } else {
                    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)best_sk * tot);
                    volta_q4k_prefill_v3_256x128x32_kernel<1><<<dim3(gm256, gn128, best_sk), 256, 53248, stream>>>(
                        dAR, dBh, ws.get(), M, N, K, nb_row, best_sp);
                    launch_volta_q4k_reduce_sk(ws.get(), dC, tot, best_sk, stream);
                }
            }
        } else {
            const int gn = (N + 127) / 128;
            int best_sp = nb_row;
            const int best_sk = pick_sk_p(gm, gn, 160, best_sp);
            if (best_sk == 1) {
                volta_q4k_prefill_128x128_v2_kernel<BType, 2, 0><<<dim3(gm, gn), 256, 0, stream>>>(
                    dAR, dB, dC, M, N, K, nb_row, nb_row);
            } else {
                ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)best_sk * tot);
                volta_q4k_prefill_128x128_v2_kernel<BType, 2, 1><<<dim3(gm, gn, best_sk), 256, 0, stream>>>(
                    dAR, dB, ws.get(), M, N, K, nb_row, best_sp);
                launch_volta_q4k_reduce_sk(ws.get(), dC, tot, best_sk, stream);
            }
        }
    }
}

template <typename BType>
static void dispatch_volta_q4k_unrepacked(
    ggml_backend_cuda_context & ctx,
    const block_q4_K * dA,
    const BType * dB,
    float * dC,
    int M, int N, int K, int nb_row,
    cudaStream_t stream)
{
    const int gm = (M + 127) / 128;
    const int64_t tot = (int64_t)M * N;
    int sp = nb_row;
    if (N <= 8) {
        const int gn = 1;
        const int actual_sk = pick_sk(gm, gn, nb_row, 240, sp);
        if (actual_sk == 1) {
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 1, 0, 3><<<dim3(gm, gn), 128, 0, stream>>>(dA, dB, dC, M, N, K, nb_row, nb_row);
        } else {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 1, 1, 3><<<dim3(gm, gn, actual_sk), 128, 0, stream>>>(dA, dB, ws.get(), M, N, K, nb_row, sp);
            volta_q4k_reduce_sk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(ws.get(), dC, tot, actual_sk);
        }
    } else if (N <= 16) {
        const int gn = 1;
        const int actual_sk = pick_sk(gm, gn, nb_row, 240, sp);
        if (actual_sk == 1) {
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 2, 0, 3><<<dim3(gm, gn), 128, 0, stream>>>(dA, dB, dC, M, N, K, nb_row, nb_row);
        } else {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 2, 1, 3><<<dim3(gm, gn, actual_sk), 128, 0, stream>>>(dA, dB, ws.get(), M, N, K, nb_row, sp);
            volta_q4k_reduce_sk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(ws.get(), dC, tot, actual_sk);
        }
    } else if (N <= 24 || (N > 32 && N <= 48)) {
        const int gn = (N + 23) / 24;
        const int actual_sk = pick_sk(gm, gn, nb_row, 160, sp);
        if (actual_sk == 1) {
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 3, 0, 2><<<dim3(gm, gn), 128, 0, stream>>>(dA, dB, dC, M, N, K, nb_row, nb_row);
        } else {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 3, 1, 2><<<dim3(gm, gn, actual_sk), 128, 0, stream>>>(dA, dB, ws.get(), M, N, K, nb_row, sp);
            volta_q4k_reduce_sk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(ws.get(), dC, tot, actual_sk);
        }
    } else {
        const int gn = (N + 31) / 32;
        const int actual_sk = pick_sk(gm, gn, nb_row, 160, sp);
        if (actual_sk == 1) {
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 4, 0, 2><<<dim3(gm, gn), 128, 0, stream>>>(dA, dB, dC, M, N, K, nb_row, nb_row);
        } else {
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);
            volta_q4k_coal_hmma_f16_kernel<BType, 4, 4, 1, 2><<<dim3(gm, gn, actual_sk), 128, 0, stream>>>(dA, dB, ws.get(), M, N, K, nb_row, sp);
            volta_q4k_reduce_sk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(ws.get(), dC, tot, actual_sk);
        }
    }
}

static const half * volta_q4k_get_small_b16(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src1,
    int N, int K,
    cudaStream_t stream,
    ggml_cuda_pool_alloc<half> & fallback_buf)
{
    const int64_t nk = (int64_t)N * K;
    const int64_t nk4 = nk >> 2;
    const float * dB = reinterpret_cast<const float *>(src1->data);

    if (volta_q4k_b16_cache_enabled() &&
            ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES &&
            stream == ctx.stream(ctx.device, 0) &&
            (size_t)nk <= volta_b16_cache_t::SMALL_CAP) {
        volta_b16_cache_t & cache = g_b16_cache[ctx.device];
        if (cache.small_buf == nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
            if (!capturing) {
                CUDA_CHECK(cudaMalloc(&cache.small_buf, volta_b16_cache_t::SMALL_CAP * sizeof(half)));
            }
        }
        if (cache.small_buf != nullptr) {
            if (cache.last_is_small && cache.last_src1 == src1 && cache.last_data == dB &&
                    cache.last_N == N && cache.last_K == K) {
                return cache.small_buf;
            }
            volta_f32_to_f16_vec4_kernel<<<(int)((nk4 + 255) / 256), 256, 0, stream>>>(dB, cache.small_buf, nk4);
            cache.last_src1     = src1;
            cache.last_data     = dB;
            cache.last_bytes    = (size_t)nk * sizeof(float);
            cache.last_N        = N;
            cache.last_K        = K;
            cache.last_is_small = true;
            return cache.small_buf;
        }
    }

    fallback_buf.alloc(ctx.pool(), (size_t)nk);
    volta_f32_to_f16_vec4_kernel<<<(int)((nk4 + 255) / 256), 256, 0, stream>>>(dB, fallback_buf.get(), nk4);
    return fallback_buf.get();
}

void ggml_cuda_mul_mat_volta_q4k(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst)
{
    cudaStream_t stream = ctx.stream();
    const int M = (int)src0->ne[1];
    const int K = (int)src0->ne[0];
    const int N = (int)(src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const int nb_row = K / QK_K;
    float * dC = reinterpret_cast<float *>(dst->data);

    if (ensure_repacked(ctx, src0, stream)) {
        const tile_q4k_r32 * dAR = reinterpret_cast<const tile_q4k_r32 *>(src0->data);
        if (src1->type == GGML_TYPE_F16) {
            dispatch_volta_q4k_repacked<half>(ctx, src1, dAR, reinterpret_cast<const half *>(src1->data), dC, M, N, K, nb_row, stream);
        } else if (N >= 1 && N <= 64 && (K & 7) == 0) {
            ggml_cuda_pool_alloc<half> b_half;
            const half * dBh = volta_q4k_get_small_b16(ctx, src1, N, K, stream, b_half);
            dispatch_volta_q4k_repacked<half>(ctx, src1, dAR, dBh, dC, M, N, K, nb_row, stream);
        } else {
            dispatch_volta_q4k_repacked<float>(ctx, src1, dAR, reinterpret_cast<const float *>(src1->data), dC, M, N, K, nb_row, stream);
        }
        return;
    }

    const block_q4_K * dA = reinterpret_cast<const block_q4_K *>(src0->data);
    if (src1->type == GGML_TYPE_F16) {
        dispatch_volta_q4k_unrepacked<half>(ctx, dA, reinterpret_cast<const half *>(src1->data), dC, M, N, K, nb_row, stream);
    } else {
        dispatch_volta_q4k_unrepacked<float>(ctx, dA, reinterpret_cast<const float *>(src1->data), dC, M, N, K, nb_row, stream);
    }
}

bool ggml_cuda_volta_bf16_ensure_f16(const ggml_tensor * src0, int cc, cudaStream_t stream) {
    if (src0 == nullptr || src0->data == nullptr) {
        return false;
    }
    if (ggml_cuda_volta_bf16_is_f16(src0->data)) {
        return true;
    }
    static int inplace_en = -1;
    static int as_f16_en  = -1;
    if (inplace_en < 0) {
        const char * e1 = std::getenv("VOLTA_BF16_INPLACE_F16");
        const char * e2 = std::getenv("VOLTA_BF16_AS_F16");
        inplace_en = (e1 && e1[0] == '0') ? 0 : 1;
        as_f16_en  = (e2 && e2[0] == '0') ? 0 : 1;
    }
    if (!inplace_en || !as_f16_en || cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 || src0->view_src != nullptr || !ggml_is_contiguous(src0)) {
        return false;
    }
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (std::strncmp(src0->name, "token_embd", 10) == 0 ||
            std::strstr(src0->name, "predecessor") != nullptr ||
            std::strstr(src0->name, "successor") != nullptr) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    const int64_t n = ggml_nelements(src0);
    if (n <= 0) {
        return false;
    }
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(src0->data) & 7) == 0) {
        const int64_t n4 = n >> 2;
        volta_bf16_to_f16_inplace_v4_kernel<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<uint2 *>(src0->data), n4);
    } else {
        volta_bf16_to_f16_inplace_scalar_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<uint16_t *>(src0->data), n);
    }
    {
        std::lock_guard<std::mutex> lock(g_bf16_mutex);
        g_bf16_f16_map[src0->data] = volta_bf16_f16_entry{src0->data, (size_t)n * sizeof(uint16_t)};
        g_bf16_f16_count.store(g_bf16_f16_map.size(), std::memory_order_relaxed);
    }
    return true;
}


// ---------------------------------------------------------------------------
// Iter 12: Warp-split fused repacked Volta Q4_K gate + up + SwiGLU (BM=64, sk=1)
//   Reuses Bs SMEM for s_gate (0 extra SMEM), 0.000e+00 max diff vs sk=1 unfused
// ---------------------------------------------------------------------------
__device__ __forceinline__ float volta_q4k_silu(float x) {
    return x / (1.0f + expf(-x));
}

template <typename BType>
__global__ void __launch_bounds__(128, 8)
volta_q4k_repacked_dp4a_swiglu_kernel(
    const tile_q4k_r32 * __restrict__ A_gate,
    const tile_q4k_r32 * __restrict__ A_up,
    const BType * __restrict__ B,
    float * __restrict__ C,
    int M, int K, int nb_row)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int wm = warp_id & 1, is_up = warp_id >> 1;
    const int m_tile = blockIdx.x * 2 + wm;

    __shared__ int32_t sBq[2][8][8];
    __shared__ float   sBd[2][8];
    __shared__ float   sBsum[2][8];
    __shared__ float   s_gate[2][32];

    const bool valid_m = (m_tile < (M / 32));
    const tile_q4k_r32 * tbase = (is_up ? A_up : A_gate) + (int64_t)m_tile * nb_row;
    auto quantize_B_sb = [&](int stage, int sb) {
        const int kb = sb * QK_K;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = warp_id + p * 4;
            float v;
            if constexpr (std::is_same_v<BType, half>) {
                v = __half2float(__ldg(B + kb + j * 32 + lane));
            } else {
                v = __ldg(B + kb + j * 32 + lane);
            }
            float amax = fabsf(v), sum = v;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                sum += __shfl_xor_sync(0xffffffffu, sum, mask);
            }
            const float d_b = amax * (1.0f / 127.0f), inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qv = __float2int_rn(v * inv_d);
            const uint32_t b0 = (uint32_t)(qv & 0xFF);
            const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
            if ((lane & 3) == 0) sBq[stage][j][lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            if (lane == 0) { sBd[stage][j] = d_b; sBsum[stage][j] = sum; }
        }
    };
    float acc = 0.0f;
    int stage = 0;
    quantize_B_sb(0, 0);
    __syncthreads();
    for (int sb = 0; sb < nb_row; ++sb) {
        const bool has_next = (sb + 1 < nb_row);
        if (has_next) quantize_B_sb(stage ^ 1, sb + 1);
        if (valid_m) {
            const tile_q4k_r32 * t = tbase + sb;
            const uint4 hdr = __ldg(&t->hdr[lane]);
            const half2 dm = *reinterpret_cast<const half2 *>(&hdr.x);
            const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
            auto do_il = [&](auto IL_tag) {
                constexpr int il = decltype(IL_tag)::value;
                uint8_t sl, ml, sh, mh;
                volta_q4k_get_scale_min_reg<il>(hdr, sl, ml, sh, mh);
                const uint4 q0 = __ldg(&t->q[il][0][lane]), q1 = __ldg(&t->q[il][1][lane]);
                const int32_t * bl = sBq[stage][2 * il + 0], * bh = sBq[stage][2 * il + 1];
                int lo = 0, hi = 0;
                lo = __dp4a((int)(q0.x & 0x0F0F0F0Fu), bl[0], lo); lo = __dp4a((int)(q0.y & 0x0F0F0F0Fu), bl[1], lo);
                lo = __dp4a((int)(q0.z & 0x0F0F0F0Fu), bl[2], lo); lo = __dp4a((int)(q0.w & 0x0F0F0F0Fu), bl[3], lo);
                lo = __dp4a((int)(q1.x & 0x0F0F0F0Fu), bl[4], lo); lo = __dp4a((int)(q1.y & 0x0F0F0F0Fu), bl[5], lo);
                lo = __dp4a((int)(q1.z & 0x0F0F0F0Fu), bl[6], lo); lo = __dp4a((int)(q1.w & 0x0F0F0F0Fu), bl[7], lo);
                hi = __dp4a((int)((q0.x >> 4) & 0x0F0F0F0Fu), bh[0], hi); hi = __dp4a((int)((q0.y >> 4) & 0x0F0F0F0Fu), bh[1], hi);
                hi = __dp4a((int)((q0.z >> 4) & 0x0F0F0F0Fu), bh[2], hi); hi = __dp4a((int)((q0.w >> 4) & 0x0F0F0F0Fu), bh[3], hi);
                hi = __dp4a((int)((q1.x >> 4) & 0x0F0F0F0Fu), bh[4], hi); hi = __dp4a((int)((q1.y >> 4) & 0x0F0F0F0Fu), bh[5], hi);
                hi = __dp4a((int)((q1.z >> 4) & 0x0F0F0F0Fu), bh[6], hi); hi = __dp4a((int)((q1.w >> 4) & 0x0F0F0F0Fu), bh[7], hi);
                acc += (dall * (float)sl) * (sBd[stage][2 * il + 0] * (float)lo) - (dmin * (float)ml) * sBsum[stage][2 * il + 0];
                acc += (dall * (float)sh) * (sBd[stage][2 * il + 1] * (float)hi) - (dmin * (float)mh) * sBsum[stage][2 * il + 1];
            };
            do_il(std::integral_constant<int,0>{});
            do_il(std::integral_constant<int,1>{});
            do_il(std::integral_constant<int,2>{});
            do_il(std::integral_constant<int,3>{});
        }
        if (has_next) { __syncthreads(); stage ^= 1; }
    }
    if (!is_up && valid_m) s_gate[wm][lane] = acc;
    __syncthreads();
    if (is_up && valid_m) {
        const int row = m_tile * 32 + volta_q4k_r_in_warp(lane);
        C[row] = volta_q4k_silu(s_gate[wm][lane]) * acc;
    }
#else
    GGML_UNUSED_VARS(A_gate, A_up, B, C, M, K, nb_row);
#endif
}

template <typename BType, int WARPS_N, int WTILES_N, int MIN_BLK, int PREFETCH_Q = 0, bool PIPE_B = false>
__global__ void __launch_bounds__(4 * WARPS_N * 32, MIN_BLK)
volta_q4k_repacked_hmma_swiglu_kernel(
    const tile_q4k_r32 * __restrict__ A_gate,
    const tile_q4k_r32 * __restrict__ A_up,
    const BType * __restrict__ B,
    float * __restrict__ C,
    int M, int N, int K, int nb_row)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int NWARPS = 4 * WARPS_N;
    constexpr int BN_W = WTILES_N * 8;
    constexpr int BN = WARPS_N * BN_W;
    constexpr int BS_STRIDE = 32 + 4;
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;
    const int wm = warp_id & 1;
    const int is_up = (warp_id >> 1) & 1;
    const int wn = warp_id >> 2;
    const int m_tile = blockIdx.x * 2 + wm;
    const int n_block = blockIdx.y * BN;

    __shared__ half2 Bs[2][BN][BS_STRIDE];
    const int b_row_lane = ((lane >> 4) * 4) + (lane & 3);
    const bool valid_m = (m_tile < (M / 32));
    const tile_q4k_r32 * tbase = (is_up ? A_up : A_gate) + (int64_t)m_tile * nb_row;

    float acc[WTILES_N][8];
    #pragma unroll
    for (int j = 0; j < WTILES_N; ++j)
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc[j][l] = 0.0f;

    const int n_valid = max(0, min(BN, N - n_block));
    if (n_valid < BN) {
        for (int idx = tid; idx < (BN - n_valid) * 16; idx += NWARPS * 32) {
            const int n_loc = n_valid + (idx >> 4), k_f4 = idx & 15;
            Bs[0][n_loc][k_f4*2+0] = __float2half2_rn(0.0f); Bs[0][n_loc][k_f4*2+1] = __float2half2_rn(0.0f);
            Bs[1][n_loc][k_f4*2+0] = __float2half2_rn(0.0f); Bs[1][n_loc][k_f4*2+1] = __float2half2_rn(0.0f);
        }
    }
    const int valid_q4 = n_valid * 16;
    const int valid_u4 = n_valid * 8;
    auto load_B_chunk = [&](int stage, int sb, int il) {
        const int k_base = sb * QK_K + il * 64;
        if constexpr (std::is_same_v<BType, half>) {
            for (int idx = tid; idx < valid_u4; idx += NWARPS * 32) {
                const int n_loc = idx >> 3, k_u4 = idx & 7, n = n_block + n_loc;
                *reinterpret_cast<uint4 *>(&Bs[stage][n_loc][k_u4 * 4]) =
                    __ldg(reinterpret_cast<const uint4 *>(B + (int64_t)n * K + k_base + k_u4 * 8));
            }
        } else {
            for (int idx = tid; idx < valid_q4; idx += NWARPS * 32) {
                const int n_loc = idx >> 4, k_f4 = idx & 15, n = n_block + n_loc;
                const float4 v = __ldg(reinterpret_cast<const float4 *>(B + (int64_t)n * K + k_base + k_f4 * 4));
                Bs[stage][n_loc][k_f4 * 2 + 0] = __floats2half2_rn(v.x, v.y);
                Bs[stage][n_loc][k_f4 * 2 + 1] = __floats2half2_rn(v.z, v.w);
            }
        }
    };
    auto mma_pair_pipe = [&](int stage, uint32_t w0, uint32_t w1, int b_col, int shift, half2 d_v, half2 nm_v) {
        half2 a[4];
        volta_q4k_unpack_u64_a4(w0, w1, shift, d_v, nm_v, a);
        const int nb_base = wn * BN_W + b_row_lane;
        if constexpr (PIPE_B && WTILES_N >= 2) {
            half2 b_cur[4], b_nxt[4];
            *reinterpret_cast<uint4 *>(b_cur) = *reinterpret_cast<const uint4 *>(&Bs[stage][nb_base][b_col]);
            #pragma unroll
            for (int j = 0; j < WTILES_N; ++j) {
                if (j + 1 < WTILES_N) *reinterpret_cast<uint4 *>(b_nxt) = *reinterpret_cast<const uint4 *>(&Bs[stage][nb_base + (j + 1) * 8][b_col]);
                volta_mma_m8n8k4_k8(acc[j], a, b_cur);
                if (j + 1 < WTILES_N) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) b_cur[t] = b_nxt[t];
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < WTILES_N; ++j) {
                half2 b[4];
                *reinterpret_cast<uint4 *>(b) = *reinterpret_cast<const uint4 *>(&Bs[stage][nb_base + j * 8][b_col]);
                volta_mma_m8n8k4_k8(acc[j], a, b);
            }
        }
    };
    load_B_chunk(0, 0, 0);
    uint4 hdr_cur = make_uint4(0,0,0,0), q0_cur = make_uint4(0,0,0,0), q1_cur = make_uint4(0,0,0,0);
    if (valid_m) {
        hdr_cur = __ldg(&tbase[0].hdr[lane]);
        if constexpr (PREFETCH_Q) {
            q0_cur = __ldg(&tbase[0].q[0][0][lane]);
            q1_cur = __ldg(&tbase[0].q[0][1][lane]);
        }
    }
    __syncthreads();
    for (int sb = 0; sb < nb_row; ++sb) {
        const half2 dm = *reinterpret_cast<const half2 *>(&hdr_cur.x);
        const float dall = __half2float(__low2half(dm)), dmin = __half2float(__high2half(dm));
        const bool has_next_sb = (sb + 1 < nb_row);
        uint4 hdr_next = hdr_cur;
        auto do_il = [&](auto IL_tag) {
            constexpr int il = decltype(IL_tag)::value;
            const int stage = il & 1, next_stage = stage ^ 1;
            const bool has_next = (il < 3) || has_next_sb;
            const int next_sb = (il < 3) ? sb : (sb + 1), next_il = (il + 1) & 3;
            uint4 q0_use, q1_use, q0_next = make_uint4(0,0,0,0), q1_next = make_uint4(0,0,0,0);
            if constexpr (PREFETCH_Q) { q0_use = q0_cur; q1_use = q1_cur; }
            else if (valid_m) { q0_use = __ldg(&tbase[sb].q[il][0][lane]); q1_use = __ldg(&tbase[sb].q[il][1][lane]); }
            else { q0_use = make_uint4(0,0,0,0); q1_use = make_uint4(0,0,0,0); }
            if (has_next) {
                load_B_chunk(next_stage, next_sb, next_il);
                if (valid_m) {
                    if (il == 3) hdr_next = __ldg(&tbase[next_sb].hdr[lane]);
                    if constexpr (PREFETCH_Q) {
                        q0_next = __ldg(&tbase[next_sb].q[next_il][0][lane]);
                        q1_next = __ldg(&tbase[next_sb].q[next_il][1][lane]);
                    }
                }
            }
            uint8_t sl, ml, sh, mh;
            volta_q4k_get_scale_min_reg<il>(hdr_cur, sl, ml, sh, mh);
            const half2 dl = __float2half2_rn(dall * sl), nml = __float2half2_rn(-dmin * ml);
            const half2 dh = __float2half2_rn(dall * sh), nmh = __float2half2_rn(-dmin * mh);
            mma_pair_pipe(stage, q0_use.x, q0_use.y,  0, 0, dl, nml); mma_pair_pipe(stage, q0_use.z, q0_use.w,  4, 0, dl, nml);
            mma_pair_pipe(stage, q1_use.x, q1_use.y,  8, 0, dl, nml); mma_pair_pipe(stage, q1_use.z, q1_use.w, 12, 0, dl, nml);
            mma_pair_pipe(stage, q0_use.x, q0_use.y, 16, 4, dh, nmh); mma_pair_pipe(stage, q0_use.z, q0_use.w, 20, 4, dh, nmh);
            mma_pair_pipe(stage, q1_use.x, q1_use.y, 24, 4, dh, nmh); mma_pair_pipe(stage, q1_use.z, q1_use.w, 28, 4, dh, nmh);
            if (has_next) {
                __syncthreads();
                if constexpr (PREFETCH_Q) { q0_cur = q0_next; q1_cur = q1_next; }
            }
        };
        do_il(std::integral_constant<int,0>{});
        do_il(std::integral_constant<int,1>{});
        do_il(std::integral_constant<int,2>{});
        do_il(std::integral_constant<int,3>{});
        if (has_next_sb) hdr_cur = hdr_next;
    }

    __syncthreads();
    static_assert(64 * (BN + 1) * sizeof(float) <= sizeof(Bs), "s_gate must fit in Bs");
    auto s_gate = reinterpret_cast<float (*)[BN + 1]>(Bs);
    const int i_base = (((lane & 15) >> 2) * 8) + ((lane >> 4) * 4) + (lane & 1), j_base = (lane & 2);
    if (!is_up && valid_m) {
        #pragma unroll
        for (int j = 0; j < WTILES_N; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_gate[wm * 32 + i_base + (l & 2)][wn * BN_W + j * 8 + j_base + (l & 5)] = acc[j][l];
            }
    }
    __syncthreads();
    if (is_up && valid_m) {
        #pragma unroll
        for (int j = 0; j < WTILES_N; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int col = wn * BN_W + j * 8 + j_base + (l & 5);
                const int m = m_tile * 32 + i_base + (l & 2);
                const int n = n_block + col;
                if (m < M && n < N) {
                    const float g = s_gate[wm * 32 + i_base + (l & 2)][col];
                    C[(int64_t)n * M + m] = volta_q4k_silu(g) * acc[j][l];
                }
            }
    }
#else
    GGML_UNUSED_VARS(A_gate, A_up, B, C, M, N, K, nb_row);
#endif
}

static inline bool volta_q4k_fused_swiglu_enabled() {
    static int en = -1;
    if (en < 0) {
        const char * e = std::getenv("VOLTA_Q4K_FUSED_SWIGLU");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0;
}

bool ggml_cuda_should_use_volta_q4k_swiglu(
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    int cc)
{
    if (!volta_q4k_fused_swiglu_enabled() || volta_rl_exact_k_enabled() || cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (gate_w == nullptr || up_w == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (gate_w->type != GGML_TYPE_Q4_K || up_w->type != GGML_TYPE_Q4_K ||
            !ggml_are_same_shape(gate_w, up_w) || !ggml_are_same_stride(gate_w, up_w)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t M = gate_w->ne[1];
    const int64_t K = gate_w->ne[0];
    const int64_t N = src1->ne[1];
    if (K % QK_K != 0 || M % 64 != 0 || M < 10240) {
        return false;
    }
    // Microbench-verified winning ranges (bench_volta_swiglu.cu):
    //   N=1 (-9.4%), N<=8 (-6.7%), N<=16 (-2.5%), N<=24 (-11.4%), N<=32 (-8.4%), 49<=N<=64 (-1.7%)
    const bool n_ok = (N >= 1 && N <= 32) || (N >= 49 && N <= 64);
    if (!n_ok) {
        return false;
    }
    const bool g_ok = ggml_cuda_volta_q4k_is_repacked(gate_w->data, nullptr, nullptr) || ggml_cuda_volta_q4k_can_repack(gate_w, cc);
    const bool u_ok = ggml_cuda_volta_q4k_is_repacked(up_w->data, nullptr, nullptr)   || ggml_cuda_volta_q4k_can_repack(up_w, cc);
    return g_ok && u_ok;
}

template <typename BType>
static void dispatch_volta_q4k_swiglu(
    const tile_q4k_r32 * dG,
    const tile_q4k_r32 * dU,
    const BType * dB,
    float * dC,
    int M, int N, int K, int nb_row,
    cudaStream_t stream)
{
    const int gm = M / 64;
    if (N == 1) {
        if constexpr (std::is_same_v<BType, half>) {
            set_bk128_smem_carveout(ggml_cuda_get_device());
            volta_q4k_repacked_hmma_swiglu_bk128_kernel<1, 8><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        } else {
            volta_q4k_repacked_dp4a_swiglu_kernel<BType><<<gm, 128, 0, stream>>>(dG, dU, dB, dC, M, K, nb_row);
        }
    } else if (N <= 8) {
        if constexpr (std::is_same_v<BType, half>) {
            set_bk128_smem_carveout(ggml_cuda_get_device());
            volta_q4k_repacked_hmma_swiglu_bk128_kernel<1, 8><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        } else {
            volta_q4k_repacked_hmma_swiglu_kernel<BType, 1, 1, 6, 0, false><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        }
    } else if (N <= 16) {
        if constexpr (std::is_same_v<BType, half>) {
            set_bk128_smem_carveout(ggml_cuda_get_device());
            volta_q4k_repacked_hmma_swiglu_bk128_kernel<2, 6><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        } else {
            volta_q4k_repacked_hmma_swiglu_kernel<BType, 1, 2, 6, 0, false><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        }
    } else if (N <= 24) {
        if constexpr (std::is_same_v<BType, half>) {
            set_bk128_smem_carveout(ggml_cuda_get_device());
            volta_q4k_repacked_hmma_swiglu_bk128_kernel<3, 5><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        } else {
            volta_q4k_repacked_hmma_swiglu_kernel<BType, 1, 3, 4, 0, false><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        }
    } else if (N <= 32) {
        if constexpr (std::is_same_v<BType, half>) {
            set_bk128_smem_carveout(ggml_cuda_get_device());
            volta_q4k_repacked_hmma_swiglu_bk128_kernel<4, 4><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        } else {
            volta_q4k_repacked_hmma_swiglu_kernel<BType, 1, 4, 4, 1, true><<<dim3(gm, 1), 128, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
        }
    } else {
        volta_q4k_repacked_hmma_swiglu_kernel<BType, 2, 4, 2, 0, false><<<dim3(gm, 1), 256, 0, stream>>>(dG, dU, dB, dC, M, N, K, nb_row);
    }
}

static bool volta_q4k_fused_qgkv_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = std::getenv("VOLTA_Q4K_FUSED_QGKV");
        enabled = (e && e[0] == 0) ? 0 : 1;
    }
    return enabled != 0;
}

bool ggml_cuda_should_use_volta_q4k_multi_mm(
    const ggml_tensor * const * src0s,
    const ggml_tensor * src1,
    int n_mats,
    int cc)
{
    if (!volta_q4k_fused_qgkv_enabled() || cc != GGML_CUDA_CC_VOLTA) return false;
    if (n_mats < 3 || n_mats > 4 || src1 == nullptr) return false;
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
    if (!ggml_is_contiguous(src1) || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    const int K = (int)src1->ne[0];
    const int N = (int)src1->ne[1];
    if (N < 2 || N > 32 || (K % QK_K) != 0 || (K & 7) != 0 || K < QK_K * 2) return false;
    int M_tot = 0;
    for (int i = 0; i < n_mats; ++i) {
        const ggml_tensor * w = src0s[i];
        if (w == nullptr || w->type != GGML_TYPE_Q4_K || !ggml_is_contiguous(w)) return false;
        if (w->ne[0] != K || w->ne[2] != 1 || w->ne[3] != 1) return false;
        if ((w->ne[1] % 128) != 0 || w->ne[1] < 128) return false;
        if (!ggml_cuda_volta_q4k_can_repack(w, cc)) return false;
        M_tot += (int)w->ne[1];
    }
    return M_tot >= 1024;
}

bool ggml_cuda_mul_mat_volta_q4k_multi_mm(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * const * src0s,
    const ggml_tensor * src1,
    ggml_tensor * const * dsts,
    int n_mats)
{
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < n_mats; ++i) {
        if (!ensure_repacked(ctx, src0s[i], stream)) return false;
    }
    const int K = (int)src1->ne[0];
    const int N = (int)src1->ne[1];
    const int nb_row = K / QK_K;
    const tile_q4k_r32 * A0 = reinterpret_cast<const tile_q4k_r32 *>(src0s[0]->data);
    const tile_q4k_r32 * A1 = reinterpret_cast<const tile_q4k_r32 *>(src0s[1]->data);
    const tile_q4k_r32 * A2 = reinterpret_cast<const tile_q4k_r32 *>(src0s[2]->data);
    const tile_q4k_r32 * A3 = (n_mats == 4) ? reinterpret_cast<const tile_q4k_r32 *>(src0s[3]->data) : A2;
    float * C0 = reinterpret_cast<float *>(dsts[0]->data);
    float * C1 = reinterpret_cast<float *>(dsts[1]->data);
    float * C2 = reinterpret_cast<float *>(dsts[2]->data);
    float * C3 = (n_mats == 4) ? reinterpret_cast<float *>(dsts[3]->data) : C2;
    const int M0 = (int)src0s[0]->ne[1];
    const int M1 = (int)src0s[1]->ne[1];
    const int M2 = (int)src0s[2]->ne[1];
    const int M3 = (n_mats == 4) ? (int)src0s[3]->ne[1] : 0;
    const int M_tot = M0 + M1 + M2 + M3;
    const int gm = M_tot >> 7;

    ggml_cuda_pool_alloc<half> b_half;
    const half * dBh = (src1->type == GGML_TYPE_F16)
        ? reinterpret_cast<const half *>(src1->data)
        : volta_q4k_get_small_b16(ctx, src1, N, K, stream, b_half);

    set_bk128_smem_carveout(ctx.device);

    const int slots = (N <= 8) ? 640 : (N <= 16) ? 480 : (N <= 24) ? 400 : 320;
    int sp = nb_row;
    int actual_sk = volta_rl_exact_k_enabled() ? 1 : pick_sk_v2(gm, 1, nb_row, M_tot, N, slots, sp);
    // For N=32, gm=68, nb_row=26: pick_sk_v2 with slots=320 picks sk=5 (4.70ms)!
    // Ensure actual_sk >= 1 (ws holds actual_sk * N * M_tot floats)
    const int64_t tot = (int64_t)N * M_tot;
    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t)actual_sk * tot);

    if (N <= 8) {
        volta_q4k_repacked_hmma_bk128_multi4_kernel<1, 8><<<dim3(gm, 1, actual_sk), 128, 0, stream>>>(
            A0, A1, A2, A3, dBh, ws.get(), M0, M1, M2, M3, N, K, nb_row, sp);
    } else if (N <= 16) {
        volta_q4k_repacked_hmma_bk128_multi4_kernel<2, 6><<<dim3(gm, 1, actual_sk), 128, 0, stream>>>(
            A0, A1, A2, A3, dBh, ws.get(), M0, M1, M2, M3, N, K, nb_row, sp);
    } else if (N <= 24) {
        volta_q4k_repacked_hmma_bk128_multi4_kernel<3, 5><<<dim3(gm, 1, actual_sk), 128, 0, stream>>>(
            A0, A1, A2, A3, dBh, ws.get(), M0, M1, M2, M3, N, K, nb_row, sp);
    } else {
        volta_q4k_repacked_hmma_bk128_multi4_kernel<4, 4><<<dim3(gm, 1, actual_sk), 128, 0, stream>>>(
            A0, A1, A2, A3, dBh, ws.get(), M0, M1, M2, M3, N, K, nb_row, sp);
    }
    const int64_t tot4 = tot >> 2;
    volta_q4k_reduce_sk_multi4_f4_kernel<<<(int)((tot4 + 255) / 256), 256, 0, stream>>>(
        ws.get(), C0, C1, C2, C3, M0, M1, M2, M3, N, actual_sk);
    return true;
}

bool ggml_cuda_mul_mat_volta_q4k_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    ggml_tensor * dst)
{
    cudaStream_t stream = ctx.stream();
    if (!ensure_repacked(ctx, gate_w, stream) || !ensure_repacked(ctx, up_w, stream)) {
        return false;
    }
    ggml_cuda_volta_q4k_invalidate_b16_ptr(ctx.device, dst->data);
    const int M = (int)gate_w->ne[1];
    const int K = (int)gate_w->ne[0];
    const int N = (int)src1->ne[1];
    const int nb_row = K / QK_K;
    const tile_q4k_r32 * dG = reinterpret_cast<const tile_q4k_r32 *>(gate_w->data);
    const tile_q4k_r32 * dU = reinterpret_cast<const tile_q4k_r32 *>(up_w->data);
    float * dC = reinterpret_cast<float *>(dst->data);
    if (src1->type == GGML_TYPE_F16) {
        dispatch_volta_q4k_swiglu<half>(dG, dU, reinterpret_cast<const half *>(src1->data), dC, M, N, K, nb_row, stream);
    } else if (N >= 1 && N <= 64 && (K & 7) == 0) {
        ggml_cuda_pool_alloc<half> b_half;
        const half * dBh = volta_q4k_get_small_b16(ctx, src1, N, K, stream, b_half);
        dispatch_volta_q4k_swiglu<half>(dG, dU, dBh, dC, M, N, K, nb_row, stream);
    } else {
        dispatch_volta_q4k_swiglu<float>(dG, dU, reinterpret_cast<const float *>(src1->data), dC, M, N, K, nb_row, stream);
    }
    return true;
}

#else

bool ggml_cuda_should_use_volta_q4k_swiglu(
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    int cc)
{
    GGML_UNUSED_VARS(gate_w, up_w, src1, dst, cc);
    return false;
}

bool ggml_cuda_should_use_volta_q4k_multi_mm(
    const ggml_tensor * const *, const ggml_tensor *, int, int) { return false; }

bool ggml_cuda_mul_mat_volta_q4k_multi_mm(
    ggml_backend_cuda_context &, const ggml_tensor * const *, const ggml_tensor *, ggml_tensor * const *, int) { return false; }

bool ggml_cuda_mul_mat_volta_q4k_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    ggml_tensor * dst)
{
    GGML_UNUSED_VARS(ctx, gate_w, up_w, src1, dst);
    return false;
}

bool ggml_cuda_volta_bf16_ensure_f16(const ggml_tensor * src0, int cc, cudaStream_t stream) {
    GGML_UNUSED_VARS(src0, cc, stream);
    return false;
}

void ggml_cuda_mul_mat_volta_q4k(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst)
{
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("fatal error: volta q4k kernel unavailable");
}

#endif


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_volta_q4k_ensure_repacked(
    ggml_backend_t backend,
    const ggml_tensor * src0)
{
    if (!backend || !src0) return false;
    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    cudaSetDevice(ctx->device);
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (cc != GGML_CUDA_CC_VOLTA) {
        // On Ampere/Hopper/Blackwell (cc >= 800, e.g. sm_120 G4): NEVER repack in-place!
        // Keep raw GGML block_q4_K intact for native sm_120 MMQ forward + sm80_q4k_* Baton backward.
        return (src0->type == GGML_TYPE_Q4_K && (src0->ne[0] % QK_K) == 0);
    }
    return ensure_repacked(*ctx, src0, ctx->stream());
}

void ggml_cuda_volta_q4k_fwd_exact_k_f16(
    const void * W_repacked,
    const half * X_f16,
    float * Y_f32,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (!W_repacked || !X_f16 || !Y_f32 || M <= 0 || N <= 0 || K <= 0) return;
    int dev = 0;
    cudaGetDevice(&dev);
    const tile_q4k_r32 * dAR = reinterpret_cast<const tile_q4k_r32 *>(W_repacked);
    const int nb_row = K / QK_K;
    const int gm = (M + 127) / 128;

    if (N <= 8) {
        set_bk128_smem_carveout(dev);
        volta_q4k_repacked_hmma_bk128_kernel<1, 8, 0><<<dim3(gm, 1), 128, 0, stream>>>(
            dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
    } else if (N <= 16) {
        set_bk128_smem_carveout(dev);
        volta_q4k_repacked_hmma_bk128_kernel<2, 6, 0><<<dim3(gm, 1), 128, 0, stream>>>(
            dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
    } else if (N <= 24) {
        set_bk128_smem_carveout(dev);
        volta_q4k_repacked_hmma_bk128_kernel<3, 5, 0><<<dim3(gm, 1), 128, 0, stream>>>(
            dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
    } else if (N <= 32) {
        set_bk128_smem_carveout(dev);
        volta_q4k_repacked_hmma_bk128_kernel<4, 5, 0><<<dim3(gm, 1), 128, 0, stream>>>(
            dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
    } else if (N <= 48) {
        volta_q4k_repacked_hmma_kernel<half, 4, 2, 3, 0, 2, 0, false><<<dim3(gm, 1), 256, 0, stream>>>(
            dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
    } else if (N <= 64) {
        volta_q4k_repacked_hmma_kernel<half, 4, 2, 4, 0, 2, 0, false><<<dim3(gm, 1), 256, 0, stream>>>(
            dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
    } else {
        set_prefill_smem_carveout(dev);
        const bool force_64 = (M <= 512) || (N <= 256 && M <= 6656 && K <= 6656);
        const int n_tail = (N > 128) ? (N % 128) : 0;
        const bool split_n = !force_64 && (N > 128) && (n_tail > 0) && (n_tail <= 64);
        if (force_64) {
            const int gn64 = (N + 63) / 64;
            volta_q4k_prefill_v3_128x64x32_kernel<3, 0><<<dim3(gm, gn64), 128, 0, stream>>>(
                dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
        } else if (split_n) {
            const int N_main = N - n_tail;
            const int gm256 = (M + 255) / 256;
            const int gn128 = N_main / 128;
            volta_q4k_prefill_v3_256x128x32_kernel<0><<<dim3(gm256, gn128), 256, 53248, stream>>>(
                dAR, X_f16, Y_f32, M, N_main, K, nb_row, nb_row);
            volta_q4k_prefill_v3_128x64x32_kernel<3, 0><<<dim3(gm, 1), 128, 0, stream>>>(
                dAR, X_f16 + (size_t)N_main * K, Y_f32 + (size_t)N_main * M, M, n_tail, K, nb_row, nb_row);
        } else {
            const int gm256 = (M + 255) / 256;
            const int gn128 = (N + 127) / 128;
            volta_q4k_prefill_v3_256x128x32_kernel<0><<<dim3(gm256, gn128), 256, 53248, stream>>>(
                dAR, X_f16, Y_f32, M, N, K, nb_row, nb_row);
        }
    }
}
#endif
