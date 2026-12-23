#include "mmv-sm121-bf16p12.cuh"

#include "common-arch.cuh"
#include "ggml-impl.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

static constexpr int P12_CHUNK_K = 256;
static constexpr int P12_MAX_NKB = 64; // supports K up to 16,384

enum p12_base_mode : int {
    P12_BASE_GLOBAL = 0, // single scalar base across entire tensor
    P12_BASE_ROW    = 1, // per-row uint8_t base[N] (e.g. w1/ffn_up with dead ReLU^2 rows)
    P12_BASE_COL    = 2, // per-col uint8_t base[K] (e.g. w2/ffn_down with dead ReLU^2 cols)
};

struct bf16p12_entry {
    int64_t N = 0;
    int64_t K = 0;
    int32_t eb = 0; // global base - 1 when mode == P12_BASE_GLOBAL
    p12_base_mode mode = P12_BASE_GLOBAL;
    bool disabled = false;

    uint8_t  * axis_base = nullptr; // [N] if ROW, [K] if COL, nullptr if GLOBAL (stores base in [0..241])
    uint8_t  * plane_a   = nullptr; // [N, K]     (sign << 7) | mant7
    uint8_t  * plane_b   = nullptr; // [N, K / 2] 2x 4-bit codes per byte
    uint8_t  * ec        = nullptr; // [N, nkb]   single escape exponent per 256-weight chunk
    uint64_t * row_conf  = nullptr; // [N]        bit c set iff chunk (r, c) has >=2 distinct escape exponents
    uint64_t * esc_meta  = nullptr; // [N, nkb]   (start << 16) | count (null if total_esc == 0)
    uint32_t * esc_list  = nullptr; // [total_esc] (local_k << 16) | raw_bf16_bits
    uint64_t   total_esc = 0;

    void free_all() {
        if (axis_base) { cudaFree(axis_base); axis_base = nullptr; }
        if (plane_a)   { cudaFree(plane_a);   plane_a   = nullptr; }
        if (plane_b)   { cudaFree(plane_b);   plane_b   = nullptr; }
        if (ec)        { cudaFree(ec);        ec        = nullptr; }
        if (row_conf)  { cudaFree(row_conf);  row_conf  = nullptr; }
        if (esc_meta)  { cudaFree(esc_meta);  esc_meta  = nullptr; }
        if (esc_list)  { cudaFree(esc_list);  esc_list  = nullptr; }
    }
};

struct draft_q4_entry {
    int64_t N = 0;
    int64_t K = 0;
    uint32_t * q_packed = nullptr; // [N, K / 8] 8x 4-bit unsigned ints per uint32_t
    half2    * sz       = nullptr; // [N, K / 64] (scale, zero) per 64-weight group

    void free_all() {
        if (q_packed) { cudaFree(q_packed); q_packed = nullptr; }
        if (sz)       { cudaFree(sz);       sz       = nullptr; }
    }
};

struct sm121_cache_state {
    std::mutex mu;
    std::unordered_map<const void *, bf16p12_entry> p12;
    std::unordered_map<const void *, draft_q4_entry> dq4;

    ~sm121_cache_state() {
        for (auto & kv : p12) { kv.second.free_all(); }
        for (auto & kv : dq4) { kv.second.free_all(); }
    }
};

static sm121_cache_state & get_cache() {
    static sm121_cache_state s;
    return s;
}

static int env_int(const char * name, int def_val) {
    const char * s = std::getenv(name);
    if (!s || !s[0]) return def_val;
    return std::atoi(s);
}

static __device__ __forceinline__ uint16_t float_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t *>(&b);
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
#endif
}

// -----------------------------------------------------------------------------
// Lossless 12-bit BF16 GPU Packer Kernels (Global / Per-Row / Per-Col base)
// -----------------------------------------------------------------------------

static __global__ void k_bf16_exp_hist(
        const uint16_t * __restrict__ w,
        uint64_t n_elems,
        unsigned long long * __restrict__ hist) {
    __shared__ unsigned int shist[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        shist[i] = 0u;
    }
    __syncthreads();

    const uint64_t n4 = n_elems >> 3;
    const uint4 * w4 = reinterpret_cast<const uint4 *>(w);
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4; idx += stride) {
        uint4 v = w4[idx];
        uint32_t words[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            atomicAdd(&shist[(words[i] >> 7) & 0xFFu], 1u);
            atomicAdd(&shist[(words[i] >> 23) & 0xFFu], 1u);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (shist[i] > 0u) {
            atomicAdd(&hist[i], (unsigned long long) shist[i]);
        }
    }
}

// Compute optimal 15-exponent base per row (1 block of 256 threads per row).
static __global__ void k_bf16_row_bases(
        const uint16_t * __restrict__ w,
        int64_t N, int64_t K,
        uint8_t * __restrict__ row_base,
        unsigned long long * __restrict__ d_row_esc_sum) {
    const int64_t r = blockIdx.x;
    if (r >= N) return;

    __shared__ unsigned int shist[256];
    shist[threadIdx.x] = 0u;
    __syncthreads();

    const uint4 * row4 = reinterpret_cast<const uint4 *>(w + size_t(r) * size_t(K));
    const int n4 = int(K >> 3);
    for (int idx = threadIdx.x; idx < n4; idx += blockDim.x) {
        uint4 v = row4[idx];
        uint32_t words[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            atomicAdd(&shist[(words[i] >> 7) & 0xFFu], 1u);
            atomicAdd(&shist[(words[i] >> 23) & 0xFFu], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        unsigned int cur = 0u;
        for (int i = 0; i < 15; ++i) cur += shist[i];
        unsigned int best = cur;
        int best_b = 0;
        for (int b = 1; b <= 256 - 15; ++b) {
            cur = cur - shist[b - 1] + shist[b + 14];
            if (cur > best) {
                best = cur;
                best_b = b;
            }
        }
        row_base[r] = uint8_t(best_b);
        atomicAdd(d_row_esc_sum, (unsigned long long) (uint64_t(K) - uint64_t(best)));
    }
}

// Compute optimal 15-exponent base per column (1 block of 256 threads per col).
static __global__ void k_bf16_col_bases(
        const uint16_t * __restrict__ w,
        int64_t N, int64_t K,
        uint8_t * __restrict__ col_base,
        unsigned long long * __restrict__ d_col_esc_sum) {
    const int64_t col = blockIdx.x;
    if (col >= K) return;

    __shared__ unsigned int shist[256];
    shist[threadIdx.x] = 0u;
    __syncthreads();

    for (int64_t r = threadIdx.x; r < N; r += blockDim.x) {
        uint32_t b = w[size_t(r) * size_t(K) + size_t(col)];
        atomicAdd(&shist[(b >> 7) & 0xFFu], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        unsigned int cur = 0u;
        for (int i = 0; i < 15; ++i) cur += shist[i];
        unsigned int best = cur;
        int best_b = 0;
        for (int b = 1; b <= 256 - 15; ++b) {
            cur = cur - shist[b - 1] + shist[b + 14];
            if (cur > best) {
                best = cur;
                best_b = b;
            }
        }
        col_base[col] = uint8_t(best_b);
        atomicAdd(d_col_esc_sum, (unsigned long long) (uint64_t(N) - uint64_t(best)));
    }
}

template <int MODE>
static __global__ void k_bf16p12_pack_pass1(
        const uint16_t * __restrict__ w,
        int64_t N, int64_t K, int32_t global_base,
        const uint8_t  * __restrict__ axis_base,
        uint8_t  * __restrict__ plane_a,
        uint8_t  * __restrict__ plane_b,
        uint8_t  * __restrict__ ec,
        uint64_t * __restrict__ row_conf,
        uint64_t * __restrict__ esc_meta,
        unsigned long long * __restrict__ d_total_esc) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y;
    const int lane = threadIdx.x;
    const int nkb = int(K >> 8);
    if (r >= N || c >= nkb) return;

    const size_t row_k = size_t(r) * size_t(K) + size_t(c) * 256u;
    const uint4 raw = reinterpret_cast<const uint4 *>(w + row_k)[lane];
    uint16_t wb[8] = {
        uint16_t(raw.x & 0xFFFFu), uint16_t(raw.x >> 16),
        uint16_t(raw.y & 0xFFFFu), uint16_t(raw.y >> 16),
        uint16_t(raw.z & 0xFFFFu), uint16_t(raw.z >> 16),
        uint16_t(raw.w & 0xFFFFu), uint16_t(raw.w >> 16),
    };

    int bases[8];
    if constexpr (MODE == P12_BASE_GLOBAL) {
#pragma unroll
        for (int i = 0; i < 8; ++i) bases[i] = global_base;
    } else if constexpr (MODE == P12_BASE_ROW) {
        const int rb = int(axis_base[r]);
#pragma unroll
        for (int i = 0; i < 8; ++i) bases[i] = rb;
    } else {
        const uint2 cb = reinterpret_cast<const uint2 *>(axis_base + (c << 8))[lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) bases[i]     = int((cb.x >> (8 * i)) & 0xFFu);
#pragma unroll
        for (int i = 0; i < 4; ++i) bases[4 + i] = int((cb.y >> (8 * i)) & 0xFFu);
    }

    uint32_t pa0 = 0u, pa1 = 0u, pb = 0u;
    int lo_exp = 255;
    int hi_exp = -1;
    uint8_t exps[8];
    uint8_t is_esc[8];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t b = wb[i];
        uint32_t a = ((b >> 8) & 0x80u) | (b & 0x7Fu);
        int exp = int((b >> 7) & 0xFFu);
        exps[i] = uint8_t(exp);
        int diff = exp - bases[i];
        uint32_t code = (diff >= 0 && diff <= 14) ? uint32_t(diff + 1) : 0u;
        is_esc[i] = (code == 0u) ? 1u : 0u;
        if (code == 0u) {
            if (exp < lo_exp) lo_exp = exp;
            if (exp > hi_exp) hi_exp = exp;
        }
        if (i < 4) pa0 |= (a << (8 * i));
        else       pa1 |= (a << (8 * (i - 4)));
        pb |= (code << (4 * i));
    }

    reinterpret_cast<uint2 *>(plane_a + row_k)[lane] = make_uint2(pa0, pa1);
    reinterpret_cast<uint32_t *>(plane_b + (row_k >> 1))[lane] = pb;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int other_lo = __shfl_xor_sync(0xFFFFFFFFu, lo_exp, off);
        int other_hi = __shfl_xor_sync(0xFFFFFFFFu, hi_exp, off);
        if (other_lo < lo_exp) lo_exp = other_lo;
        if (other_hi > hi_exp) hi_exp = other_hi;
    }

    // Prefer ec_val = 0 if lo_exp == 0 (dead zeros), otherwise hi_exp.
    const int ec_val = (hi_exp >= 0) ? (lo_exp == 0 ? 0 : hi_exp) : 0;
    const size_t chunk_idx = size_t(r) * size_t(nkb) + size_t(c);
    if (lane == 0) {
        ec[chunk_idx] = uint8_t(ec_val);
    }

    if (hi_exp >= 0 && lo_exp < hi_exp) {
        int my_cnt = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (is_esc[i] && int(exps[i]) != ec_val) {
                ++my_cnt;
            }
        }
        int tot = my_cnt;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            atomicOr(reinterpret_cast<unsigned long long *>(&row_conf[r]), 1ULL << c);
            unsigned long long start = atomicAdd(d_total_esc, (unsigned long long) tot);
            esc_meta[chunk_idx] = (uint64_t(start) << 16) | uint64_t(tot);
        }
    } else if (lane == 0) {
        esc_meta[chunk_idx] = 0ULL;
    }
}

template <int MODE>
static __global__ void k_bf16p12_pack_pass2(
        const uint16_t * __restrict__ w,
        int64_t N, int64_t K, int32_t global_base,
        const uint8_t  * __restrict__ axis_base,
        const uint8_t  * __restrict__ ec,
        const uint64_t * __restrict__ row_conf,
        const uint64_t * __restrict__ esc_meta,
        uint32_t       * __restrict__ esc_list) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y;
    const int lane = threadIdx.x;
    const int nkb = int(K >> 8);
    if (r >= N || c >= nkb) return;

    if (((row_conf[r] >> c) & 1ULL) == 0ULL) return;

    const size_t row_k = size_t(r) * size_t(K) + size_t(c) * 256u;
    const size_t chunk_idx = size_t(r) * size_t(nkb) + size_t(c);
    const int ec_val = int(ec[chunk_idx]);
    const uint64_t meta = esc_meta[chunk_idx];
    const uint64_t start = meta >> 16;

    int bases[8];
    if constexpr (MODE == P12_BASE_GLOBAL) {
#pragma unroll
        for (int i = 0; i < 8; ++i) bases[i] = global_base;
    } else if constexpr (MODE == P12_BASE_ROW) {
        const int rb = int(axis_base[r]);
#pragma unroll
        for (int i = 0; i < 8; ++i) bases[i] = rb;
    } else {
        const uint2 cb = reinterpret_cast<const uint2 *>(axis_base + (c << 8))[lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) bases[i]     = int((cb.x >> (8 * i)) & 0xFFu);
#pragma unroll
        for (int i = 0; i < 4; ++i) bases[4 + i] = int((cb.y >> (8 * i)) & 0xFFu);
    }

    const uint4 raw = reinterpret_cast<const uint4 *>(w + row_k)[lane];
    uint16_t wb[8] = {
        uint16_t(raw.x & 0xFFFFu), uint16_t(raw.x >> 16),
        uint16_t(raw.y & 0xFFFFu), uint16_t(raw.y >> 16),
        uint16_t(raw.z & 0xFFFFu), uint16_t(raw.z >> 16),
        uint16_t(raw.w & 0xFFFFu), uint16_t(raw.w >> 16),
    };

    int my_cnt = 0;
    uint32_t my_ent[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t b = wb[i];
        int exp = int((b >> 7) & 0xFFu);
        int diff = exp - bases[i];
        bool esc = (diff < 0 || diff > 14);
        if (esc && exp != ec_val) {
            uint32_t local_k = uint32_t((lane << 3) + i);
            my_ent[my_cnt++] = (local_k << 16) | b;
        }
    }

    int prefix = my_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int prev = __shfl_up_sync(0xFFFFFFFFu, prefix, off);
        if (lane >= off) prefix += prev;
    }
    int off_base = prefix - my_cnt;
    for (int i = 0; i < my_cnt; ++i) {
        esc_list[start + uint64_t(off_base + i)] = my_ent[i];
    }
}

template <int MODE>
static __global__ void k_bf16p12_verify_exact(
        const uint16_t * __restrict__ w,
        int64_t N, int64_t K, int32_t eb_scalar,
        const uint8_t  * __restrict__ axis_base,
        const uint8_t  * __restrict__ plane_a,
        const uint8_t  * __restrict__ plane_b,
        const uint8_t  * __restrict__ ec,
        const uint64_t * __restrict__ row_conf,
        const uint64_t * __restrict__ esc_meta,
        const uint32_t * __restrict__ esc_list,
        unsigned long long * __restrict__ d_mismatches) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y;
    const int lane = threadIdx.x;
    const int nkb = int(K >> 8);
    if (r >= N || c >= nkb) return;

    const size_t row_k = size_t(r) * size_t(K) + size_t(c) * 256u;
    const uint4 raw = reinterpret_cast<const uint4 *>(w + row_k)[lane];
    uint16_t orig[8] = {
        uint16_t(raw.x & 0xFFFFu), uint16_t(raw.x >> 16),
        uint16_t(raw.y & 0xFFFFu), uint16_t(raw.y >> 16),
        uint16_t(raw.z & 0xFFFFu), uint16_t(raw.z >> 16),
        uint16_t(raw.w & 0xFFFFu), uint16_t(raw.w >> 16),
    };

    int ebs[8];
    if constexpr (MODE == P12_BASE_GLOBAL) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ebs[i] = eb_scalar;
    } else if constexpr (MODE == P12_BASE_ROW) {
        const int eb_r = int(axis_base[r]) - 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) ebs[i] = eb_r;
    } else {
        const uint2 cb = reinterpret_cast<const uint2 *>(axis_base + (c << 8))[lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) ebs[i]     = int((cb.x >> (8 * i)) & 0xFFu) - 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) ebs[4 + i] = int((cb.y >> (8 * i)) & 0xFFu) - 1;
    }

    const uint2 pa = reinterpret_cast<const uint2 *>(plane_a + row_k)[lane];
    const uint32_t pb = reinterpret_cast<const uint32_t *>(plane_b + (row_k >> 1))[lane];
    const uint32_t ec_val = uint32_t(ec[size_t(r) * size_t(nkb) + size_t(c)]);

    uint16_t rec[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a = (pa.x >> (8 * i)) & 0xFFu;
        uint32_t code = (pb >> (4 * i)) & 0xFu;
        uint32_t expo = (code == 0u) ? ec_val : uint32_t(int(code) + ebs[i]);
        rec[i] = uint16_t(((a & 0x80u) << 8) | (expo << 7) | (a & 0x7Fu));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a = (pa.y >> (8 * i)) & 0xFFu;
        uint32_t code = (pb >> (16 + 4 * i)) & 0xFu;
        uint32_t expo = (code == 0u) ? ec_val : uint32_t(int(code) + ebs[4 + i]);
        rec[4 + i] = uint16_t(((a & 0x80u) << 8) | (expo << 7) | (a & 0x7Fu));
    }
    if ((row_conf[r] >> c) & 1ULL) {
        uint64_t meta = esc_meta[size_t(r) * size_t(nkb) + size_t(c)];
        uint64_t start = meta >> 16;
        uint32_t cnt = uint32_t(meta & 0xFFFFu);
        for (uint32_t e = 0; e < cnt; ++e) {
            uint32_t ent = esc_list[start + e];
            uint32_t pos = ent >> 16;
            if ((pos >> 3) == uint32_t(lane)) {
                rec[pos & 7u] = uint16_t(ent & 0xFFFFu);
            }
        }
    }

    unsigned long long bad = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (rec[i] != orig[i]) ++bad;
    }
    if (bad) atomicAdd(d_mismatches, bad);
}

// -----------------------------------------------------------------------------
// Lossless 12-bit BF16 GEMV / Low-M Kernel (ne11 = 1..16)
// -----------------------------------------------------------------------------

template <typename T_y, typename T_dst, int MAX_COLS, bool EXACT_COLS, int NWARPS, bool USE_COL_BASE>
__launch_bounds__(32 * NWARPS)
static __global__ void k_bf16p12_gemv(
        const uint8_t  * __restrict__ plane_a,
        const uint8_t  * __restrict__ plane_b,
        const uint8_t  * __restrict__ ec,
        const uint64_t * __restrict__ row_conf,
        const uint64_t * __restrict__ esc_meta,
        const uint32_t * __restrict__ esc_list,
        const uint8_t  * __restrict__ axis_base,
        const T_y      * __restrict__ y,
        T_dst          * __restrict__ dst,
        int64_t N, int64_t K, int32_t eb_scalar,
        int ncols_dst, int64_t stride_y, int64_t stride_dst) {
    const int64_t r = int64_t(blockIdx.x) * NWARPS + threadIdx.y;
    if (r >= N) return;

    const int lane = threadIdx.x;
    const int nkb  = int(K >> 8);
    const uint64_t conf = __ldg(&row_conf[r]);
    // For GLOBAL/ROW modes, eb_row is a single register constant across the entire K loop!
    const int32_t eb_row = (!USE_COL_BASE && axis_base != nullptr)
        ? (int32_t(__ldg(&axis_base[r])) - 1)
        : eb_scalar;

    const uint8_t * pa_row = plane_a + size_t(r) * size_t(K);
    const uint8_t * pb_row = plane_b + size_t(r) * size_t(K >> 1);
    const uint8_t * ec_row = ec      + size_t(r) * size_t(nkb);

    float acc[MAX_COLS];
#pragma unroll
    for (int j = 0; j < MAX_COLS; ++j) {
        acc[j] = 0.0f;
    }

    if constexpr (MAX_COLS <= 4) {
        // Keep unroll=2 for low-M (M<=4) to hide LPDDR5X latency without spilling registers at M=8..16
    }
    for (int c = 0; c < nkb; ++c) {
        const uint2    pa     = __ldg(reinterpret_cast<const uint2 *>(pa_row + (c << 8)) + lane);
        const uint32_t pb     = __ldg(reinterpret_cast<const uint32_t *>(pb_row + (c << 7)) + lane);
        const uint32_t ec_val = uint32_t(__ldg(&ec_row[c]));

        float w[8];
        if constexpr (!USE_COL_BASE) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a    = (pa.x >> (8 * i)) & 0xFFu;
                const uint32_t code = (pb >> (4 * i)) & 0xFu;
                const uint32_t expo = (code == 0u) ? ec_val : uint32_t(int(code) + eb_row);
                w[i] = __uint_as_float(((a & 0x80u) << 24) | (expo << 23) | ((a & 0x7Fu) << 16));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a    = (pa.y >> (8 * i)) & 0xFFu;
                const uint32_t code = (pb >> (16 + 4 * i)) & 0xFu;
                const uint32_t expo = (code == 0u) ? ec_val : uint32_t(int(code) + eb_row);
                w[4 + i] = __uint_as_float(((a & 0x80u) << 24) | (expo << 23) | ((a & 0x7Fu) << 16));
            }
        } else {
            // axis_base[K] is only 3-12 KB total -> 100% L1 cache broadcast across all warps!
            const uint2 cb = __ldg(reinterpret_cast<const uint2 *>(axis_base + (c << 8)) + lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a    = (pa.x >> (8 * i)) & 0xFFu;
                const uint32_t code = (pb >> (4 * i)) & 0xFu;
                const int32_t  ebc  = int32_t((cb.x >> (8 * i)) & 0xFFu) - 1;
                const uint32_t expo = (code == 0u) ? ec_val : uint32_t(int(code) + ebc);
                w[i] = __uint_as_float(((a & 0x80u) << 24) | (expo << 23) | ((a & 0x7Fu) << 16));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a    = (pa.y >> (8 * i)) & 0xFFu;
                const uint32_t code = (pb >> (16 + 4 * i)) & 0xFu;
                const int32_t  ebc  = int32_t((cb.y >> (8 * i)) & 0xFFu) - 1;
                const uint32_t expo = (code == 0u) ? ec_val : uint32_t(int(code) + ebc);
                w[4 + i] = __uint_as_float(((a & 0x80u) << 24) | (expo << 23) | ((a & 0x7Fu) << 16));
            }
        }

        if ((conf >> c) & 1ULL) {
            const uint64_t meta  = esc_meta[size_t(r) * size_t(nkb) + size_t(c)];
            const uint64_t start = meta >> 16;
            const uint32_t cnt   = uint32_t(meta & 0xFFFFu);
            for (uint32_t e = 0; e < cnt; ++e) {
                const uint32_t ent = esc_list[start + e];
                const uint32_t pos = ent >> 16;
                if ((pos >> 3) == uint32_t(lane)) {
                    w[pos & 7u] = __uint_as_float((ent & 0xFFFFu) << 16);
                }
            }
        }

        const int k_off = (c << 8) + (lane << 3);
#pragma unroll
        for (int j = 0; j < MAX_COLS; ++j) {
            if (!EXACT_COLS && j >= ncols_dst) break;
            if constexpr (std::is_same_v<T_y, float>) {
                const float4 x0 = __ldg(reinterpret_cast<const float4 *>(y + size_t(j) * size_t(stride_y) + k_off));
                const float4 x1 = __ldg(reinterpret_cast<const float4 *>(y + size_t(j) * size_t(stride_y) + k_off + 4));
                acc[j] = fmaf(w[0], x0.x, acc[j]);
                acc[j] = fmaf(w[1], x0.y, acc[j]);
                acc[j] = fmaf(w[2], x0.z, acc[j]);
                acc[j] = fmaf(w[3], x0.w, acc[j]);
                acc[j] = fmaf(w[4], x1.x, acc[j]);
                acc[j] = fmaf(w[5], x1.y, acc[j]);
                acc[j] = fmaf(w[6], x1.z, acc[j]);
                acc[j] = fmaf(w[7], x1.w, acc[j]);
            } else {
                const uint4 x_raw = __ldg(reinterpret_cast<const uint4 *>(y + size_t(j) * size_t(stride_y) + k_off));
                const uint32_t xw[4] = { x_raw.x, x_raw.y, x_raw.z, x_raw.w };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float x_lo = __uint_as_float((xw[p] & 0xFFFFu) << 16);
                    const float x_hi = __uint_as_float(xw[p] & 0xFFFF0000u);
                    acc[j] = fmaf(w[2 * p],     x_lo, acc[j]);
                    acc[j] = fmaf(w[2 * p + 1], x_hi, acc[j]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < MAX_COLS; ++j) {
        if (!EXACT_COLS && j >= ncols_dst) break;
        float v = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            if constexpr (std::is_same_v<T_dst, float>) {
                dst[size_t(j) * size_t(stride_dst) + size_t(r)] = v;
            } else {
                uint16_t b = float_to_bf16_bits(v);
                reinterpret_cast<uint16_t *>(dst)[size_t(j) * size_t(stride_dst) + size_t(r)] = b;
            }
        }
    }
}

template <typename T_y, typename T_dst, bool USE_COL_BASE>
static void launch_bf16p12_gemv_mode(
        const bf16p12_entry & e,
        const T_y * y, T_dst * dst,
        int ncols_dst, int64_t stride_y, int64_t stride_dst,
        cudaStream_t stream) {
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((e.N + NWARPS - 1) / NWARPS), 1, 1);

#define LAUNCH_P12(MC, EX) \
    k_bf16p12_gemv<T_y, T_dst, MC, EX, NWARPS, USE_COL_BASE><<<grid, block, 0, stream>>>( \
        e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, e.esc_list, e.axis_base, \
        y, dst, e.N, e.K, e.eb, ncols_dst, stride_y, stride_dst)

    switch (ncols_dst) {
        case 1:  LAUNCH_P12(1,  true);  break;
        case 2:  LAUNCH_P12(2,  true);  break;
        case 3:  LAUNCH_P12(3,  true);  break;
        case 4:  LAUNCH_P12(4,  true);  break;
        case 5:  case 6:  LAUNCH_P12(6,  false); break;
        case 7:  case 8:  LAUNCH_P12(8,  false); break;
        case 9:  case 10: case 11: case 12: LAUNCH_P12(12, false); break;
        default: LAUNCH_P12(16, false); break;
    }
#undef LAUNCH_P12
}

template <typename T_y, typename T_dst>
static void launch_bf16p12_gemv(
        const bf16p12_entry & e,
        const T_y * y, T_dst * dst,
        int ncols_dst, int64_t stride_y, int64_t stride_dst,
        cudaStream_t stream) {
    if (e.mode == P12_BASE_COL) {
        launch_bf16p12_gemv_mode<T_y, T_dst, true>(e, y, dst, ncols_dst, stride_y, stride_dst, stream);
    } else {
        launch_bf16p12_gemv_mode<T_y, T_dst, false>(e, y, dst, ncols_dst, stride_y, stride_dst, stream);
    }
}

// -----------------------------------------------------------------------------
// Draft-Only Asymmetric INT4 (G=64) lm_head Quantizer & GEMV Kernel
// -----------------------------------------------------------------------------

static __global__ void k_quantize_draft_q4_g64(
        const uint16_t * __restrict__ w,
        int64_t N, int64_t K,
        uint32_t * __restrict__ q_packed,
        half2    * __restrict__ sz) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y;
    const int lane = threadIdx.x;
    const int nkb = int(K >> 8);
    if (r >= N || c >= nkb) return;

    const size_t row_k = size_t(r) * size_t(K) + size_t(c) * 256u;
    const uint4 raw = reinterpret_cast<const uint4 *>(w + row_k)[lane];
    float wf[8];
    wf[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
    wf[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    wf[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
    wf[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    wf[4] = __uint_as_float((raw.z & 0xFFFFu) << 16);
    wf[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    wf[6] = __uint_as_float((raw.w & 0xFFFFu) << 16);
    wf[7] = __uint_as_float(raw.w & 0xFFFF0000u);

    float vmin = wf[0], vmax = wf[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        vmin = fminf(vmin, wf[i]);
        vmax = fmaxf(vmax, wf[i]);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off, 8));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off, 8));
    }

    const float scale = fmaxf((vmax - vmin) * (1.0f / 15.0f), 1e-12f);
    const float inv_s = 1.0f / scale;
    const half2 sz_h2 = __floats2half2_rn(scale, vmin);

    if ((lane & 7) == 0) {
        const size_t ng = size_t(K >> 6);
        sz[size_t(r) * ng + size_t(c * 4 + (lane >> 3))] = sz_h2;
    }

    uint32_t qword = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float qf = rintf((wf[i] - vmin) * inv_s);
        int qi = int(qf);
        qi = qi < 0 ? 0 : (qi > 15 ? 15 : qi);
        qword |= (uint32_t(qi) << (4 * i));
    }
    q_packed[size_t(r) * size_t(K >> 3) + size_t(c * 32 + lane)] = qword;
}

template <typename T_y, typename T_dst, int MAX_COLS, bool EXACT_COLS, int NWARPS>
__launch_bounds__(32 * NWARPS)
static __global__ void k_draft_q4_g64_gemv(
        const uint32_t * __restrict__ q_packed,
        const half2    * __restrict__ sz,
        const T_y      * __restrict__ y,
        T_dst          * __restrict__ dst,
        int64_t N, int64_t K,
        int ncols_dst, int64_t stride_y, int64_t stride_dst) {
    const int64_t r = int64_t(blockIdx.x) * NWARPS + threadIdx.y;
    if (r >= N) return;

    const int lane = threadIdx.x;
    const int nkb  = int(K >> 8);
    const int grp_in_chunk = lane >> 3;

    const uint32_t * q_row  = q_packed + size_t(r) * size_t(K >> 3);
    const half2    * sz_row = sz       + size_t(r) * size_t(K >> 6);

    float acc[MAX_COLS];
#pragma unroll
    for (int j = 0; j < MAX_COLS; ++j) {
        acc[j] = 0.0f;
    }

    if constexpr (MAX_COLS <= 4) {
        // Keep unroll=2 for low-M (M<=4) to hide LPDDR5X latency without spilling registers at M=8..16
    }
    for (int c = 0; c < nkb; ++c) {
        const uint32_t qw   = __ldg(&q_row[(c << 5) + lane]);
        const float2   szf  = __half22float2(__ldg(&sz_row[(c << 2) + grp_in_chunk]));
        const float    s    = szf.x;
        const float    z    = szf.y;

        float w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = fmaf(float((qw >> (4 * i)) & 0xFu), s, z);
        }

        const int k_off = (c << 8) + (lane << 3);
#pragma unroll
        for (int j = 0; j < MAX_COLS; ++j) {
            if (!EXACT_COLS && j >= ncols_dst) break;
            if constexpr (std::is_same_v<T_y, float>) {
                const float4 x0 = __ldg(reinterpret_cast<const float4 *>(y + size_t(j) * size_t(stride_y) + k_off));
                const float4 x1 = __ldg(reinterpret_cast<const float4 *>(y + size_t(j) * size_t(stride_y) + k_off + 4));
                acc[j] = fmaf(w[0], x0.x, acc[j]);
                acc[j] = fmaf(w[1], x0.y, acc[j]);
                acc[j] = fmaf(w[2], x0.z, acc[j]);
                acc[j] = fmaf(w[3], x0.w, acc[j]);
                acc[j] = fmaf(w[4], x1.x, acc[j]);
                acc[j] = fmaf(w[5], x1.y, acc[j]);
                acc[j] = fmaf(w[6], x1.z, acc[j]);
                acc[j] = fmaf(w[7], x1.w, acc[j]);
            } else {
                const uint4 x_raw = __ldg(reinterpret_cast<const uint4 *>(y + size_t(j) * size_t(stride_y) + k_off));
                const uint32_t xw[4] = { x_raw.x, x_raw.y, x_raw.z, x_raw.w };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float x_lo = __uint_as_float((xw[p] & 0xFFFFu) << 16);
                    const float x_hi = __uint_as_float(xw[p] & 0xFFFF0000u);
                    acc[j] = fmaf(w[2 * p],     x_lo, acc[j]);
                    acc[j] = fmaf(w[2 * p + 1], x_hi, acc[j]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < MAX_COLS; ++j) {
        if (!EXACT_COLS && j >= ncols_dst) break;
        float v = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            if constexpr (std::is_same_v<T_dst, float>) {
                dst[size_t(j) * size_t(stride_dst) + size_t(r)] = v;
            } else {
                uint16_t b = float_to_bf16_bits(v);
                reinterpret_cast<uint16_t *>(dst)[size_t(j) * size_t(stride_dst) + size_t(r)] = b;
            }
        }
    }
}

template <typename T_y, typename T_dst>
static void launch_draft_q4_gemv(
        const draft_q4_entry & e,
        const T_y * y, T_dst * dst,
        int ncols_dst, int64_t stride_y, int64_t stride_dst,
        cudaStream_t stream) {
    constexpr int NWARPS = 4;
    const dim3 block(32, NWARPS, 1);
    const dim3 grid((unsigned int)((e.N + NWARPS - 1) / NWARPS), 1, 1);

#define LAUNCH_Q4(MC, EX) \
    k_draft_q4_g64_gemv<T_y, T_dst, MC, EX, NWARPS><<<grid, block, 0, stream>>>( \
        e.q_packed, e.sz, y, dst, e.N, e.K, ncols_dst, stride_y, stride_dst)

    switch (ncols_dst) {
        case 1:  LAUNCH_Q4(1,  true);  break;
        case 2:  LAUNCH_Q4(2,  true);  break;
        case 3:  LAUNCH_Q4(3,  true);  break;
        case 4:  LAUNCH_Q4(4,  true);  break;
        case 5:  case 6:  LAUNCH_Q4(6,  false); break;
        case 7:  case 8:  LAUNCH_Q4(8,  false); break;
        case 9:  case 10: case 11: case 12: LAUNCH_Q4(12, false); break;
        default: LAUNCH_Q4(16, false); break;
    }
#undef LAUNCH_Q4
}

// -----------------------------------------------------------------------------
// Build Helpers (executed lazily outside CUDA graph capture)
// -----------------------------------------------------------------------------

static bf16p12_entry build_bf16p12(const uint16_t * w_dev, int64_t N, int64_t K, cudaStream_t stream) {
    bf16p12_entry e;
    e.N = N;
    e.K = K;
    const int64_t nkb = K / P12_CHUNK_K;

    unsigned long long * d_hist = nullptr;
    unsigned long long * d_total_esc = nullptr;
    if (cudaMalloc(&d_hist, 256 * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&d_total_esc, sizeof(unsigned long long)) != cudaSuccess) {
        if (d_hist) cudaFree(d_hist);
        if (d_total_esc) cudaFree(d_total_esc);
        e.disabled = true;
        return e;
    }

    CUDA_CHECK(cudaMemsetAsync(d_hist, 0, 256 * sizeof(unsigned long long), stream));
    CUDA_CHECK(cudaMemsetAsync(d_total_esc, 0, sizeof(unsigned long long), stream));

    const uint64_t n_elems = uint64_t(N) * uint64_t(K);
    const int hist_blocks = (int) std::min<uint64_t>(2048, ((n_elems >> 3) + 255) / 256);
    k_bf16_exp_hist<<<hist_blocks, 256, 0, stream>>>(w_dev, n_elems, d_hist);

    unsigned long long h_hist[256];
    CUDA_CHECK(cudaMemcpyAsync(h_hist, d_hist, sizeof(h_hist), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_hist);

    uint64_t cur_sum = 0;
    for (int i = 0; i < 15; ++i) cur_sum += h_hist[i];
    uint64_t best_sum = cur_sum;
    int best_base = 0;
    for (int b = 1; b <= 256 - 15; ++b) {
        cur_sum = cur_sum - h_hist[b - 1] + h_hist[b + 14];
        if (cur_sum > best_sum) {
            best_sum = cur_sum;
            best_base = b;
        }
    }
    e.eb = best_base - 1;
    e.mode = P12_BASE_GLOBAL;

    const uint64_t global_esc = n_elems - best_sum;
    // If global escape rate > 0.1% (e.g. dead ReLU^2 neurons in FFN w1/w2), check per-row & per-col bases!
    if (global_esc * 1000ULL > n_elems) {
        uint8_t * d_rb = nullptr;
        uint8_t * d_cb = nullptr;
        unsigned long long * d_counts = nullptr; // [0]=row_esc, [1]=col_esc
        if (cudaMalloc(&d_rb, size_t(N)) == cudaSuccess &&
            cudaMalloc(&d_cb, size_t(K)) == cudaSuccess &&
            cudaMalloc(&d_counts, 2 * sizeof(unsigned long long)) == cudaSuccess) {
            CUDA_CHECK(cudaMemsetAsync(d_counts, 0, 2 * sizeof(unsigned long long), stream));
            k_bf16_row_bases<<<(unsigned int) N, 256, 0, stream>>>(w_dev, N, K, d_rb, &d_counts[0]);
            k_bf16_col_bases<<<(unsigned int) K, 256, 0, stream>>>(w_dev, N, K, d_cb, &d_counts[1]);
            unsigned long long h_counts[2] = { global_esc, global_esc };
            CUDA_CHECK(cudaMemcpyAsync(h_counts, d_counts, sizeof(h_counts), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(d_counts);

            if (h_counts[0] <= h_counts[1] && h_counts[0] * 10ULL < global_esc * 8ULL) {
                e.mode = P12_BASE_ROW;
                e.axis_base = d_rb;
                cudaFree(d_cb);
            } else if (h_counts[1] * 10ULL < global_esc * 8ULL) {
                e.mode = P12_BASE_COL;
                e.axis_base = d_cb;
                cudaFree(d_rb);
            } else {
                cudaFree(d_rb);
                cudaFree(d_cb);
            }
        } else {
            if (d_rb) cudaFree(d_rb);
            if (d_cb) cudaFree(d_cb);
            if (d_counts) cudaFree(d_counts);
        }
    }

    if (cudaMalloc(&e.plane_a,  size_t(N) * size_t(K)) != cudaSuccess ||
        cudaMalloc(&e.plane_b,  size_t(N) * size_t(K / 2)) != cudaSuccess ||
        cudaMalloc(&e.ec,       size_t(N) * size_t(nkb)) != cudaSuccess ||
        cudaMalloc(&e.row_conf, size_t(N) * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&e.esc_meta, size_t(N) * size_t(nkb) * sizeof(uint64_t)) != cudaSuccess) {
        cudaFree(d_total_esc);
        e.free_all();
        e.disabled = true;
        return e;
    }

    CUDA_CHECK(cudaMemsetAsync(e.row_conf, 0, size_t(N) * sizeof(uint64_t), stream));
    const dim3 pack_grid((unsigned int) N, (unsigned int) nkb, 1);
    if (e.mode == P12_BASE_GLOBAL) {
        k_bf16p12_pack_pass1<P12_BASE_GLOBAL><<<pack_grid, 32, 0, stream>>>(
            w_dev, N, K, best_base, nullptr,
            e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, d_total_esc);
    } else if (e.mode == P12_BASE_ROW) {
        k_bf16p12_pack_pass1<P12_BASE_ROW><<<pack_grid, 32, 0, stream>>>(
            w_dev, N, K, best_base, e.axis_base,
            e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, d_total_esc);
    } else {
        k_bf16p12_pack_pass1<P12_BASE_COL><<<pack_grid, 32, 0, stream>>>(
            w_dev, N, K, best_base, e.axis_base,
            e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, d_total_esc);
    }

    unsigned long long h_total_esc = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_total_esc, d_total_esc, sizeof(h_total_esc), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_total_esc);

    e.total_esc = (uint64_t) h_total_esc;
    // Reject high-escape tensors (>0.15% multi-exponent escapes even after axis selection)
    // so they never stall on serial escape-list loops (clean fallback to mmvf/mmf at ~100us).
    if (e.total_esc * 650ULL > n_elems) {
        e.free_all();
        e.disabled = true;
        return e;
    }

    if (e.total_esc == 0) {
        cudaFree(e.esc_meta);
        e.esc_meta = nullptr;
    } else {
        if (cudaMalloc(&e.esc_list, size_t(e.total_esc) * sizeof(uint32_t)) != cudaSuccess) {
            e.free_all();
            e.disabled = true;
            return e;
        }
        if (e.mode == P12_BASE_GLOBAL) {
            k_bf16p12_pack_pass2<P12_BASE_GLOBAL><<<pack_grid, 32, 0, stream>>>(
                w_dev, N, K, best_base, nullptr, e.ec, e.row_conf, e.esc_meta, e.esc_list);
        } else if (e.mode == P12_BASE_ROW) {
            k_bf16p12_pack_pass2<P12_BASE_ROW><<<pack_grid, 32, 0, stream>>>(
                w_dev, N, K, best_base, e.axis_base, e.ec, e.row_conf, e.esc_meta, e.esc_list);
        } else {
            k_bf16p12_pack_pass2<P12_BASE_COL><<<pack_grid, 32, 0, stream>>>(
                w_dev, N, K, best_base, e.axis_base, e.ec, e.row_conf, e.esc_meta, e.esc_list);
        }
    }

    static int verify_flag = env_int("SM121_BF16_PACK12_VERIFY", 0);
    if (verify_flag) {
        unsigned long long * d_bad = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(unsigned long long), stream));
        if (e.mode == P12_BASE_GLOBAL) {
            k_bf16p12_verify_exact<P12_BASE_GLOBAL><<<pack_grid, 32, 0, stream>>>(
                w_dev, N, K, e.eb, nullptr, e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, e.esc_list, d_bad);
        } else if (e.mode == P12_BASE_ROW) {
            k_bf16p12_verify_exact<P12_BASE_ROW><<<pack_grid, 32, 0, stream>>>(
                w_dev, N, K, e.eb, e.axis_base, e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, e.esc_list, d_bad);
        } else {
            k_bf16p12_verify_exact<P12_BASE_COL><<<pack_grid, 32, 0, stream>>>(
                w_dev, N, K, e.eb, e.axis_base, e.plane_a, e.plane_b, e.ec, e.row_conf, e.esc_meta, e.esc_list, d_bad);
        }
        unsigned long long h_bad = 0;
        CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(h_bad), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_bad);
        if (h_bad != 0) {
            fprintf(stderr, "[sm121-bf16p12] FATAL: %llu bit mismatches on [%lld, %lld] mode=%d!\n",
                    h_bad, (long long) N, (long long) K, (int) e.mode);
            GGML_ABORT("sm121-bf16p12 bit-exact verification failed");
        }
    }

    return e;
}

static draft_q4_entry build_draft_q4(const uint16_t * w_dev, int64_t N, int64_t K, cudaStream_t stream) {
    draft_q4_entry e;
    e.N = N;
    e.K = K;
    if (cudaMalloc(&e.q_packed, size_t(N) * size_t(K / 8) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&e.sz,       size_t(N) * size_t(K / 64) * sizeof(half2)) != cudaSuccess) {
        e.free_all();
        return e;
    }
    const dim3 qgrid((unsigned int) N, (unsigned int) (K / P12_CHUNK_K), 1);
    k_quantize_draft_q4_g64<<<qgrid, 32, 0, stream>>>(w_dev, N, K, e.q_packed, e.sz);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return e;
}

} // namespace

bool ggml_cuda_sm121_bf16p12_try_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_BLACKWELL) {
        return false;
    }

    if (src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];

    if (K < 512 || (K % P12_CHUNK_K) != 0 || (K / P12_CHUNK_K) > P12_MAX_NKB || N < 512) {
        return false;
    }
    if ((((uintptr_t) src0->data) & 15u) != 0 || (((uintptr_t) src1->data) & 15u) != 0) {
        return false;
    }

    static const int enable_p12     = env_int("SM121_BF16_PACK12", 1);
    static const int max_m_p12      = env_int("SM121_BF16_PACK12_MAX_M", 4);
    static const int enable_draftq4 = env_int("MTP_DRAFT_LM_HEAD_Q4", 1);

    if (M < 1 || M > std::max(16, max_m_p12) || M > 16) {
        return false;
    }

    const int64_t stride_y   = src1->nb[1] / ggml_type_size(src1->type);
    const int64_t stride_dst = dst->nb[1]  / ggml_type_size(dst->type);

    // 1) Draft-only Q4_G64 lm_head for MTP drafting (exact target distribution preserved!)
    const bool is_mtp_draft_lm_head = (dst->op_params[2] == GGML_HINT_MTP_DRAFT_LM_HEAD);
    if (enable_draftq4 && is_mtp_draft_lm_head) {
        auto & cache = get_cache();
        draft_q4_entry entry;
        bool ready = false;
        {
            std::lock_guard<std::mutex> lk(cache.mu);
            auto it = cache.dq4.find(src0->data);
            if (it != cache.dq4.end() && it->second.N == N && it->second.K == K && it->second.q_packed) {
                entry = it->second;
                ready = true;
            }
        }
        if (!ready) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
                // Fall through while capturing
            } else {
                entry = build_draft_q4(reinterpret_cast<const uint16_t *>(src0->data), N, K, ctx.stream());
                if (entry.q_packed) {
                    std::lock_guard<std::mutex> lk(cache.mu);
                    auto & slot = cache.dq4[src0->data];
                    if (slot.q_packed) slot.free_all();
                    slot = entry;
                    ready = true;
                    static bool logged_dq4 = false;
                    if (!logged_dq4) {
                        logged_dq4 = true;
                        fprintf(stderr, "[sm121-draft-q4] quantized MTP draft lm_head [%lld, %lld] -> %.1f MiB (G=64 asym INT4)\n",
                                (long long) N, (long long) K,
                                (double(N) * double(K / 2) + double(N) * double(K / 64) * 4.0) / (1024.0 * 1024.0));
                    }
                }
            }
        }
        if (ready) {
            if (src1->type == GGML_TYPE_F32) {
                if (dst->type == GGML_TYPE_F32)
                    launch_draft_q4_gemv(entry, (const float *) src1->data, (float *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
                else
                    launch_draft_q4_gemv(entry, (const float *) src1->data, (nv_bfloat16 *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
            } else {
                if (dst->type == GGML_TYPE_F32)
                    launch_draft_q4_gemv(entry, (const nv_bfloat16 *) src1->data, (float *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
                else
                    launch_draft_q4_gemv(entry, (const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
            }
            return true;
        }
    }

    // 2) Lossless 12-bit BF16 packing (bit-exact BF16 reconstruction in registers)
    if (!enable_p12 || M > max_m_p12) {
        return false;
    }

    auto & cache = get_cache();
    bf16p12_entry entry;
    bool hit = false;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.p12.find(src0->data);
        if (it != cache.p12.end() && it->second.N == N && it->second.K == K) {
            entry = it->second;
            hit = true;
        }
    }

    if (!hit) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return false;
        }
        entry = build_bf16p12(reinterpret_cast<const uint16_t *>(src0->data), N, K, ctx.stream());
        std::lock_guard<std::mutex> lk(cache.mu);
        auto & slot = cache.p12[src0->data];
        if (slot.plane_a) slot.free_all();
        slot = entry;
    }

    if (entry.disabled || !entry.plane_a) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32) {
        if (dst->type == GGML_TYPE_F32)
            launch_bf16p12_gemv(entry, (const float *) src1->data, (float *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
        else
            launch_bf16p12_gemv(entry, (const float *) src1->data, (nv_bfloat16 *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
    } else {
        if (dst->type == GGML_TYPE_F32)
            launch_bf16p12_gemv(entry, (const nv_bfloat16 *) src1->data, (float *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
        else
            launch_bf16p12_gemv(entry, (const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data, (int) M, stride_y, stride_dst, ctx.stream());
    }
    return true;
}

void ggml_cuda_sm121_bf16p12_invalidate_range(const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;

    auto & cache = get_cache();
    std::lock_guard<std::mutex> lk(cache.mu);

    for (auto it = cache.p12.begin(); it != cache.p12.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            it->second.free_all();
            it = cache.p12.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = cache.dq4.begin(); it != cache.dq4.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            it->second.free_all();
            it = cache.dq4.erase(it);
        } else {
            ++it;
        }
    }
}
