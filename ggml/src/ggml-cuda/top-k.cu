#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        uint32_t * __restrict__ block_max_key,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    const size_t histogram_offset = ((size_t) row * blocks_per_row + row_block) * NBINS;

    if (col_begin >= col_end) {
        block_histograms[histogram_offset + tid] = 0;
        if (shift == 24 && tid == 0) {
            block_max_key[blockIdx.x] = 0u;
        }
        return;
    }

    const top_k_radix_state state = states[row];
    const uint32_t prefix = state.prefix;
    const uint32_t pmask  = state.prefix_mask;

    // Passes 1..3: exact block-max pruning! Since lower (32 - p) bits of prefix are 0, any element with
    // (key & pmask) == prefix must satisfy key >= prefix. If max(key in block) < prefix, zero elements match!
    if (shift < 24 && block_max_key[blockIdx.x] < prefix) {
        block_histograms[histogram_offset + tid] = 0;
        return;
    }

    // Fast register-accumulated -INF (ordered key 0x007FFFFF) counting avoids 256-thread SMEM atomicAdd
    // serialization on histogram[0] when 50%-87.5% of causal/multi-session scores are masked to -INF!
    const bool track_ninf = ((0x007FFFFFu & pmask) == prefix);

    __shared__ int histogram[NBINS];
    __shared__ uint32_t s_warp_max[nwarps];
    histogram[tid] = 0;
    __syncthreads();

    const uint32_t ninf_bin = (0x007FFFFFu >> shift) & (NBINS - 1);
    int ninf_cnt = 0;
    uint32_t tmax = 0u;

    auto process_val = [&](float v) {
        const uint32_t key = top_k_float_to_ordered(v);
        if (shift == 24) {
            tmax = max(tmax, key);
        }
        if (key == 0x007FFFFFu) {
            if (track_ninf) {
                ++ninf_cnt;
            }
            return;
        }
        if ((key & pmask) == prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    };

    int64_t col = col_begin;
    if ((((uintptr_t)(row_src + col_begin)) & 15u) == 0) {
        const int64_t vec_end = col_begin + ((col_end - col_begin) & ~3LL);
        for (int64_t c4 = col_begin + int64_t(tid) * 4; c4 < vec_end; c4 += int64_t(BLOCK_SIZE) * 4) {
            const float4 fv = __ldg(reinterpret_cast<const float4 *>(row_src + c4));
            process_val(fv.x);
            process_val(fv.y);
            process_val(fv.z);
            process_val(fv.w);
        }
        col = vec_end;
    }
    for (int64_t c = col + tid; c < col_end; c += BLOCK_SIZE) {
        process_val(__ldg(&row_src[c]));
    }
    if (track_ninf) {
        ninf_cnt = warp_reduce_sum<warp_size>(ninf_cnt);
        if ((tid % warp_size) == 0 && ninf_cnt > 0) {
            atomicAdd(&histogram[ninf_bin], ninf_cnt);
        }
    }
    if (shift == 24) {
        #pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            tmax = max(tmax, __shfl_xor_sync(0xffffffffu, tmax, offset, warp_size));
        }
        if ((tid % warp_size) == 0) {
            s_warp_max[tid / warp_size] = tmax;
        }
    }
    __syncthreads();

    if (shift == 24 && tid == 0) {
        uint32_t bmax = s_warp_max[0];
        #pragma unroll
        for (int w = 1; w < nwarps; ++w) {
            bmax = max(bmax, s_warp_max[w]);
        }
        block_max_key[blockIdx.x] = bmax;
    }
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const uint32_t * __restrict__ block_max_key,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // Exact block-max pruning: skip blocks with zero elements >= threshold (neither > threshold nor == threshold)!
    if ((int64_t) row_block * block_cols >= (int64_t) ncols || block_max_key[blockIdx.x] < threshold) {
        return;
    }

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    auto emit_warp_gt = [&](bool is_gt, int64_t col_idx) {
        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        if (gt_mask != 0) {
            const int cnt = ggml_cuda_popc(gt_mask);
            int base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(&state->greater_count, cnt);
            }
            base_pos = warp_reduce_sum<warp_size>(base_pos);
            if (is_gt) {
                const int off = ggml_cuda_popc(gt_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
                row_dst[base_pos + off] = (int) col_idx;
            }
        }
    };

    int64_t tile_start = warp_begin;
    if ((((uintptr_t)(row_src + warp_begin)) & 15u) == 0 && (warp_end - warp_begin) >= 4 * warp_size) {
        const int64_t vec_end = warp_begin + (((warp_end - warp_begin) / (4 * warp_size)) * (4 * warp_size));
        for (int64_t base = warp_begin; base < vec_end; base += 4 * warp_size) {
            const int64_t c4 = base + (int64_t) lane * 4;
            const float4 fv = __ldg(reinterpret_cast<const float4 *>(row_src + c4));
            const uint32_t k0 = top_k_float_to_ordered(fv.x);
            const uint32_t k1 = top_k_float_to_ordered(fv.y);
            const uint32_t k2 = top_k_float_to_ordered(fv.z);
            const uint32_t k3 = top_k_float_to_ordered(fv.w);
            emit_warp_gt(k0 > threshold, c4 + 0);
            emit_warp_gt(k1 > threshold, c4 + 1);
            emit_warp_gt(k2 > threshold, c4 + 2);
            emit_warp_gt(k3 > threshold, c4 + 3);
            nties += (k0 == threshold) + (k1 == threshold) + (k2 == threshold) + (k3 == threshold);
        }
        tile_start = vec_end;
    }
    for (int64_t base = tile_start; base < warp_end; base += warp_size) {
        const int64_t col = base + lane;
        const bool in_bounds = col < warp_end;
        const uint32_t key = in_bounds ? top_k_float_to_ordered(__ldg(&row_src[col])) : 0u;
        emit_warp_gt(in_bounds && key > threshold, col);
        if (in_bounds && key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}


// 2-stage SMEM radix top-k for few rows, small k <= 64, large vocab (32K..262K):
// 2 kernel launches instead of 10 (2.2x faster + -256 CUDA graph nodes/step at C4!).
static __device__ __forceinline__ uint32_t top_k_smem_radix_select_k(
        const uint32_t * s_ord, int n, int k, int * s_hist, int * s_meta) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    uint32_t prefix = 0, pmask = 0;
    int rank = k;
    __shared__ int warp_sums[8];

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += 256) {
            const uint32_t o = s_ord[i];
            if ((o & pmask) == prefix) {
                atomicAdd(&s_hist[(o >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        const int cnt = s_hist[255 - tid];
        int val = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int t = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += t;
        }
        if (lane == 31) warp_sums[wid] = val;
        __syncthreads();
        if (wid == 0) {
            int ws = (lane < 8) ? warp_sums[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int t = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += t;
            }
            if (lane < 8) warp_sums[lane] = ws;
        }
        __syncthreads();
        const int inc = val + ((wid > 0) ? warp_sums[wid - 1] : 0);
        const int exc = inc - cnt;
        if (exc < rank && inc >= rank) {
            s_meta[0] = 255 - tid;
            s_meta[1] = rank - exc;
        }
        __syncthreads();
        const uint32_t chosen = (uint32_t) s_meta[0];
        rank = s_meta[1];
        prefix |= (chosen << shift);
        pmask  |= (0xFFu << shift);
    }
    return prefix;
}

template <int NBLK>
static __global__ void top_k_2stage_s1(
        const float * __restrict__ src,
        uint32_t * __restrict__ tmp_ord,
        int * __restrict__ tmp_idx,
        int ncols, int k) {
    __shared__ uint32_t s_ord[4096];
    __shared__ int s_hist[256];
    __shared__ int s_meta[4];

    const int tid = threadIdx.x;
    const int chunk = (ncols + NBLK - 1) / NBLK;
    const int base  = blockIdx.x * chunk;
    const int n     = min(chunk, max(0, ncols - base));
    const int64_t row_off = (int64_t) blockIdx.y * ncols;
    const int out_base = (blockIdx.y * NBLK + blockIdx.x) * k;

    for (int i = tid; i < n; i += 256) {
        s_ord[i] = top_k_float_to_ordered(__ldg(src + row_off + base + i));
    }
    __syncthreads();

    if (n <= k) {
        for (int i = tid; i < k; i += 256) {
            if (i < n) { tmp_ord[out_base + i] = s_ord[i]; tmp_idx[out_base + i] = base + i; }
            else       { tmp_ord[out_base + i] = 0u;       tmp_idx[out_base + i] = -1; }
        }
        return;
    }

    const uint32_t thresh = top_k_smem_radix_select_k(s_ord, n, k, s_hist, s_meta);
    if (tid == 0) { s_meta[2] = 0; s_meta[3] = 0; }
    __syncthreads();

    for (int i = tid; i < n; i += 256) {
        const uint32_t o = s_ord[i];
        if (o > thresh) {
            const int pos = atomicAdd(&s_meta[2], 1);
            if (pos < k) { tmp_ord[out_base + pos] = o; tmp_idx[out_base + pos] = base + i; }
        }
    }
    __syncthreads();
    const int gt_cnt = s_meta[2];
    const int rem = k - gt_cnt;
    if (rem > 0) {
        for (int i = tid; i < n; i += 256) {
            const uint32_t o = s_ord[i];
            if (o == thresh) {
                const int pos = atomicAdd(&s_meta[3], 1);
                if (pos < rem) { tmp_ord[out_base + gt_cnt + pos] = o; tmp_idx[out_base + gt_cnt + pos] = base + i; }
            }
        }
    }
}

template <int NBLK>
static __global__ void top_k_2stage_s2(
        const uint32_t * __restrict__ tmp_ord,
        const int * __restrict__ tmp_idx,
        int * __restrict__ dst,
        int k) {
    __shared__ uint32_t s_ord[4096];
    __shared__ int s_idx[4096];
    __shared__ int s_hist[256];
    __shared__ int s_meta[4];

    const int tid = threadIdx.x;
    const int n = NBLK * k;
    const int in_base  = blockIdx.y * n;
    const int out_base = blockIdx.y * k;

    for (int i = tid; i < n; i += 256) {
        s_ord[i] = __ldg(tmp_ord + in_base + i);
        s_idx[i] = __ldg(tmp_idx + in_base + i);
    }
    __syncthreads();

    const uint32_t thresh = top_k_smem_radix_select_k(s_ord, n, k, s_hist, s_meta);
    if (tid == 0) { s_meta[2] = 0; s_meta[3] = 0; }
    __syncthreads();

    for (int i = tid; i < n; i += 256) {
        if (s_ord[i] > thresh && s_idx[i] >= 0) {
            const int pos = atomicAdd(&s_meta[2], 1);
            if (pos < k) dst[out_base + pos] = s_idx[i];
        }
    }
    __syncthreads();
    const int gt_cnt = s_meta[2];
    const int rem = k - gt_cnt;
    if (rem > 0) {
        for (int i = tid; i < n; i += 256) {
            if (s_ord[i] == thresh && s_idx[i] >= 0) {
                const int pos = atomicAdd(&s_meta[3], 1);
                if (pos < rem) dst[out_base + gt_cnt + pos] = s_idx[i];
            }
        }
    }
}

static void top_k_2stage_cuda(
        ggml_cuda_pool & pool,
        const float *    src,
        int *            dst,
        const int        ncols,
        const int64_t    nrows,
        const int        k,
        cudaStream_t     stream) {
    constexpr int NBLK = 64;
    const size_t n_tmp = (size_t) nrows * NBLK * k;
    ggml_cuda_pool_alloc<uint32_t> tmp_ord(pool, n_tmp);
    ggml_cuda_pool_alloc<int>      tmp_idx(pool, n_tmp);
    top_k_2stage_s1<NBLK><<<dim3(NBLK, (unsigned) nrows), 256, 0, stream>>>(src, tmp_ord.get(), tmp_idx.get(), ncols, k);
    top_k_2stage_s2<NBLK><<<dim3(1,    (unsigned) nrows), 256, 0, stream>>>(tmp_ord.get(), tmp_idx.get(), dst, k);
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    if (nrows >= 1 && nrows <= 4 && k >= 1 && k <= 64 && ncols >= 32768 && ncols <= 64 * 4096) {
        top_k_2stage_cuda(pool, src, dst, ncols, nrows, k, stream);
        return;
    }
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<uint32_t> block_max_alloc(pool, (size_t) chunk_nrows * blocks_per_row);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    uint32_t * block_max_key = block_max_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, block_max_key, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, block_max_key, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD || (ncols >= 32768 && k >= 256)) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
