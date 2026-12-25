#include "volta-rl-lse.cuh"
#include "fattn-volta-q4_1.cuh"
#include "ggml-backend-impl.h"
#include "common.cuh"
#include "common-context.cuh"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <mutex>

namespace {

static __device__ __forceinline__ float rl_warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float rl_warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void volta_rl_full_vocab_lse_kernel(
    const float * __restrict__ logits,
    int64_t row_stride,
    int n_vocab,
    int n_rows,
    float * __restrict__ d_lse,
    const int32_t * __restrict__ d_tgt_ids,
    float * __restrict__ d_tgt_lp)
{
    const int row = (int)blockIdx.x;
    if (row >= n_rows) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float * row_ptr = logits + (int64_t)row * row_stride;
    const bool vec4_ok = ((n_vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0);

    // Pass 1: exact row max across full vocab
    float local_max = -FLT_MAX;
    if (vec4_ok) {
        const float4 * p4 = reinterpret_cast<const float4 *>(row_ptr);
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 v = __ldg(p4 + i);
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = tid; i < n_vocab; i += 256) {
            local_max = fmaxf(local_max, __ldg(row_ptr + i));
        }
    }

    __shared__ float s_red[8];
    local_max = rl_warp_reduce_max(local_max);
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_red[lane] : -FLT_MAX;
        m = rl_warp_reduce_max(m);
        if (lane == 0) s_red[0] = m;
    }
    __syncthreads();
    const float row_max = s_red[0];

    // Pass 2: sum exp(x - row_max) (row hot in V100 6 MB L2 cache)
    float local_sum = 0.0f;
    if (vec4_ok) {
        const float4 * p4 = reinterpret_cast<const float4 *>(row_ptr);
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 v = __ldg(p4 + i);
            local_sum += expf(v.x - row_max) + expf(v.y - row_max) + expf(v.z - row_max) + expf(v.w - row_max);
        }
    } else {
        for (int i = tid; i < n_vocab; i += 256) {
            local_sum += expf(__ldg(row_ptr + i) - row_max);
        }
    }

    local_sum = rl_warp_reduce_sum(local_sum);
    if (lane == 0) s_red[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = rl_warp_reduce_sum(s);
        if (lane == 0) {
            const float lse = row_max + logf(s);
            d_lse[row] = lse;
            if (d_tgt_ids != nullptr && d_tgt_lp != nullptr) {
                const int32_t tid_tok = d_tgt_ids[row];
                d_tgt_lp[row] = (tid_tok >= 0 && tid_tok < n_vocab)
                    ? (__ldg(row_ptr + tid_tok) - lse)
                    : 0.0f;
            }
        }
    }
}

__global__ void volta_rl_gather_lp_pol_kernel(
    const float * __restrict__ logits,
    int64_t row_stride,
    int n_vocab,
    const float * __restrict__ d_lse_q,
    const int32_t * __restrict__ d_rows,
    const int32_t * __restrict__ d_tok_ids,
    int n_queries,
    float * __restrict__ d_out_lp)
{
    const int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= n_queries) return;
    const int32_t r   = d_rows[q];
    const int32_t tok = d_tok_ids[q];
    if (r >= 0 && tok >= 0 && tok < n_vocab) {
        const float lg = __ldg(logits + (int64_t)r * row_stride + tok);
        d_out_lp[q] = lg - d_lse_q[q];
    } else {
        d_out_lp[q] = 0.0f;
    }
}

struct rl_lse_scratch {
    float   * d_f32_a = nullptr;
    float   * d_f32_b = nullptr;
    int32_t * d_i32_a = nullptr;
    int32_t * d_i32_b = nullptr;
    ggml_cuda_rl_sample_req * d_sreq = nullptr;
    ggml_cuda_rl_sample_out * d_sout = nullptr;
    int cap = 0;
    float * d_logits_snap = nullptr;
    size_t  snap_cap_floats = 0;
    const void * snap_src = nullptr;
    int     snap_rows = 0;
    int     snap_vocab = 0;

    bool ensure_snap(size_t n_floats) {
        if (n_floats <= snap_cap_floats) return true;
        if (d_logits_snap) cudaFree(d_logits_snap);
        d_logits_snap = nullptr;
        snap_cap_floats = 0;
        if (cudaMalloc(&d_logits_snap, n_floats * sizeof(float)) != cudaSuccess) return false;
        snap_cap_floats = n_floats;
        return true;
    }

    bool ensure(int n) {
        if (n <= cap) return true;
        const int new_cap = std::max(256, n * 2);
        if (d_f32_a) cudaFree(d_f32_a);
        if (d_f32_b) cudaFree(d_f32_b);
        if (d_i32_a) cudaFree(d_i32_a);
        if (d_i32_b) cudaFree(d_i32_b);
        if (d_sreq)  cudaFree(d_sreq);
        if (d_sout)  cudaFree(d_sout);
        d_f32_a = d_f32_b = nullptr;
        d_i32_a = d_i32_b = nullptr;
        d_sreq  = nullptr;
        d_sout  = nullptr;
        cap = 0;
        if (cudaMalloc(&d_f32_a, (size_t)new_cap * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_f32_b, (size_t)new_cap * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_i32_a, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_i32_b, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_sreq,  (size_t)new_cap * sizeof(ggml_cuda_rl_sample_req)) != cudaSuccess) return false;
        if (cudaMalloc(&d_sout,  (size_t)new_cap * sizeof(ggml_cuda_rl_sample_out)) != cudaSuccess) return false;
        cap = new_cap;
        return true;
    }
};

static __device__ __forceinline__ double rl_warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ int rl_logit_hist_bin(float row_max, float v) {
    if (!(v <= row_max)) return 31;
    const float diff = row_max - v;
    if (!isfinite(diff)) return 31;
    if (diff < 0.5f) {
        int b = (int)(diff * 16.0f);
        return b < 0 ? 0 : (b > 7 ? 7 : b);
    }
    if (diff < 8.5f) {
        int b = 8 + (int)((diff - 0.5f) * 2.0f);
        return b < 8 ? 8 : (b > 23 ? 23 : b);
    }
    if (diff < 22.5f) {
        int b = 24 + (int)((diff - 8.5f) * 0.5f);
        return b < 24 ? 24 : (b > 30 ? 30 : b);
    }
    return 31;
}

static __device__ __forceinline__ bool rl_cand_comes_before(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void volta_rl_sample_rows_kernel(
    const float * __restrict__ logits,
    int64_t row_stride,
    int n_vocab,
    const float * __restrict__ d_lse_q,
    const ggml_cuda_rl_sample_req * __restrict__ d_reqs,
    int n_queries,
    ggml_cuda_rl_sample_out * __restrict__ d_outs)
{
    const int q = (int)blockIdx.x;
    if (q >= n_queries) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const ggml_cuda_rl_sample_req req = d_reqs[q];
    const float lse_q = d_lse_q[q];
    if (req.dev_row < 0 || n_vocab <= 0) {
        if (tid == 0) {
            d_outs[q] = { 0, 1, 0.0f, 0.0f };
        }
        return;
    }

    const float * row_ptr = logits + (int64_t)req.dev_row * row_stride;
    const bool vec4_ok = ((n_vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0);

    __shared__ float   s_fred[8];
    __shared__ int32_t s_ired[8];
    __shared__ double  s_dred[8];
    __shared__ double  s_dred2[8];
    __shared__ int     s_hist[32];
    __shared__ float   s_val[4096];
    __shared__ int32_t s_id[4096];
    __shared__ int     s_cnt;
    __shared__ int     s_max_bin;
    __shared__ int     s_ncand;
    __shared__ int     s_kpow2;

    // 1. Greedy fast-path (1 single coalesced pass across full vocab!)
    if (req.temp <= 0.0f || req.top_k == 1) {
        float   best_val = -FLT_MAX;
        int32_t best_id  = INT32_MAX;
        if (vec4_ok) {
            const float4 * p4 = reinterpret_cast<const float4 *>(row_ptr);
            const int n4 = n_vocab >> 2;
            for (int i = tid; i < n4; i += 256) {
                const float4 v = __ldg(p4 + i);
                const int32_t base = i << 2;
                if (rl_cand_comes_before(v.x, base + 0, best_val, best_id)) { best_val = v.x; best_id = base + 0; }
                if (rl_cand_comes_before(v.y, base + 1, best_val, best_id)) { best_val = v.y; best_id = base + 1; }
                if (rl_cand_comes_before(v.z, base + 2, best_val, best_id)) { best_val = v.z; best_id = base + 2; }
                if (rl_cand_comes_before(v.w, base + 3, best_val, best_id)) { best_val = v.w; best_id = base + 3; }
            }
        } else {
            for (int i = tid; i < n_vocab; i += 256) {
                const float v = __ldg(row_ptr + i);
                if (rl_cand_comes_before(v, i, best_val, best_id)) { best_val = v; best_id = i; }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_val, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id,  off);
            if (rl_cand_comes_before(ov, oi, best_val, best_id)) { best_val = ov; best_id = oi; }
        }
        if (lane == 0) { s_fred[wid] = best_val; s_ired[wid] = best_id; }
        __syncthreads();
        if (wid == 0) {
            float   bv = (lane < 8) ? s_fred[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_ired[lane] : INT32_MAX;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (rl_cand_comes_before(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                if (bi >= 0 && bi < n_vocab) {
                    d_outs[q] = { bi, 0, bv - lse_q, 1.0f };
                } else {
                    d_outs[q] = { 0, 1, 0.0f, 0.0f };
                }
            }
        }
        return;
    }

    if (req.top_k > 4096) {
        if (tid == 0) {
            d_outs[q] = { 0, 1, 0.0f, 0.0f };
        }
        return;
    }

    // 2. Stochastic exact path: Pass 1 -> exact row_max + clear histogram
    if (tid < 32) s_hist[tid] = 0;
    float local_max = -FLT_MAX;
    if (vec4_ok) {
        const float4 * p4 = reinterpret_cast<const float4 *>(row_ptr);
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 v = __ldg(p4 + i);
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = tid; i < n_vocab; i += 256) {
            local_max = fmaxf(local_max, __ldg(row_ptr + i));
        }
    }
    local_max = rl_warp_reduce_max(local_max);
    if (lane == 0) s_fred[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_fred[lane] : -FLT_MAX;
        m = rl_warp_reduce_max(m);
        if (lane == 0) s_fred[0] = m;
    }
    __syncthreads();
    const float row_max = s_fred[0];
    if (!isfinite(row_max)) {
        if (tid == 0) d_outs[q] = { 0, 1, 0.0f, 0.0f };
        return;
    }

    // 2a. Untruncated categorical fast-path (temp > 0, top_k <= 0, top_p >= 1.0, min_p <= 0):
    //     Walks ascending token IDs 0..n_vocab-1 in contiguous per-thread slices matching llama_sampler_dist_apply!
    if (req.top_k <= 0 && req.top_p >= 1.0f && req.min_p <= 0.0f) {
        double * s_chunk_sum = reinterpret_cast<double *>(s_val); // 256 doubles = 2 KiB inside 8 KiB s_val
        const float inv_t    = 1.0f / req.temp;
        const float max_sc   = row_max * inv_t;
        const int   chunk    = (n_vocab + 255) >> 8;
        const int   c_beg    = tid * chunk;
        const int   c_end    = min(n_vocab, c_beg + chunk);
        double my_sum = 0.0;
        for (int i = c_beg; i < c_end; ++i) {
            const float v = __ldg(row_ptr + i);
            if (isfinite(v)) {
                my_sum += (inv_t == 1.0f) ? (double)expf(v - row_max) : (double)expf(v * inv_t - max_sc);
            }
        }
        s_chunk_sum[tid] = my_sum;
        __syncthreads();

        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 256; ++t) tot += s_chunk_sum[t];
            if (!(tot > 0.0)) {
                s_ired[0] = -1;
            } else {
                const double tgt = tot * req.u_rand;
                double run = 0.0;
                int win_t = 255;
                while (win_t > 0 && win_t * chunk >= n_vocab) --win_t;
                double pre_win = 0.0;
                for (int t = 0; t < 256; ++t) {
                    if (t * chunk >= n_vocab) break;
                    const double nxt = run + s_chunk_sum[t];
                    if (nxt >= tgt) {
                        win_t   = t;
                        pre_win = run;
                        break;
                    }
                    run     = nxt;
                    pre_win = run;
                }
                s_ired[0]  = win_t;
                s_dred[0]  = tot;
                s_dred2[0] = tgt - pre_win;
            }
        }
        __syncthreads();

        const int win_t = s_ired[0];
        if (win_t < 0) {
            if (tid == 0) d_outs[q] = { 0, 1, 0.0f, 0.0f };
            return;
        }
        if (tid == win_t) {
            const double tot = s_dred[0];
            const double rem = s_dred2[0];
            double run = 0.0;
            int    sel = max(c_beg, c_end - 1);
            float  p_sel = 0.0f;
            for (int i = c_beg; i < c_end; ++i) {
                const float v = __ldg(row_ptr + i);
                const float p = isfinite(v)
                    ? ((inv_t == 1.0f) ? expf(v - row_max) : expf(v * inv_t - max_sc))
                    : 0.0f;
                p_sel = p;
                sel   = i;
                run  += (double)p;
                if (run >= rem) break;
            }
            const float raw_sel = __ldg(row_ptr + sel);
            d_outs[q] = { sel, 0, raw_sel - lse_q, (float)((double)p_sel / tot) };
        }
        return;
    }

    // Pass 2 (L2-hot): exact total_exp_raw, total_exp_temp, and 32-bin monotone logit histogram
    const float inv_temp   = 1.0f / req.temp;
    const float max_scaled = row_max * inv_temp;
    double lsum_raw = 0.0;
    double lsum_tmp = 0.0;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = __ldg(row_ptr + i);
        if (isfinite(v)) {
            lsum_raw += (double)expf(v - row_max);
            lsum_tmp += (inv_temp == 1.0f) ? (double)expf(v - row_max) : (double)expf(v * inv_temp - max_scaled);
            const int b = rl_logit_hist_bin(row_max, v);
            atomicAdd(&s_hist[b], 1);
        }
    }
    lsum_raw = rl_warp_reduce_sum_f64(lsum_raw);
    lsum_tmp = rl_warp_reduce_sum_f64(lsum_tmp);
    if (lane == 0) {
        s_dred[wid]  = lsum_raw;
        s_dred2[wid] = lsum_tmp;
    }
    __syncthreads();
    if (wid == 0) {
        double sr = (lane < 8) ? s_dred[lane]  : 0.0;
        double st = (lane < 8) ? s_dred2[lane] : 0.0;
        sr = rl_warp_reduce_sum_f64(sr);
        st = rl_warp_reduce_sum_f64(st);
        if (lane == 0) {
            s_dred[0]  = sr;
            s_dred2[0] = st;
            int cum = 0;
            int mb  = -1;
            const int max_b = (n_vocab <= 4096) ? 31 : 30;
            for (int b = 0; b <= max_b; ++b) {
                if (cum + s_hist[b] <= 4096) {
                    cum += s_hist[b];
                    mb = b;
                } else {
                    break;
                }
            }
            s_max_bin = mb;
            s_ncand   = cum;
            int kp = 16;
            while (kp < cum && kp < 4096) kp <<= 1;
            s_kpow2 = kp;
            s_cnt   = 0;
        }
    }
    __syncthreads();

    const int max_bin = s_max_bin;
    const int n_cand  = s_ncand;
    const int k_pow2  = s_kpow2;
    if (max_bin < 0 || n_cand <= 0 || n_cand > 4096) {
        if (tid == 0) d_outs[q] = { 0, 1, 0.0f, 0.0f };
        return;
    }

    // Pass 3 (L2-hot): compact exact top n_cand <= 4096 candidates & bitonic sort in SMEM
    for (int j = tid; j < k_pow2; j += 256) {
        s_val[j] = -FLT_MAX;
        s_id[j]  = INT32_MAX;
    }
    __syncthreads();

    for (int i = tid; i < n_vocab; i += 256) {
        const float v = __ldg(row_ptr + i);
        if (isfinite(v) && rl_logit_hist_bin(row_max, v) <= max_bin) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < 4096) {
                s_val[pos] = v;
                s_id[pos]  = i;
            }
        }
    }
    __syncthreads();

    for (int sz = 2; sz <= k_pow2; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < k_pow2; idx += 256) {
                const int ixj = idx ^ stride;
                if (ixj > idx) {
                    const bool dir_desc = ((idx & sz) == 0);
                    const float   va = s_val[idx];
                    const int32_t ia = s_id[idx];
                    const float   vb = s_val[ixj];
                    const int32_t ib = s_id[ixj];
                    const bool swap_needed = dir_desc
                        ? rl_cand_comes_before(vb, ib, va, ia)
                        : rl_cand_comes_before(va, ia, vb, ib);
                    if (swap_needed) {
                        s_val[idx] = vb; s_id[idx] = ib;
                        s_val[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Step 4: Thread 0 runs exact sampler chain stages in order + llama_sampler_dist CDF draw
    if (tid == 0) {
        const double total_exp_raw  = s_dred[0];
        const double total_exp_temp = s_dred2[0];
        const int    min_keep       = req.min_keep > 1 ? req.min_keep : 1;

        int  n_kept           = n_cand;
        bool truncated_closed = (n_cand == n_vocab);
        bool scaled_by_temp   = false;

        for (int st = 0; st < 4; ++st) {
            const int op = (req.stage_order >> (st * 4)) & 0xf;
            if (op == 0) break;

            if (op == 1) { // TOP_K
                if (req.top_k > 0) {
                    if (!truncated_closed && req.top_k > n_cand) {
                        d_outs[q] = { 0, 1, 0.0f, 0.0f };
                        return;
                    }
                    if (req.top_k < n_kept) {
                        n_kept = req.top_k;
                    }
                    truncated_closed = true;
                }
            } else if (op == 4) { // TEMP
                if (!scaled_by_temp) {
                    for (int i = 0; i < n_kept; ++i) {
                        s_val[i] *= inv_temp;
                    }
                    scaled_by_temp = true;
                }
            } else if (op == 2) { // TOP_P
                if (req.top_p < 1.0f) {
                    double denom = 0.0;
                    if (truncated_closed) {
                        const float m0 = s_val[0];
                        for (int i = 0; i < n_kept; ++i) {
                            denom += (double)expf(s_val[i] - m0);
                        }
                    } else {
                        denom = scaled_by_temp ? total_exp_temp : total_exp_raw;
                    }
                    if (!(denom > 0.0)) {
                        d_outs[q] = { 0, 1, 0.0f, 0.0f };
                        return;
                    }
                    const float m0 = s_val[0];
                    float cum_sum = 0.0f;
                    bool hit = false;
                    for (int i = 0; i < n_kept; ++i) {
                        const float p_i = (float)((double)expf(s_val[i] - m0) / denom);
                        cum_sum += p_i;
                        if (cum_sum >= req.top_p && (i + 1) >= min_keep) {
                            n_kept = i + 1;
                            truncated_closed = true;
                            hit = true;
                            break;
                        }
                    }
                    if (!hit && !truncated_closed) {
                        d_outs[q] = { 0, 1, 0.0f, 0.0f };
                        return;
                    }
                }
            } else if (op == 3) { // MIN_P
                if (req.min_p > 0.0f && n_kept > 1) {
                    const float thresh = s_val[0] + logf(req.min_p);
                    bool hit = false;
                    for (int i = 1; i < n_kept; ++i) {
                        if (s_val[i] < thresh && i >= min_keep) {
                            n_kept = i;
                            truncated_closed = true;
                            hit = true;
                            break;
                        }
                    }
                    if (!hit && !truncated_closed) {
                        d_outs[q] = { 0, 1, 0.0f, 0.0f };
                        return;
                    }
                }
            }
        }

        if (!truncated_closed || n_kept <= 0) {
            d_outs[q] = { 0, 1, 0.0f, 0.0f };
            return;
        }

        if (n_kept == 1) {
            const int32_t sel_id  = s_id[0];
            const float   raw_sel = __ldg(row_ptr + sel_id);
            d_outs[q] = { sel_id, 0, raw_sel - lse_q, 1.0f };
            return;
        }

        const float m0 = s_val[0];
        double sum_cum = 0.0;
        for (int i = 0; i < n_kept; ++i) {
            const float p = expf(s_val[i] - m0);
            s_val[i] = p;
            sum_cum += (double)p;
        }
        const double sum_tgt = sum_cum * req.u_rand;
        double sum_run = 0.0;
        int sel = n_kept - 1;
        for (int i = 0; i < n_kept; ++i) {
            sum_run += (double)s_val[i];
            if (sum_run >= sum_tgt) {
                sel = i;
                break;
            }
        }
        const int32_t sel_id  = s_id[sel];
        const float   raw_sel = __ldg(row_ptr + sel_id);
        const float   p_norm  = (sum_cum > 0.0) ? (float)((double)s_val[sel] / sum_cum) : 0.0f;
        d_outs[q] = { sel_id, 0, raw_sel - lse_q, p_norm };
    }
}

static std::mutex g_rl_lse_mutex;
static rl_lse_scratch g_rl_lse_scratch[GGML_CUDA_MAX_DEVICES];

static void rl_sync_stream_impl(int device, cudaStream_t stream) {
    if (!ggml_cuda_blocking_sync_enabled()) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    thread_local cudaEvent_t tl_ev[GGML_CUDA_MAX_DEVICES] = {};
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        if (tl_ev[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventCreateWithFlags(&tl_ev[device], cudaEventBlockingSync | cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(tl_ev[device], stream));
        CUDA_CHECK(cudaEventSynchronize(tl_ev[device]));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

} // namespace

bool ggml_cuda_blocking_sync_enabled() {
    static const bool enabled = []() {
        const char * e1 = getenv("LLAMA_CUDA_BLOCKING_SYNC");
        if (e1 != nullptr) return atoi(e1) != 0;
        const char * e2 = getenv("GGML_CUDA_BLOCKING_SYNC");
        if (e2 != nullptr) return atoi(e2) != 0;
        return false;
    }();
    return enabled;
}

void ggml_cuda_backend_synchronize_stream(ggml_backend_t backend) {
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    rl_sync_stream_impl(cuda_ctx->device, cuda_ctx->stream());
}

bool ggml_cuda_rl_full_vocab_lse(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    int n_rows,
    float * lse_host_out,
    const int32_t * tgt_ids_host,
    float * tgt_lp_host_out)
{
    if (!backend || !t_logits || !t_logits->data || !lse_host_out || n_rows <= 0) {
        return false;
    }
    if (t_logits->type != GGML_TYPE_F32) {
        return false;
    }
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    const int n_vocab = (int)t_logits->ne[0];
    const int64_t row_stride = (int64_t)(t_logits->nb[1] / sizeof(float));

    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    auto & sc = g_rl_lse_scratch[cuda_ctx->device];
    if (!sc.ensure(n_rows)) {
        return false;
    }

    const bool want_tgt = (tgt_ids_host != nullptr && tgt_lp_host_out != nullptr);
    if (want_tgt) {
        CUDA_CHECK(cudaMemcpyAsync(sc.d_i32_a, tgt_ids_host, (size_t)n_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    volta_rl_full_vocab_lse_kernel<<<n_rows, 256, 0, stream>>>(
        reinterpret_cast<const float *>(t_logits->data),
        row_stride,
        n_vocab,
        n_rows,
        sc.d_f32_a,
        want_tgt ? sc.d_i32_a : nullptr,
        want_tgt ? sc.d_f32_b : nullptr);
    CUDA_CHECK(cudaGetLastError());

    // Snapshot t_logits into dedicated GPU buffer (<= 256 rows = <= 197.3 MiB on 32 GB V100;
    // <= 1024 rows = <= 789.3 MiB on >40 GB GPUs such as 98 GB Colab G4 running 24..64 spec slots)
    // so child speculative schedulers or trailing ubatches can NEVER clobber t_logits before gather_lp_pol / sample_rows runs!
    sc.snap_src = nullptr;
    sc.snap_rows = 0;
    const int max_snap_rows = (ggml_cuda_info().devices[cuda_ctx->device].total_vram > (40ULL << 30)) ? 1024 : 256;
    if (n_rows <= max_snap_rows && row_stride == (int64_t)n_vocab) {
        const size_t nf = (size_t)n_rows * (size_t)n_vocab;
        if (sc.ensure_snap(nf)) {
            CUDA_CHECK(cudaMemcpyAsync(sc.d_logits_snap, t_logits->data, nf * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            sc.snap_src   = t_logits->data;
            sc.snap_rows  = n_rows;
            sc.snap_vocab = n_vocab;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(lse_host_out, sc.d_f32_a, (size_t)n_rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (want_tgt) {
        CUDA_CHECK(cudaMemcpyAsync(tgt_lp_host_out, sc.d_f32_b, (size_t)n_rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    rl_sync_stream_impl(cuda_ctx->device, stream);
    return true;
}

bool ggml_cuda_rl_gather_lp_pol(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    const float * lse_host,
    const int32_t * rows_host,
    const int32_t * tok_ids_host,
    int n_queries,
    float * lp_pol_host_out)
{
    if (!backend || !t_logits || !t_logits->data || !lse_host || !rows_host || !tok_ids_host || !lp_pol_host_out || n_queries <= 0) {
        return false;
    }
    if (t_logits->type != GGML_TYPE_F32) {
        return false;
    }
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    const int n_vocab = (int)t_logits->ne[0];
    const int64_t row_stride = (int64_t)(t_logits->nb[1] / sizeof(float));

    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    auto & sc = g_rl_lse_scratch[cuda_ctx->device];
    if (!sc.ensure(n_queries)) {
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(sc.d_f32_a, lse_host,     (size_t)n_queries * sizeof(float),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(sc.d_i32_a, rows_host,    (size_t)n_queries * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(sc.d_i32_b, tok_ids_host, (size_t)n_queries * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    bool use_snap = (sc.d_logits_snap != nullptr && sc.snap_src == t_logits->data && sc.snap_vocab == n_vocab && row_stride == (int64_t)n_vocab);
    if (use_snap) {
        for (int q = 0; q < n_queries; ++q) {
            if (rows_host[q] < 0 || rows_host[q] >= sc.snap_rows) { use_snap = false; break; }
        }
    }
    const float * src_logits = use_snap ? sc.d_logits_snap : reinterpret_cast<const float *>(t_logits->data);
    const int grid = (n_queries + 255) / 256;
    volta_rl_gather_lp_pol_kernel<<<grid, 256, 0, stream>>>(
        src_logits,
        row_stride,
        n_vocab,
        sc.d_f32_a,
        sc.d_i32_a,
        sc.d_i32_b,
        n_queries,
        sc.d_f32_b);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(lp_pol_host_out, sc.d_f32_b, (size_t)n_queries * sizeof(float), cudaMemcpyDeviceToHost, stream));
    rl_sync_stream_impl(cuda_ctx->device, stream);
    return true;
}

bool ggml_cuda_rl_sample_rows(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    const float * lse_host,
    const ggml_cuda_rl_sample_req * reqs_host,
    int n_queries,
    ggml_cuda_rl_sample_out * outs_host)
{
    if (!backend || !t_logits || !t_logits->data || !lse_host || !reqs_host || !outs_host || n_queries <= 0) {
        return false;
    }
    if (t_logits->type != GGML_TYPE_F32) {
        return false;
    }
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    const int n_vocab = (int)t_logits->ne[0];
    const int64_t row_stride = (int64_t)(t_logits->nb[1] / sizeof(float));

    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    auto & sc = g_rl_lse_scratch[cuda_ctx->device];
    if (!sc.ensure(n_queries)) {
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(sc.d_f32_a, lse_host,  (size_t)n_queries * sizeof(float),                   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(sc.d_sreq,  reqs_host, (size_t)n_queries * sizeof(ggml_cuda_rl_sample_req), cudaMemcpyHostToDevice, stream));

    bool use_snap = (sc.d_logits_snap != nullptr && sc.snap_src == t_logits->data && sc.snap_vocab == n_vocab && row_stride == (int64_t)n_vocab);
    if (use_snap) {
        for (int q = 0; q < n_queries; ++q) {
            if (reqs_host[q].dev_row < 0 || reqs_host[q].dev_row >= sc.snap_rows) { use_snap = false; break; }
        }
    }
    if (!use_snap) {
        return false;
    }
    const float * src_logits = sc.d_logits_snap;

    volta_rl_sample_rows_kernel<<<n_queries, 256, 0, stream>>>(
        src_logits,
        row_stride,
        n_vocab,
        sc.d_f32_a,
        sc.d_sreq,
        n_queries,
        sc.d_sout);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(outs_host, sc.d_sout, (size_t)n_queries * sizeof(ggml_cuda_rl_sample_out), cudaMemcpyDeviceToHost, stream));
    rl_sync_stream_impl(cuda_ctx->device, stream);
    return true;
}

bool ggml_cuda_rl_has_logits_snap(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    int n_rows)
{
    if (!backend || !t_logits || !t_logits->data || n_rows <= 0 || t_logits->type != GGML_TYPE_F32) {
        return false;
    }
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const int n_vocab = (int)t_logits->ne[0];
    const int64_t row_stride = (int64_t)(t_logits->nb[1] / sizeof(float));
    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    const auto & sc = g_rl_lse_scratch[cuda_ctx->device];
    return sc.d_logits_snap != nullptr
        && sc.snap_src == t_logits->data
        && sc.snap_vocab == n_vocab
        && row_stride == (int64_t)n_vocab
        && n_rows <= sc.snap_rows;
}

bool ggml_cuda_rl_copy_snap_row(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    int dev_row,
    float * dst_host,
    int n_vocab)
{
    if (!backend || !t_logits || !t_logits->data || !dst_host || n_vocab <= 0 || t_logits->type != GGML_TYPE_F32) {
        return false;
    }
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    const auto & sc = g_rl_lse_scratch[cuda_ctx->device];
    if (!sc.d_logits_snap || sc.snap_src != t_logits->data || sc.snap_vocab != n_vocab || dev_row < 0 || dev_row >= sc.snap_rows) {
        return false;
    }
    const float * src_row = sc.d_logits_snap + (size_t)dev_row * (size_t)n_vocab;
    CUDA_CHECK(cudaMemcpyAsync(dst_host, src_row, (size_t)n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
    rl_sync_stream_impl(cuda_ctx->device, stream);
    return true;
}

namespace {

static constexpr int KQ_MIRROR_SLOTS = 16;
static constexpr int KQ_QINFO_RING   = 64;
static constexpr int KQ_MAX_DIRTY_INC = 512;

struct kq_resolved_query_dev {
    const int32_t  * d_pos;
    const uint64_t * d_seq_bits;
    int32_t          n_cells;
    int32_t          n_words;
    int32_t          used_hi;
    int32_t          p1;
    int32_t          seq_pos_min;
    int32_t          row_slice_idx;
};

struct kv_cells_gpu_mirror {
    uint64_t   uid        = 0;
    uint64_t   synced_gen = 0;
    uint64_t   last_tick  = 0;
    uint32_t   n_cells    = 0;
    uint32_t   n_words    = 0;
    uint32_t   cap_seqs   = 0;
    int32_t  * d_pos      = nullptr; // [n_words * 64]
    uint64_t * d_seq_bits = nullptr; // [cap_seqs * n_words]
    uint8_t  * d_stage    = nullptr;
    size_t     stage_cap  = 0;

    void release() {
        if (d_pos)      { cudaFree(d_pos);      d_pos      = nullptr; }
        if (d_seq_bits) { cudaFree(d_seq_bits); d_seq_bits = nullptr; }
        if (d_stage)    { cudaFree(d_stage);    d_stage    = nullptr; }
        uid = 0;
        synced_gen = 0;
        last_tick = 0;
        n_cells = 0;
        n_words = 0;
        cap_seqs = 0;
        stage_cap = 0;
    }

    bool ensure_stage(size_t nbytes) {
        if (nbytes <= stage_cap) return true;
        if (d_stage) { cudaFree(d_stage); d_stage = nullptr; stage_cap = 0; }
        const size_t alloc_b = std::max<size_t>(65536, nbytes * 2);
        if (cudaMalloc(&d_stage, alloc_b) != cudaSuccess) return false;
        stage_cap = alloc_b;
        return true;
    }
};

struct kq_mask_device_state {
    uint64_t              tick = 0;
    kv_cells_gpu_mirror   mirrors[KQ_MIRROR_SLOTS];
    kq_resolved_query_dev * d_qring = nullptr;
    int                   qring_cap_per_slot = 0;
    int                   qring_cursor = 0;
    int32_t             * d_rows_ring[8] = {};
    size_t                rows_ring_cap[8] = {};
    int                   rows_ring_cursor = 0;
    std::vector<uint8_t>  h_pack;
    std::vector<kq_resolved_query_dev> h_qtmp;

    void release_all() {
        for (int i = 0; i < KQ_MIRROR_SLOTS; ++i) {
            mirrors[i].release();
        }
        if (d_qring) {
            cudaFree(d_qring);
            d_qring = nullptr;
        }
        qring_cap_per_slot = 0;
        qring_cursor = 0;
        for (int i = 0; i < 8; ++i) {
            if (d_rows_ring[i]) {
                cudaFree(d_rows_ring[i]);
                d_rows_ring[i] = nullptr;
            }
            rows_ring_cap[i] = 0;
        }
        rows_ring_cursor = 0;
    }

    kq_resolved_query_dev * alloc_qslot(int n_tokens) {
        if (n_tokens > qring_cap_per_slot) {
            const int new_cap = std::max(512, n_tokens * 2);
            if (d_qring) { cudaFree(d_qring); d_qring = nullptr; qring_cap_per_slot = 0; }
            if (cudaMalloc(&d_qring, (size_t)KQ_QINFO_RING * (size_t)new_cap * sizeof(kq_resolved_query_dev)) != cudaSuccess) {
                return nullptr;
            }
            qring_cap_per_slot = new_cap;
            qring_cursor = 0;
        }
        const int slot = qring_cursor;
        qring_cursor = (qring_cursor + 1) & (KQ_QINFO_RING - 1);
        return d_qring + (size_t)slot * (size_t)qring_cap_per_slot;
    }

    int32_t * alloc_rows_slot(size_t n_ints) {
        const int slot = rows_ring_cursor;
        rows_ring_cursor = (rows_ring_cursor + 1) & 7;
        if (n_ints > rows_ring_cap[slot]) {
            if (d_rows_ring[slot]) { cudaFree(d_rows_ring[slot]); d_rows_ring[slot] = nullptr; rows_ring_cap[slot] = 0; }
            const size_t new_cap = std::max<size_t>(4096, n_ints);
            if (cudaMalloc(&d_rows_ring[slot], new_cap * sizeof(int32_t)) != cudaSuccess) {
                return nullptr;
            }
            rows_ring_cap[slot] = new_cap;
        }
        return d_rows_ring[slot];
    }
};

static kq_mask_device_state g_kq_mask_state[GGML_CUDA_MAX_DEVICES];

static inline uint32_t kq_next_cap_seqs(uint32_t max_seq_seen) {
    uint32_t c = 8;
    while (c < max_seq_seen && c < 256) c <<= 1;
    return std::max<uint32_t>(c, max_seq_seen);
}

__global__ void scatter_dirty_kv_words_kernel(
    int32_t        * __restrict__ d_pos,
    uint64_t       * __restrict__ d_seq_bits,
    uint32_t                      n_words,
    uint32_t                      cap_seqs,
    const uint32_t * __restrict__ d_dirty_w,
    const int32_t  * __restrict__ d_dirty_pos,
    const uint64_t * __restrict__ d_dirty_seq)
{
    const uint32_t k   = (uint32_t)blockIdx.x;
    const uint32_t tid = (uint32_t)threadIdx.x; // 0..63
    const uint32_t w   = d_dirty_w[k];
    if (w >= n_words) return;

    d_pos[((size_t)w << 6) + tid] = d_dirty_pos[((size_t)k << 6) + tid];
    for (uint32_t s = tid; s < cap_seqs; s += 64u) {
        d_seq_bits[(size_t)s * (size_t)n_words + w] = d_dirty_seq[(size_t)k * (size_t)cap_seqs + s];
    }
}

static __device__ __forceinline__ bool dev_is_masked_swa(uint32_t n_swa, int32_t swa_type, int32_t p0, int32_t p1) {
    switch (swa_type) {
        case 0: // LLAMA_SWA_TYPE_NONE
            return false;
        case 1: // LLAMA_SWA_TYPE_STANDARD
            return (p1 - p0) >= (int32_t)n_swa;
        case 2: { // LLAMA_SWA_TYPE_CHUNKED (matches C++ uint32_t promotion `(p1 / n_swa) * n_swa`)
            const int32_t pos_chunk_start = (int32_t)(((uint32_t)p1 / n_swa) * n_swa);
            return p0 < pos_chunk_start;
        }
        case 3: { // LLAMA_SWA_TYPE_SYMMETRIC
            const int32_t half_n_swa = (int32_t)n_swa / 2;
            const int32_t pos_diff   = p1 - p0;
            return (pos_diff < -half_n_swa) || (pos_diff > half_n_swa);
        }
        default:
            return false;
    }
}

// Fast 128-bit vectorized FP16 unified-cache dense mask fill (1 CTA of 256 threads per 64 KV columns across all query rows).
template <bool CAUSAL, bool HAS_SWA>
__global__ void volta_fill_kq_mask_f16_vec8_kernel(
    uint16_t                    * __restrict__ dst_u16,
    int64_t                                    n_kv,
    int32_t                                    n_tokens,
    const int32_t               * __restrict__ d_pos_shared,
    int32_t                                    n_cells,
    int32_t                                    n_words,
    int32_t                                    max_used_hi,
    const kq_resolved_query_dev * __restrict__ d_queries,
    uint32_t                                   n_swa,
    int32_t                                    swa_type,
    bool                                       non_causal_swa_full)
{
    const int32_t word_idx = (int32_t)blockIdx.x;
    const int32_t col0     = word_idx << 6;
    if ((int64_t)col0 >= n_kv) return;

    const int32_t tid     = (int32_t)threadIdx.x; // 0..255
    const int32_t lane8   = tid & 7;              // 0..7 -> 8 halfs (16B uint4) per thread
    const int32_t row_grp = tid >> 3;             // 0..31 -> 32 query rows written in parallel
    const int32_t c_sub0  = lane8 << 3;
    const uint4   drop_v4 = make_uint4(0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u);

    if (col0 >= max_used_hi || word_idx >= n_words) {
        for (int32_t r = row_grp; r < n_tokens; r += 32) {
            uint16_t * row_dst = dst_u16 + (uint64_t)r * (uint64_t)n_kv + col0 + c_sub0;
            *reinterpret_cast<uint4 *>(row_dst) = drop_v4;
        }
        return;
    }

    __shared__ int32_t s_pos[64];
    if (tid < 64) {
        const int32_t c = col0 + tid;
        s_pos[tid] = (c < n_cells) ? __ldg(&d_pos_shared[c]) : -1;
    }
    __syncthreads();

    int32_t p0_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        p0_reg[k] = s_pos[c_sub0 + k];
    }

    for (int32_t r = row_grp; r < n_tokens; r += 32) {
        uint16_t * row_dst = dst_u16 + (uint64_t)r * (uint64_t)n_kv + col0 + c_sub0;
        const kq_resolved_query_dev q = d_queries[r];
        if (col0 >= q.used_hi || q.d_seq_bits == nullptr) {
            *reinterpret_cast<uint4 *>(row_dst) = drop_v4;
            continue;
        }

        const uint64_t seq_w = __ldg(&q.d_seq_bits[word_idx]);
        const uint32_t bits8 = (uint32_t)((seq_w >> c_sub0) & 0xffULL);
        if (bits8 == 0u) {
            *reinterpret_cast<uint4 *>(row_dst) = drop_v4;
            continue;
        }

        uint32_t out_u32[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k0 = pair << 1;
            const int k1 = k0 + 1;

            bool ok0 = ((col0 + c_sub0 + k0) < q.used_hi) && ((bits8 & (1u << k0)) != 0u) && (p0_reg[k0] >= 0);
            if (CAUSAL && ok0) {
                ok0 = (p0_reg[k0] <= q.p1);
            }
            if (HAS_SWA && ok0) {
                const bool in_span0 = non_causal_swa_full && (p0_reg[k0] >= q.seq_pos_min);
                if (!in_span0 && dev_is_masked_swa(n_swa, swa_type, p0_reg[k0], q.p1)) {
                    ok0 = false;
                }
            }

            bool ok1 = ((col0 + c_sub0 + k1) < q.used_hi) && ((bits8 & (1u << k1)) != 0u) && (p0_reg[k1] >= 0);
            if (CAUSAL && ok1) {
                ok1 = (p0_reg[k1] <= q.p1);
            }
            if (HAS_SWA && ok1) {
                const bool in_span1 = non_causal_swa_full && (p0_reg[k1] >= q.seq_pos_min);
                if (!in_span1 && dev_is_masked_swa(n_swa, swa_type, p0_reg[k1], q.p1)) {
                    ok1 = false;
                }
            }

            const uint32_t h0 = ok0 ? 0x0000u : 0xfc00u;
            const uint32_t h1 = ok1 ? 0x0000u : 0xfc00u;
            out_u32[pair] = h0 | (h1 << 16);
        }
        *reinterpret_cast<uint4 *>(row_dst) = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
    }
}

// General fallback kernel supporting both F16 & F32, multi-stream v_cells, arbitrary n_kv, and optional kv_rows slices.
template <bool IS_F16>
__global__ void volta_fill_kq_mask_generic_kernel(
    void                        * __restrict__ dst_raw,
    int64_t                                    n_kv,
    int32_t                                    n_tokens,
    const kq_resolved_query_dev * __restrict__ d_queries,
    const int32_t               * __restrict__ d_rows,
    uint32_t                                   n_swa,
    int32_t                                    swa_type,
    bool                                       causal,
    bool                                       non_causal_swa_full)
{
    const int64_t col = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int32_t r   = (int32_t)blockIdx.y;
    if (col >= n_kv || r >= n_tokens) return;

    const kq_resolved_query_dev q = d_queries[r];
    bool keep = false;

    if (d_rows == nullptr && col >= (int64_t)q.used_hi) {
        keep = false;
    } else {
        const int32_t j = (d_rows != nullptr)
            ? __ldg(&d_rows[(int64_t)q.row_slice_idx * n_kv + col])
            : (int32_t)col;
        if (j >= 0 && j < q.n_cells && q.d_seq_bits != nullptr) {
            const uint32_t w = (uint32_t)j >> 6;
            const uint32_t b = (uint32_t)j & 63u;
            if (w < (uint32_t)q.n_words && ((__ldg(&q.d_seq_bits[w]) >> b) & 1ULL) != 0ULL) {
                const int32_t p0 = __ldg(&q.d_pos[j]);
                if (p0 >= 0) {
                    keep = true;
                    if (causal && p0 > q.p1) {
                        keep = false;
                    }
                    if (keep && swa_type != 0) {
                        const bool in_span = non_causal_swa_full && (p0 >= q.seq_pos_min);
                        if (!in_span && dev_is_masked_swa(n_swa, swa_type, p0, q.p1)) {
                            keep = false;
                        }
                    }
                }
            }
        }
    }

    const uint64_t idx = (uint64_t)r * (uint64_t)n_kv + (uint64_t)col;
    if (IS_F16) {
        reinterpret_cast<uint16_t *>(dst_raw)[idx] = keep ? (uint16_t)0x0000u : (uint16_t)0xfc00u;
    } else {
        reinterpret_cast<float *>(dst_raw)[idx] = keep ? 0.0f : -INFINITY;
    }
}

static kv_cells_gpu_mirror * sync_stream_cells_mirror(
    kq_mask_device_state & st,
    const ggml_kq_mask_stream_cells & sc,
    cudaStream_t stream)
{
    if (sc.cells_uid == 0 || sc.n_cells == 0 || sc.host_pos == nullptr) {
        return nullptr;
    }

    ++st.tick;
    kv_cells_gpu_mirror * m = nullptr;
    for (int i = 0; i < KQ_MIRROR_SLOTS; ++i) {
        if (st.mirrors[i].uid == sc.cells_uid) {
            m = &st.mirrors[i];
            break;
        }
    }

    const uint32_t n_words       = (sc.n_cells + 63u) >> 6;
    const uint32_t need_cap_seqs = kq_next_cap_seqs(std::max<uint32_t>(1u, sc.max_seq_seen));
    bool need_full_sync = false;

    if (m == nullptr) {
        int victim = 0;
        for (int i = 1; i < KQ_MIRROR_SLOTS; ++i) {
            if (st.mirrors[i].uid == 0) { victim = i; break; }
            if (st.mirrors[i].last_tick < st.mirrors[victim].last_tick) victim = i;
        }
        m = &st.mirrors[victim];
        m->release();
        need_full_sync = true;
    } else if (m->n_cells != sc.n_cells) {
        m->release();
        need_full_sync = true;
    }

    m->last_tick = st.tick;

    if (m->d_pos == nullptr) {
        if (cudaMalloc(&m->d_pos, (size_t)n_words * 64u * sizeof(int32_t)) != cudaSuccess) {
            m->release();
            return nullptr;
        }
        m->n_cells = sc.n_cells;
        m->n_words = n_words;
        need_full_sync = true;
    }

    if (m->d_seq_bits == nullptr || need_cap_seqs > m->cap_seqs) {
        uint64_t * new_seq = nullptr;
        if (cudaMalloc(&new_seq, (size_t)need_cap_seqs * (size_t)n_words * sizeof(uint64_t)) != cudaSuccess) {
            m->release();
            return nullptr;
        }
        CUDA_CHECK(cudaMemsetAsync(new_seq, 0, (size_t)need_cap_seqs * (size_t)n_words * sizeof(uint64_t), stream));
        if (!need_full_sync && m->d_seq_bits != nullptr && m->cap_seqs > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                new_seq,
                m->d_seq_bits,
                (size_t)m->cap_seqs * (size_t)n_words * sizeof(uint64_t),
                cudaMemcpyDeviceToDevice,
                stream));
            const uint32_t used_words = (std::min<uint32_t>(sc.used_max_p1, sc.n_cells) + 63u) >> 6;
            if (used_words > 0 && sc.seq_bits_ptrs != nullptr) {
                for (uint32_t s = m->cap_seqs; s < sc.max_seq_seen && s < need_cap_seqs; ++s) {
                    if (sc.seq_bits_ptrs[s] != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            new_seq + (size_t)s * (size_t)n_words,
                            sc.seq_bits_ptrs[s],
                            (size_t)used_words * sizeof(uint64_t),
                            cudaMemcpyHostToDevice,
                            stream));
                    }
                }
            }
        }
        if (m->d_seq_bits) {
            cudaFree(m->d_seq_bits);
        }
        m->d_seq_bits = new_seq;
        m->cap_seqs   = need_cap_seqs;
    }

    if (need_full_sync) {
        m->uid = sc.cells_uid;
        CUDA_CHECK(cudaMemsetAsync(m->d_pos, 0xff, (size_t)n_words * 64u * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(m->d_seq_bits, 0, (size_t)m->cap_seqs * (size_t)n_words * sizeof(uint64_t), stream));

        const uint32_t used_cells = std::min<uint32_t>(sc.used_max_p1, sc.n_cells);
        const uint32_t used_words = (used_cells + 63u) >> 6;
        if (used_cells > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                m->d_pos,
                sc.host_pos,
                (size_t)used_cells * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream));
            if (sc.seq_bits_ptrs != nullptr) {
                for (uint32_t s = 0; s < sc.max_seq_seen && s < m->cap_seqs; ++s) {
                    if (sc.seq_bits_ptrs[s] != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            m->d_seq_bits + (size_t)s * (size_t)n_words,
                            sc.seq_bits_ptrs[s],
                            (size_t)used_words * sizeof(uint64_t),
                            cudaMemcpyHostToDevice,
                            stream));
                    }
                }
            }
        }
        m->synced_gen = sc.mut_gen;
        if (sc.ack_synced) {
            sc.ack_synced(sc.ack_user_ctx, sc.mut_gen);
        }
        return m;
    }

    if (m->synced_gen == sc.mut_gen) {
        return m;
    }

    if (sc.n_dirty_words == 0) {
        m->synced_gen = sc.mut_gen;
        return m;
    }

    if (sc.n_dirty_words <= KQ_MAX_DIRTY_INC && sc.dirty_words != nullptr) {
        const uint32_t W          = sc.n_dirty_words;
        const size_t   off_w      = 0;
        const size_t   bytes_w    = ((size_t)W * sizeof(uint32_t) + 7u) & ~size_t(7u);
        const size_t   off_pos    = off_w + bytes_w;
        const size_t   bytes_pos  = (size_t)W * 64u * sizeof(int32_t);
        const size_t   off_seq    = off_pos + bytes_pos;
        const size_t   bytes_seq  = (size_t)W * (size_t)m->cap_seqs * sizeof(uint64_t);
        const size_t   total_b    = off_seq + bytes_seq;

        if (!m->ensure_stage(total_b)) {
            return nullptr;
        }
        st.h_pack.resize(total_b);
        auto * h_w   = reinterpret_cast<uint32_t *>(st.h_pack.data() + off_w);
        auto * h_pos = reinterpret_cast<int32_t  *>(st.h_pack.data() + off_pos);
        auto * h_seq = reinterpret_cast<uint64_t *>(st.h_pack.data() + off_seq);

        for (uint32_t k = 0; k < W; ++k) {
            const uint32_t w = sc.dirty_words[k];
            h_w[k] = w;
            const uint32_t c0 = w << 6;
            int32_t * dst_p = h_pos + ((size_t)k << 6);
            if (c0 + 64u <= sc.n_cells) {
                memcpy(dst_p, sc.host_pos + c0, 64u * sizeof(int32_t));
            } else {
                for (uint32_t t = 0; t < 64u; ++t) {
                    dst_p[t] = (c0 + t < sc.n_cells) ? sc.host_pos[c0 + t] : -1;
                }
            }
            uint64_t * dst_s = h_seq + (size_t)k * (size_t)m->cap_seqs;
            for (uint32_t s = 0; s < m->cap_seqs; ++s) {
                dst_s[s] = (sc.seq_bits_ptrs != nullptr && s < sc.max_seq_seen && sc.seq_bits_ptrs[s] != nullptr && w < n_words)
                    ? sc.seq_bits_ptrs[s][w]
                    : 0ULL;
            }
        }

        // Pageable host source <= ~60 KB is copied synchronously into the CUDA driver's command ring buffer
        // before cudaMemcpyAsync returns, so st.h_pack can be immediately reused by SWA / subsequent ubatches.
        CUDA_CHECK(cudaMemcpyAsync(m->d_stage, st.h_pack.data(), total_b, cudaMemcpyHostToDevice, stream));
        scatter_dirty_kv_words_kernel<<<W, 64, 0, stream>>>(
            m->d_pos,
            m->d_seq_bits,
            n_words,
            m->cap_seqs,
            reinterpret_cast<const uint32_t *>(m->d_stage + off_w),
            reinterpret_cast<const int32_t  *>(m->d_stage + off_pos),
            reinterpret_cast<const uint64_t *>(m->d_stage + off_seq));
        CUDA_CHECK(cudaGetLastError());
    } else {
        uint32_t max_w = (std::min<uint32_t>(sc.used_max_p1, sc.n_cells) + 63u) >> 6;
        if (sc.dirty_words != nullptr) {
            for (uint32_t k = 0; k < sc.n_dirty_words; ++k) {
                max_w = std::max<uint32_t>(max_w, sc.dirty_words[k] + 1u);
            }
        }
        max_w = std::min<uint32_t>(max_w, n_words);
        const uint32_t sync_cells = std::min<uint32_t>(sc.n_cells, max_w << 6);
        if (sync_cells < (n_words << 6)) {
            CUDA_CHECK(cudaMemsetAsync(
                m->d_pos + sync_cells,
                0xff,
                ((size_t)(n_words << 6) - (size_t)sync_cells) * sizeof(int32_t),
                stream));
        }
        if (sync_cells > 0) {
            CUDA_CHECK(cudaMemcpyAsync(m->d_pos, sc.host_pos, (size_t)sync_cells * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        for (uint32_t s = 0; s < m->cap_seqs; ++s) {
            uint64_t * d_row = m->d_seq_bits + (size_t)s * (size_t)n_words;
            if (sc.seq_bits_ptrs != nullptr && s < sc.max_seq_seen && sc.seq_bits_ptrs[s] != nullptr && max_w > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_row, sc.seq_bits_ptrs[s], (size_t)max_w * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                if (max_w < n_words) {
                    CUDA_CHECK(cudaMemsetAsync(d_row + max_w, 0, (size_t)(n_words - max_w) * sizeof(uint64_t), stream));
                }
            } else {
                CUDA_CHECK(cudaMemsetAsync(d_row, 0, (size_t)n_words * sizeof(uint64_t), stream));
            }
        }
    }

    m->synced_gen = sc.mut_gen;
    if (sc.ack_synced) {
        sc.ack_synced(sc.ack_user_ctx, sc.mut_gen);
    }
    return m;
}

} // namespace

bool ggml_cuda_fill_kq_mask(
    ggml_backend_t backend,
    struct ggml_tensor * dst,
    const struct ggml_kq_mask_fill_params * params)
{
    if (!backend || !dst || !dst->data || !params || params->n_tokens <= 0 || params->n_kv <= 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (params->n_streams_cells <= 0 || !params->streams || !params->queries) {
        return false;
    }
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    auto & st = g_kq_mask_state[cuda_ctx->device];

    kv_cells_gpu_mirror * stream_mirrors[256] = {};
    if (params->n_streams_cells > 256) {
        return false;
    }
    for (int32_t si = 0; si < params->n_streams_cells; ++si) {
        if (params->streams[si].n_cells == 0) {
            stream_mirrors[si] = nullptr;
            continue;
        }
        stream_mirrors[si] = sync_stream_cells_mirror(st, params->streams[si], stream);
        if (!stream_mirrors[si]) {
            return false;
        }
    }

    kq_resolved_query_dev * d_qslot = st.alloc_qslot(params->n_tokens);
    if (!d_qslot) {
        return false;
    }

    st.h_qtmp.resize((size_t)params->n_tokens);
    int32_t max_used_hi = 0;
    for (int32_t r = 0; r < params->n_tokens; ++r) {
        const ggml_kq_mask_query_meta & qm = params->queries[r];
        kq_resolved_query_dev qr = {};
        qr.p1            = qm.p1;
        qr.seq_pos_min   = qm.seq_pos_min;
        qr.row_slice_idx = qm.row_slice_idx;

        if (qm.stream_cells_idx >= 0 && qm.stream_cells_idx < params->n_streams_cells) {
            const auto & sc = params->streams[qm.stream_cells_idx];
            kv_cells_gpu_mirror * m = stream_mirrors[qm.stream_cells_idx];
            if (m != nullptr) {
                qr.d_pos   = m->d_pos;
                qr.n_cells = (int32_t)m->n_cells;
                qr.n_words = (int32_t)m->n_words;
                const bool has_seq = (qm.seq_id >= 0 && (uint32_t)qm.seq_id < sc.max_seq_seen
                                      && (uint32_t)qm.seq_id < m->cap_seqs
                                      && sc.seq_bits_ptrs != nullptr
                                      && sc.seq_bits_ptrs[qm.seq_id] != nullptr);
                if (has_seq) {
                    qr.d_seq_bits = m->d_seq_bits + (size_t)qm.seq_id * (size_t)m->n_words;
                    qr.used_hi    = (params->host_rows == nullptr)
                        ? (int32_t)std::min<int64_t>(params->n_kv, (int64_t)sc.used_max_p1)
                        : (int32_t)params->n_kv;
                } else {
                    qr.d_seq_bits = nullptr;
                    qr.used_hi    = 0;
                }
            }
        }
        max_used_hi = std::max<int32_t>(max_used_hi, qr.used_hi);
        st.h_qtmp[r] = qr;
    }

    CUDA_CHECK(cudaMemcpyAsync(
        d_qslot,
        st.h_qtmp.data(),
        (size_t)params->n_tokens * sizeof(kq_resolved_query_dev),
        cudaMemcpyHostToDevice,
        stream));

    const int32_t * d_rows = nullptr;
    if (params->host_rows != nullptr) {
        const size_t n_row_ints = (size_t)params->n_kv * (size_t)std::max<int64_t>(1, params->n_stream_mask);
        int32_t * d_rslot = st.alloc_rows_slot(n_row_ints);
        if (!d_rslot) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_rslot, params->host_rows, n_row_ints * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        d_rows = d_rslot;
    }

    const bool can_vec8_f16 = (dst->type == GGML_TYPE_F16)
        && (d_rows == nullptr)
        && (params->n_streams_cells == 1)
        && (stream_mirrors[0] != nullptr)
        && ((params->n_kv & 63) == 0)
        && ((reinterpret_cast<uintptr_t>(dst->data) & 15u) == 0u);

    const bool causal = (params->causal != 0);
    const bool swa    = (params->swa_type != 0);
    const bool nc_swa = (params->non_causal_swa_full != 0);

    if (can_vec8_f16) {
        const uint32_t grid_words = (uint32_t)(params->n_kv >> 6);
        auto * dst_u16 = reinterpret_cast<uint16_t *>(dst->data);
        const kv_cells_gpu_mirror * m0 = stream_mirrors[0];
        if (causal && !swa) {
            volta_fill_kq_mask_f16_vec8_kernel<true, false><<<grid_words, 256, 0, stream>>>(
                dst_u16, params->n_kv, params->n_tokens, m0->d_pos, (int32_t)m0->n_cells, (int32_t)m0->n_words,
                max_used_hi, d_qslot, params->n_swa, params->swa_type, nc_swa);
        } else if (causal && swa) {
            volta_fill_kq_mask_f16_vec8_kernel<true, true><<<grid_words, 256, 0, stream>>>(
                dst_u16, params->n_kv, params->n_tokens, m0->d_pos, (int32_t)m0->n_cells, (int32_t)m0->n_words,
                max_used_hi, d_qslot, params->n_swa, params->swa_type, nc_swa);
        } else if (!causal && swa) {
            volta_fill_kq_mask_f16_vec8_kernel<false, true><<<grid_words, 256, 0, stream>>>(
                dst_u16, params->n_kv, params->n_tokens, m0->d_pos, (int32_t)m0->n_cells, (int32_t)m0->n_words,
                max_used_hi, d_qslot, params->n_swa, params->swa_type, nc_swa);
        } else {
            volta_fill_kq_mask_f16_vec8_kernel<false, false><<<grid_words, 256, 0, stream>>>(
                dst_u16, params->n_kv, params->n_tokens, m0->d_pos, (int32_t)m0->n_cells, (int32_t)m0->n_words,
                max_used_hi, d_qslot, params->n_swa, params->swa_type, nc_swa);
        }
    } else {
        const dim3 block(256, 1, 1);
        const dim3 grid((uint32_t)((params->n_kv + 255) / 256), (uint32_t)params->n_tokens, 1);
        if (dst->type == GGML_TYPE_F16) {
            volta_fill_kq_mask_generic_kernel<true><<<grid, block, 0, stream>>>(
                dst->data, params->n_kv, params->n_tokens, d_qslot, d_rows,
                params->n_swa, params->swa_type, causal, nc_swa);
        } else {
            volta_fill_kq_mask_generic_kernel<false><<<grid, block, 0, stream>>>(
                dst->data, params->n_kv, params->n_tokens, d_qslot, d_rows,
                params->n_swa, params->swa_type, causal, nc_swa);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_volta_fattn_q4_1_reset_mask_cache(cuda_ctx->device);
    return true;
}

void ggml_cuda_rl_release_lse_scratch(ggml_backend_t backend) {
    if (!backend) return;
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_volta_fattn_q4_1_free_mask_cache(cuda_ctx->device);
    std::lock_guard<std::mutex> lock(g_rl_lse_mutex);
    auto & sc = g_rl_lse_scratch[cuda_ctx->device];
    if (sc.d_f32_a) { cudaFree(sc.d_f32_a); sc.d_f32_a = nullptr; }
    if (sc.d_f32_b) { cudaFree(sc.d_f32_b); sc.d_f32_b = nullptr; }
    if (sc.d_i32_a) { cudaFree(sc.d_i32_a); sc.d_i32_a = nullptr; }
    if (sc.d_i32_b) { cudaFree(sc.d_i32_b); sc.d_i32_b = nullptr; }
    if (sc.d_sreq)  { cudaFree(sc.d_sreq);  sc.d_sreq  = nullptr; }
    if (sc.d_sout)  { cudaFree(sc.d_sout);  sc.d_sout  = nullptr; }
    sc.cap = 0;
    if (sc.d_logits_snap) { cudaFree(sc.d_logits_snap); sc.d_logits_snap = nullptr; }
    sc.snap_cap_floats = 0;
    sc.snap_src = nullptr;
    sc.snap_rows = 0;
    sc.snap_vocab = 0;
    g_kq_mask_state[cuda_ctx->device].release_all();
}
