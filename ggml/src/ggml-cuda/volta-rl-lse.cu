#include "volta-rl-lse.cuh"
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

} // namespace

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
    CUDA_CHECK(cudaStreamSynchronize(stream));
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
    CUDA_CHECK(cudaStreamSynchronize(stream));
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
    CUDA_CHECK(cudaStreamSynchronize(stream));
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
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

void ggml_cuda_rl_release_lse_scratch(ggml_backend_t backend) {
    if (!backend) return;
    auto * cuda_ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!cuda_ctx || cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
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
}
