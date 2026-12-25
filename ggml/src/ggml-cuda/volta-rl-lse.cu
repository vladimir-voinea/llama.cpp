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
        d_f32_a = d_f32_b = nullptr;
        d_i32_a = d_i32_b = nullptr;
        cap = 0;
        if (cudaMalloc(&d_f32_a, (size_t)new_cap * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_f32_b, (size_t)new_cap * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_i32_a, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_i32_b, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess) return false;
        cap = new_cap;
        return true;
    }
};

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

    // Snapshot t_logits into dedicated GPU buffer (<= 32 rows = <= 25 MiB, ~1-7 us D2D) so DFlash-2 child
    // scheduler (sched_shared_parent) can NEVER clobber t_logits[0..~3072] before gather_lp_pol runs!
    sc.snap_src = nullptr;
    sc.snap_rows = 0;
    if (n_rows <= 32 && row_stride == (int64_t)n_vocab) {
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
    static const bool force_sync_lse = (std::getenv("VOLTA_RL_SYNC_LSE") && std::getenv("VOLTA_RL_SYNC_LSE")[0] == '1');
    if (want_tgt || force_sync_lse) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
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
