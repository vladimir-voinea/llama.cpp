#include "volta-rl-baton.cuh"
#include "volta-rl-bwd-q4k.cuh"
#include "volta-rl-bwd-ops.cuh"
#include "volta-rl-bwd-fattn.cuh"
#include "nemochonk-rl-ops.cuh"
#include "mmq-volta-q4k.cuh"
#include "mm.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define VOLTA_BT_SM70 1
#else
#define VOLTA_BT_SM70 0
#endif

// ===========================================================================
// Lightweight Forward Helper Kernels (exact match to muse-glimmer.cpp)
// ===========================================================================

static __device__ __forceinline__ float bt_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Dequantize token_embd (raw block_q4_K) for ids[0..T-1] -> out[T, D] (FP32)
// 1 block (256 threads) per token; each thread handles one super-block? Better: 1 block per (t, sb)
__global__ void volta_bt_embed_q4k_kernel(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ ids,
    float * __restrict__ out,
    int T, int D, int nb_row)
{
    const int t  = blockIdx.y;
    const int sb = blockIdx.x;
    if (t >= T || sb >= nb_row) return;
    const int tid = threadIdx.x; // 0..255 (1 element per thread inside super-block!)
    const int tok = ids[t];
    const block_q4_K * b = tok_embd + (int64_t)tok * nb_row + sb;
    const float dall = __half2float(__low2half(b->dm));
    const float dmin = __half2float(__high2half(b->dm));

    const int il  = tid >> 6;        // 0..3 (each il covers 64 elems)
    const int rem = tid & 63;        // 0..63
    const int hi  = rem >> 5;        // 0 -> low nibble (0..31), 1 -> high nibble (32..63)
    const int l   = rem & 31;        // 0..31
    const int j   = il * 2 + hi;     // 0..7 sub-block index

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
    out[(int64_t)t * D + sb * 256 + tid] = (float)qv * (dall * sc) - (dmin * mn);
}

// RMSNorm forward (1 block of 256 threads per token row); optional w (nullptr for embd_norm), optional F16 output
__global__ void volta_bt_rmsnorm_fwd_kernel(
    const float * __restrict__ x,
    const float * __restrict__ w,
    float * __restrict__ y_f32,
    half  * __restrict__ y_f16,
    int T, int D, float eps)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * xr = x + (int64_t)t * D;

    float s2 = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = xr[d];
        s2 += v * v;
    }
    s2 = bt_warp_sum(s2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = bt_warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float r = sm[0];
    float * y32 = y_f32 ? (y_f32 + (int64_t)t * D) : nullptr;
    half  * y16 = y_f16 ? (y_f16 + (int64_t)t * D) : nullptr;
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = xr[d] * r * (w ? w[d] : 1.0f);
        if (y32) y32[d] = v;
        if (y16) y16[d] = __float2half_rn(v);
    }
}

// Per-head QK-RMSNorm + optional RoPE-NORM forward (Hd=128, 1 warp per (t, h)) -> writes half and optional FP32 out[T, H, 128]
__global__ void volta_bt_qk_rmsnorm_rope_fwd_hd128_kernel(
    const float * __restrict__ x_in,
    const float * __restrict__ w,
    const int32_t * __restrict__ pos,
    half * __restrict__ y_f16,
    float * __restrict__ y_f32,
    int T, int H, float eps, float rope_theta, bool apply_rope)
{
    const int row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= T * H) return;
    const int t = row / H;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)row * 128;

    const int i0 = lane * 2;
    const int i1 = (lane + 32) * 2;

    const float x0 = x_in[base + i0 + 0], x1 = x_in[base + i0 + 1];
    const float x2 = x_in[base + i1 + 0], x3 = x_in[base + i1 + 1];

    float s2 = x0*x0 + x1*x1 + x2*x2 + x3*x3;
    s2 = bt_warp_sum(s2);
    const float r = rsqrtf(s2 * (1.0f / 128.0f) + eps);

    float y0 = x0 * r * (w ? w[i0 + 0] : 1.0f);
    float y1 = x1 * r * (w ? w[i0 + 1] : 1.0f);
    float y2 = x2 * r * (w ? w[i1 + 0] : 1.0f);
    float y3 = x3 * r * (w ? w[i1 + 1] : 1.0f);

    if (apply_rope) {
        const float p = (float)pos[t];
        const float f0 = powf(rope_theta, -((float)i0) * (1.0f / 128.0f));
        const float f1 = powf(rope_theta, -((float)i1) * (1.0f / 128.0f));
        float s0, c0, s1, c1;
        __sincosf(p * f0, &s0, &c0);
        __sincosf(p * f1, &s1, &c1);
        const float ny0 = y0 * c0 - y1 * s0;
        const float ny1 = y0 * s0 + y1 * c0;
        const float ny2 = y2 * c1 - y3 * s1;
        const float ny3 = y2 * s1 + y3 * c1;
        y0 = ny0; y1 = ny1; y2 = ny2; y3 = ny3;
    }

    if (y_f16) {
        y_f16[base + i0 + 0] = __float2half_rn(y0);
        y_f16[base + i0 + 1] = __float2half_rn(y1);
        y_f16[base + i1 + 0] = __float2half_rn(y2);
        y_f16[base + i1 + 1] = __float2half_rn(y3);
    }
    if (y_f32) {
        y_f32[base + i0 + 0] = y0;
        y_f32[base + i0 + 1] = y1;
        y_f32[base + i1 + 0] = y2;
        y_f32[base + i1 + 1] = y3;
    }
}

// Output gate forward: y = sigmoid(g) * a (writes both FP32 and FP16)
__global__ void volta_bt_gate_mul_fwd_kernel(
    const float * __restrict__ a,
    const float * __restrict__ g,
    float * __restrict__ y_f32,
    half  * __restrict__ y_f16,
    int64_t N)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float s = 1.0f / (1.0f + expf(-g[i]));
    const float y = a[i] * s;
    if (y_f32) y_f32[i] = y;
    if (y_f16) y_f16[i] = __float2half_rn(y);
}

// SwiGLU forward: y = silu(g) * u (writes FP16 for LoRA/bwd and optional FP32 for exact MMQ ffn_down)
__global__ void volta_bt_swiglu_fwd_kernel(
    const float * __restrict__ g,
    const float * __restrict__ u,
    half  * __restrict__ y_f16,
    float * __restrict__ y_f32,
    int64_t N)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float gv  = g[i];
    const float s   = 1.0f / (1.0f + expf(-gv));
    const float val = gv * s * u[i];
    if (y_f16) y_f16[i] = __float2half_rn(val);
    if (y_f32) y_f32[i] = val;
}

__global__ void volta_bt_add_f32_kernel(
    const float * __restrict__ a,
    const float * __restrict__ b,
    const float * __restrict__ cvec, // optional [D] broadcast per row
    float * __restrict__ out,
    int T, int D)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t)T * D;
    if (idx >= tot) return;
    float v = a[idx] + b[idx];
    if (cvec) v += cvec[idx % D];
    out[idx] = v;
}

__global__ void volta_bt_f32_to_f16_kernel(const float * __restrict__ src, half * __restrict__ dst, int64_t N) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2half_rn(src[i]);
}

__global__ void volta_bt_f16_to_f32_kernel(const half * __restrict__ src, float * __restrict__ dst, int64_t N) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __half2float(src[i]);
}

// Symmetric orthogonal Fast Walsh-Hadamard Transform matching ggml/src/ggml-cuda/fwht.cu bit-for-bit
// (n_rot_k = 128 on Q/K, n_rot_v = 64 on V/attn_out for quantized Q4_1 Global KV layers).
template <int N, typename TOut>
__launch_bounds__(128)
__global__ void volta_bt_fwht_kernel(const float * src, TOut * dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int el_w = N / warp_size;
    const int64_t r = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float * sr = src + r * N;
    TOut * dr = dst + r * N;
    const int lane = threadIdx.x;

    float reg[el_w];
    #pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = sr[i * warp_size + lane] * scale;
    }

    #pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
        #pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? (val + val2) : (val2 - val);
        }
    }

    #pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
        #pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
            #pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < el_w; ++i) {
        if constexpr (std::is_same_v<TOut, half>) {
            dr[i * warp_size + lane] = __float2half_rn(reg[i]);
        } else {
            dr[i * warp_size + lane] = reg[i];
        }
    }
}

template <int N, typename TOut>
static inline void volta_bt_launch_fwht(const float * src, TOut * dst, int64_t n_rows, cudaStream_t stream) {
    if (n_rows <= 0) return;
    const dim3 block(32, 4, 1);
    const dim3 grid((unsigned int)((n_rows + 3) / 4), 1, 1);
    const float scale = 1.0f / std::sqrt((float)N);
    volta_bt_fwht_kernel<N, TOut><<<grid, block, 0, stream>>>(src, dst, n_rows, scale);
}

// ===========================================================================
// cuBLAS LoRA Helpers (exact CUBLAS_COMPUTE_32F with FP16 inputs -> FP32 out)
// ===========================================================================

static inline void cublas_check(cublasStatus_t st, const char * msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error (%d) at %s\n", (int)st, msg);
    }
}

// VB_DEBUG_SYNC=1 -> synchronize + check after every Baton stage to pinpoint the first faulting kernel.
static int vb_debug_sync() {
    static int v = -1;
    if (v < 0) {
        const char * e = std::getenv("VB_DEBUG_SYNC");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

static inline bool vb_check(cudaStream_t s, const char * stage, int il) {
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess && vb_debug_sync()) {
        e = cudaStreamSynchronize(s);
        if (e == cudaSuccess) e = cudaGetLastError();
    }
    if (e != cudaSuccess) {
        static int n_reported = 0;
        if (n_reported++ < 32) {
            fprintf(stderr, "[baton-check] CUDA error '%s' at stage=%s layer=%d\n", cudaGetErrorString(e), stage, il);
        }
        return false;
    }
    return true;
}

// Y[T, M] += scale * (X[T, K] @ A[r, K]^T) @ B[M, r]^T
// On Volta (sm_70): dispatches HMMA.884 nemochonk_fast_dense_lora_a_f16 + nemochonk_fast_dense_lora_b_scale_add
// matching llama-server forward bit-for-bit (or exact FP32-input volta_rl_exact_f16_mm under RL_EXACT_K=1 / fd_check).
// On Ampere/Hopper/Blackwell (cc >= 800, e.g. sm_120 G4): uses cuBLAS FP16->FP32 Tensor Cores matching llama-server.
static void lora_fwd_add(
    cublasHandle_t handle,
    const float * X_f32,
    const half * X_h,
    const half * A_h, const half * B_h,
    float * Y_f32,
    float * tmp_ha_f32, half * out_ha_h,
    int T, int M, int K, int r, float scale,
    bool use_cublas,
    bool exact_fd_mode,
    cudaStream_t stream)
{
    if (!A_h || !B_h || r <= 0 || scale == 0.0f) return;
    const int64_t nr = (int64_t)T * r;
    if (use_cublas) {
        if (!exact_fd_mode && X_f32 != nullptr && !ggml_cuda_rl_exact_k_enabled()) {
            nemochonk_fast_dense_lora_a_f16(A_h, X_f32, tmp_ha_f32, K, r, T, K, K, r, stream);
            nemochonk_fast_dense_lora_b_scale_add(B_h, tmp_ha_f32, Y_f32, Y_f32, scale, r, M, T, r, r, M, M, stream);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        cublas_check(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            r, T, K,
            &one,
            A_h, CUDA_R_16F, K,
            X_h, CUDA_R_16F, K,
            &zero,
            tmp_ha_f32, CUDA_R_32F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_fwd_Ha");
        volta_bt_f32_to_f16_kernel<<<(int)((nr + 255) / 256), 256, 0, stream>>>(tmp_ha_f32, out_ha_h, nr);
        cublas_check(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            M, T, r,
            &scale,
            B_h,      CUDA_R_16F, r,
            out_ha_h, CUDA_R_16F, r,
            &one,
            Y_f32,    CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_fwd_add");
        return;
    }
    (void)handle;
    if (!exact_fd_mode && X_f32 != nullptr && !ggml_cuda_rl_exact_k_enabled()) {
        nemochonk_fast_dense_lora_a_f16(A_h, X_f32, tmp_ha_f32, K, r, T, K, K, r, stream);
        nemochonk_fast_dense_lora_b_scale_add(B_h, tmp_ha_f32, Y_f32, Y_f32, scale, r, M, T, r, r, M, M, stream);
        return;
    }
    if (X_f32 != nullptr && ggml_cuda_rl_exact_k_enabled()) {
        volta_rl_exact_f16_mm(A_h, X_f32, false, tmp_ha_f32, r, T, K, 1.0f, 0.0f, stream);
        volta_rl_exact_f16_mm(B_h, tmp_ha_f32, false, Y_f32, M, T, r, scale, 1.0f, stream);
        return;
    }
    // FD check fallback (differentiates w.r.t. FP16 X_h / out_ha_h matching linear_lora_bwd!)
    volta_rl_exact_f16_mm(A_h, X_h, true, tmp_ha_f32, r, T, K, 1.0f, 0.0f, stream);
    volta_bt_f32_to_f16_kernel<<<(int)((nr + 255) / 256), 256, 0, stream>>>(tmp_ha_f32, out_ha_h, nr);
    volta_rl_exact_f16_mm(B_h, out_ha_h, true, Y_f32, M, T, r, scale, 1.0f, stream);
}

// Backward through Y = X @ W^T + scale * (X @ A^T) @ B^T:
//   dX[T, K] += dY @ W + scale * (dY @ B) @ A  (or = if !add_to_dx)
//   grad_B[M, r] += scale * dY^T @ H_a
//   grad_A[r, K] += (scale * dY @ B)^T @ X
static void linear_lora_bwd(
    cublasHandle_t handle,
    const void * W_q4k,
    const half * X_h,
    const half * dY_h,
    float * dX_f32,
    float * ws_q4k,
    half * w_f16_buf,
    size_t w_f16_buf_elems,
    const half * A_h, const half * B_h,
    float * grad_A_f32, float * grad_B_f32,
    float * tmp_ha_f32, half * tmp_ha_h,
    float * tmp_dha_f32, half * tmp_dha_h,
    int T, int M, int K, int r, float scale,
    bool add_to_dx,
    cudaStream_t stream)
{
    // 1. Base Q4_K backward dX (zero weight duplication!)
    if (w_f16_buf != nullptr) {
        sm80_q4k_bwd_dx_f16(
            handle, W_q4k, dY_h, dX_f32, w_f16_buf, w_f16_buf_elems, T, M, K, add_to_dx, stream);
    } else {
        volta_q4k_bwd_dx_f16(
            reinterpret_cast<const volta_tile_q4k_r32 *>(W_q4k),
            dY_h, dX_f32, ws_q4k, T, M, K, add_to_dx, stream);
    }

    if (!A_h || !B_h || r <= 0 || scale == 0.0f) return;

    const float one = 1.0f, zero = 0.0f;
    const int64_t nr = (int64_t)T * r;

    // Recompute H_a = X_h @ A_h^T (tiny: T x r x K ~ 15 us, saves storing H_a!)
    cublas_check(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        r, T, K,
        &one,
        A_h, CUDA_R_16F, K,
        X_h, CUDA_R_16F, K,
        &zero,
        tmp_ha_f32, CUDA_R_32F, r,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_bwd_re_Ha");
    volta_bt_f32_to_f16_kernel<<<(int)((nr + 255) / 256), 256, 0, stream>>>(tmp_ha_f32, tmp_ha_h, nr);

    // 2. grad_B[M, r] += scale * dY_h^T @ H_a_h  (col-major: [r, T] @ [T, M] -> [r, M])
    if (grad_B_f32) {
        cublas_check(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T,
            r, M, T,
            &scale,
            tmp_ha_h, CUDA_R_16F, r,
            dY_h, CUDA_R_16F, M,
            &one,
            grad_B_f32, CUDA_R_32F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_bwd_dB");
    }

    // 3. tmp_dha[T, r] = scale * dY_h[T, M] @ B_h[M, r]  (col-major: [r, M] @ [M, T] -> [r, T])
    cublas_check(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        r, T, M,
        &scale,
        B_h, CUDA_R_16F, r,
        dY_h, CUDA_R_16F, M,
        &zero,
        tmp_dha_f32, CUDA_R_32F, r,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_bwd_dHa");
    volta_bt_f32_to_f16_kernel<<<(int)((nr + 255) / 256), 256, 0, stream>>>(tmp_dha_f32, tmp_dha_h, nr);

    // 4. grad_A[r, K] += tmp_dha^T @ X_h  (col-major: [K, T] @ [T, r] -> [K, r])
    if (grad_A_f32) {
        cublas_check(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T,
            K, r, T,
            &one,
            X_h, CUDA_R_16F, K,
            tmp_dha_h, CUDA_R_16F, r,
            &one,
            grad_A_f32, CUDA_R_32F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_bwd_dA");
    }

    // 5. dX_f32[T, K] += tmp_dha[T, r] @ A_h[r, K]  (col-major: [K, r] @ [r, T] -> [K, T])
    cublas_check(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        K, T, r,
        &one,
        A_h, CUDA_R_16F, K,
        tmp_dha_h, CUDA_R_16F, r,
        &one,
        dX_f32, CUDA_R_32F, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lora_bwd_dX");
}

// ===========================================================================
// Persistent VoltaBatonTrainer State (zero host RAM, <= 4.5 GiB GPU)
// ===========================================================================

struct LoraParamState {
    void  * f16_ptr = nullptr; // borrowed from llama_adapter_lora (fixed GPU address!)
    int64_t n_elems = 0;
    size_t  offset  = 0;       // offset in flat master/grad/m/v buffers
};

struct VoltaBatonTrainer {
    int device = 0;
    cublasHandle_t cublas = nullptr;

    // Model dimensions cached
    int n_layer = 0, D = 0, I = 0, H = 0, H_kv = 0, Hd = 0, V = 0, n_swa = 0;
    int max_leg = 0;

    // Flat FP32 optimizer buffers for ALL trainable LoRA parameters (4 x ~800 MiB for r=32)
    uint64_t synced_lora_version = 0;
    int64_t  total_lora_elems    = 0;
    std::vector<LoraParamState> params_a; // [n_layer * 8]
    std::vector<LoraParamState> params_b; // [n_layer * 8]
    float   * d_master = nullptr;
    float   * d_grad   = nullptr;
    float   * d_m      = nullptr;
    float   * d_v      = nullptr;
    float   * d_gnorm_sq = nullptr;
    int32_t * d_found_inf = nullptr;

    uint64_t opt_step    = 0;
    float    loss_scale  = 1024.0f;
    int32_t  good_steps  = 0;
    std::vector<float> h_grad_saved;
    std::vector<float> h_m_saved;
    std::vector<float> h_v_saved;

    // 53-layer residual checkpoints [n_layer + 1, max_leg, D] FP16 (344 MiB at leg=512)
    half * d_h_ckpt = nullptr;

    // Dynamic Baton F16 KV cache (per episode):
    //   Global layers (13): [kv_cap_global, H_kv, Hd] half (416 MiB at 32K)
    //   SWA layers    (39): [kv_cap_swa,    H_kv, Hd] half (sliding 2*n_swa + max_leg = 175 MiB at ANY length!)
    int kv_cap_global = 0;
    int kv_cap_swa    = 0;
    std::vector<half *> d_k_cache; // [n_layer]
    std::vector<half *> d_v_cache; // [n_layer]

    // 2-slot mm_spans-aware prefix-carry cache:
    //   slot 0 = Turn-0 shared root prefix (siblings r0..r7)
    //   slot 1 = rolling monotonically growing segment prefix (multi-segment chunked backward)
    struct CachedMmSig {
        int32_t  pos   = 0;
        int32_t  n_tok = 0;
        uint64_t hash  = 0;
    };
    struct PrefixSlot {
        std::vector<int32_t>     ids;
        std::vector<CachedMmSig> mm;
        int                      len        = 0;
        std::vector<half *>      d_k;       // [n_layer]
        std::vector<half *>      d_v;       // [n_layer]
        int                      cap_global = 0;
        int                      cap_swa    = 0;
        int                      global_q4_1 = 0;
    };
    PrefixSlot prefix_slots[2];

    static uint64_t hash_mm_span_fnv1a(const volta_baton_mm_span & sp, int D) {
        uint64_t h = 14695981039346656037ULL;
        auto mix64 = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix64((uint64_t)(uint32_t)sp.pos);
        mix64((uint64_t)(uint32_t)sp.n_tok);
        const uint8_t * ptr = nullptr;
        size_t n_bytes = 0;
        if (sp.embd_f32) {
            mix64(1ULL);
            ptr = reinterpret_cast<const uint8_t *>(sp.embd_f32);
            n_bytes = (size_t)sp.n_tok * (size_t)D * sizeof(float);
        } else if (sp.embd_f16) {
            mix64(2ULL);
            ptr = reinterpret_cast<const uint8_t *>(sp.embd_f16);
            n_bytes = (size_t)sp.n_tok * (size_t)D * sizeof(uint16_t);
        }
        if (ptr && n_bytes > 0) {
            const size_t n_words = n_bytes / 8;
            for (size_t i = 0; i < n_words; ++i) {
                uint64_t w = 0;
                std::memcpy(&w, ptr + i * 8, 8);
                mix64(w);
            }
            for (size_t i = n_words * 8; i < n_bytes; ++i) {
                h ^= (uint64_t)ptr[i];
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    void invalidate_prefix_slots() {
        for (int si = 0; si < 2; ++si) {
            prefix_slots[si].len = 0;
            prefix_slots[si].ids.clear();
            prefix_slots[si].mm.clear();
        }
    }

    // Single-layer recompute & backward scratchpad + shared 202k LM-head buffer
    // (LM-head runs before layer 51 backward -> share raw_logits/d_raw_unit with FFN scratch!)
    size_t scratch_bytes = 0;
    char * d_scratch = nullptr;
    float * d_q4k_ws = nullptr; // 64 MiB Split-M workspace (Volta sm_70)
    size_t  q4k_ws_floats = 0;
    bool    is_volta_sm70 = true;
    half  * d_w_f16_buf = nullptr; // 267 MiB chunked Q4_K -> FP16 scratch (cc >= 800 only, 0 B on V100!)
    size_t  w_f16_buf_elems = 0;
    // token_embd lives in a CPU buffer in llama.cpp; mmap'd pageable host memory is NOT GPU-accessible
    // (pinned CUDA_Host is, via UVA). Resolve once to a device-accessible pointer (copy if needed).
    const void * tok_embd_key = nullptr;
    const void * tok_embd_dev = nullptr;
    void       * d_tok_embd_copy = nullptr;
    ggml_backend_cuda_context * cuda_ctx = nullptr;
    bool         force_fp16_fwd = false;

    // Auto-sized selective FFN activation cache on >40 GiB GPUs (e.g. 98 GiB Colab G4 / 128 GiB GB10):
    // Caches FFN gate [T, I] FP16 + FFN up [T, I] FP16 + FFN down [T, D] FP32 for 0..n_layer layers,
    // skipping 82.7% of layer forward-recompute GEMMs during backward_layer while preserving >=5 GiB free VRAM!
    int n_ffn_cache_layers = 0;
    int ffn_cache_leg_cap  = 0;
    std::vector<half *>  d_ffn_gate_cache;
    std::vector<half *>  d_ffn_up_cache;
    std::vector<float *> d_ffn_down_cache;

    // Small token/index staging buffers on device
    int32_t * d_ids  = nullptr;
    int32_t * d_pos  = nullptr;
    int32_t * d_tgt  = nullptr;
    uint8_t * d_mask = nullptr;
    float   * d_lp   = nullptr;
    float   * d_row_scale = nullptr;

    // Derived pointers inside d_scratch
    // Layer scratch:
    float * s_h_cur = nullptr;      // [T, D]
    float * s_h_next = nullptr;     // [T, D]
    float * s_dh_cur = nullptr;     // [T, D]
    float * s_dh_next = nullptr;    // [T, D]
    float * s_x_norm = nullptr;     // [T, D]
    half  * s_x_norm_h = nullptr;   // [T, D]
    float * s_q_pre = nullptr;      // [T, H*Hd]
    float * s_k_pre = nullptr;      // [T, H_kv*Hd]
    float * s_v_pre = nullptr;      // [T, H_kv*Hd]
    half  * s_q_h = nullptr;        // [T, H*Hd]
    half  * s_k_h = nullptr;        // [T, H_kv*Hd]
    half  * s_v_h = nullptr;        // [T, H_kv*Hd]
    float * s_gate_pre = nullptr;   // [T, H*Hd]
    float * s_attn_o = nullptr;     // [T, H*Hd]
    float * s_lse = nullptr;        // [H, T]
    float * s_D_vec = nullptr;      // [H, T]
    float * s_attn_gated = nullptr; // [T, H*Hd]
    half  * s_attn_gated_h = nullptr;// [T, H*Hd]
    float * s_o_proj = nullptr;     // [T, D]
    float * s_post_attn = nullptr;  // [T, D]
    float * s_ffn_inp = nullptr;    // [T, D]
    float * s_ffn_norm = nullptr;   // [T, D]
    half  * s_ffn_norm_h = nullptr; // [T, D]
    float * s_ffn_gate = nullptr;   // [T, I]
    float * s_ffn_up = nullptr;     // [T, I]
    half  * s_ffn_act_h = nullptr;  // [T, I]
    float * s_ffn_down = nullptr;   // [T, D]
    float * s_post_ffn = nullptr;   // [T, D]
    // Backward temps (can alias dead forward buffers, or keep clean inside FFN union):
    float * s_df_gate = nullptr;    // [T, I]
    float * s_df_up = nullptr;      // [T, I]
    half  * s_d_f16_I = nullptr;    // [T, I]
    half  * s_d_f16_D = nullptr;    // [T, D]
    half  * s_d_f16_Q = nullptr;    // [T, H*Hd]
    half  * s_d_f16_KV = nullptr;   // [T, H_kv*Hd]
    float * s_d_attn_o = nullptr;   // [T, H*Hd]
    float * s_d_gate_pre = nullptr; // [T, H*Hd]
    float * s_d_q = nullptr;        // [T, H*Hd]
    float * s_d_k = nullptr;        // [T, H_kv*Hd]
    float * s_d_v = nullptr;        // [T, H_kv*Hd]
    float * s_d_q_pre = nullptr;    // [T, H*Hd]
    float * s_d_k_pre = nullptr;    // [T, H_kv*Hd]
    float * s_d_ffn_inp = nullptr;  // [T, D]
    float * s_d_norm_tmp = nullptr; // [T, D]
    float * s_ha_f32 = nullptr;     // [T, 64]
    half  * s_ha_h = nullptr;       // [T, 64]
    float * s_dha_f32 = nullptr;    // [T, 64]
    half  * s_dha_h = nullptr;      // [T, 64]

    // LM-head chunked buffers (aliased to start of d_scratch when LM-head runs!)
    static constexpr int LM_CHUNK = 256;
    float * s_lm_raw = nullptr;      // [256, V] FP32 (197 MiB)
    half  * s_lm_du  = nullptr;      // [256, V] FP16 ( 98.7 MiB)
    float * s_lm_dh_u = nullptr;     // [256, D] FP32 (  6.5 MiB)

    ~VoltaBatonTrainer() { release_all(); }

    void release_kv() {
        for (auto * p : d_k_cache) if (p) cudaFree(p);
        for (auto * p : d_v_cache) if (p) cudaFree(p);
        d_k_cache.clear(); d_v_cache.clear(); kv_cap_global = 0; kv_cap_swa = 0;
    }

    void release_prefix_slot(int si) {
        auto & sl = prefix_slots[si];
        for (auto * p : sl.d_k) if (p) cudaFree(p);
        for (auto * p : sl.d_v) if (p) cudaFree(p);
        sl.d_k.clear(); sl.d_v.clear();
        sl.ids.clear(); sl.mm.clear(); sl.len = 0;
        sl.cap_global = 0; sl.cap_swa = 0; sl.global_q4_1 = 0;
    }

    void release_prefix() {
        release_prefix_slot(0);
        release_prefix_slot(1);
    }

    void release_opt() {
        if (d_master) cudaFree(d_master);
        if (d_grad)   cudaFree(d_grad);
        if (d_m)      cudaFree(d_m);
        if (d_v)      cudaFree(d_v);
        d_master = d_grad = d_m = d_v = nullptr;
        total_lora_elems = 0;
        synced_lora_version = 0;
    }

    void release_ffn_cache() {
        for (auto * p : d_ffn_gate_cache) if (p) cudaFree(p);
        for (auto * p : d_ffn_up_cache)   if (p) cudaFree(p);
        for (auto * p : d_ffn_down_cache) if (p) cudaFree(p);
        d_ffn_gate_cache.clear();
        d_ffn_up_cache.clear();
        d_ffn_down_cache.clear();
        n_ffn_cache_layers = 0;
        ffn_cache_leg_cap  = 0;
    }

    bool use_mmq_fwd() const {
        static const bool env_fp16 = []() {
            const char * e = std::getenv("VB_SM80_FP16_FWD");
            return e && e[0] == '1';
        }();
        return !is_volta_sm70 && !force_fp16_fwd && !env_fp16 && cuda_ctx != nullptr;
    }

    void ensure_ffn_cache() {
        if (is_volta_sm70 || force_fp16_fwd || n_layer <= 0 || max_leg <= 0) return;
        static const bool env_off = []() {
            const char * e = std::getenv("VB_FFN_CACHE");
            return e && e[0] == '0';
        }();
        if (env_off) return;
        if (n_ffn_cache_layers == n_layer && ffn_cache_leg_cap >= max_leg) return;

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b <= (40ULL << 30)) return;

        const size_t reserve_b   = 6656ULL << 20; // strictly preserve >= 6.5 GiB free VRAM (>5 GiB suspend threshold!)
        const size_t bytes_gate  = (size_t)max_leg * (size_t)I * sizeof(half);
        const size_t bytes_up    = (size_t)max_leg * (size_t)I * sizeof(half);
        const size_t bytes_down  = (size_t)max_leg * (size_t)D * sizeof(float);
        const size_t per_layer_b = bytes_gate + bytes_up + bytes_down;

        const size_t cur_cache_b = (size_t)n_ffn_cache_layers *
            ((size_t)ffn_cache_leg_cap * ((size_t)I * 4 + (size_t)D * 4));
        const size_t eff_free_b = free_b + cur_cache_b;
        if (eff_free_b <= reserve_b + per_layer_b) return;

        const int target_layers = (int)std::min<size_t>((size_t)n_layer, (eff_free_b - reserve_b) / per_layer_b);
        if (target_layers <= n_ffn_cache_layers && ffn_cache_leg_cap >= max_leg) return;

        release_ffn_cache();
        d_ffn_gate_cache.assign(target_layers, nullptr);
        d_ffn_up_cache.assign(target_layers, nullptr);
        d_ffn_down_cache.assign(target_layers, nullptr);
        int ok_layers = 0;
        for (int il = 0; il < target_layers; ++il) {
            if (cudaMalloc(&d_ffn_gate_cache[il], bytes_gate) != cudaSuccess ||
                cudaMalloc(&d_ffn_up_cache[il],   bytes_up)   != cudaSuccess ||
                cudaMalloc(&d_ffn_down_cache[il], bytes_down) != cudaSuccess) {
                (void)cudaGetLastError();
                if (d_ffn_gate_cache[il]) { cudaFree(d_ffn_gate_cache[il]); d_ffn_gate_cache[il] = nullptr; }
                if (d_ffn_up_cache[il])   { cudaFree(d_ffn_up_cache[il]);   d_ffn_up_cache[il]   = nullptr; }
                if (d_ffn_down_cache[il]) { cudaFree(d_ffn_down_cache[il]); d_ffn_down_cache[il] = nullptr; }
                break;
            }
            ++ok_layers;
        }
        d_ffn_gate_cache.resize(ok_layers);
        d_ffn_up_cache.resize(ok_layers);
        d_ffn_down_cache.resize(ok_layers);
        n_ffn_cache_layers = ok_layers;
        ffn_cache_leg_cap  = (ok_layers > 0) ? max_leg : 0;
        if (ok_layers > 0) {
            fprintf(stderr, "[baton] FFN activation cache enabled: %d/%d layers (%.2f GiB, leg_cap=%d)\n",
                    ok_layers, n_layer, (double)((size_t)ok_layers * per_layer_b) / (1024.0 * 1024.0 * 1024.0), max_leg);
        }
    }

    void release_volta_scratch_keep_grads() {
        release_ffn_cache();
        release_kv();
        release_prefix();
        if (d_h_ckpt)    { cudaFree(d_h_ckpt);    d_h_ckpt    = nullptr; }
        if (d_scratch)   { cudaFree(d_scratch);   d_scratch   = nullptr; }
        if (d_q4k_ws)    { cudaFree(d_q4k_ws);    d_q4k_ws    = nullptr; }
        if (d_w_f16_buf) { cudaFree(d_w_f16_buf); d_w_f16_buf = nullptr; w_f16_buf_elems = 0; }
        if (d_ids)       { cudaFree(d_ids);       d_ids       = nullptr; }
        if (d_pos)       { cudaFree(d_pos);       d_pos       = nullptr; }
        if (d_tgt)       { cudaFree(d_tgt);       d_tgt       = nullptr; }
        if (d_mask)      { cudaFree(d_mask);      d_mask      = nullptr; }
        if (d_lp)        { cudaFree(d_lp);        d_lp        = nullptr; }
        if (d_row_scale) { cudaFree(d_row_scale); d_row_scale = nullptr; }
        max_leg = 0;
    }

    void release_volta_all_vram_keep_host_state(cudaStream_t stream) {
        const size_t n = (total_lora_elems > 0) ? (size_t)total_lora_elems : 0;
        if (n > 0 && d_grad) {
            h_grad_saved.resize(n);
            cudaMemcpyAsync(h_grad_saved.data(), d_grad, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        if (n > 0 && d_m && d_v) {
            h_m_saved.resize(n);
            h_v_saved.resize(n);
            cudaMemcpyAsync(h_m_saved.data(), d_m, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_v_saved.data(), d_v, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaStreamSynchronize(stream);
        const uint64_t saved_ver  = synced_lora_version;
        const int64_t  saved_tot  = total_lora_elems;
        const uint64_t saved_step = opt_step;
        const float    saved_ls   = loss_scale;
        const int32_t  saved_gs   = good_steps;
        release_all();
        max_leg             = 0;
        synced_lora_version = saved_ver;
        total_lora_elems    = saved_tot;
        opt_step            = saved_step;
        loss_scale          = saved_ls;
        good_steps          = saved_gs;
    }

    void release_all() {
        release_ffn_cache();
        release_kv();
        release_prefix();
        release_opt();
        if (d_gnorm_sq) cudaFree(d_gnorm_sq);
        if (d_found_inf) cudaFree(d_found_inf);
        if (d_h_ckpt) cudaFree(d_h_ckpt);
        if (d_scratch) cudaFree(d_scratch);
        if (d_q4k_ws) cudaFree(d_q4k_ws);
        if (d_w_f16_buf) cudaFree(d_w_f16_buf);
        if (d_tok_embd_copy) cudaFree(d_tok_embd_copy);
        d_tok_embd_copy = nullptr; tok_embd_key = nullptr; tok_embd_dev = nullptr;
        if (d_ids) cudaFree(d_ids);
        if (d_pos) cudaFree(d_pos);
        if (d_tgt) cudaFree(d_tgt);
        if (d_mask) cudaFree(d_mask);
        if (d_lp) cudaFree(d_lp);
        if (d_row_scale) cudaFree(d_row_scale);
        if (cublas) cublasDestroy(cublas);
        d_gnorm_sq = nullptr; d_found_inf = nullptr; d_h_ckpt = nullptr;
        d_scratch = nullptr; d_q4k_ws = nullptr;
        d_w_f16_buf = nullptr; w_f16_buf_elems = 0;
        d_ids = d_pos = d_tgt = nullptr; d_mask = nullptr;
        d_lp = d_row_scale = nullptr; cublas = nullptr;
    }

    bool ensure_init(const volta_baton_model_desc & m, int leg_len, cudaStream_t stream, std::string & err) {
        cudaGetDevice(&device);
        {
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, device);
            is_volta_sm70 = (prop.major == 7 && prop.minor == 0);
        }
        if (!cublas) {
            if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
                err = "cublasCreate failed"; return false;
            }
            cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);
        }
        cublasSetStream(cublas, stream);

        if (tok_embd_key != m.tok_embd_q4k) {
            if (d_tok_embd_copy) { cudaFree(d_tok_embd_copy); d_tok_embd_copy = nullptr; }
            tok_embd_key = m.tok_embd_q4k;
            tok_embd_dev = m.tok_embd_q4k;
            cudaPointerAttributes attr{};
            const cudaError_t pe = cudaPointerGetAttributes(&attr, m.tok_embd_q4k);
            (void)cudaGetLastError();
            const bool is_dev = (pe == cudaSuccess) &&
                (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged);
            const bool is_pinned = (pe == cudaSuccess) && attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr;
            if (is_pinned) {
                tok_embd_dev = attr.devicePointer;
            } else if (!is_dev) {
                const size_t bytes = (size_t)m.V * (size_t)(m.D / 256) * 144ull;
                if (cudaMalloc(&d_tok_embd_copy, bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "OOM device copy of host-pageable token_embd";
                    return false;
                }
                if (cudaMemcpy(d_tok_embd_copy, m.tok_embd_q4k, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "cudaMemcpy token_embd host->device failed";
                    return false;
                }
                tok_embd_dev = d_tok_embd_copy;
                fprintf(stderr, "[baton] token_embd is host-pageable -> made %.1f MiB device copy\n", bytes / 1048576.0);
            }
            {
                cudaPointerAttributes oa{};
                const cudaError_t oe = cudaPointerGetAttributes(&oa, m.output_w_q4k);
                (void)cudaGetLastError();
                if (oe != cudaSuccess || (oa.type != cudaMemoryTypeDevice && oa.type != cudaMemoryTypeManaged)) {
                    err = "output.weight is not in GPU memory (run llama-server with full -ngl offload)";
                    return false;
                }
            }
        }

        if (n_layer != m.n_layer || D != m.D || I != m.I || V != m.V || max_leg < leg_len) {
            release_ffn_cache();
            // (Re)allocate scratchpad & checkpoints
            if (d_h_ckpt) { cudaFree(d_h_ckpt); d_h_ckpt = nullptr; }
            if (d_scratch) { cudaFree(d_scratch); d_scratch = nullptr; }
            if (d_q4k_ws) { cudaFree(d_q4k_ws); d_q4k_ws = nullptr; }
            if (d_w_f16_buf) { cudaFree(d_w_f16_buf); d_w_f16_buf = nullptr; w_f16_buf_elems = 0; }
            if (d_ids) { cudaFree(d_ids); cudaFree(d_pos); cudaFree(d_tgt); cudaFree(d_mask); cudaFree(d_lp); cudaFree(d_row_scale); }

            n_layer = m.n_layer; D = m.D; I = m.I; H = m.H; H_kv = m.H_kv; Hd = m.Hd; V = m.V; n_swa = m.n_swa;
            max_leg = std::max(leg_len, 512);

            const size_t ckpt_bytes = (size_t)(n_layer + 1) * (size_t)max_leg * (size_t)D * sizeof(half);
            if (cudaMalloc(&d_h_ckpt, ckpt_bytes) != cudaSuccess) { err = "OOM d_h_ckpt"; return false; }

            // Compute single-layer scratch offsets (256-byte aligned)
            auto align256 = [](size_t x) { return (x + 255ull) & ~255ull; };
            size_t off = 0;
            auto alloc_off = [&](size_t bytes) -> size_t {
                size_t cur = off; off = align256(off + bytes); return cur;
            };
            const size_t sz_D_f32  = (size_t)max_leg * D * 4;
            const size_t sz_D_f16  = (size_t)max_leg * D * 2;
            const size_t sz_Q_f32  = (size_t)max_leg * H * Hd * 4;
            const size_t sz_Q_f16  = (size_t)max_leg * H * Hd * 2;
            const size_t sz_KV_f32 = (size_t)max_leg * H_kv * Hd * 4;
            const size_t sz_KV_f16 = (size_t)max_leg * H_kv * Hd * 2;
            const size_t sz_I_f32  = (size_t)max_leg * I * 4;
            const size_t sz_I_f16  = (size_t)max_leg * I * 2;
            const size_t sz_HT_f32 = (size_t)H * max_leg * 4;
            const size_t sz_R_f32  = (size_t)max_leg * 64 * 4;
            const size_t sz_R_f16  = (size_t)max_leg * 64 * 2;

            // Persistent across LM-head + layer loop (must NOT overlap LM-head!):
            size_t o_h_cur    = alloc_off(sz_D_f32);
            size_t o_h_next   = alloc_off(sz_D_f32);
            size_t o_dh_cur   = alloc_off(sz_D_f32);
            size_t o_dh_next  = alloc_off(sz_D_f32);
            size_t o_x_norm   = alloc_off(sz_D_f32);
            size_t o_x_norm_h = alloc_off(sz_D_f16);

            // Overlay region: EITHER LM-head buffers OR single-layer intermediates!
            const size_t overlay_base = off;
            // Branch A: single-layer intermediates
            size_t o_q_pre      = alloc_off(sz_Q_f32);
            size_t o_k_pre      = alloc_off(sz_KV_f32);
            size_t o_v_pre      = alloc_off(sz_KV_f32);
            size_t o_q_h        = alloc_off(sz_Q_f16);
            size_t o_k_h        = alloc_off(sz_KV_f16);
            size_t o_v_h        = alloc_off(sz_KV_f16);
            size_t o_gate_pre   = alloc_off(sz_Q_f32);
            size_t o_attn_o     = alloc_off(sz_Q_f32);
            size_t o_lse        = alloc_off(sz_HT_f32);
            size_t o_D_vec      = alloc_off(sz_HT_f32);
            size_t o_attn_g     = alloc_off(sz_Q_f32);
            size_t o_attn_g_h   = alloc_off(sz_Q_f16);
            size_t o_o_proj     = alloc_off(sz_D_f32);
            size_t o_post_attn  = alloc_off(sz_D_f32);
            size_t o_ffn_inp    = alloc_off(sz_D_f32);
            size_t o_ffn_norm   = alloc_off(sz_D_f32);
            size_t o_ffn_norm_h = alloc_off(sz_D_f16);
            size_t o_ffn_gate   = alloc_off(sz_I_f32);
            size_t o_ffn_up     = alloc_off(sz_I_f32);
            size_t o_ffn_act_h  = alloc_off(sz_I_f16);
            size_t o_ffn_down   = alloc_off(sz_D_f32);
            size_t o_post_ffn   = alloc_off(sz_D_f32);
            size_t o_df_gate    = alloc_off(sz_I_f32);
            size_t o_df_up      = alloc_off(sz_I_f32);
            size_t o_d_f16_I    = alloc_off(sz_I_f16);
            size_t o_d_f16_D    = alloc_off(sz_D_f16);
            size_t o_d_f16_Q    = alloc_off(sz_Q_f16);
            size_t o_d_f16_KV   = alloc_off(sz_KV_f16);
            size_t o_d_attn_o   = alloc_off(sz_Q_f32);
            size_t o_d_gate_pre = alloc_off(sz_Q_f32);
            size_t o_d_q        = alloc_off(sz_Q_f32);
            size_t o_d_k        = alloc_off(sz_KV_f32);
            size_t o_d_v        = alloc_off(sz_KV_f32);
            size_t o_d_q_pre    = alloc_off(sz_Q_f32);
            size_t o_d_k_pre    = alloc_off(sz_KV_f32);
            size_t o_d_ffn_inp  = alloc_off(sz_D_f32);
            size_t o_d_norm_tmp = alloc_off(sz_D_f32);
            size_t o_ha_f32     = alloc_off(sz_R_f32);
            size_t o_ha_h       = alloc_off(sz_R_f16);
            size_t o_dha_f32    = alloc_off(sz_R_f32);
            size_t o_dha_h      = alloc_off(sz_R_f16);
            const size_t end_layer = off;

            // Branch B: chunked 202k LM-head (shares overlay_base!)
            size_t off_lm = overlay_base;
            size_t o_lm_raw  = off_lm; off_lm = align256(off_lm + (size_t)LM_CHUNK * V * 4);
            size_t o_lm_du   = off_lm; off_lm = align256(off_lm + (size_t)LM_CHUNK * V * 2);
            size_t o_lm_dhu  = off_lm; off_lm = align256(off_lm + (size_t)LM_CHUNK * D * 4);

            scratch_bytes = std::max(end_layer, off_lm);
            if (cudaMalloc(&d_scratch, scratch_bytes) != cudaSuccess) {
                err = "OOM d_scratch (" + std::to_string(scratch_bytes / (1024*1024)) + " MiB)";
                return false;
            }

            auto ptr_f = [&](size_t o) { return reinterpret_cast<float *>(d_scratch + o); };
            auto ptr_h = [&](size_t o) { return reinterpret_cast<half  *>(d_scratch + o); };
            s_h_cur = ptr_f(o_h_cur); s_h_next = ptr_f(o_h_next);
            s_dh_cur = ptr_f(o_dh_cur); s_dh_next = ptr_f(o_dh_next);
            s_x_norm = ptr_f(o_x_norm); s_x_norm_h = ptr_h(o_x_norm_h);
            s_q_pre = ptr_f(o_q_pre); s_k_pre = ptr_f(o_k_pre); s_v_pre = ptr_f(o_v_pre);
            s_q_h = ptr_h(o_q_h); s_k_h = ptr_h(o_k_h); s_v_h = ptr_h(o_v_h);
            s_gate_pre = ptr_f(o_gate_pre); s_attn_o = ptr_f(o_attn_o);
            s_lse = ptr_f(o_lse); s_D_vec = ptr_f(o_D_vec);
            s_attn_gated = ptr_f(o_attn_g); s_attn_gated_h = ptr_h(o_attn_g_h);
            s_o_proj = ptr_f(o_o_proj); s_post_attn = ptr_f(o_post_attn);
            s_ffn_inp = ptr_f(o_ffn_inp); s_ffn_norm = ptr_f(o_ffn_norm); s_ffn_norm_h = ptr_h(o_ffn_norm_h);
            s_ffn_gate = ptr_f(o_ffn_gate); s_ffn_up = ptr_f(o_ffn_up); s_ffn_act_h = ptr_h(o_ffn_act_h);
            s_ffn_down = ptr_f(o_ffn_down); s_post_ffn = ptr_f(o_post_ffn);
            s_df_gate = ptr_f(o_df_gate); s_df_up = ptr_f(o_df_up);
            s_d_f16_I = ptr_h(o_d_f16_I); s_d_f16_D = ptr_h(o_d_f16_D);
            s_d_f16_Q = ptr_h(o_d_f16_Q); s_d_f16_KV = ptr_h(o_d_f16_KV);
            s_d_attn_o = ptr_f(o_d_attn_o); s_d_gate_pre = ptr_f(o_d_gate_pre);
            s_d_q = ptr_f(o_d_q); s_d_k = ptr_f(o_d_k); s_d_v = ptr_f(o_d_v);
            s_d_q_pre = ptr_f(o_d_q_pre); s_d_k_pre = ptr_f(o_d_k_pre);
            s_d_ffn_inp = ptr_f(o_d_ffn_inp); s_d_norm_tmp = ptr_f(o_d_norm_tmp);
            s_ha_f32 = ptr_f(o_ha_f32); s_ha_h = ptr_h(o_ha_h);
            s_dha_f32 = ptr_f(o_dha_f32); s_dha_h = ptr_h(o_dha_h);
            s_lm_raw = ptr_f(o_lm_raw); s_lm_du = ptr_h(o_lm_du); s_lm_dh_u = ptr_f(o_lm_dhu);

            // Split-M workspace (64 MiB on Volta sm_70) vs chunked Q4_K->FP16 scratch (267 MiB on cc >= 800)
            if (is_volta_sm70) {
                q4k_ws_floats = 16ull * 1024ull * 1024ull;
                if (cudaMalloc(&d_q4k_ws, q4k_ws_floats * sizeof(float)) != cudaSuccess) { err = "OOM d_q4k_ws"; return false; }
            } else {
                w_f16_buf_elems = std::max<size_t>((size_t)I * (size_t)D, 140ull * 1024ull * 1024ull);
                if (cudaMalloc(&d_w_f16_buf, w_f16_buf_elems * sizeof(half)) != cudaSuccess) { err = "OOM d_w_f16_buf"; return false; }
            }

            if (!d_gnorm_sq && cudaMalloc(&d_gnorm_sq, sizeof(float)) != cudaSuccess) { err = "OOM d_gnorm_sq"; return false; }
            if (!d_found_inf && cudaMalloc(&d_found_inf, sizeof(int32_t)) != cudaSuccess) { err = "OOM d_found_inf"; return false; }

            cudaMalloc(&d_ids, max_leg * sizeof(int32_t));
            cudaMalloc(&d_pos, max_leg * sizeof(int32_t));
            cudaMalloc(&d_tgt, max_leg * sizeof(int32_t));
            cudaMalloc(&d_mask, max_leg * sizeof(uint8_t));
            cudaMalloc(&d_lp, max_leg * sizeof(float));
            cudaMalloc(&d_row_scale, max_leg * sizeof(float));
        }

        // Sync/allocate FP32 LoRA master + optimizer states if lora_version changed or first init
        if (synced_lora_version != m.lora_version || d_master == nullptr) {
            std::vector<LoraParamState> na((size_t)n_layer * VB_PROJ_COUNT);
            std::vector<LoraParamState> nb((size_t)n_layer * VB_PROJ_COUNT);
            size_t tot = 0;
            for (int il = 0; il < n_layer; ++il) {
                for (int p = 0; p < VB_PROJ_COUNT; ++p) {
                    const int idx = il * VB_PROJ_COUNT + p;
                    const int r = m.layers[il].lora_r[p];
                    if (r > 0 && m.layers[il].lora_a[p] && m.layers[il].lora_b[p]) {
                        na[idx] = { m.layers[il].lora_a[p], (int64_t)r * m.layers[il].w_K[p], tot };
                        tot += (size_t)na[idx].n_elems;
                        nb[idx] = { m.layers[il].lora_b[p], (int64_t)m.layers[il].w_M[p] * r, tot };
                        tot += (size_t)nb[idx].n_elems;
                    }
                }
            }
            const bool same_lora = (synced_lora_version == m.lora_version && (int64_t)tot == total_lora_elems);
            if (!same_lora) {
                h_grad_saved.clear();
                h_m_saved.clear();
                h_v_saved.clear();
            }
            if ((int64_t)tot != total_lora_elems || d_master == nullptr) {
                const uint64_t prev_step = opt_step;
                const float    prev_ls   = loss_scale;
                const int32_t  prev_gs   = good_steps;
                release_opt();
                total_lora_elems = (int64_t)tot;
                if (tot > 0) {
                    const size_t bytes = tot * sizeof(float);
                    // Allocate d_master + d_grad up front; lazily allocate AdamW moments d_m/d_v only when do_step!=0 (saves 1.09 GiB V100 VRAM!)
                    if (cudaMalloc(&d_master, bytes) != cudaSuccess ||
                        cudaMalloc(&d_grad,   bytes) != cudaSuccess) {
                        (void)cudaGetLastError();
                        release_opt();
                        err = "OOM FP32 LoRA master/grad buffers";
                        return false;
                    }
                    if (same_lora && h_grad_saved.size() == tot) {
                        cudaMemcpyAsync(d_grad, h_grad_saved.data(), bytes, cudaMemcpyHostToDevice, stream);
                    } else {
                        cudaMemsetAsync(d_grad, 0, bytes, stream);
                    }
                }
                if (same_lora) {
                    opt_step   = prev_step;
                    loss_scale = prev_ls;
                    good_steps = prev_gs;
                } else {
                    opt_step   = 0;
                    loss_scale = 1024.0f;
                    good_steps = 0;
                }
            }
            params_a = std::move(na);
            params_b = std::move(nb);
            // Copy current FP16 LoRA weights into FP32 masters
            for (const auto & st : params_a) {
                if (st.n_elems > 0) {
                    volta_bt_f16_to_f32_kernel<<<(int)((st.n_elems + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const half *>(st.f16_ptr), d_master + st.offset, st.n_elems);
                }
            }
            for (const auto & st : params_b) {
                if (st.n_elems > 0) {
                    volta_bt_f16_to_f32_kernel<<<(int)((st.n_elems + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const half *>(st.f16_ptr), d_master + st.offset, st.n_elems);
                }
            }
            // Invalidate sibling/segment prefix KV cache whenever LoRA weights reload (including external do_step=0 reloads!)
            invalidate_prefix_slots();
            synced_lora_version = m.lora_version;
        }
        return true;
    }

    bool ensure_opt_moments(cudaStream_t stream, std::string & err) {
        if (total_lora_elems <= 0 || (d_m != nullptr && d_v != nullptr)) return true;
        const size_t bytes = (size_t)total_lora_elems * sizeof(float);
        if (!d_m && cudaMalloc(&d_m, bytes) != cudaSuccess) {
            err = "OOM FP32 AdamW d_m";
            return false;
        }
        if (!d_v && cudaMalloc(&d_v, bytes) != cudaSuccess) {
            cudaFree(d_m);
            d_m = nullptr;
            err = "OOM FP32 AdamW d_v";
            return false;
        }
        if (h_m_saved.size() == (size_t)total_lora_elems && h_v_saved.size() == (size_t)total_lora_elems) {
            cudaMemcpyAsync(d_m, h_m_saved.data(), bytes, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_v, h_v_saved.data(), bytes, cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemsetAsync(d_m, 0, bytes, stream);
            cudaMemsetAsync(d_v, 0, bytes, stream);
        }
        return true;
    }

    int kv_global_q4_1 = 0;

    size_t kv_tok_bytes(bool is_swa, bool global_q4) const {
        if (!is_swa && global_q4) {
            return (size_t)H_kv * (size_t)(Hd / 32) * sizeof(volta_block_q4_1);
        }
        return (size_t)H_kv * (size_t)Hd * sizeof(half);
    }

    bool ensure_kv_cap(const volta_baton_model_desc & m, int need_len, std::string & err) {
        int want_g = std::max(need_len, 1024);
        want_g = ((want_g + 511) / 512) * 512;
        int want_s = std::min(want_g, 2 * m.n_swa + max_leg);
        want_s = std::max(want_s, std::min(want_g, 1024));
        want_s = ((want_s + 511) / 512) * 512;
        const int want_q4 = m.global_kv_q4_1 ? 1 : 0;
        if (want_g <= kv_cap_global && want_s <= kv_cap_swa && kv_global_q4_1 == want_q4) return true;
        release_kv();
        auto try_alloc_kv = [&]() -> bool {
            d_k_cache.assign(n_layer, nullptr);
            d_v_cache.assign(n_layer, nullptr);
            for (int il = 0; il < n_layer; ++il) {
                const bool swa = m.layers[il].is_swa != 0;
                const int cap = swa ? want_s : want_g;
                const size_t bytes = (size_t)cap * kv_tok_bytes(swa, want_q4 != 0);
                if (cudaMalloc(&d_k_cache[il], bytes) != cudaSuccess ||
                    cudaMalloc(&d_v_cache[il], bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    release_kv();
                    return false;
                }
            }
            return true;
        };
        if (!try_alloc_kv()) {
            if (n_ffn_cache_layers > 0) {
                release_ffn_cache();
            }
            if (!try_alloc_kv()) {
                err = "OOM Baton KV cache (global=" + std::to_string(want_g) + ", swa=" + std::to_string(want_s) + ")";
                return false;
            }
        }
        kv_cap_global  = want_g;
        kv_cap_swa     = want_s;
        kv_global_q4_1 = want_q4;
        return true;
    }

    bool ensure_prefix_slot_cap(int si, const volta_baton_model_desc & m, int need_len, std::string & err) {
        auto & sl = prefix_slots[si];
        int want_g = ((need_len + 511) / 512) * 512;
        int want_s = std::min(want_g, m.n_swa);
        const int want_q4 = m.global_kv_q4_1 ? 1 : 0;
        if (want_g <= sl.cap_global && want_s <= sl.cap_swa && sl.global_q4_1 == want_q4) return true;
        release_prefix_slot(si);
        sl.d_k.assign(n_layer, nullptr);
        sl.d_v.assign(n_layer, nullptr);
        for (int il = 0; il < n_layer; ++il) {
            const bool swa = m.layers[il].is_swa != 0;
            const int cap = swa ? want_s : want_g;
            const size_t bytes = (size_t)cap * kv_tok_bytes(swa, want_q4 != 0);
            if (cudaMalloc(&sl.d_k[il], bytes) != cudaSuccess ||
                cudaMalloc(&sl.d_v[il], bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                release_prefix_slot(si);
                err = "OOM Baton prefix KV cache";
                return false;
            }
        }
        sl.cap_global  = want_g;
        sl.cap_swa     = want_s;
        sl.global_q4_1 = want_q4;
        return true;
    }

    // Single-layer forward (exact match to muse-glimmer.cpp!)
    void forward_layer(
        const volta_baton_model_desc & m, int il, int T, int s_pos, int swa_base,
        const float * h_in, float * h_out,
        bool write_kv, bool save_lse, cudaStream_t stream,
        bool save_ffn_cache = false, bool attn_only = false)
    {
        const auto & L = m.layers[il];
        const int Q_dim  = H * Hd;
        const int KV_dim = H_kv * Hd;
        const float kq_scale = 1.0f / std::sqrt((float)Hd);
        const int window = L.is_swa ? m.n_swa : 0;
        const int kv_s   = L.is_swa ? (s_pos - swa_base) : s_pos;
        const bool mmq_fwd = use_mmq_fwd();

        // 1. pre-attention RMSNorm (eps=1e-5) -> s_x_norm, s_x_norm_h
        volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(h_in, L.attn_norm, s_x_norm, s_x_norm_h, T, D, m.rms_eps);

        // 2. Q, K, V, gate projections (Volta exact-K Q4_K vs sm_80+ exact MMQ Q4_KxQ8_1 / FP16 TC + LoRA)
        auto run_proj = [&](int p, const float * xf32, const half * xh, float * y32, int M_out, int K_in) {
            if (is_volta_sm70) {
                ggml_cuda_volta_q4k_fwd_exact_k_f16(L.w_q4k[p], xh, y32, M_out, T, K_in, stream);
            } else if (mmq_fwd) {
                ggml_cuda_mmq_q4k_fwd_f32(*cuda_ctx, L.w_q4k[p], xf32, y32, M_out, T, K_in, stream);
            } else {
                sm80_q4k_fwd_f16(cublas, L.w_q4k[p], xh, y32, d_w_f16_buf, w_f16_buf_elems, M_out, T, K_in, stream);
            }
            lora_fwd_add(cublas, xf32, xh,
                         reinterpret_cast<const half *>(L.lora_a[p]),
                         reinterpret_cast<const half *>(L.lora_b[p]),
                         y32, s_ha_f32, s_ha_h, T, M_out, K_in, L.lora_r[p], L.lora_scale[p], !is_volta_sm70, force_fp16_fwd, stream);
        };
        run_proj(VB_PROJ_Q,    s_x_norm, s_x_norm_h, s_q_pre,    Q_dim,  D);
        vb_check(stream, "fwd_proj_q", il);
        run_proj(VB_PROJ_K,    s_x_norm, s_x_norm_h, s_k_pre,    KV_dim, D);
        run_proj(VB_PROJ_V,    s_x_norm, s_x_norm_h, s_v_pre,    KV_dim, D);
        run_proj(VB_PROJ_GATE, s_x_norm, s_x_norm_h, s_gate_pre, Q_dim,  D);
        vb_check(stream, "fwd_proj_kvg", il);

        // 3. Per-head QK-RMSNorm + RoPE-NORM (39 SWA) / NoPE (13 Global) -> FP16 (+ FP32 K for Q4_1 Global KV!)
        const bool use_q4_kv = (!L.is_swa && m.global_kv_q4_1 != 0);
        {
            const int blk_q = (T * H + 7) / 8;
            if (use_q4_kv) {
                // Match llama-server's n_rot_k = 128 FWHT rotation on Q before FP16 rounding
                volta_bt_qk_rmsnorm_rope_fwd_hd128_kernel<<<blk_q, 256, 0, stream>>>(
                    s_q_pre, L.attn_q_norm, d_pos, nullptr, s_d_q, T, H, m.rms_eps, m.rope_theta, L.apply_rope != 0);
                volta_bt_launch_fwht<128, half>(s_d_q, s_q_h, (int64_t)T * H, stream);
            } else {
                volta_bt_qk_rmsnorm_rope_fwd_hd128_kernel<<<blk_q, 256, 0, stream>>>(
                    s_q_pre, L.attn_q_norm, d_pos, s_q_h, nullptr, T, H, m.rms_eps, m.rope_theta, L.apply_rope != 0);
            }
            const int blk_k = (T * H_kv + 7) / 8;
            // Reuse s_d_k as temporary FP32 K_norm buffer only when quantizing K locally.
            const bool have_fwd_q4_kv = (use_q4_kv && m.fwd_k_cache_q4_1 && m.fwd_v_cache_q4_1 &&
                                         m.fwd_k_cache_q4_1[il] && m.fwd_v_cache_q4_1[il] &&
                                         kv_s >= 0 && kv_s + T <= m.fwd_kv_max_tokens);
            volta_bt_qk_rmsnorm_rope_fwd_hd128_kernel<<<blk_k, 256, 0, stream>>>(
                s_k_pre, L.attn_k_norm, d_pos, use_q4_kv ? nullptr : s_k_h,
                (use_q4_kv && write_kv && !have_fwd_q4_kv) ? s_d_k : nullptr,
                T, H_kv, m.rms_eps, m.rope_theta, L.apply_rope != 0);
            if (!use_q4_kv) {
                const int64_t nkv = (int64_t)T * KV_dim;
                volta_bt_f32_to_f16_kernel<<<(int)((nkv + 255) / 256), 256, 0, stream>>>(s_v_pre, s_v_h, nkv);
            }
        }

        // Write K_leg, V_leg into Baton KV cache at [kv_s, kv_s + T)
        if (use_q4_kv) {
            auto * k_q4 = reinterpret_cast<volta_block_q4_1 *>(d_k_cache[il]);
            auto * v_q4 = reinterpret_cast<volta_block_q4_1 *>(d_v_cache[il]);
            const int64_t blks_per_tok = (int64_t)H_kv * (Hd / 32);
            if (write_kv) {
                const int64_t blk_off = (int64_t)kv_s * blks_per_tok;
                const int64_t n_blks  = (int64_t)T    * blks_per_tok;
                bool copied_fwd = false;
                const int fwd_avail = (m.fwd_k_cache_q4_1 && m.fwd_v_cache_q4_1 &&
                                       m.fwd_k_cache_q4_1[il] && m.fwd_v_cache_q4_1[il] &&
                                       kv_s >= 0 && kv_s < m.fwd_kv_max_tokens)
                    ? std::min(T, m.fwd_kv_max_tokens - kv_s)
                    : 0;
                if (fwd_avail == T) {
                    const size_t src_off_bytes = (size_t)blk_off * sizeof(volta_block_q4_1);
                    const size_t copy_bytes    = (size_t)n_blks  * sizeof(volta_block_q4_1);
                    const cudaError_t ek = cudaMemcpyAsync(
                        k_q4 + blk_off,
                        static_cast<const char *>(m.fwd_k_cache_q4_1[il]) + src_off_bytes,
                        copy_bytes, cudaMemcpyDefault, stream);
                    const cudaError_t ev = cudaMemcpyAsync(
                        v_q4 + blk_off,
                        static_cast<const char *>(m.fwd_v_cache_q4_1[il]) + src_off_bytes,
                        copy_bytes, cudaMemcpyDefault, stream);
                    if (ek == cudaSuccess && ev == cudaSuccess) {
                        copied_fwd = true;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
                if (!copied_fwd) {
                    volta_bt_launch_fwht<128, float>(s_d_k,   s_d_k, (int64_t)T * H_kv, stream);
                    volta_bt_launch_fwht<64,  float>(s_v_pre, s_d_v, (int64_t)T * H_kv * (Hd / 64), stream);
                    volta_quantize_f32_to_q4_1(s_d_k, k_q4 + blk_off, n_blks, stream);
                    volta_quantize_f32_to_q4_1(s_d_v, v_q4 + blk_off, n_blks, stream);
                    if (fwd_avail > 0) {
                        const size_t src_off_bytes = (size_t)blk_off * sizeof(volta_block_q4_1);
                        const size_t copy_bytes    = (size_t)fwd_avail * (size_t)blks_per_tok * sizeof(volta_block_q4_1);
                        (void)cudaMemcpyAsync(
                            k_q4 + blk_off,
                            static_cast<const char *>(m.fwd_k_cache_q4_1[il]) + src_off_bytes,
                            copy_bytes, cudaMemcpyDefault, stream);
                        (void)cudaMemcpyAsync(
                            v_q4 + blk_off,
                            static_cast<const char *>(m.fwd_v_cache_q4_1[il]) + src_off_bytes,
                            copy_bytes, cudaMemcpyDefault, stream);
                    }
                }
            }
            // 4. FlashAttention forward over Hadamard-rotated Q4_1 Global KV (saving exact LSE for STE backward) + inverse V rotation
            const bool fa_fp16_vkq = (is_volta_sm70 && !force_fp16_fwd);
            volta_fattn_q4_1_fwd_lse(
                s_q_h, k_q4, v_q4,
                s_attn_o, s_lse, T, kv_s + T, kv_s, H, H_kv, 0, kq_scale, stream, fa_fp16_vkq);
            volta_bt_launch_fwht<64, float>(s_attn_o, s_attn_o, (int64_t)T * H * (Hd / 64), stream);
        } else {
            if (write_kv) {
                const size_t kv_bytes = (size_t)T * KV_dim * sizeof(half);
                const size_t kv_off   = (size_t)kv_s * KV_dim;
                cudaMemcpyAsync(d_k_cache[il] + kv_off, s_k_h, kv_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_v_cache[il] + kv_off, s_v_h, kv_bytes, cudaMemcpyDeviceToDevice, stream);
            }
            // 4. FlashAttention forward over F16 SWA/Global KV (saving LSE for backward)
            const bool fa_fp16_vkq = (is_volta_sm70 && !force_fp16_fwd);
            volta_fattn_f16_fwd_lse(
                s_q_h, d_k_cache[il], d_v_cache[il],
                s_attn_o, s_lse, T, kv_s + T, kv_s, H, H_kv, window, kq_scale, stream, fa_fp16_vkq);
        }
        (void)save_lse;
        vb_check(stream, L.is_swa ? "fwd_fattn_swa" : "fwd_fattn_global", il);

        // 5. Output gate: sigmoid(gate_pre) * attn_o -> s_attn_gated_h
        {
            const int64_t nq = (int64_t)T * Q_dim;
            volta_bt_gate_mul_fwd_kernel<<<(int)((nq + 255) / 256), 256, 0, stream>>>(
                s_attn_o, s_gate_pre, s_attn_gated, s_attn_gated_h, nq);
        }

        // 6. o_proj -> post_attention_norm (1e-8!) -> + residual -> s_ffn_inp
        run_proj(VB_PROJ_O, s_attn_gated, s_attn_gated_h, s_o_proj, D, Q_dim);
        volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(
            s_o_proj, L.attn_post_norm, s_post_attn, nullptr, T, D, m.post_norm_eps);
        {
            const int64_t nd = (int64_t)T * D;
            volta_bt_add_f32_kernel<<<(int)((nd + 255) / 256), 256, 0, stream>>>(
                s_post_attn, h_in, nullptr, s_ffn_inp, T, D);
        }
        if (attn_only) {
            return;
        }

        // 7. pre-FFN RMSNorm (1e-5) -> gate, up -> SwiGLU -> down -> post_ffw_norm (1e-8!) -> + residual (+ cvec) -> h_out
        volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(
            s_ffn_inp, L.ffn_norm, s_ffn_norm, s_ffn_norm_h, T, D, m.rms_eps);
        run_proj(VB_PROJ_FFN_GATE, s_ffn_norm, s_ffn_norm_h, s_ffn_gate, I, D);
        run_proj(VB_PROJ_FFN_UP,   s_ffn_norm, s_ffn_norm_h, s_ffn_up,   I, D);
        {
            const int64_t ni = (int64_t)T * I;
            // s_df_gate is unused during forward_layer -> holds exact unrounded FP32 SwiGLU for MMQ & HMMA LoRA ffn_down!
            volta_bt_swiglu_fwd_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(
                s_ffn_gate, s_ffn_up, s_ffn_act_h, s_df_gate, ni);
        }
        run_proj(VB_PROJ_FFN_DOWN, s_df_gate, s_ffn_act_h, s_ffn_down, D, I);
        if (save_ffn_cache && il < n_ffn_cache_layers && d_ffn_down_cache[il] != nullptr) {
            const int64_t ni = (int64_t)T * I;
            volta_bt_f32_to_f16_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(s_ffn_gate, d_ffn_gate_cache[il], ni);
            volta_bt_f32_to_f16_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(s_ffn_up,   d_ffn_up_cache[il],   ni);
            cudaMemcpyAsync(d_ffn_down_cache[il], s_ffn_down, (size_t)T * (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(
            s_ffn_down, L.ffn_post_norm, s_post_ffn, nullptr, T, D, m.post_norm_eps);
        {
            const int64_t nd = (int64_t)T * D;
            volta_bt_add_f32_kernel<<<(int)((nd + 255) / 256), 256, 0, stream>>>(
                s_post_ffn, s_ffn_inp, L.cvec, h_out, T, D);
        }
    }

    // Single-layer backward (recomputes activations from h_in = H_ckpt[il], propagates dH_out -> dH_in, accumulates FP32 LoRA grads!)
    void backward_layer(
        const volta_baton_model_desc & m, int il, int T, int s_pos, int swa_base,
        const float * h_in, const float * dH_out, float * dH_in,
        cudaStream_t stream)
    {
        const auto & L = m.layers[il];
        const int Q_dim  = H * Hd;
        const int KV_dim = H_kv * Hd;
        const float kq_scale = 1.0f / std::sqrt((float)Hd);
        const int window = L.is_swa ? m.n_swa : 0;
        const int kv_s   = L.is_swa ? (s_pos - swa_base) : s_pos;

        // 0. Recompute layer il forward (KV is already in d_k_cache/d_v_cache -> write_kv=false).
        //    When selective FFN cache holds this layer, skip all 3 huge FFN GEMMs (82.7% of layer weights)!
        const bool has_ffn_cached = (!force_fp16_fwd && il < n_ffn_cache_layers && d_ffn_down_cache[il] != nullptr);
        const float * ffn_down_for_norm = s_ffn_down;
        if (has_ffn_cached) {
            forward_layer(m, il, T, s_pos, swa_base, h_in, s_h_next, false, true, stream, false, true);
            volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(
                s_ffn_inp, L.ffn_norm, s_ffn_norm, s_ffn_norm_h, T, D, m.rms_eps);
            const int64_t ni = (int64_t)T * I;
            volta_bt_f16_to_f32_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(d_ffn_gate_cache[il], s_ffn_gate, ni);
            volta_bt_f16_to_f32_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(d_ffn_up_cache[il],   s_ffn_up,   ni);
            volta_bt_swiglu_fwd_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(s_ffn_gate, s_ffn_up, s_ffn_act_h, nullptr, ni);
            ffn_down_for_norm = d_ffn_down_cache[il];
        } else {
            forward_layer(m, il, T, s_pos, swa_base, h_in, s_h_next, false, true, stream, false, false);
        }

        auto grad_A = [&](int p) -> float * {
            const auto & st = params_a[il * VB_PROJ_COUNT + p];
            return (st.n_elems > 0) ? (d_grad + st.offset) : nullptr;
        };
        auto grad_B = [&](int p) -> float * {
            const auto & st = params_b[il * VB_PROJ_COUNT + p];
            return (st.n_elems > 0) ? (d_grad + st.offset) : nullptr;
        };

        // 1. post_ffw_norm backward (eps = 1e-8): dH_out -> s_d_norm_tmp (= d_ffn_down)
        volta_rmsnorm_bwd_f32(
            ffn_down_for_norm, L.ffn_post_norm, dH_out, nullptr,
            s_d_norm_tmp, nullptr, T, D, m.post_norm_eps, stream);
        {
            const int64_t nd = (int64_t)T * D;
            volta_bt_f32_to_f16_kernel<<<(int)((nd + 255) / 256), 256, 0, stream>>>(s_d_norm_tmp, s_d_f16_D, nd);
        }

        // 2. ffn_down backward: d_ffn_down -> d_swiglu (stored in s_df_gate as temp) + LoRA dA/dB
        linear_lora_bwd(
            cublas, L.w_q4k[VB_PROJ_FFN_DOWN], s_ffn_act_h, s_d_f16_D, s_df_gate, d_q4k_ws,
            d_w_f16_buf, w_f16_buf_elems,
            reinterpret_cast<const half *>(L.lora_a[VB_PROJ_FFN_DOWN]),
            reinterpret_cast<const half *>(L.lora_b[VB_PROJ_FFN_DOWN]),
            grad_A(VB_PROJ_FFN_DOWN), grad_B(VB_PROJ_FFN_DOWN),
            s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
            T, D, I, L.lora_r[VB_PROJ_FFN_DOWN], L.lora_scale[VB_PROJ_FFN_DOWN],
            false, stream);

        // 3. SwiGLU backward: d_swiglu (in s_df_gate) -> s_df_gate (dG), s_df_up (dU)
        {
            const int64_t ni = (int64_t)T * I;
            volta_swiglu_bwd_f32(s_ffn_gate, s_ffn_up, s_df_gate, s_df_gate, s_df_up, ni, stream);
            // ffn_gate backward -> s_d_norm_tmp (= d_ffn_norm)
            volta_bt_f32_to_f16_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(s_df_gate, s_d_f16_I, ni);
            linear_lora_bwd(
                cublas, L.w_q4k[VB_PROJ_FFN_GATE], s_ffn_norm_h, s_d_f16_I, s_d_norm_tmp, d_q4k_ws,
                d_w_f16_buf, w_f16_buf_elems,
                reinterpret_cast<const half *>(L.lora_a[VB_PROJ_FFN_GATE]),
                reinterpret_cast<const half *>(L.lora_b[VB_PROJ_FFN_GATE]),
                grad_A(VB_PROJ_FFN_GATE), grad_B(VB_PROJ_FFN_GATE),
                s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
                T, I, D, L.lora_r[VB_PROJ_FFN_GATE], L.lora_scale[VB_PROJ_FFN_GATE],
                false, stream);
            // ffn_up backward -> accumulate into s_d_norm_tmp!
            volta_bt_f32_to_f16_kernel<<<(int)((ni + 255) / 256), 256, 0, stream>>>(s_df_up, s_d_f16_I, ni);
            linear_lora_bwd(
                cublas, L.w_q4k[VB_PROJ_FFN_UP], s_ffn_norm_h, s_d_f16_I, s_d_norm_tmp, d_q4k_ws,
                d_w_f16_buf, w_f16_buf_elems,
                reinterpret_cast<const half *>(L.lora_a[VB_PROJ_FFN_UP]),
                reinterpret_cast<const half *>(L.lora_b[VB_PROJ_FFN_UP]),
                grad_A(VB_PROJ_FFN_UP), grad_B(VB_PROJ_FFN_UP),
                s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
                T, I, D, L.lora_r[VB_PROJ_FFN_UP], L.lora_scale[VB_PROJ_FFN_UP],
                true, stream);
        }

        // 4. pre-FFN RMSNorm backward (eps = 1e-5) + fused residual dH_out -> s_d_ffn_inp!
        volta_rmsnorm_bwd_f32(
            s_ffn_inp, L.ffn_norm, s_d_norm_tmp, dH_out,
            s_d_ffn_inp, nullptr, T, D, m.rms_eps, stream);

        // 5. post_attention_norm backward (eps = 1e-8): s_d_ffn_inp -> s_d_norm_tmp (= d_o_proj)
        volta_rmsnorm_bwd_f32(
            s_o_proj, L.attn_post_norm, s_d_ffn_inp, nullptr,
            s_d_norm_tmp, nullptr, T, D, m.post_norm_eps, stream);
        {
            const int64_t nd = (int64_t)T * D;
            volta_bt_f32_to_f16_kernel<<<(int)((nd + 255) / 256), 256, 0, stream>>>(s_d_norm_tmp, s_d_f16_D, nd);
        }

        // 6. o_proj backward: d_o_proj -> s_d_attn_o (= d_attn_gated) + LoRA dA/dB
        linear_lora_bwd(
            cublas, L.w_q4k[VB_PROJ_O], s_attn_gated_h, s_d_f16_D, s_d_attn_o, d_q4k_ws,
            d_w_f16_buf, w_f16_buf_elems,
            reinterpret_cast<const half *>(L.lora_a[VB_PROJ_O]),
            reinterpret_cast<const half *>(L.lora_b[VB_PROJ_O]),
            grad_A(VB_PROJ_O), grad_B(VB_PROJ_O),
            s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
            T, D, Q_dim, L.lora_r[VB_PROJ_O], L.lora_scale[VB_PROJ_O],
            false, stream);

        // 7. Output gate backward: y = sigmoid(gate_pre) * attn_o -> s_d_attn_o (dO), s_d_gate_pre (dG)
        volta_gate_mul_bwd_f32(s_attn_o, s_gate_pre, s_d_attn_o, s_d_attn_o, s_d_gate_pre, (int64_t)T * Q_dim, stream);

        // 8. FlashAttention backward: dQ over full prefix [0, kv_s+T); dK_leg, dV_leg over [s_pos, s_pos+T)
        //    On Global Q4_1 layers: exact on-the-fly Q4_1 dQ + exact STE dK_leg/dV_leg w.r.t. (K_leg_hat, V_leg_hat)!
        vb_check(stream, "bwd_ffn_oproj", il);
        volta_fattn_bwd_prep_d(s_attn_o, s_d_attn_o, s_D_vec, T, H, stream);
        if (!L.is_swa && m.global_kv_q4_1 != 0) {
            auto * k_q4 = reinterpret_cast<const volta_block_q4_1 *>(d_k_cache[il]);
            auto * v_q4 = reinterpret_cast<const volta_block_q4_1 *>(d_v_cache[il]);
            // Rotate dO into V-Hadamard space (H_64^T = H_64; orthogonal so D_vec = <O, dO> is invariant)
            volta_bt_launch_fwht<64, float>(s_d_attn_o, s_d_attn_o, (int64_t)T * H * (Hd / 64), stream);
            volta_fattn_q4_1_bwd_dq(
                s_q_h, k_q4, v_q4,
                s_d_attn_o, s_lse, s_D_vec, s_d_q,
                T, kv_s + T, kv_s, H, H_kv, 0, kq_scale, stream);
            // Dequantize ONLY current leg's T tokens (256 KiB @ T=512) into s_k_h, s_v_h for exact STE dK/dV!
            const int64_t blks_per_tok = (int64_t)H_kv * (Hd / 32);
            const int64_t blk_off = (int64_t)kv_s * blks_per_tok;
            const int64_t n_blks  = (int64_t)T    * blks_per_tok;
            volta_dequantize_q4_1_to_f16(k_q4 + blk_off, s_k_h, n_blks, stream);
            volta_dequantize_q4_1_to_f16(v_q4 + blk_off, s_v_h, n_blks, stream);
            volta_fattn_bwd_dkv_leg(
                s_q_h, s_k_h, s_v_h,
                s_d_attn_o, s_lse, s_D_vec, s_d_k, s_d_v,
                T, s_pos, H, H_kv, 0, kq_scale, stream);
            // Adjoint Hadamard rotations back to un-rotated Q, K, V spaces
            volta_bt_launch_fwht<128, float>(s_d_q, s_d_q, (int64_t)T * H, stream);
            volta_bt_launch_fwht<128, float>(s_d_k, s_d_k, (int64_t)T * H_kv, stream);
            volta_bt_launch_fwht<64,  float>(s_d_v, s_d_v, (int64_t)T * H_kv * (Hd / 64), stream);
        } else {
            volta_fattn_f16_bwd_dq(
                s_q_h, d_k_cache[il], d_v_cache[il],
                s_d_attn_o, s_lse, s_D_vec, s_d_q,
                T, kv_s + T, kv_s, H, H_kv, window, kq_scale, stream);
            volta_fattn_bwd_dkv_leg(
                s_q_h, s_k_h, s_v_h,
                s_d_attn_o, s_lse, s_D_vec, s_d_k, s_d_v,
                T, s_pos, H, H_kv, window, kq_scale, stream);
        }

        // 9. QK-RMSNorm + RoPE-NORM / NoPE backward -> s_d_q_pre, s_d_k_pre
        vb_check(stream, L.is_swa ? "bwd_fattn_swa" : "bwd_fattn_global", il);
        volta_qk_rmsnorm_rope_bwd_f32(
            s_q_pre, L.attn_q_norm, s_d_q, d_pos, s_d_q_pre, nullptr,
            T, H, Hd, m.rms_eps, m.rope_theta, L.apply_rope != 0, stream);
        volta_qk_rmsnorm_rope_bwd_f32(
            s_k_pre, L.attn_k_norm, s_d_k, d_pos, s_d_k_pre, nullptr,
            T, H_kv, Hd, m.rms_eps, m.rope_theta, L.apply_rope != 0, stream);

        // 10. Q, K, V, gate projections backward -> accumulate into s_d_norm_tmp (= d_x_norm) + LoRA dA/dB
        {
            const int64_t nq  = (int64_t)T * Q_dim;
            const int64_t nkv = (int64_t)T * KV_dim;

            volta_bt_f32_to_f16_kernel<<<(int)((nq + 255) / 256), 256, 0, stream>>>(s_d_q_pre, s_d_f16_Q, nq);
            linear_lora_bwd(
                cublas, L.w_q4k[VB_PROJ_Q], s_x_norm_h, s_d_f16_Q, s_d_norm_tmp, d_q4k_ws,
                d_w_f16_buf, w_f16_buf_elems,
                reinterpret_cast<const half *>(L.lora_a[VB_PROJ_Q]),
                reinterpret_cast<const half *>(L.lora_b[VB_PROJ_Q]),
                grad_A(VB_PROJ_Q), grad_B(VB_PROJ_Q),
                s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
                T, Q_dim, D, L.lora_r[VB_PROJ_Q], L.lora_scale[VB_PROJ_Q],
                false, stream);

            volta_bt_f32_to_f16_kernel<<<(int)((nkv + 255) / 256), 256, 0, stream>>>(s_d_k_pre, s_d_f16_KV, nkv);
            linear_lora_bwd(
                cublas, L.w_q4k[VB_PROJ_K], s_x_norm_h, s_d_f16_KV, s_d_norm_tmp, d_q4k_ws,
                d_w_f16_buf, w_f16_buf_elems,
                reinterpret_cast<const half *>(L.lora_a[VB_PROJ_K]),
                reinterpret_cast<const half *>(L.lora_b[VB_PROJ_K]),
                grad_A(VB_PROJ_K), grad_B(VB_PROJ_K),
                s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
                T, KV_dim, D, L.lora_r[VB_PROJ_K], L.lora_scale[VB_PROJ_K],
                true, stream);

            volta_bt_f32_to_f16_kernel<<<(int)((nkv + 255) / 256), 256, 0, stream>>>(s_d_v, s_d_f16_KV, nkv);
            linear_lora_bwd(
                cublas, L.w_q4k[VB_PROJ_V], s_x_norm_h, s_d_f16_KV, s_d_norm_tmp, d_q4k_ws,
                d_w_f16_buf, w_f16_buf_elems,
                reinterpret_cast<const half *>(L.lora_a[VB_PROJ_V]),
                reinterpret_cast<const half *>(L.lora_b[VB_PROJ_V]),
                grad_A(VB_PROJ_V), grad_B(VB_PROJ_V),
                s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
                T, KV_dim, D, L.lora_r[VB_PROJ_V], L.lora_scale[VB_PROJ_V],
                true, stream);

            volta_bt_f32_to_f16_kernel<<<(int)((nq + 255) / 256), 256, 0, stream>>>(s_d_gate_pre, s_d_f16_Q, nq);
            linear_lora_bwd(
                cublas, L.w_q4k[VB_PROJ_GATE], s_x_norm_h, s_d_f16_Q, s_d_norm_tmp, d_q4k_ws,
                d_w_f16_buf, w_f16_buf_elems,
                reinterpret_cast<const half *>(L.lora_a[VB_PROJ_GATE]),
                reinterpret_cast<const half *>(L.lora_b[VB_PROJ_GATE]),
                grad_A(VB_PROJ_GATE), grad_B(VB_PROJ_GATE),
                s_ha_f32, s_ha_h, s_dha_f32, s_dha_h,
                T, Q_dim, D, L.lora_r[VB_PROJ_GATE], L.lora_scale[VB_PROJ_GATE],
                true, stream);
        }

        // 11. pre-attention RMSNorm backward (eps = 1e-5) + fused residual s_d_ffn_inp -> dH_in!
        volta_rmsnorm_bwd_f32(
            h_in, L.attn_norm, s_d_norm_tmp, s_d_ffn_inp,
            dH_in, nullptr, T, D, m.rms_eps, stream);
        vb_check(stream, "bwd_layer_done", il);
    }

    // Load leg inputs [s_pos, s_pos + T) -> embed + optional mm_spans + embd_norm -> s_h_cur
    void build_leg_embeddings(
        const volta_baton_model_desc & m,
        const volta_baton_episode_desc & ep,
        int s_pos, int T, cudaStream_t stream)
    {
        std::vector<int32_t> h_pos(T);
        for (int k = 0; k < T; ++k) h_pos[k] = s_pos + k;
        // Keep both H2D copies on the SAME non-blocking stream (prevents default-stream race)
        // and check return codes + sync AFTER the copies so pageable h_pos stays alive (#astra1).
        if (cudaMemcpyAsync(d_ids, ep.ids + s_pos, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr, "[volta-rl] embed H2D copy failed (s_pos=%d T=%d)\n", s_pos, T);
            return;
        }

        const int nb_row = D / 256;
        volta_bt_embed_q4k_kernel<<<dim3(nb_row, T, 1), 256, 0, stream>>>(
            reinterpret_cast<const block_q4_K *>(tok_embd_dev ? tok_embd_dev : m.tok_embd_q4k), d_ids, s_h_next, T, D, nb_row);
        vb_check(stream, "embed_q4k", -1);

        // Optional vision mm_spans override (pre-embd_norm, matching muse-glimmer.cpp!)
        for (int mi = 0; mi < ep.n_mm_spans; ++mi) {
            const auto & sp = ep.mm_spans[mi];
            const int o_lo = std::max(s_pos, sp.pos);
            const int o_hi = std::min(s_pos + T, sp.pos + sp.n_tok);
            if (o_lo >= o_hi) continue;
            const int cnt = o_hi - o_lo;
            const int dst_t = o_lo - s_pos;
            const int src_t = o_lo - sp.pos;
            if (sp.embd_f32) {
                cudaMemcpyAsync(
                    s_h_next + (int64_t)dst_t * D,
                    sp.embd_f32 + (int64_t)src_t * D,
                    (size_t)cnt * D * sizeof(float),
                    cudaMemcpyHostToDevice, stream);
            } else if (sp.embd_f16) {
                const size_t n = (size_t)cnt * D;
                cudaMemcpyAsync(
                    s_x_norm_h,
                    reinterpret_cast<const half *>(sp.embd_f16) + (int64_t)src_t * D,
                    n * sizeof(half), cudaMemcpyHostToDevice, stream);
                volta_bt_f16_to_f32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
                    s_x_norm_h, s_h_next + (int64_t)dst_t * D, (int64_t)n);
            }
        }

        // Unweighted embd_norm (eps = 1e-5) -> s_h_cur
        volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(s_h_next, nullptr, s_h_cur, nullptr, T, D, m.rms_eps);
    }

    // Run full Baton forward + backward for one episode, accumulating FP32 LoRA grads!
    bool run_episode(
        const volta_baton_model_desc & m,
        const volta_baton_episode_desc & ep,
        int leg_len, int ntok_total, float tis, bool use_is, bool do_backward,
        double & loss_accum, double & kl_k1_sum, double & kl_k3_sum, double & kl_max,
        int64_t & clip_cnt, int64_t & nt_cnt, int32_t & legs_grad, int32_t & legs_nograd,
        int32_t & prefix_hits, cudaStream_t stream, std::string & err)
    {
        const int N = ep.seq_len - 1;
        if (N <= 0) return true;
        if (!ensure_kv_cap(m, N, err)) return false;
        if (do_backward) {
            ensure_ffn_cache();
        }

        // Unpack per-position lp_pol, lp_smp, adv arrays of length N
        std::vector<float> lpp_full(N, 0.0f), lps_full(N, 0.0f), adv_full(N, 0.0f);
        if (ep.n_asst_packed > 0) {
            int p_idx = 0;
            for (int i = 0; i < N; ++i) {
                if (ep.train_mask[i]) {
                    if (p_idx < ep.n_asst_packed) {
                        lpp_full[i] = ep.lp_pol ? ep.lp_pol[p_idx] : 0.0f;
                        lps_full[i] = ep.lp_smp ? ep.lp_smp[p_idx] : lpp_full[i];
                        adv_full[i] = ep.adv    ? ep.adv[p_idx]    : 0.0f;
                    }
                    ++p_idx;
                }
            }
        } else {
            for (int i = 0; i < N; ++i) {
                lpp_full[i] = ep.lp_pol ? ep.lp_pol[i] : 0.0f;
                lps_full[i] = ep.lp_smp ? ep.lp_smp[i] : lpp_full[i];
                adv_full[i] = ep.adv    ? ep.adv[i]    : 0.0f;
            }
        }

        // Pre-compute sorted FNV-1a content signatures for ep.mm_spans (enables bit-exact multimodal prefix caching!)
        std::vector<CachedMmSig> ep_mm_sigs;
        if (ep.n_mm_spans > 0 && ep.mm_spans) {
            ep_mm_sigs.reserve(ep.n_mm_spans);
            for (int mi = 0; mi < ep.n_mm_spans; ++mi) {
                if (ep.mm_spans[mi].n_tok <= 0) continue;
                ep_mm_sigs.push_back(CachedMmSig{
                    ep.mm_spans[mi].pos,
                    ep.mm_spans[mi].n_tok,
                    hash_mm_span_fnv1a(ep.mm_spans[mi], D)
                });
            }
            std::sort(ep_mm_sigs.begin(), ep_mm_sigs.end(),
                [](const CachedMmSig & a, const CachedMmSig & b) { return a.pos < b.pos; });
        }

        // Check 2-slot mm_spans-aware prefix-carry cache (slot 0 = root, slot 1 = rolling segment)
        int prefix_skip_to = 0;
        int swa_base = 0;
        int best_si = -1;
        int best_usable = 0;
        int slot0_common_end = 0;
        const int want_q4 = m.global_kv_q4_1 ? 1 : 0;
        const bool use_fwd_q4 = (want_q4 != 0 && m.fwd_k_cache_q4_1 != nullptr && m.fwd_v_cache_q4_1 != nullptr && m.fwd_kv_max_tokens > 0);
        for (int si = 0; si < 2; ++si) {
            if (use_fwd_q4) break; // Always pull exact forward Q4_1 blocks directly when provided (fast D2D copy, 0 drift).
            const auto & sl = prefix_slots[si];
            if (sl.len <= 0 || sl.len > N || sl.global_q4_1 != want_q4) continue;
            int match_ids = 0;
            while (match_ids < sl.len && ep.ids[match_ids] == sl.ids[match_ids] && !ep.train_mask[match_ids]) {
                ++match_ids;
            }
            int mm_div = match_ids;
            size_t ia = 0, ib = 0;
            while (ia < sl.mm.size() && sl.mm[ia].pos < mm_div &&
                   ib < ep_mm_sigs.size() && ep_mm_sigs[ib].pos < mm_div) {
                if (sl.mm[ia].pos == ep_mm_sigs[ib].pos &&
                    sl.mm[ia].n_tok == ep_mm_sigs[ib].n_tok &&
                    sl.mm[ia].hash == ep_mm_sigs[ib].hash) {
                    ++ia; ++ib;
                } else {
                    mm_div = std::min(mm_div, std::min(sl.mm[ia].pos, ep_mm_sigs[ib].pos));
                    break;
                }
            }
            if (ia < sl.mm.size() && sl.mm[ia].pos < mm_div) {
                mm_div = std::min(mm_div, sl.mm[ia].pos);
            }
            if (ib < ep_mm_sigs.size() && ep_mm_sigs[ib].pos < mm_div) {
                mm_div = std::min(mm_div, ep_mm_sigs[ib].pos);
            }
            const int common_end = (mm_div / leg_len) * leg_len;
            int usable = common_end;
            // If sl.len > n_swa, SWA prefix only stores tail [sl.len - n_swa .. sl.len)
            if (sl.len > m.n_swa && usable != sl.len) {
                if (si == 0 && common_end > 0) {
                    slot0_common_end = common_end;
                }
                usable = 0;
            }
            if (usable > best_usable) {
                best_usable = usable;
                best_si = si;
            }
        }
        if (best_si >= 0 && best_usable > 0) {
            const auto & sl = prefix_slots[best_si];
            const int swa_p0  = std::max(0, best_usable - m.n_swa);
            const int swa_len = best_usable - swa_p0;
            const size_t g_bytes = (size_t)best_usable * kv_tok_bytes(false, m.global_kv_q4_1 != 0);
            const size_t s_bytes = (size_t)swa_len     * kv_tok_bytes(true,  false);
            bool restore_ok = true;
            for (int il = 0; il < n_layer; ++il) {
                const size_t nb = m.layers[il].is_swa ? s_bytes : g_bytes;
                if (cudaMemcpyAsync(d_k_cache[il], sl.d_k[il], nb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_v_cache[il], sl.d_v[il], nb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    (void)cudaGetLastError();
                    restore_ok = false;
                    break;
                }
            }
            if (restore_ok) {
                prefix_skip_to = best_usable;
                swa_base       = swa_p0;
                prefix_hits += best_usable / leg_len;
            }
        }

        // Track longest pure-prompt leg boundary for sibling prefix caching
        int pure_prompt_end = 0;
        for (int s = 0; s < N; s += leg_len) {
            const int e = std::min(N, s + leg_len);
            bool any_m = false;
            for (int i = s; i < e; ++i) if (ep.train_mask[i]) { any_m = true; break; }
            if (!any_m) pure_prompt_end = e;
            else break;
        }

        for (int s = prefix_skip_to; s < N; s += leg_len) {
            const int e = std::min(N, s + leg_len);
            const int T = e - s;
            bool has_mask = false;
            for (int i = s; i < e; ++i) if (ep.train_mask[i]) { has_mask = true; break; }

            // Slide SWA KV buffer if [s - swa_base, s + T - swa_base) exceeds kv_cap_swa
            if ((s + T) - swa_base > kv_cap_swa) {
                const int new_base = std::max(0, s - m.n_swa);
                const int keep     = s - new_base;
                const int src_off  = new_base - swa_base; // strictly >= keep (non-overlapping!)
                const size_t keep_bytes = (size_t)keep * H_kv * Hd * sizeof(half);
                const size_t src_elems  = (size_t)src_off * H_kv * Hd;
                for (int il = 0; il < n_layer; ++il) {
                    if (!m.layers[il].is_swa) continue;
                    cudaMemcpyAsync(d_k_cache[il], d_k_cache[il] + src_elems, keep_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(d_v_cache[il], d_v_cache[il] + src_elems, keep_bytes, cudaMemcpyDeviceToDevice, stream);
                }
                swa_base = new_base;
            }

            build_leg_embeddings(m, ep, s, T, stream);

            if (!has_mask) {
                // Pure prompt leg -> no-grad forward only (populates KV cache!)
                for (int il = 0; il < n_layer; ++il) {
                    forward_layer(m, il, T, s, swa_base, s_h_cur, s_h_next, true, false, stream);
                    std::swap(s_h_cur, s_h_next);
                }
                ++legs_nograd;
                auto save_prefix_slot = [&](int dst_si, int snap_len) {
                    if (snap_len <= 0) return;
                    std::string perr;
                    if (!ensure_prefix_slot_cap(dst_si, m, snap_len, perr)) return;
                    auto & sl = prefix_slots[dst_si];
                    const int swa_p0   = std::max(0, snap_len - m.n_swa);
                    const int swa_len  = snap_len - swa_p0;
                    const size_t swa_src_el = (size_t)(swa_p0 - swa_base) * H_kv * Hd;
                    const size_t g_bytes = (size_t)snap_len * kv_tok_bytes(false, m.global_kv_q4_1 != 0);
                    const size_t s_bytes = (size_t)swa_len  * kv_tok_bytes(true,  false);
                    bool copy_ok = true;
                    for (int il = 0; il < n_layer; ++il) {
                        cudaError_t ce1, ce2;
                        if (m.layers[il].is_swa) {
                            ce1 = cudaMemcpyAsync(sl.d_k[il], d_k_cache[il] + swa_src_el, s_bytes, cudaMemcpyDeviceToDevice, stream);
                            ce2 = cudaMemcpyAsync(sl.d_v[il], d_v_cache[il] + swa_src_el, s_bytes, cudaMemcpyDeviceToDevice, stream);
                        } else {
                            ce1 = cudaMemcpyAsync(sl.d_k[il], d_k_cache[il], g_bytes, cudaMemcpyDeviceToDevice, stream);
                            ce2 = cudaMemcpyAsync(sl.d_v[il], d_v_cache[il], g_bytes, cudaMemcpyDeviceToDevice, stream);
                        }
                        if (ce1 != cudaSuccess || ce2 != cudaSuccess) {
                            (void)cudaGetLastError();
                            copy_ok = false;
                            break;
                        }
                    }
                    if (!copy_ok) {
                        sl.len = 0;
                        return;
                    }
                    sl.ids.assign(ep.ids, ep.ids + snap_len);
                    sl.mm.clear();
                    for (const auto & sig : ep_mm_sigs) {
                        if (sig.pos < snap_len) sl.mm.push_back(sig);
                    }
                    sl.len = snap_len;
                };
                // On sibling divergence inside slot 0 (> n_swa), re-anchor slot 0 at the true shared root
                // (common_end) so ep[2..g-1] hit 100% cleanly without weakening the SWA tail guard (#413).
                const bool save_shared_root = (best_si < 0 && slot0_common_end > 0 && slot0_common_end <= pure_prompt_end && e == slot0_common_end);
                if (save_shared_root) {
                    save_prefix_slot(0, slot0_common_end);
                }
                // Snapshot pure-prompt prefix KV (including mm_spans in [0, pure_prompt_end))!
                // On miss -> write slot 0 (shared Turn-0 root); on extension/re-anchor -> write slot 1!
                if (e == pure_prompt_end && pure_prompt_end > 0 && pure_prompt_end > best_usable) {
                    const int dst_si = (best_si < 0 && slot0_common_end == 0) ? 0 : 1;
                    if (!(dst_si == 1 && slot0_common_end > 0 && pure_prompt_end == slot0_common_end)) {
                        save_prefix_slot(dst_si, pure_prompt_end);
                    }
                }
                continue;
            }

            // Active assistant leg -> forward saving H_ckpt[0..n_layer] (FP16) & populating KV (+ selective FFN cache)
            const size_t ckpt_stride = (size_t)max_leg * D;
            const int64_t nTD = (int64_t)T * D;
            for (int il = 0; il < n_layer; ++il) {
                volta_bt_f32_to_f16_kernel<<<(int)((nTD + 255) / 256), 256, 0, stream>>>(
                    s_h_cur, d_h_ckpt + (size_t)il * ckpt_stride, nTD);
                forward_layer(m, il, T, s, swa_base, s_h_cur, s_h_next, true, false, stream, do_backward, false);
                std::swap(s_h_cur, s_h_next);
            }
            // Save final pre-norm residual (layer n_layer output) into H_ckpt[n_layer]
            volta_bt_f32_to_f16_kernel<<<(int)((nTD + 255) / 256), 256, 0, stream>>>(
                s_h_cur, d_h_ckpt + (size_t)n_layer * ckpt_stride, nTD);

            // Final output_norm (eps = 1e-5) -> s_x_norm, s_x_norm_h
            volta_bt_rmsnorm_fwd_kernel<<<T, 256, 0, stream>>>(
                s_h_cur, m.output_norm, s_x_norm, s_x_norm_h, T, D, m.rms_eps);

            // Chunked 202,048-vocab LM-head forward + analytical TIS/OPD unit-Jacobian backward!
            // Writes d_h_norm[T, D] into s_dh_next!
            cudaMemsetAsync(s_dh_next, 0, (size_t)T * D * sizeof(float), stream);
            std::vector<float> h_lp_leg(T, 0.0f);
            std::vector<float> h_row_scale(T, 0.0f);
            const bool mmq_lm = use_mmq_fwd();

            for (int c0 = 0; c0 < T; c0 += LM_CHUNK) {
                const int C = std::min(LM_CHUNK, T - c0);
                // 1. raw_logits[C, V] = s_x_norm[c0..c0+C) @ output_w^T
                if (is_volta_sm70) {
                    ggml_cuda_volta_q4k_fwd_exact_k_f16(
                        m.output_w_q4k, s_x_norm_h + (int64_t)c0 * D, s_lm_raw, V, C, D, stream);
                } else if (mmq_lm) {
                    ggml_cuda_mmq_q4k_fwd_f32(
                        *cuda_ctx, m.output_w_q4k, s_x_norm + (int64_t)c0 * D, s_lm_raw, V, C, D, stream);
                } else {
                    sm80_q4k_fwd_f16(
                        cublas, m.output_w_q4k, s_x_norm_h + (int64_t)c0 * D, s_lm_raw,
                        d_w_f16_buf, w_f16_buf_elems, V, C, D, stream);
                }
                // 2. Unit-Jacobian softcap TIS backward + exact lp[C]
                cudaMemcpyAsync(d_tgt, ep.ids + s + c0 + 1, C * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_mask, ep.train_mask + s + c0, C * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
                volta_softcap_tis_unit_bwd(
                    s_lm_raw, d_tgt, d_mask, d_lp, s_lm_du, C, V, m.logit_scale, m.softcap, stream);
                cudaMemcpyAsync(h_lp_leg.data() + c0, d_lp, C * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                // Compute TIS weights, loss, parity metrics (kl_k1, kl_k3, mismatch_max_abs), and row_scale
                for (int j = 0; j < C; ++j) {
                    const int g = s + c0 + j;
                    if (!ep.train_mask[g]) {
                        h_row_scale[c0 + j] = 0.0f;
                        continue;
                    }
                    const double lp_val = (double)h_lp_leg[c0 + j];
                    const double lpp    = ep.ref_exact_lp ? (double)ep.ref_exact_lp[g] : (double)lpp_full[g];
                    const double lps    = (double)lps_full[g];
                    const double adv    = (double)adv_full[g];

                    double w = 1.0;
                    if (use_is) {
                        double ratio = std::exp(lp_val - lps);
                        if (tis > 0.0f && ratio > (double)tis) {
                            w = (double)tis;
                            ++clip_cnt;
                        } else {
                            w = ratio;
                        }
                    }
                    const double denom = (double)std::max(ntok_total, 1);
                    const double d_lp_val = -(w * adv) / denom;
                    loss_accum += -(w * adv * lp_val) / denom;
                    h_row_scale[c0 + j] = (float)(d_lp_val * (double)loss_scale);

                    if (ep.lp_pol || ep.ref_exact_lp) {
                        const double d = (double)lpp_full[g] - (ep.ref_exact_lp ? lpp : lp_val);
                        kl_k1_sum += d;
                        kl_k3_sum += std::exp(d) - 1.0 - d;
                        kl_max = std::max(kl_max, std::fabs(d));
                    }
                    ++nt_cnt;
                }

                if (do_backward) {
                    // 3. d_h_unit[C, D] = s_lm_du[C, V] @ output_w[V, D] (zero weight duplication!)
                    if (is_volta_sm70) {
                        volta_q4k_bwd_dx_f16(
                            reinterpret_cast<const volta_tile_q4k_r32 *>(m.output_w_q4k),
                            s_lm_du, s_lm_dh_u, d_q4k_ws, C, V, D, false, stream);
                    } else {
                        sm80_q4k_bwd_dx_f16(
                            cublas, m.output_w_q4k, s_lm_du, s_lm_dh_u,
                            d_w_f16_buf, w_f16_buf_elems, C, V, D, false, stream);
                    }
                    // 4. Multiply row-wise by (d_lp * loss_scale) in FP32 -> s_dh_next[c0..c0+C, D]
                    cudaMemcpyAsync(d_row_scale, h_row_scale.data() + c0, C * sizeof(float), cudaMemcpyHostToDevice, stream);
                    volta_scale_rows_f32(s_lm_dh_u, d_row_scale, s_dh_next + (int64_t)c0 * D, C, D, stream);
                }
            }

            if (!do_backward) {
                ++legs_grad;
                continue;
            }

            // Final output_norm backward: s_dh_next (= d_h_norm) -> s_dh_cur (= d_h entering layer 51 bwd)
            volta_rmsnorm_bwd_f32(
                s_h_cur, m.output_norm, s_dh_next, nullptr,
                s_dh_cur, nullptr, T, D, m.rms_eps, stream);

            // Reverse loop il = n_layer - 1 .. 0 (single-layer recompute + M2 Volta backward!)
            for (int il = n_layer - 1; il >= 0; --il) {
                volta_bt_f16_to_f32_kernel<<<(int)((nTD + 255) / 256), 256, 0, stream>>>(
                    d_h_ckpt + (size_t)il * ckpt_stride, s_h_cur, nTD);
                backward_layer(m, il, T, s, swa_base, s_h_cur, s_dh_cur, s_dh_next, stream);
                std::swap(s_dh_cur, s_dh_next);
            }
            ++legs_grad;
        }
        return true;
    }

    // Dynamic FP16 loss scale unscale + global L2 grad-norm + inf check + FP32 AdamW + in-place FP16 sync!
    void step_optimizer(
        const volta_baton_step_cfg & cfg,
        double & out_gnorm, int32_t & out_found_inf, cudaStream_t stream)
    {
        out_gnorm = 0.0;
        out_found_inf = 0;
        if (total_lora_elems <= 0) return;

        cudaMemsetAsync(d_gnorm_sq, 0, sizeof(float), stream);
        cudaMemsetAsync(d_found_inf, 0, sizeof(int32_t), stream);

        const float inv_s = 1.0f / loss_scale;
        volta_grad_norm_sq_check(d_grad, total_lora_elems, inv_s, d_gnorm_sq, d_found_inf, stream);

        float h_nsq = 0.0f;
        int32_t h_inf = 0;
        cudaMemcpyAsync(&h_nsq, d_gnorm_sq, sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&h_inf, d_found_inf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        out_found_inf = h_inf;
        out_gnorm = h_inf ? 0.0 : std::sqrt((double)h_nsq);

        if (h_inf) {
            // Skip step, halve dynamic loss scale, zero grads
            loss_scale = std::max(1.0f, loss_scale * 0.5f);
            good_steps = 0;
            cudaMemsetAsync(d_grad, 0, (size_t)total_lora_elems * sizeof(float), stream);
            return;
        }

        if (!cfg.do_step) return;
        std::string merr;
        if (!ensure_opt_moments(stream, merr)) return;

        ++opt_step;
        const float bc1_inv = 1.0f / (1.0f - std::pow(cfg.beta1, (float)opt_step));
        const float bc2_inv = 1.0f / (1.0f - std::pow(cfg.beta2, (float)opt_step));

        auto update_list = [&](const std::vector<LoraParamState> & lst) {
            for (const auto & st : lst) {
                if (st.n_elems <= 0) continue;
                volta_adamw_step_f32_to_f16(
                    d_master + st.offset,
                    reinterpret_cast<half *>(st.f16_ptr),
                    d_grad + st.offset,
                    d_m + st.offset,
                    d_v + st.offset,
                    st.n_elems,
                    cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay,
                    bc1_inv, bc2_inv,
                    inv_s, cfg.max_grad_norm,
                    d_gnorm_sq, d_found_inf, true, stream);
            }
        };
        update_list(params_a);
        update_list(params_b);

        // Increase dynamic loss scale slowly after 100 clean steps
        ++good_steps;
        if (good_steps >= 100 && loss_scale < 65536.0f) {
            loss_scale *= 2.0f;
            good_steps = 0;
        }
        // Invalidate prefix cache after weight update!
        invalidate_prefix_slots();
    }
};

static std::mutex g_baton_mutex;
static std::unique_ptr<VoltaBatonTrainer> g_baton_trainer;

static VoltaBatonTrainer & get_baton_trainer() {
    if (!g_baton_trainer) g_baton_trainer = std::make_unique<VoltaBatonTrainer>();
    return *g_baton_trainer;
}

// ===========================================================================
// Public C-ABI Entry Points (registered via ggml_backend_cuda_reg_get_proc_address)
// ===========================================================================

bool ggml_cuda_rl_baton_step(
    ggml_backend_t                   backend,
    const volta_baton_model_desc   * model,
    const volta_baton_episode_desc * episodes,
    int32_t                          n_episodes,
    const volta_baton_step_cfg     * cfg,
    volta_baton_step_result        * out)
{
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!backend || !model || !episodes || n_episodes <= 0 || !cfg) {
        snprintf(out->err, sizeof(out->err), "invalid arguments to ggml_cuda_rl_baton_step");
        return false;
    }

    std::lock_guard<std::mutex> lock(g_baton_mutex);
    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    cudaSetDevice(ctx->device);
    cudaStream_t stream = ctx->stream();

    const auto t0 = std::chrono::steady_clock::now();
    auto & tr = get_baton_trainer();
    tr.cuda_ctx       = ctx;
    tr.force_fp16_fwd = false;
    const int leg_len = (cfg->leg_len > 0) ? cfg->leg_len : 512;

    std::string err;
    if (!tr.ensure_init(*model, leg_len, stream, err)) {
        snprintf(out->err, sizeof(out->err), "%s", err.c_str());
        return false;
    }

    if (cfg->reset_opt && tr.total_lora_elems > 0) {
        const size_t bytes = (size_t)tr.total_lora_elems * sizeof(float);
        if (tr.d_m) cudaMemsetAsync(tr.d_m, 0, bytes, stream);
        if (tr.d_v) cudaMemsetAsync(tr.d_v, 0, bytes, stream);
        tr.h_m_saved.clear();
        tr.h_v_saved.clear();
        tr.opt_step = 0;
        tr.loss_scale = 1024.0f;
        tr.good_steps = 0;
    }
    if (cfg->do_step && !tr.ensure_opt_moments(stream, err)) {
        snprintf(out->err, sizeof(out->err), "%s", err.c_str());
        return false;
    }
    {
        int max_ep_n = 0;
        for (int i = 0; i < n_episodes; ++i) max_ep_n = std::max(max_ep_n, episodes[i].seq_len - 1);
        if (max_ep_n > 0 && !tr.ensure_kv_cap(*model, max_ep_n, err)) {
            snprintf(out->err, sizeof(out->err), "%s", err.c_str());
            return false;
        }
        tr.ensure_ffn_cache();
    }
    if (cfg->zero_grad_before && tr.total_lora_elems > 0) {
        cudaMemsetAsync(tr.d_grad, 0, (size_t)tr.total_lora_elems * sizeof(float), stream);
        tr.h_grad_saved.clear();
    }

    double loss_accum = 0.0, kl_k1_sum = 0.0, kl_k3_sum = 0.0, kl_max = 0.0;
    int64_t clip_cnt = 0, nt_cnt = 0;
    int32_t legs_grad = 0, legs_nograd = 0, prefix_hits = 0;
    int64_t total_ep_tokens = 0;

    for (int i = 0; i < n_episodes; ++i) {
        total_ep_tokens += std::max(0, episodes[i].seq_len - 1);
        if (!tr.run_episode(
                *model, episodes[i], leg_len, cfg->ntok_total,
                cfg->tis, cfg->use_is != 0, true,
                loss_accum, kl_k1_sum, kl_k3_sum, kl_max,
                clip_cnt, nt_cnt, legs_grad, legs_nograd, prefix_hits, stream, err)) {
            snprintf(out->err, sizeof(out->err), "%s", err.c_str());
            return false;
        }
    }

    double gnorm = 0.0;
    int32_t found_inf = 0;
    tr.step_optimizer(*cfg, gnorm, found_inf, stream);
    cudaStreamSynchronize(stream);

    if (cfg->do_step && !found_inf) {
        tr.synced_lora_version = model->lora_version + 1;
    }
    if (tr.is_volta_sm70 && cfg->do_step != 0) {
        // On do_step != 0, spill host state and release 100% of Baton GPU VRAM immediately.
        // On do_step == 0, keep d_grad + prefix_slots resident across consecutive chunked segments;
        // ggml_cuda_volta_rl_baton_release_vram() releases 100% of VRAM right before ctx_tgt resumes!
        tr.release_volta_all_vram_keep_host_state(stream);
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out->ok               = 1;
    out->opt_step         = tr.opt_step;
    out->loss             = loss_accum;
    out->grad_norm        = gnorm;
    out->loss_scale       = (double)tr.loss_scale;
    out->found_inf        = found_inf;
    out->mismatch_kl_k1   = (nt_cnt > 0) ? (kl_k1_sum / (double)nt_cnt) : 0.0;
    out->kl_k3            = (nt_cnt > 0) ? (kl_k3_sum / (double)nt_cnt) : 0.0;
    out->mismatch_max_abs = kl_max;
    out->tis_clip_frac    = (nt_cnt > 0) ? ((double)clip_cnt / (double)nt_cnt) : 0.0;
    out->ntok             = nt_cnt;
    out->legs_grad        = legs_grad;
    out->legs_nograd      = legs_nograd;
    out->prefix_cache_hits= prefix_hits;
    out->elapsed_ms       = elapsed_ms;
    out->bwd_tok_s        = (elapsed_ms > 0.0) ? ((double)total_ep_tokens / (elapsed_ms * 1e-3)) : 0.0;
    return true;
}

// Live 52-layer finite-difference gradient check on real Muse Glimmer 1.5 weights!
// Checks central finite difference (L(w+eps) - L(w-eps))/(2*eps) on LoRA B weights at layers {0, n_layer/2, n_layer-1}
// against analytical gradient computed by full 52-layer baton_episode_backward!
bool ggml_cuda_rl_baton_fd_check(
    ggml_backend_t                   backend,
    const volta_baton_model_desc   * model,
    const volta_baton_episode_desc * ep,
    int32_t                          leg_len,
    float                            fd_eps,
    volta_baton_fd_result          * out)
{
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!backend || !model || !ep) {
        snprintf(out->err, sizeof(out->err), "invalid args to fd_check");
        return false;
    }

    std::lock_guard<std::mutex> lock(g_baton_mutex);
    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    cudaSetDevice(ctx->device);
    cudaStream_t stream = ctx->stream();

    auto & tr = get_baton_trainer();
    tr.cuda_ctx       = ctx;
    tr.force_fp16_fwd = true;
    struct FdResetGuard { VoltaBatonTrainer & t; ~FdResetGuard() { t.force_fp16_fwd = false; } } fd_guard{tr};
    if (leg_len <= 0) leg_len = 512;
    if (fd_eps <= 0.0f) fd_eps = 2e-2f;

    // Run smooth FP16 Global KV during FD check so 4-bit Q4_1 nibble step discontinuities do not corrupt central differences
    volta_baton_model_desc m_fd = *model;
    m_fd.global_kv_q4_1   = 0;
    m_fd.fwd_k_cache_q4_1 = nullptr;
    m_fd.fwd_v_cache_q4_1 = nullptr;
    m_fd.fwd_kv_max_tokens= 0;

    std::string err;
    if (!tr.ensure_init(m_fd, leg_len, stream, err)) {
        snprintf(out->err, sizeof(out->err), "%s", err.c_str());
        return false;
    }
    if (tr.total_lora_elems <= 0) {
        snprintf(out->err, sizeof(out->err), "no active LoRA parameters for fd_check");
        return false;
    }

    // Count active assistant tokens for ntok_total
    int n_asst = 0;
    for (int i = 0; i < ep->seq_len - 1; ++i) if (ep->train_mask[i]) ++n_asst;
    if (n_asst <= 0) {
        snprintf(out->err, sizeof(out->err), "no active train_mask tokens for fd_check");
        return false;
    }

    // 1. Run full 52-layer analytical backward (use_is=false so dL/dlp = -adv/ntok_total is exact!)
    const float saved_ls = tr.loss_scale;
    tr.loss_scale = 256.0f; // moderate scale for clean FD check
    cudaMemsetAsync(tr.d_grad, 0, (size_t)tr.total_lora_elems * sizeof(float), stream);
    tr.invalidate_prefix_slots();

    double loss0 = 0, k1 = 0, k3 = 0, km = 0;
    int64_t cc = 0, nt = 0;
    int32_t lg = 0, ln = 0, ph = 0;
    if (!tr.run_episode(m_fd, *ep, leg_len, n_asst, 0.0f, false, true,
                        loss0, k1, k3, km, cc, nt, lg, ln, ph, stream, err)) {
        tr.loss_scale = saved_ls;
        snprintf(out->err, sizeof(out->err), "%s", err.c_str());
        return false;
    }
    cudaStreamSynchronize(stream);

    // 2. Test 3 probe layers: 0 (deepest chain rule!), n_layer/2 (mid), n_layer-1 (top)
    // Full-tensor directional FD along normalized gradient v_j = fd_eps * g_j / max|g| across ALL M*r elements
    // of ffn_down.lora_b! Eliminates 1-element FP16 staircase noise while staying strictly in the linear regime!
    const int probes[3] = { 0, m_fd.n_layer / 2, m_fd.n_layer - 1 };
    double max_rel = 0.0;
    const float dir_eps = (fd_eps > 0.0f && fd_eps < 0.05f) ? fd_eps : 2e-3f;

    for (int pi = 0; pi < 3; ++pi) {
        const int il = probes[pi];
        out->layer_idx[pi] = il;
        const auto & st = tr.params_b[il * VB_PROJ_COUNT + VB_PROJ_FFN_DOWN];
        if (st.n_elems <= 0) continue;

        const size_t ne = (size_t)st.n_elems;
        std::vector<float> hg(ne);
        std::vector<half>  h_orig(ne), h_plus(ne), h_minus(ne);
        cudaMemcpy(hg.data(), tr.d_grad + st.offset, ne * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_orig.data(), st.f16_ptr, ne * sizeof(half), cudaMemcpyDeviceToHost);

        float max_g = 0.0f;
        for (size_t j = 0; j < ne; ++j) {
            float av = std::fabs(hg[j]);
            if (av > max_g) max_g = av;
        }
        if (max_g <= 0.0f) continue;

        double ana_dir = 0.0;
        const double inv_ls = 1.0 / (double)tr.loss_scale;
        for (size_t j = 0; j < ne; ++j) {
            const float w0 = __half2float(h_orig[j]);
            const float dv = dir_eps * (hg[j] / max_g);
            h_plus[j]  = __float2half_rn(w0 + dv);
            h_minus[j] = __float2half_rn(w0 - dv);
            const double actual_dw = 0.5 * ((double)__half2float(h_plus[j]) - (double)__half2float(h_minus[j]));
            ana_dir += ((double)hg[j] * inv_ls) * actual_dw;
        }

        auto eval_loss_only = [&](const std::vector<half> & hw) -> double {
            cudaMemcpy(st.f16_ptr, hw.data(), ne * sizeof(half), cudaMemcpyHostToDevice);
            tr.invalidate_prefix_slots();
            double lv = 0, tk1 = 0, tk3 = 0, tkm = 0;
            int64_t tcc = 0, tnt = 0; int32_t tlg = 0, tln = 0, tph = 0;
            std::string terr;
            tr.run_episode(m_fd, *ep, leg_len, n_asst, 0.0f, false, false,
                           lv, tk1, tk3, tkm, tcc, tnt, tlg, tln, tph, stream, terr);
            cudaStreamSynchronize(stream);
            return lv;
        };

        const double lp_val = eval_loss_only(h_plus);
        const double lm_val = eval_loss_only(h_minus);
        // Restore original tensor!
        cudaMemcpy(st.f16_ptr, h_orig.data(), ne * sizeof(half), cudaMemcpyHostToDevice);

        const double fd_dir = 0.5 * (lp_val - lm_val);
        const double rel    = std::fabs(ana_dir - fd_dir) / std::max({std::fabs(ana_dir), std::fabs(fd_dir), 1e-8});
        out->layer_ana_grad[pi] = ana_dir;
        out->layer_fd_grad[pi]  = fd_dir;
        out->layer_rel_err[pi]  = rel;
        max_rel = std::max(max_rel, rel);
        ++out->n_checked;
    }

    // Zero grads & restore loss_scale
    cudaMemsetAsync(tr.d_grad, 0, (size_t)tr.total_lora_elems * sizeof(float), stream);
    tr.h_grad_saved.clear();
    tr.loss_scale = saved_ls;
    tr.invalidate_prefix_slots();
    cudaStreamSynchronize(stream);
    if (tr.is_volta_sm70) {
        tr.release_volta_all_vram_keep_host_state(stream);
    }

    out->max_rel_err = max_rel;
    out->ok = 1;
    return true;
}

bool ggml_cuda_volta_rl_baton_copy_grad(
    ggml_backend_t backend,
    const void   * f16_ptr,
    float        * dst_host_f32,
    int64_t        numel,
    double       * out_loss_scale)
{
    if (!backend || !f16_ptr || !dst_host_f32 || numel <= 0) return false;
    std::lock_guard<std::mutex> lock(g_baton_mutex);
    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    cudaSetDevice(ctx->device);
    cudaStream_t stream = ctx->stream();

    auto & tr = get_baton_trainer();
    const bool has_gpu_grad  = (tr.d_grad != nullptr && tr.total_lora_elems > 0);
    const bool has_host_grad = (!has_gpu_grad && !tr.h_grad_saved.empty() && (int64_t)tr.h_grad_saved.size() == tr.total_lora_elems);
    if (!has_gpu_grad && !has_host_grad) return false;

    auto try_copy = [&](const std::vector<LoraParamState> & lst) -> bool {
        for (const auto & st : lst) {
            if (st.f16_ptr == f16_ptr && st.n_elems == numel) {
                if (has_gpu_grad) {
                    if (cudaMemcpyAsync(
                            dst_host_f32,
                            tr.d_grad + st.offset,
                            (size_t)numel * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) {
                        return false;
                    }
                    if (cudaStreamSynchronize(stream) != cudaSuccess) {
                        return false;
                    }
                } else {
                    if (st.offset + (size_t)numel > tr.h_grad_saved.size()) {
                        return false;
                    }
                    std::memcpy(dst_host_f32, tr.h_grad_saved.data() + st.offset, (size_t)numel * sizeof(float));
                }
                const float inv_ls = (tr.loss_scale > 0.0f) ? (1.0f / tr.loss_scale) : 1.0f;
                if (inv_ls != 1.0f) {
                    for (int64_t i = 0; i < numel; ++i) {
                        dst_host_f32[i] *= inv_ls;
                    }
                }
                if (out_loss_scale) *out_loss_scale = (double)tr.loss_scale;
                return true;
            }
        }
        return false;
    };

    return try_copy(tr.params_a) || try_copy(tr.params_b);
}

void ggml_cuda_volta_rl_baton_release_vram(ggml_backend_t backend) {
    if (!backend) return;
    std::lock_guard<std::mutex> lock(g_baton_mutex);
    auto * ctx = reinterpret_cast<ggml_backend_cuda_context *>(backend->context);
    if (!ctx) return;
    auto & tr = get_baton_trainer();
    if (!tr.is_volta_sm70) return;
    cudaSetDevice(ctx->device);
    cudaStream_t stream = ctx->stream();
    tr.release_volta_all_vram_keep_host_state(stream);
}
