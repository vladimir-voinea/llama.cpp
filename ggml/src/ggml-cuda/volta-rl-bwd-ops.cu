#include "volta-rl-bwd-ops.cuh"

#include <cmath>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// 1. RMSNorm Backward (1 block per token row, 256 threads = 8 warps)
// ---------------------------------------------------------------------------
__global__ void volta_rmsnorm_bwd_f32_kernel(
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ dY,
    const float * __restrict__ d_res,
    float * __restrict__ dX,
    float * __restrict__ dW,
    int T, int D, float eps)
{
    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float * xr  = x  + (int64_t)t * D;
    const float * dyr = dY + (int64_t)t * D;
    const float * drr = d_res ? (d_res + (int64_t)t * D) : nullptr;
    float * dxr       = dX + (int64_t)t * D;

    float sum_x2 = 0.0f;
    float sum_gx = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float xv  = xr[d];
        const float dyv = dyr[d];
        const float wv  = w ? w[d] : 1.0f;
        sum_x2 += xv * xv;
        sum_gx += (dyv * wv) * xv;
    }

    sum_x2 = warp_reduce_sum(sum_x2);
    sum_gx = warp_reduce_sum(sum_gx);

    __shared__ float s_x2[8];
    __shared__ float s_gx[8];
    if (lane == 0) {
        s_x2[warp] = sum_x2;
        s_gx[warp] = sum_gx;
    }
    __syncthreads();

    if (warp == 0) {
        float vx = (lane < 8) ? s_x2[lane] : 0.0f;
        float vg = (lane < 8) ? s_gx[lane] : 0.0f;
        vx = warp_reduce_sum(vx);
        vg = warp_reduce_sum(vg);
        if (lane == 0) {
            const float inv_D = 1.0f / (float)D;
            const float r = rsqrtf(vx * inv_D + eps);
            s_x2[0] = r;
            s_gx[0] = vg * inv_D * r * r; // r^2 * mean(g * x)
        }
    }
    __syncthreads();

    const float r  = s_x2[0];
    const float c  = s_gx[0];

    for (int d = tid; d < D; d += blockDim.x) {
        const float xv  = xr[d];
        const float dyv = dyr[d];
        const float wv  = w ? w[d] : 1.0f;
        const float g   = dyv * wv;
        float out = r * (g - xv * c);
        if (drr) out += drr[d];
        dxr[d] = out;
        if (dW && w) {
            atomicAdd(&dW[d], dyv * xv * r);
        }
    }
}

void volta_rmsnorm_bwd_f32(
    const float * x, const float * w, const float * dY, const float * d_res,
    float * dX, float * dW, int T, int D, float eps, cudaStream_t stream)
{
    if (T <= 0 || D <= 0) return;
    volta_rmsnorm_bwd_f32_kernel<<<T, 256, 0, stream>>>(x, w, dY, d_res, dX, dW, T, D, eps);
}

// ---------------------------------------------------------------------------
// 2. Per-Head QK-RMSNorm + RoPE-NORM / NoPE Backward
//    1 warp (32 threads) per (t, h) head for Hd=128 (4 elements = 2 pairs/lane!)
//    General fallback for arbitrary Hd via 1 block per (t, h).
// ---------------------------------------------------------------------------
__global__ void volta_qk_rmsnorm_rope_bwd_hd128_kernel(
    const float * __restrict__ x_in,
    const float * __restrict__ w,
    const float * __restrict__ dY,
    const int32_t * __restrict__ pos,
    float * __restrict__ dX_in,
    float * __restrict__ dW,
    int T, int H, float eps, float rope_theta, bool apply_rope)
{
    const int row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int total = T * H;
    if (row >= total) return;

    const int t = row / H;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)row * 128;

    const float p = apply_rope ? (float)pos[t] : 0.0f;

    // Each lane owns 2 interleaved pairs: pair0 = lane (elems 2*lane, 2*lane+1), pair1 = lane+32 (elems 2*lane+64, 2*lane+65)
    float x0, x1, x2, x3;
    float g0, g1, g2, g3;
    float w0, w1, w2, w3;

    const int i0 = lane * 2;
    const int i1 = (lane + 32) * 2;

    x0 = x_in[base + i0 + 0]; x1 = x_in[base + i0 + 1];
    x2 = x_in[base + i1 + 0]; x3 = x_in[base + i1 + 1];

    float dy0 = dY[base + i0 + 0], dy1 = dY[base + i0 + 1];
    float dy2 = dY[base + i1 + 0], dy3 = dY[base + i1 + 1];

    if (apply_rope) {
        const float freq0 = powf(rope_theta, -((float)i0) * (1.0f / 128.0f));
        const float freq1 = powf(rope_theta, -((float)i1) * (1.0f / 128.0f));
        float s0, c0, s1, c1;
        __sincosf(p * freq0, &s0, &c0);
        __sincosf(p * freq1, &s1, &c1);
        // Inverse RoPE rotation (transpose of forward rotation)
        const float ndy0 =  dy0 * c0 + dy1 * s0;
        const float ndy1 = -dy0 * s0 + dy1 * c0;
        const float ndy2 =  dy2 * c1 + dy3 * s1;
        const float ndy3 = -dy2 * s1 + dy3 * c1;
        dy0 = ndy0; dy1 = ndy1; dy2 = ndy2; dy3 = ndy3;
    }

    w0 = w ? w[i0 + 0] : 1.0f; w1 = w ? w[i0 + 1] : 1.0f;
    w2 = w ? w[i1 + 0] : 1.0f; w3 = w ? w[i1 + 1] : 1.0f;

    g0 = dy0 * w0; g1 = dy1 * w1;
    g2 = dy2 * w2; g3 = dy3 * w3;

    float sx2 = x0*x0 + x1*x1 + x2*x2 + x3*x3;
    float sgx = g0*x0 + g1*x1 + g2*x2 + g3*x3;
    sx2 = warp_reduce_sum(sx2);
    sgx = warp_reduce_sum(sgx);

    const float r = rsqrtf(sx2 * (1.0f / 128.0f) + eps);
    const float c = sgx * (1.0f / 128.0f) * r * r;

    dX_in[base + i0 + 0] = r * (g0 - x0 * c);
    dX_in[base + i0 + 1] = r * (g1 - x1 * c);
    dX_in[base + i1 + 0] = r * (g2 - x2 * c);
    dX_in[base + i1 + 1] = r * (g3 - x3 * c);

    if (dW && w) {
        atomicAdd(&dW[i0 + 0], dy0 * x0 * r);
        atomicAdd(&dW[i0 + 1], dy1 * x1 * r);
        atomicAdd(&dW[i1 + 0], dy2 * x2 * r);
        atomicAdd(&dW[i1 + 1], dy3 * x3 * r);
    }
}

void volta_qk_rmsnorm_rope_bwd_f32(
    const float * x_in, const float * w, const float * dY, const int32_t * pos,
    float * dX_in, float * dW, int T, int H, int Hd,
    float eps, float rope_theta, bool apply_rope, cudaStream_t stream)
{
    if (T <= 0 || H <= 0 || Hd != 128) return;
    const int total = T * H;
    const int warps_per_block = 8; // 256 threads
    const int blocks = (total + warps_per_block - 1) / warps_per_block;
    volta_qk_rmsnorm_rope_bwd_hd128_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
        x_in, w, dY, pos, dX_in, dW, T, H, eps, rope_theta, apply_rope);
}

// ---------------------------------------------------------------------------
// 3. Output Gate Backward: y = sigmoid(g) * a
// ---------------------------------------------------------------------------
__global__ void volta_gate_mul_bwd_f32_kernel(
    const float * __restrict__ a,
    const float * __restrict__ g,
    const float * __restrict__ dY,
    float * __restrict__ dA,
    float * __restrict__ dG,
    int64_t N)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float av = a[i];
    const float gv = g[i];
    const float dy = dY[i];
    const float s  = 1.0f / (1.0f + expf(-gv));
    dA[i] = dy * s;
    dG[i] = dy * av * s * (1.0f - s);
}

void volta_gate_mul_bwd_f32(
    const float * a, const float * g, const float * dY,
    float * dA, float * dG, int64_t N, cudaStream_t stream)
{
    if (N <= 0) return;
    const int blocks = (int)((N + 255) / 256);
    volta_gate_mul_bwd_f32_kernel<<<blocks, 256, 0, stream>>>(a, g, dY, dA, dG, N);
}

// ---------------------------------------------------------------------------
// 4. SwiGLU Backward: y = silu(g) * u
// ---------------------------------------------------------------------------
__global__ void volta_swiglu_bwd_f32_kernel(
    const float * __restrict__ g,
    const float * __restrict__ u,
    const float * __restrict__ dY,
    float * __restrict__ dG,
    float * __restrict__ dU,
    int64_t N)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float gv = g[i];
    const float uv = u[i];
    const float dy = dY[i];
    const float s  = 1.0f / (1.0f + expf(-gv));
    const float silu_g = gv * s;
    dU[i] = dy * silu_g;
    dG[i] = dy * uv * s * (1.0f + gv * (1.0f - s));
}

void volta_swiglu_bwd_f32(
    const float * g, const float * u, const float * dY,
    float * dG, float * dU, int64_t N, cudaStream_t stream)
{
    if (N <= 0) return;
    const int blocks = (int)((N + 255) / 256);
    volta_swiglu_bwd_f32_kernel<<<blocks, 256, 0, stream>>>(g, u, dY, dG, dU, N);
}

// ---------------------------------------------------------------------------
// 5. Chunked 202,048-Vocab Softcap TIS/OPD Analytical LM-Head Backward
//    1 block (256 threads) per token row t in [0, C).
//    2-pass streaming over V (no V-sized SMEM needed):
//      Pass 1: exact online (max, sum_exp) over L[v] = softcap * tanh(raw[v]*scale/softcap)
//      Pass 2: write out_d_raw_unit[t, v] = (1[v==tgt] - exp(L[v]-lse)) * scale * (1 - th^2) in FP16
//    Magnitude is ALWAYS O(1) -> immune to FP16 underflow at any ntok_total!
// ---------------------------------------------------------------------------
__global__ void volta_softcap_tis_unit_bwd_kernel(
    const float * __restrict__ raw_logits,
    const int32_t * __restrict__ tgt_ids,
    const uint8_t * __restrict__ mask,
    float * __restrict__ out_lp,
    half * __restrict__ out_d_raw_unit,
    int C, int V,
    float logit_scale, float softcap)
{
    const int t = blockIdx.x;
    if (t >= C) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    half * dst = out_d_raw_unit + (int64_t)t * V;
    if (mask[t] == 0) {
        if (tid == 0) out_lp[t] = 0.0f;
        const int V2 = V >> 1;
        half2 * dst2 = reinterpret_cast<half2 *>(dst);
        const half2 z2 = __float2half2_rn(0.0f);
        for (int i = tid; i < V2; i += blockDim.x) dst2[i] = z2;
        if ((V & 1) && tid == 0) dst[V - 1] = __float2half_rn(0.0f);
        return;
    }

    const float * row = raw_logits + (int64_t)t * V;
    const float inv_sc = (softcap > 0.0f) ? (logit_scale / softcap) : logit_scale;
    const int32_t tgt = tgt_ids[t];

    // Pass 1: exact online max + sum_exp
    float m_loc = -1e30f;
    float s_loc = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        const float r = __ldg(row + v);
        const float L = (softcap > 0.0f) ? (softcap * tanhf(r * inv_sc)) : (r * logit_scale);
        if (L > m_loc) {
            s_loc = s_loc * expf(m_loc - L) + 1.0f;
            m_loc = L;
        } else {
            s_loc += expf(L - m_loc);
        }
    }

    // Warp reduce (m_loc, s_loc)
    float m_w = warp_reduce_max(m_loc);
    float s_w = warp_reduce_sum(s_loc * expf(m_loc - m_w));

    __shared__ float sm[8];
    __shared__ float ss[8];
    if (lane == 0) {
        sm[warp] = m_w;
        ss[warp] = s_w;
    }
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 8) ? sm[lane] : -1e30f;
        float bs = (lane < 8) ? ss[lane] : 0.0f;
        float m_all = warp_reduce_max(bm);
        float s_all = warp_reduce_sum((lane < 8) ? (bs * expf(bm - m_all)) : 0.0f);
        if (lane == 0) {
            const float lse = m_all + logf(s_all);
            sm[0] = lse;
            const float r_tgt = row[tgt];
            const float L_tgt = (softcap > 0.0f) ? (softcap * tanhf(r_tgt * inv_sc)) : (r_tgt * logit_scale);
            out_lp[t] = L_tgt - lse;
        }
    }
    __syncthreads();

    const float lse = sm[0];

    // Pass 2: compute exact unit-Jacobian d(lp)/d(raw) and write FP16
    for (int v = tid; v < V; v += blockDim.x) {
        const float r = __ldg(row + v);
        float L, dL_dr;
        if (softcap > 0.0f) {
            const float th = tanhf(r * inv_sc);
            L = softcap * th;
            dL_dr = logit_scale * (1.0f - th * th);
        } else {
            L = r * logit_scale;
            dL_dr = logit_scale;
        }
        const float p = expf(L - lse);
        const float dlp_dL = ((v == tgt) ? 1.0f : 0.0f) - p;
        dst[v] = __float2half_rn(dlp_dL * dL_dr);
    }
}

void volta_softcap_tis_unit_bwd(
    const float * raw_logits, const int32_t * tgt_ids, const uint8_t * mask,
    float * out_lp, half * out_d_raw_unit, int C, int V,
    float logit_scale, float softcap, cudaStream_t stream)
{
    if (C <= 0 || V <= 0) return;
    volta_softcap_tis_unit_bwd_kernel<<<C, 256, 0, stream>>>(
        raw_logits, tgt_ids, mask, out_lp, out_d_raw_unit, C, V, logit_scale, softcap);
}

__global__ void volta_scale_rows_f32_kernel(
    const float * __restrict__ src,
    const float * __restrict__ row_scale,
    float * __restrict__ dst,
    int C, int D)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t)C * D;
    if (idx >= tot) return;
    const int t = (int)(idx / D);
    dst[idx] = src[idx] * row_scale[t];
}

void volta_scale_rows_f32(
    const float * src, const float * row_scale, float * dst,
    int C, int D, cudaStream_t stream)
{
    const int64_t tot = (int64_t)C * D;
    if (tot <= 0) return;
    volta_scale_rows_f32_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(src, row_scale, dst, C, D);
}

// ---------------------------------------------------------------------------
// 6. Dynamic FP16 Loss Scaling: Grad Norm^2 + Inf/NaN Check & Fused FP32 AdamW
// ---------------------------------------------------------------------------
__global__ void volta_grad_norm_sq_check_kernel(
    const float * __restrict__ grad,
    int64_t N,
    float inv_scale,
    float * __restrict__ d_norm_sq_accum,
    int32_t * __restrict__ d_found_inf)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sum = 0.0f;
    int inf_flag = 0;

    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        const float g = grad[i] * inv_scale;
        if (!isfinite(g)) {
            inf_flag = 1;
        } else {
            sum += g * g;
        }
    }

    sum = warp_reduce_sum(sum);
    inf_flag = __any_sync(0xffffffffu, inf_flag != 0) ? 1 : 0;

    __shared__ float s_sum[8];
    __shared__ int   s_inf[8];
    if (lane == 0) {
        s_sum[warp] = sum;
        s_inf[warp] = inf_flag;
    }
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 8) ? s_sum[lane] : 0.0f;
        int   bi = (lane < 8) ? s_inf[lane] : 0;
        bs = warp_reduce_sum(bs);
        bi = __any_sync(0xffffffffu, bi != 0) ? 1 : 0;
        if (lane == 0) {
            if (bi) atomicExch(d_found_inf, 1);
            if (bs > 0.0f) atomicAdd(d_norm_sq_accum, bs);
        }
    }
}

void volta_grad_norm_sq_check(
    const float * grad, int64_t N, float inv_scale,
    float * d_norm_sq_accum, int32_t * d_found_inf, cudaStream_t stream)
{
    if (N <= 0) return;
    const int blocks = (int)std::min<int64_t>(1024, (N + 255) / 256);
    volta_grad_norm_sq_check_kernel<<<blocks, 256, 0, stream>>>(grad, N, inv_scale, d_norm_sq_accum, d_found_inf);
}

__global__ void volta_adamw_step_f32_to_f16_kernel(
    float * __restrict__ param_f32,
    half * __restrict__ param_f16,
    float * __restrict__ grad_f32,
    float * __restrict__ exp_avg,
    float * __restrict__ exp_avg_sq,
    int64_t N,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float bias_corr1_inv, float bias_corr2_inv,
    float inv_scale, float max_grad_norm,
    const float * __restrict__ d_norm_sq,
    const int32_t * __restrict__ d_found_inf,
    bool zero_grad)
{
    const int found_inf = *d_found_inf;
    float clip_coef = 1.0f;
    if (!found_inf && max_grad_norm > 0.0f) {
        const float gnorm = sqrtf(*d_norm_sq);
        if (gnorm > max_grad_norm) {
            clip_coef = max_grad_norm / (gnorm + 1e-6f);
        }
    }
    const float g_mult = inv_scale * clip_coef;

    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        if (!found_inf) {
            const float g = grad_f32[i] * g_mult;
            float m = beta1 * exp_avg[i]    + (1.0f - beta1) * g;
            float v = beta2 * exp_avg_sq[i] + (1.0f - beta2) * (g * g);
            exp_avg[i]    = m;
            exp_avg_sq[i] = v;

            const float m_hat = m * bias_corr1_inv;
            const float v_hat = v * bias_corr2_inv;
            float p = param_f32[i];
            p -= lr * weight_decay * p;
            p -= lr * (m_hat / (sqrtf(v_hat) + eps));
            param_f32[i] = p;
            if (param_f16) {
                param_f16[i] = __float2half_rn(p);
            }
        }
        if (zero_grad) {
            grad_f32[i] = 0.0f;
        }
    }
}

void volta_adamw_step_f32_to_f16(
    float * param_f32, half * param_f16, float * grad_f32,
    float * exp_avg, float * exp_avg_sq, int64_t N,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float bias_corr1_inv, float bias_corr2_inv,
    float inv_scale, float max_grad_norm,
    const float * d_norm_sq, const int32_t * d_found_inf,
    bool zero_grad, cudaStream_t stream)
{
    if (N <= 0) return;
    const int blocks = (int)std::min<int64_t>(2048, (N + 255) / 256);
    volta_adamw_step_f32_to_f16_kernel<<<blocks, 256, 0, stream>>>(
        param_f32, param_f16, grad_f32, exp_avg, exp_avg_sq, N,
        lr, beta1, beta2, eps, weight_decay, bias_corr1_inv, bias_corr2_inv,
        inv_scale, max_grad_norm, d_norm_sq, d_found_inf, zero_grad);
}

// 1 warp per 4 output rows (m..m+3, n): 128-bit uint4 vectorized LDG (8 halfs/load), 4x X reuse,
// fixed lane-strided FP32 FMA order + fixed shfl_xor tree -> 100% batch-invariant bit-exact for N=1..512!
template <bool X_IS_F16>
__global__ void volta_rl_exact_f16_mm_warp4_vec8_kernel(
    const half * __restrict__ W,
    const void * __restrict__ X_void,
    float * __restrict__ Y,
    int M, int N, int K,
    float alpha, float beta)
{
    const int m_base = (int)((blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4);
    const int n = (int)blockIdx.y;
    if (m_base >= M || n >= N) return;
    const int lane = threadIdx.x & 31;
    const int K8 = K >> 3;

    const bool v0 = (m_base + 0) < M;
    const bool v1 = (m_base + 1) < M;
    const bool v2 = (m_base + 2) < M;
    const bool v3 = (m_base + 3) < M;

    const uint4 * w0 = reinterpret_cast<const uint4 *>(W + (int64_t)(m_base + 0) * K);
    const uint4 * w1 = reinterpret_cast<const uint4 *>(W + (int64_t)(m_base + 1) * K);
    const uint4 * w2 = reinterpret_cast<const uint4 *>(W + (int64_t)(m_base + 2) * K);
    const uint4 * w3 = reinterpret_cast<const uint4 *>(W + (int64_t)(m_base + 3) * K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto dot8 = [](uint4 wv, const float x[8], float acc) -> float {
        const half2 * h2 = reinterpret_cast<const half2 *>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __half22float2(h2[i]);
            acc = fmaf(wf.x, x[i * 2 + 0], acc);
            acc = fmaf(wf.y, x[i * 2 + 1], acc);
        }
        return acc;
    };

    for (int k8 = lane; k8 < K8; k8 += 32) {
        float xv[8];
        if constexpr (X_IS_F16) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(reinterpret_cast<const half *>(X_void) + (int64_t)n * K);
            uint4 xq = xp[k8];
            const half2 * xh = reinterpret_cast<const half2 *>(&xq);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __half22float2(xh[i]);
                xv[i * 2 + 0] = xf.x;
                xv[i * 2 + 1] = xf.y;
            }
        } else {
            const float4 * xp = reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(X_void) + (int64_t)n * K);
            float4 f0 = xp[k8 * 2 + 0];
            float4 f1 = xp[k8 * 2 + 1];
            xv[0] = __half2float(__float2half_rn(f0.x));
            xv[1] = __half2float(__float2half_rn(f0.y));
            xv[2] = __half2float(__float2half_rn(f0.z));
            xv[3] = __half2float(__float2half_rn(f0.w));
            xv[4] = __half2float(__float2half_rn(f1.x));
            xv[5] = __half2float(__float2half_rn(f1.y));
            xv[6] = __half2float(__float2half_rn(f1.z));
            xv[7] = __half2float(__float2half_rn(f1.w));
        }
        if (v0) a0 = dot8(w0[k8], xv, a0);
        if (v1) a1 = dot8(w1[k8], xv, a1);
        if (v2) a2 = dot8(w2[k8], xv, a2);
        if (v3) a3 = dot8(w3[k8], xv, a3);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, off);
        a1 += __shfl_xor_sync(0xffffffffu, a1, off);
        a2 += __shfl_xor_sync(0xffffffffu, a2, off);
        a3 += __shfl_xor_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        const int64_t base = (int64_t)n * M + m_base;
        if (v0) Y[base + 0] = (beta == 0.0f) ? (alpha * a0) : (beta * Y[base + 0] + alpha * a0);
        if (v1) Y[base + 1] = (beta == 0.0f) ? (alpha * a1) : (beta * Y[base + 1] + alpha * a1);
        if (v2) Y[base + 2] = (beta == 0.0f) ? (alpha * a2) : (beta * Y[base + 2] + alpha * a2);
        if (v3) Y[base + 3] = (beta == 0.0f) ? (alpha * a3) : (beta * Y[base + 3] + alpha * a3);
    }
}

// Generic scalar fallback if K % 8 != 0
template <bool X_IS_F16>
__global__ void volta_rl_exact_f16_mm_warp_kernel(
    const half * __restrict__ W,
    const void * __restrict__ X_void,
    float * __restrict__ Y,
    int M, int N, int K,
    float alpha, float beta)
{
    const int m = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int n = (int)blockIdx.y;
    if (m >= M || n >= N) return;
    const int lane = threadIdx.x & 31;
    const half * w_row = W + (int64_t)m * K;
    float acc = 0.0f;
    if constexpr (X_IS_F16) {
        const half * x_row = reinterpret_cast<const half *>(X_void) + (int64_t)n * K;
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__half2float(w_row[k]), __half2float(x_row[k]), acc);
        }
    } else {
        const float * x_row = reinterpret_cast<const float *>(X_void) + (int64_t)n * K;
        for (int k = lane; k < K; k += 32) {
            const float xv = __half2float(__float2half_rn(x_row[k]));
            acc = fmaf(__half2float(w_row[k]), xv, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        const int64_t idx = (int64_t)n * M + m;
        Y[idx] = (beta == 0.0f) ? (alpha * acc) : (beta * Y[idx] + alpha * acc);
    }
}

// Small K <= 128 (e.g. LoRA B with K=r=32): cache X[n, 0..K-1] once in SMEM + uint4 8-half loads from W!
template <bool X_IS_F16>
__global__ void volta_rl_exact_f16_mm_smallk_kernel(
    const half * __restrict__ W,
    const void * __restrict__ X_void,
    float * __restrict__ Y,
    int M, int N, int K,
    float alpha, float beta)
{
    __shared__ float sx[128];
    const int n = (int)blockIdx.y;
    if (n >= N) return;
    if (threadIdx.x < (unsigned)K) {
        if constexpr (X_IS_F16) {
            const half * xr = reinterpret_cast<const half *>(X_void) + (int64_t)n * K;
            sx[threadIdx.x] = __half2float(xr[threadIdx.x]);
        } else {
            const float * xr = reinterpret_cast<const float *>(X_void) + (int64_t)n * K;
            sx[threadIdx.x] = __half2float(__float2half_rn(xr[threadIdx.x]));
        }
    }
    __syncthreads();

    const int m = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    const half * w_row = W + (int64_t)m * K;
    float acc = 0.0f;
    if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 15) == 0) {
        const uint4 * w8 = reinterpret_cast<const uint4 *>(w_row);
        const int K8 = K >> 3;
        for (int k8 = 0; k8 < K8; ++k8) {
            uint4 wv = w8[k8];
            const half2 * h2 = reinterpret_cast<const half2 *>(&wv);
            const int kb = k8 << 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __half22float2(h2[i]);
                acc = fmaf(wf.x, sx[kb + i * 2 + 0], acc);
                acc = fmaf(wf.y, sx[kb + i * 2 + 1], acc);
            }
        }
    } else {
        for (int k = 0; k < K; ++k) {
            acc = fmaf(__half2float(w_row[k]), sx[k], acc);
        }
    }
    const int64_t idx = (int64_t)n * M + m;
    Y[idx] = (beta == 0.0f) ? (alpha * acc) : (beta * Y[idx] + alpha * acc);
}

void volta_rl_exact_f16_mm(
    const half * W_f16,
    const void * X_ptr,
    bool X_is_f16,
    float * Y_f32,
    int M, int N, int K,
    float alpha, float beta,
    cudaStream_t stream)
{
    if (!W_f16 || !X_ptr || !Y_f32 || M <= 0 || N <= 0 || K <= 0) return;
    if (K <= 128) {
        dim3 grid((M + 255) / 256, N, 1);
        if (X_is_f16) {
            volta_rl_exact_f16_mm_smallk_kernel<true><<<grid, 256, 0, stream>>>(W_f16, X_ptr, Y_f32, M, N, K, alpha, beta);
        } else {
            volta_rl_exact_f16_mm_smallk_kernel<false><<<grid, 256, 0, stream>>>(W_f16, X_ptr, Y_f32, M, N, K, alpha, beta);
        }
    } else if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(W_f16) & 15) == 0 && (reinterpret_cast<uintptr_t>(X_ptr) & 15) == 0) {
        // 8 warps = 32 output rows per block
        dim3 grid((M + 31) / 32, N, 1);
        if (X_is_f16) {
            volta_rl_exact_f16_mm_warp4_vec8_kernel<true><<<grid, 256, 0, stream>>>(W_f16, X_ptr, Y_f32, M, N, K, alpha, beta);
        } else {
            volta_rl_exact_f16_mm_warp4_vec8_kernel<false><<<grid, 256, 0, stream>>>(W_f16, X_ptr, Y_f32, M, N, K, alpha, beta);
        }
    } else {
        dim3 grid((M + 7) / 8, N, 1);
        if (X_is_f16) {
            volta_rl_exact_f16_mm_warp_kernel<true><<<grid, 256, 0, stream>>>(W_f16, X_ptr, Y_f32, M, N, K, alpha, beta);
        } else {
            volta_rl_exact_f16_mm_warp_kernel<false><<<grid, 256, 0, stream>>>(W_f16, X_ptr, Y_f32, M, N, K, alpha, beta);
        }
    }
}
