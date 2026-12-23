#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Volta sm_70 Fused Elementwise, 202k TIS LM-Head, & FP32 AdamW Backward Ops
// ---------------------------------------------------------------------------

// RMSNorm backward (supports eps=1e-5, post_norm_eps=1e-8, optional weight, optional dW, optional fused residual d_res)
// Forward: y[t, d] = x[t, d] * rsqrt(mean(x[t, :]^2) + eps) * (w ? w[d] : 1.0)
// Backward: dX[t, d] = d_rmsnorm(dY, x, w) + (d_res ? d_res[t, d] : 0)
void volta_rmsnorm_bwd_f32(
    const float * x,
    const float * w,          // nullable (unweighted embd_norm)
    const float * dY,
    const float * d_res,      // nullable (fused residual add)
    float * dX,
    float * dW,               // nullable (FP32 atomic accumulation if non-null)
    int T, int D, float eps,
    cudaStream_t stream);

// Fused Per-Head QK-RMSNorm + RoPE-NORM / NoPE Backward
// Forward:
//   x_norm[t, h, d] = x_in[t, h, d] * rsqrt(mean(x_in[t, h, :]^2) + eps) * w[d]
//   if apply_rope: interleaved pairs (2i, 2i+1) rotated by angle = pos[t] * theta^(-2i/Hd)
// Backward: inverse RoPE (if apply_rope) -> per-head RMSNorm backward -> dX_in[T, H, Hd]
void volta_qk_rmsnorm_rope_bwd_f32(
    const float * x_in,       // [T, H, Hd] pre-norm input
    const float * w,          // [Hd] shared head weight (or nullptr)
    const float * dY,         // [T, H, Hd] gradient w.r.t. post-RoPE output
    const int32_t * pos,      // [T] token positions (required if apply_rope)
    float * dX_in,            // [T, H, Hd] output gradient w.r.t. pre-norm input
    float * dW,               // nullable [Hd] FP32 accumulation
    int T, int H, int Hd,
    float eps, float rope_theta, bool apply_rope,
    cudaStream_t stream);

// Output gate backward: y = sigmoid(g) * a
void volta_gate_mul_bwd_f32(
    const float * a,
    const float * g,
    const float * dY,
    float * dA,               // [N]
    float * dG,               // [N]
    int64_t N,
    cudaStream_t stream);

// SwiGLU backward: y = silu(g) * u
void volta_swiglu_bwd_f32(
    const float * g,
    const float * u,
    const float * dY,
    float * dG,               // [N]
    float * dU,               // [N]
    int64_t N,
    cudaStream_t stream);

// Chunked 202,048-vocab Softcap TIS/OPD Analytical LM-Head Backward (Unit-Jacobian FP16 Guard)
// Inputs:
//   raw_logits [C, V] (FP32)
//   tgt_ids    [C]    (int32, valid token id in [0, V) when mask[t] != 0)
//   mask       [C]    (uint8, 0 = prompt/ignored, 1 = active)
// Outputs:
//   out_lp         [C]    (FP32) exact log-prob of tgt_ids[t] (0 if mask==0)
//   out_d_raw_unit [C, V] (FP16) unit Jacobian d(lp[t])/d(raw[t, v]) of magnitude O(1) (0 if mask==0)
// Caller then computes d_h_unit[C, D] = out_d_raw_unit @ W_out via volta_q4k_bwd_dx_f16
// and calls volta_scale_rows_f32(d_h_unit, d_lp_scaled, d_h, C, D) in FP32!
void volta_softcap_tis_unit_bwd(
    const float * raw_logits,
    const int32_t * tgt_ids,
    const uint8_t * mask,
    float * out_lp,
    half * out_d_raw_unit,
    int C, int V,
    float logit_scale, float softcap,
    cudaStream_t stream);

// Row-wise FP32 scale (d_h[t, d] = d_h_unit[t, d] * row_scale[t])
void volta_scale_rows_f32(
    const float * src,
    const float * row_scale,
    float * dst,
    int C, int D,
    cudaStream_t stream);

// Dynamic FP16 loss scale: accumulate global L2 norm^2 of (grad * inv_scale) + inf/nan flag
void volta_grad_norm_sq_check(
    const float * grad,
    int64_t N,
    float inv_scale,
    float * d_norm_sq_accum,  // single FP32 on device (zeroed before loop over tensors)
    int32_t * d_found_inf,    // single int32 on device (zeroed before loop over tensors)
    cudaStream_t stream);

// Fused FP32 AdamW step with unscale + grad-clip + in-place FP16 weight sync + grad zeroing
void volta_adamw_step_f32_to_f16(
    float * param_f32,
    half * param_f16,         // nullable (if non-null, writes __float2half_rn(param_f32) in-place!)
    float * grad_f32,         // zeroed after step when zero_grad=true
    float * exp_avg,
    float * exp_avg_sq,
    int64_t N,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float bias_corr1_inv, float bias_corr2_inv,
    float inv_scale, float max_grad_norm,
    const float * d_norm_sq,  // device pointer from volta_grad_norm_sq_check
    const int32_t * d_found_inf,
    bool zero_grad,
    cudaStream_t stream);

// Deterministic, 100% batch-size-invariant FP16 LoRA matmul (exact same K-order for N=1..512!)
// Computes dst[N, M] = beta * dst[N, M] + alpha * (X[N, K] @ W[M, K]^T)
// Supports src1 as either F32 (cast to F16 via __float2half_rn) or F16.
void volta_rl_exact_f16_mm(
    const half * W_f16,
    const void * X_ptr,
    bool X_is_f16,
    float * Y_f32,
    int M, int N, int K,
    float alpha, float beta,
    cudaStream_t stream);
