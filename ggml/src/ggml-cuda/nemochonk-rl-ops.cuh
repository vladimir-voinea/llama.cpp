#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Shared check for RL_EXACT_K=1 or VOLTA_RL_EXACT_K=1 bit-exact batch-invariant mode.
bool ggml_cuda_rl_exact_k_enabled();

// ---------------------------------------------------------------------------
// Phase 3 M1/M2: NemoChonk Bit-Exact Batch-Invariant Forward & Backward Primitives
// Every forward kernel guarantees 0.00000000 bit-for-bit identical FP32 accumulation
// order across arbitrary batch sizes N=1 (rollout), N=3 (MTP verify), and N=512+ (teacher_lp/Baton).
// ---------------------------------------------------------------------------

// Exact batch-invariant BF16 weight x F32 input -> F32 output:
//   Y[n, m] = beta * Y[n, m] + alpha * sum_{k=0..K-1} bf16_to_f32(W[m, k]) * X[n, k]
void nemochonk_rl_exact_bf16_mm(
    const void * W_bf16,
    const float * X_f32,
    float * Y_f32,
    int M, int N, int K,
    int64_t stride_w, int64_t stride_x, int64_t stride_y,
    float alpha, float beta,
    cudaStream_t stream);

// Exact batch-invariant F32 weight x F32 input -> F32 output (e.g. MoE router gate_inp):
void nemochonk_rl_exact_f32_mm(
    const float * W_f32,
    const float * X_f32,
    float * Y_f32,
    int M, int N, int K,
    int64_t stride_w, int64_t stride_x, int64_t stride_y,
    float alpha, float beta,
    cudaStream_t stream);

// Exact batch-invariant MXFP4 routed-MoE MUL_MAT_ID (identical K-order for n_tokens=1..4096):
//   W_mxfp4: [K, M, n_experts] block_mxfp4 (nb01 bytes/row, nb02 bytes/expert)
//   X_f32:   [K, n_in_slots, n_tokens] (s11 floats/slot, s12 floats/token)
//   ids:     [n_used, n_tokens] int32 (ids_s1 ints/token)
//   Y_f32:   [M, n_used, n_tokens] (s1 floats/slot, s2 floats/token)
void nemochonk_rl_exact_mxfp4_mm_id(
    const void * W_mxfp4,
    const float * X_f32,
    const int32_t * ids,
    float * Y_f32,
    int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
    size_t nb01, size_t nb02,
    int64_t s11, int64_t s12,
    int64_t ids_s1,
    int64_t s1, int64_t s2,
    cudaStream_t stream);

// Exact batch-invariant FP16 routed-MoE LoRA MUL_MAT_ID (identical K-order for n_tokens=1..4096):
void nemochonk_rl_exact_f16_mm_id(
    const half * W_f16,
    const float * X_f32,
    const int32_t * ids,
    float * Y_f32,
    int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
    int64_t s01, int64_t s02,
    int64_t s11, int64_t s12,
    int64_t ids_s1,
    int64_t s1, int64_t s2,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Phase 3 M2: Backward Primitives for NemoChonk (BF16, MXFP4 MoE, ReLU^2, GDP r=3, mHC, DSA MQA)
// ---------------------------------------------------------------------------

// BF16 transpose backward: dX[N, K] = beta * dX[N, K] + alpha * dY[N, M] @ W_bf16[M, K]
void nemochonk_bwd_bf16_dx(
    const void * W_bf16,   // [M, K] row-major BF16
    const float * dY_f32,  // [N, M] row-major FP32
    float * dX_f32,        // [N, K] row-major FP32
    int M, int N, int K,
    float alpha, float beta,
    cudaStream_t stream);

// MXFP4 routed-MoE transpose backward:
//   For each (token t, expert_slot e): exp_id = ids[t * ids_s1 + e]
//   dX[t, out_slot, k] += sum_{m=0..M-1} dY[t, e, m] * dequant(W_mxfp4[exp_id, m, k])
//   If accumulate_to_shared_slot=true (ffn_up_exps backward -> latent[T, K]), sums across all n_used slots into dX[t, 0, k] (zeroed first if beta==0).
void nemochonk_bwd_mxfp4_dx_id(
    const void * W_mxfp4,
    const float * dY_f32,
    const int32_t * ids,
    float * dX_f32,
    int K, int M, int n_experts, int n_used, int n_tokens,
    size_t nb01, size_t nb02,
    bool accumulate_to_shared_slot,
    cudaStream_t stream);
