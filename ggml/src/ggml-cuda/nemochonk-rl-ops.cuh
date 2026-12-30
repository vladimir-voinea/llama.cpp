#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Shared check for RL_EXACT_K=1 (strict bit-exact), RL_EXACT_K=2 (fast Tensor-Core BF16 + exact F32 router & MXFP4), or VOLTA_RL_EXACT_K=1.
int  ggml_cuda_rl_exact_k_mode();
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

// Fast zero-sync CUDA-Graph-safe vectorized FP16 3D routed-MoE LoRA MUL_MAT_ID (K <= 64 or M <= 64):
void nemochonk_fast_f16_mm_id(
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

// Fused 3D routed-MoE LoRA_B + SCALE + ADD: Y = res + scale * MUL_MAT_ID(W_f16 [K<=64, M, E], X_f32, ids)
void nemochonk_fast_f16_mm_id_scale_add(
    const half * W_f16,
    const float * X_f32,
    const int32_t * ids,
    const float * res_f32,
    float * Y_f32,
    float scale,
    int K, int M, int n_experts, int n_in_slots, int n_used, int n_tokens,
    int64_t s01, int64_t s02,
    int64_t s11, int64_t s12,
    int64_t ids_s1,
    int64_t res_s1, int64_t res_s2,
    int64_t s1, int64_t s2,
    cudaStream_t stream);

// Fast zero-cast multi-CTA dense FP16 LoRA_A: Y[M<=64, N<=2048] = W_f16[K, M] @ X_f32[K, N]
void nemochonk_fast_dense_lora_a_f16(
    const half * W_f16,
    const float * X_f32,
    float * Y_f32,
    int K, int M, int N,
    int64_t stride_w, int64_t stride_x, int64_t stride_y,
    cudaStream_t stream,
    const void * src1_tensor = nullptr,
    float * sk_ws = nullptr,
    int sk_override = 0);

// Fused dense FP16 LoRA_B + SCALE + ADD: dst[M, N<=2048] = res[M, N] + scale * (W_f16[K<=64, M] @ A_f32[K, N])
void nemochonk_fast_dense_lora_b_scale_add(
    const half * W_f16,
    const float * A_f32,
    const float * res_f32,
    float * dst_f32,
    float scale,
    int K, int M, int N,
    int64_t stride_w, int64_t stride_a, int64_t stride_res, int64_t stride_dst,
    cudaStream_t stream);

// Fused 3-stream mHC read + RMSNorm + scale:
//   v[d, m]   = sum_{s=0..2} w_read[s] * streams[s, m*D + d]
//   dst[d, m] = (v[d, m] * rsqrt(mean_d(v^2) + eps)) * norm_w[d]
void nemochonk_fast_mhc3_read_rmsnorm(
    const float * w_read,
    const float * streams,
    const float * norm_w,
    float * dst,
    int D, int M, float eps,
    cudaStream_t stream);

// Fused 3-stream mHC write:
//   dst[r, i] = (sum_{s=0..2} mix[r*3 + s] * streams[s, i]) + w_write[r] * update[i]
void nemochonk_fast_mhc3_write(
    const float * mix,
    const float * streams,
    const float * w_write,
    const float * update,
    float * dst,
    int64_t N_tot,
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

// ---------------------------------------------------------------------------
// Phase 3 Opt (Commit 5): Grouped Tensor Core MXFP4 MoE + Atomic-Free 3D LoRA
// Reads each expert's MXFP4 weight matrix ONCE per tile of up to BN=32 tokens
// (20x-80x less DRAM traffic than per-token GEMV at T=1024..4096) using lossless
// MXFP4 -> BF16 dequant + Tensor Core wmma::mma_sync (FP32 accumulate) on sm_80+.
// ---------------------------------------------------------------------------

struct nb_moe_tile_desc {
    int32_t exp_id;
    int32_t start;
    int32_t cnt;
};

// GPU counting sort of r_ids[T, n_used] by exp_id + BN=64 tile worklist (zero host sync!)
// Returns host upper bound max_tiles to pass as grid.y.
int nemochonk_moe_sort_and_tile_strided(
    const int32_t    * ids,
    int32_t          * exp_counts,
    int32_t          * exp_offsets,
    int32_t          * exp_cursor,
    int32_t          * sorted_te,
    int32_t          * inv_perm,
    nb_moe_tile_desc * tiles,
    int32_t          * d_n_tiles,
    int n_experts, int n_used, int n_tokens, int64_t ids_s1,
    cudaStream_t stream);

int nemochonk_moe_sort_and_tile(
    const int32_t * ids,          // [E] where E = T * n_used
    int32_t       * exp_counts,   // [n_experts] scratch
    int32_t       * exp_offsets,  // [n_experts + 1] out
    int32_t       * exp_cursor,   // [n_experts] scratch
    int32_t       * sorted_te,    // [E] out: sorted token-expert indices in 0..E-1
    int32_t       * inv_perm,     // [E] out (nullable): inv_perm[te] = sorted pos
    nb_moe_tile_desc * tiles,     // [max_tiles] out
    int32_t       * d_n_tiles,    // [1] out
    int n_experts, int n_used, int n_tokens,
    cudaStream_t stream);

// Grouped MXFP4 Forward (BN=64, BM=64, BK=64):
//   If X_is_permuted=true, X_f32 is [E, K] contiguous in sorted pos order (else [T, n_in_slots, K]).
//   If Y_is_permuted=true, writes Y_f32[pos, M] contiguously in sorted pos order (else Y_f32[te, M]).
void nemochonk_moe_mxfp4_grouped_fwd(
    const void             * W_mxfp4,
    const float            * X_f32,
    const int32_t          * sorted_te,
    const nb_moe_tile_desc * tiles,
    const int32_t          * d_n_tiles,
    int                      max_tiles,
    float                  * Y_f32,
    int K, int M, int n_in_slots, int n_used,
    size_t nb01, size_t nb02,
    bool X_is_permuted, bool Y_is_permuted,
    cudaStream_t stream,
    bool allow_q8_act = true);

// Grouped MXFP4 Backward (BN=64, BK_OUT=128, BM_RED=32):
//   If dY_is_permuted=true, dY_f32 is [E, M] contiguous in sorted pos order.
//   If dX_is_permuted=true (and !accumulate_to_shared_slot), writes dX_f32[pos, K] contiguously.
void nemochonk_moe_mxfp4_grouped_bwd_dx(
    const void             * W_mxfp4,
    const float            * dY_f32,
    const int32_t          * sorted_te,
    const nb_moe_tile_desc * tiles,
    const int32_t          * d_n_tiles,
    int                      max_tiles,
    float                  * dX_f32,
    int K, int M, int n_used,
    size_t nb01, size_t nb02,
    bool accumulate_to_shared_slot,
    bool dY_is_permuted, bool dX_is_permuted,
    cudaStream_t stream);

// Grouped Atomic-Free 3D MoE LoRA Forward Add (supports contiguous perm X/Y + optional fused ReLU^2 clamp, BF16 cache save, & next-stage A projection!)
void nemochonk_moe_lora_grouped_fwd_add(
    const half    * A_f16,        // [n_experts, r, K]
    const half    * B_f16,        // [n_experts, M, r]
    const float   * X_f32,
    const int32_t * exp_offsets,  // [n_experts + 1]
    const int32_t * sorted_te,    // [T * n_used]
    float         * lora_tmp,     // [T * n_used, r] scratch (indexed by sorted pos!)
    float         * Y_f32,        // (added in-place unless A_relu2_out && Y_bf16_cache skip writeback!)
    int K, int M, int r, int n_experts, int n_in_slots, int n_used, int E_total,
    float scale,
    bool X_is_permuted, bool Y_is_permuted,
    cudaStream_t stream,
    float * A_relu2_out       = nullptr,
    float   relu_clamp        = 0.0f,
    void  * Y_bf16_cache      = nullptr,
    bool    reuse_lora_tmp    = false,
    const half * next_A_f16   = nullptr,
    float * next_lora_tmp     = nullptr,
    int     next_r            = 0);

// Grouped Atomic-Free 3D MoE LoRA Backward (supports contiguous perm X/dY/dX + float4 vectorization + cached lora_tmp + optional fused ReLU^2 bwd!)
void nemochonk_moe_lora_grouped_bwd(
    const half    * A_f16,        // [n_experts, r, K]
    const half    * B_f16,        // [n_experts, M, r]
    const float   * X_f32,
    const float   * dY_f32,
    const int32_t * exp_offsets,  // [n_experts + 1]
    const int32_t * sorted_te,    // [T * n_used]
    float         * lora_tmp,     // [T * n_used, r] scratch (or pre-populated if reuse_lora_tmp=true!)
    float         * lora_dtmp,    // [T * n_used, r] scratch
    float         * dA_f32,       // [n_experts, r, K] (accumulated in-place, nullable)
    float         * dB_f32,       // [n_experts, M, r] (accumulated in-place, nullable)
    float         * dX_f32,       // (accumulated in-place unless fused u_relu2_in -> du_relu2_out!)
    int K, int M, int r, int n_experts, int n_in_slots, int n_used, int E_total,
    float scale,
    bool X_is_permuted, bool dY_is_permuted, bool dX_is_permuted,
    bool reuse_lora_tmp,
    cudaStream_t stream,
    const float * u_relu2_in   = nullptr,
    float       * du_relu2_out = nullptr,
    float         relu_clamp   = 0.0f);

// Split MoE LoRA Backward helpers + Ultra-Fused Direct-BF16 (down dA/dX + ReLU^2 bwd + up dB/dtmp)
void nemochonk_moe_lora_grouped_bwd_db_dtmp(
    const half    * B_f16,
    const float   * dY_f32,
    const float   * lora_tmp,
    const int32_t * exp_offsets,
    const int32_t * sorted_te,
    float         * dB_f32,
    float         * lora_dtmp,
    int M, int r, int n_experts, int E_total,
    float scale, bool dY_is_permuted,
    cudaStream_t stream);

void nemochonk_moe_lora_grouped_bwd_da_dx(
    const half    * A_f16,
    const float   * X_f32,
    const float   * lora_dtmp,
    const int32_t * exp_offsets,
    const int32_t * sorted_te,
    float         * dA_f32,
    float         * dX_f32,
    int K, int r, int n_experts, int n_in_slots, int n_used,
    bool X_is_permuted, bool dX_is_permuted,
    cudaStream_t stream);

// Ultra-Fused 1-Pass MoE Middle Backward (zero uexp/aexp restore, zero duexp re-read = -27 GB DRAM!):
// Reads mc_uexp (BF16) + daexp_b -> computes a=relu2(u) in regs -> dA_dn += dn_dtmp * a,
// daexp += dn_dtmp @ A_dn -> du = relu2_bwd(u, daexp) -> stores duexp_b -> dB_up += du * up_tmp & up_dtmp = scale_up * (du @ B_up)!
void nemochonk_moe_lora_fused_dn_da_relu2_up_db(
    const void    * mc_uexp_bf16, // [E, K_ff] BF16 in sorted pos order
    const float   * daexp_b,      // [E, K_ff] FP32 in sorted pos order
    float         * duexp_b,      // [E, K_ff] FP32 out in sorted pos order
    const float   * dn_dtmp,      // [E, r_dn] (already scaled by scale_dn)
    const half    * A_dn_f16,     // [n_experts, r_dn, K_ff]
    float         * dA_dn_f32,    // [n_experts, r_dn, K_ff] (nullable)
    const float   * up_tmp,       // [E, r_up] (cached from PASS 1)
    const half    * B_up_f16,     // [n_experts, K_ff, r_up]
    float         * dB_up_f32,    // [n_experts, K_ff, r_up] (nullable)
    float         * up_dtmp,      // [E, r_up] out (scaled by scale_up)
    const int32_t * exp_offsets,  // [n_experts + 1]
    int K_ff, int r_dn, int r_up, int n_experts, int E_total,
    float scale_up, float relu_clamp,
    cudaStream_t stream);

// Deterministic, atomic-free un-permute & weighted-reduce: oexp_perm[pos, D_lat] -> lat_out[T, D_lat]!
void nemochonk_moe_unperm_reduce_fwd(
    const float   * oexp_perm,  // [E, D_lat] in sorted pos order
    const int32_t * inv_perm,   // [E] -> pos = inv_perm[t * n_used + e_idx]
    const float   * weights,    // [T, n_used]
    float         * lat_out,    // [T, D_lat] (overwritten!)
    int T, int n_used, int D_lat,
    cudaStream_t stream);

// Fused reduce-backward writing doexp_perm[pos, D_lat] directly in sorted pos order + d_weights[T, n_used]!
// If oexp_bf16_perm != nullptr, reads BF16 cache directly (eliminates mc_oexp restore!).
void nemochonk_moe_reduce_bwd_perm(
    const float   * d_lat_out,      // [T, D_lat]
    const float   * oexp_perm,      // [E, D_lat] in sorted pos order (ignored if oexp_bf16_perm != nullptr)
    const int32_t * sorted_te,      // [E]
    const float   * weights,        // [T, n_used]
    float         * doexp_perm,     // [E, D_lat] out in sorted pos order
    float         * d_weights,      // [T, n_used] out
    int T, int n_used, int D_lat,
    cudaStream_t stream,
    const void    * oexp_bf16_perm = nullptr);
