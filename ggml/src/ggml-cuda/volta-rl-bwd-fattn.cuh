#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Volta sm_70 Flash Attention Forward (with LSE) & Baton-Leg Backward Kernels
//
// Supports Muse Glimmer 1.5 exact geometry:
//   - Hd = 128, GQA (H=32, H_kv=2, ratio=16, general gqa_ratio >= 1)
//   - 39 SWA layers (window = 2048) + 13 Global layers (window = 0 -> full causal)
//   - Baton leg semantics:
//       Queries cover leg positions [s_pos, s_pos + T)
//       KV cache covers [0, L_kv) where L_kv >= s_pos + T
//       dQ attends over full valid causal/SWA prefix in [0, s_pos + T)
//         (both F16 KV and native on-the-fly Q4_1 KV supported!)
//       dK_leg, dV_leg accumulate strictly over the current leg [s_pos, s_pos + T)
//         matching `carry_next = next_carry.detach_copy()` in ink_rl/train/grpo.py!
// ---------------------------------------------------------------------------

// GGML Q4_1 block layout (32 elements = 20 bytes: half2 dm + uint8_t qs[16])
struct volta_block_q4_1 {
    half2   dm;      // d = low(dm), m = high(dm)
    uint8_t qs[16];  // low nibbles = 0..15, high nibbles = 16..31
};
static_assert(sizeof(volta_block_q4_1) == 20, "volta_block_q4_1 size mismatch");

// Quantize contiguous FP32 [n_blocks * 32] -> GGML block_q4_1 [n_blocks]
// Exact match to GGML cpy-utils.cuh::quantize_f32_q4_1_block & ink_rl kv4_global_triton.py!
void volta_quantize_f32_to_q4_1(
    const float * src,
    volta_block_q4_1 * dst,
    int64_t n_blocks,
    cudaStream_t stream);

// Dequantize contiguous block_q4_1 [n_blocks] -> FP16 [n_blocks * 32]
// Used in STE backward to materialize only the active Baton leg's (K_leg_hat, V_leg_hat) in scratch.
void volta_dequantize_q4_1_to_f16(
    const volta_block_q4_1 * src,
    half * dst,
    int64_t n_blocks,
    cudaStream_t stream);

// Forward with F16 KV saving exact per-row LSE[H, T] (FP32) and O[T, H, 128] (FP32)
void volta_fattn_f16_fwd_lse(
    const half * Q,           // [T, H, 128]
    const half * K_cache,     // [L_kv, H_kv, 128]
    const half * V_cache,     // [L_kv, H_kv, 128]
    float * O,                // [T, H, 128]
    float * LSE,              // [H, T]
    int T, int L_kv, int s_pos,
    int H, int H_kv, int window,
    float scale,
    cudaStream_t stream,
    bool fp16_vkq = false);

// Forward with Q4_1 KV saving exact per-row LSE[H, T] (FP32) and O[T, H, 128] (FP32)
void volta_fattn_q4_1_fwd_lse(
    const half * Q,                     // [T, H, 128]
    const volta_block_q4_1 * K_cache,   // [L_kv, H_kv, 4] (4 blocks of 32 = 128)
    const volta_block_q4_1 * V_cache,   // [L_kv, H_kv, 4]
    float * O,                          // [T, H, 128]
    float * LSE,                        // [H, T]
    int T, int L_kv, int s_pos,
    int H, int H_kv, int window,
    float scale,
    cudaStream_t stream,
    bool fp16_vkq = false);

// Backward prep: D[h, t] = sum_d dO[t, h, d] * O[t, h, d]
void volta_fattn_bwd_prep_d(
    const float * O,          // [T, H, 128]
    const float * dO,         // [T, H, 128]
    float * D,                // [H, T]
    int T, int H,
    cudaStream_t stream);

// Backward dQ over F16 KV cache (attending over full causal/SWA prefix [0, s_pos + T))
void volta_fattn_f16_bwd_dq(
    const half * Q,           // [T, H, 128]
    const half * K_cache,     // [L_kv, H_kv, 128]
    const half * V_cache,     // [L_kv, H_kv, 128]
    const float * dO,         // [T, H, 128]
    const float * LSE,        // [H, T]
    const float * D,          // [H, T]
    float * dQ,               // [T, H, 128]
    int T, int L_kv, int s_pos,
    int H, int H_kv, int window,
    float scale,
    cudaStream_t stream);

// Backward dQ over native Q4_1 KV cache (on-the-fly dequant, 0 F16 KV cache copy!)
void volta_fattn_q4_1_bwd_dq(
    const half * Q,                     // [T, H, 128]
    const volta_block_q4_1 * K_cache,   // [L_kv, H_kv, 4]
    const volta_block_q4_1 * V_cache,   // [L_kv, H_kv, 4]
    const float * dO,                   // [T, H, 128]
    const float * LSE,                  // [H, T]
    const float * D,                    // [H, T]
    float * dQ,                         // [T, H, 128]
    int T, int L_kv, int s_pos,
    int H, int H_kv, int window,
    float scale,
    cudaStream_t stream);

// Backward dK_leg, dV_leg strictly over the current Baton leg [s_pos, s_pos + T)
// (K_leg and V_leg are the current leg's F16 K/V [T, H_kv, 128], reduced across GQA heads)
void volta_fattn_bwd_dkv_leg(
    const half * Q,           // [T, H, 128]
    const half * K_leg,       // [T, H_kv, 128]
    const half * V_leg,       // [T, H_kv, 128]
    const float * dO,         // [T, H, 128]
    const float * LSE,        // [H, T]
    const float * D,          // [H, T]
    float * dK_leg,           // [T, H_kv, 128] (zeroed internally before accumulate)
    float * dV_leg,           // [T, H_kv, 128] (zeroed internally before accumulate)
    int T, int s_pos,
    int H, int H_kv, int window,
    float scale,
    cudaStream_t stream);
