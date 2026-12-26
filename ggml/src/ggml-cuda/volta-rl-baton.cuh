#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_backend;
typedef struct ggml_backend * ggml_backend_t;

// ---------------------------------------------------------------------------
// M3: Native C++/CUDA 52-Layer Baton-Chunked RL Backward Engine (Volta sm_70)
//
// Plain-C ABI callable from libllama / llama-server via
// ggml_backend_reg_get_proc_address(reg, "ggml_cuda_rl_baton_step") and
// ggml_backend_reg_get_proc_address(reg, "ggml_cuda_rl_baton_fd_check").
// ---------------------------------------------------------------------------

enum volta_baton_proj_id {
    VB_PROJ_Q = 0,
    VB_PROJ_K = 1,
    VB_PROJ_V = 2,
    VB_PROJ_GATE = 3,
    VB_PROJ_O = 4,
    VB_PROJ_FFN_GATE = 5,
    VB_PROJ_FFN_UP = 6,
    VB_PROJ_FFN_DOWN = 7,
    VB_PROJ_COUNT = 8,
};

struct volta_baton_layer_desc {
    // 8 base Q4_K weights (in-place repacked tile_q4k_r32 device pointers)
    const void * w_q4k[VB_PROJ_COUNT];
    int          w_M[VB_PROJ_COUNT];
    int          w_K[VB_PROJ_COUNT];

    // 6 F32 RMSNorm weights
    const float * attn_norm;       // [D]
    const float * attn_post_norm;  // [D]
    const float * attn_q_norm;     // [Hd]
    const float * attn_k_norm;     // [Hd]
    const float * ffn_norm;        // [D]
    const float * ffn_post_norm;   // [D]

    // 8 optional FP16 LoRA adapters (fixed GPU pointers owned by llama_adapter_lora)
    void *  lora_a[VB_PROJ_COUNT]; // [r, K] half (nullable if projection has no LoRA)
    void *  lora_b[VB_PROJ_COUNT]; // [M, r] half (nullable)
    int     lora_r[VB_PROJ_COUNT];
    float   lora_scale[VB_PROJ_COUNT]; // alpha / r * adapter_scale

    // Optional per-layer steering vector [D] FP32 (nullable)
    const float * cvec;

    int is_swa;     // 1 -> sliding window n_swa; 0 -> global causal
    int apply_rope; // 1 -> RoPE-NORM (39 SWA layers); 0 -> NoPE (13 Global layers)
};

struct volta_baton_model_desc {
    int   n_layer;
    int   D;               // 6656
    int   I;               // 19968
    int   H;               // 32
    int   H_kv;            // 2
    int   Hd;              // 128
    int   V;               // 202048
    int   n_swa;           // 2048
    float rms_eps;         // 1e-5
    float post_norm_eps;   // 1e-8
    float rope_theta;      // 500000.0
    float logit_scale;     // 0.1961161345243454
    float softcap;         // 20.0

    const void  * tok_embd_q4k;   // raw block_q4_K [V, D] (NOT repacked!)
    const float * output_norm;    // [D] FP32
    const void  * output_w_q4k;   // repacked tile_q4k_r32 [V, D]

    uint64_t lora_version;
    const volta_baton_layer_desc * layers; // array of length n_layer
    int global_kv_q4_1;                    // 1 -> Meta-native Split Q4_1 Global + F16 SWA KV (STE backward!)

    // Optional: forward-pass Q4_1 KV cache device pointers (from llama.cpp KV cache).
    // When non-null and global_kv_q4_1 != 0, forward_layer copies the forward-quantized
    // Q4_1 K/V blocks directly into the Baton KV cache instead of recomputing + re-quantizing
    // (eliminates forward-vs-backward GEMM tiling nibble flips).
    // Arrays of length n_layer; entries for SWA layers are ignored (SWA stays F16).
    // Layout matches llama.cpp KV cache: [n_kv_total, H_kv, Hd/32] volta_block_q4_1 blocks,
    // row-major over tokens. blk index for token t, head h, block b = ((t * H_kv + h) * (Hd/32) + b).
    const void * const * fwd_k_cache_q4_1; // [n_layer] device pointers (nullable)
    const void * const * fwd_v_cache_q4_1; // [n_layer] device pointers (nullable)
    int fwd_kv_max_tokens;                 // total tokens capacity of the forward KV cache
};

struct volta_baton_mm_span {
    int32_t       pos;        // start token index in episode ids[0..N-1]
    int32_t       n_tok;      // number of vision tokens
    const float * embd_f32;   // host pointer [n_tok, D] FP32 (mutually exclusive with embd_f16)
    const void  * embd_f16;   // host pointer [n_tok, D] FP16
};

struct volta_baton_episode_desc {
    const int32_t * ids;           // [seq_len] (N = seq_len - 1 inputs/targets)
    int32_t         seq_len;       // >= 2
    const uint8_t * train_mask;    // [seq_len - 1], 1 = active assistant token
    const float   * lp_pol;        // [n_asst] or [seq_len - 1] rollout policy logprobs
    const float   * lp_smp;        // [n_asst] or [seq_len - 1] rollout sampler logprobs
    const float   * adv;           // [n_asst] or [seq_len - 1] per-token advantage
    int32_t         n_asst_packed; // if >0, lp_pol/lp_smp/adv are packed length n_asst; else length seq_len-1

    // Optional pre-captured exact rollout/llama_decode logprobs for 0.000000 bit-exact TIS alignment
    // (nullptr in standard mode so Baton computes its own logprobs directly!)
    const float   * ref_exact_lp;

    const volta_baton_mm_span * mm_spans;
    int32_t                     n_mm_spans;
};

struct volta_baton_step_cfg {
    int32_t ntok_total;     // denominator for loss normalization
    int32_t leg_len;        // default 512
    float   tis;            // <= 0 disables clamp; default 2.0
    int32_t use_is;         // 1 = importance sampling ratio exp(lp - lp_smp)
    float   lr;
    float   beta1;
    float   beta2;
    float   eps;
    float   weight_decay;
    float   max_grad_norm;
    int32_t do_step;        // 1 = run AdamW & sync FP16 LoRA in-place; 0 = grad accumulate only
    int32_t zero_grad_before; // 1 = zero FP32 grad accumulators before episodes
    int32_t reset_opt;      // 1 = reset AdamW moments & step counter
};

struct volta_baton_step_result {
    int32_t  ok;
    uint64_t opt_step;
    double   loss;
    double   grad_norm;
    double   loss_scale;
    int32_t  found_inf;
    double   mismatch_kl_k1;
    double   kl_k3;
    double   mismatch_max_abs;
    double   tis_clip_frac;
    int64_t  ntok;
    int32_t  legs_grad;
    int32_t  legs_nograd;
    int32_t  prefix_cache_hits;
    double   elapsed_ms;
    double   bwd_tok_s;
    char     err[256];
};

struct volta_baton_fd_result {
    int32_t ok;
    int32_t n_checked;
    double  max_rel_err;
    double  layer_rel_err[3];   // layers 0, mid, last
    double  layer_ana_grad[3];
    double  layer_fd_grad[3];
    int32_t layer_idx[3];
    char    err[256];
};

bool ggml_cuda_rl_baton_step(
    ggml_backend_t                   backend,
    const volta_baton_model_desc   * model,
    const volta_baton_episode_desc * episodes,
    int32_t                          n_episodes,
    const volta_baton_step_cfg     * cfg,
    volta_baton_step_result        * out);

bool ggml_cuda_rl_baton_fd_check(
    ggml_backend_t                   backend,
    const volta_baton_model_desc   * model,
    const volta_baton_episode_desc * ep,
    int32_t                          leg_len,
    float                            fd_eps,
    volta_baton_fd_result          * out);

bool ggml_cuda_volta_rl_baton_copy_grad(
    ggml_backend_t backend,
    const void   * f16_ptr,
    float        * dst_host_f32,
    int64_t        numel,
    double       * out_loss_scale);
