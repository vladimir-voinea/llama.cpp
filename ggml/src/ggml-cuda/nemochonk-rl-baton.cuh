#pragma once

#include "volta-rl-baton.cuh"

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// Phase 3: Native C++/CUDA 40-Layer Baton-Chunked RL Backward Engine for
// Mistral 5 Nano (NemoChonk-Nano-95B-MXFP4) on GB10 sm_121a.
//
// Reuses volta_baton_episode_desc, volta_baton_step_cfg, volta_baton_step_result,
// and volta_baton_fd_result so /rl/baton_step and /rl/baton_fd_check work
// seamlessly with zero server/client ABI changes.
// ---------------------------------------------------------------------------

enum nemochonk_baton_dense_proj_id {
    NB_PROJ_Q = 0,
    NB_PROJ_K = 1,
    NB_PROJ_V = 2,
    NB_PROJ_GATE = 3,       // GDP attn_gate (null on MQA layers)
    NB_PROJ_O = 4,
    NB_PROJ_SSM_ALPHA = 5,  // GDP ssm_alpha (null on MQA)
    NB_PROJ_SSM_BETA = 6,   // GDP ssm_beta  (null on MQA)
    NB_PROJ_FFN_UP = 7,     // Dense FFN up (null on MoE / no-FFN)
    NB_PROJ_FFN_DOWN = 8,   // Dense FFN down (null on MoE / no-FFN)
    NB_PROJ_SHEXP_UP = 9,   // MoE shared expert up (null on Dense / no-FFN)
    NB_PROJ_SHEXP_DOWN = 10,// MoE shared expert down
    NB_PROJ_LAT_DOWN = 11,  // MoE ffn_latent_down [3072 -> 768]
    NB_PROJ_LAT_UP = 12,    // MoE ffn_latent_up   [768 -> 3072]
    NB_PROJ_COUNT = 13,
};

struct nemochonk_baton_layer_desc {
    int is_recr; // 1 = GDP r=3 Householder; 0 = DSA Sparse-MQA
    int ffn_kind; // 0 = NONE, 1 = DENSE ReLU^2, 2 = MoE (512 MXFP4 experts + shared)

    // Dense BF16 base weights + optional FP16 LoRAs
    const void * w_bf16[NB_PROJ_COUNT];
    int          w_M[NB_PROJ_COUNT];
    int          w_K[NB_PROJ_COUNT];
    void *       lora_a[NB_PROJ_COUNT];     // [r, K] half
    void *       lora_b[NB_PROJ_COUNT];     // [M, r] half
    int          lora_r[NB_PROJ_COUNT];
    float        lora_scale[NB_PROJ_COUNT];

    // mHC 3-stream F32 weights
    const float * hc_attn_read;  // [3]
    const float * hc_attn_write; // [3]
    const float * hc_attn_mix;   // [3, 3] (s_out * 3 + s_in)
    const float * attn_norm;     // [D]

    const float * hc_ffn_read;   // [3] (nullable if no-FFN)
    const float * hc_ffn_write;  // [3]
    const float * hc_ffn_mix;    // [3, 3]
    const float * ffn_norm;      // [D]

    const float * hc_moe_read;      // [3] (nullable unless MoE)
    const float * ffn_pre_exp_norm; // [D]

    // GDP-specific F32 tensors (non-null iff is_recr == 1)
    const float * ssm_conv1d; // [4, 16896] (k_conv * C or C * k_conv: ne[0]=4, ne[1]=16896)
    const float * ssm_a;      // [24]
    const float * ssm_dt_b;   // [24]
    const float * ssm_norm;   // [1536]

    // DSA Indexer tensors (non-null iff is_recr == 0)
    const float * idx_q_norm;   // [D]
    const float * idx_q_norm_b; // [D]
    const float * idx_k_norm;   // [128]
    const float * idx_k_norm_b; // [128]
    const void  * idx_wq_b;     // BF16 [512, D]
    const void  * idx_wk;       // BF16 [128, D]
    const void  * idx_proj;     // BF16 [4, D]

    // MoE-specific tensors (non-null iff ffn_kind == 2)
    const float * ffn_gate_inp;     // F32 [512, D]
    const float * ffn_exp_probs_b;  // F32 [512]
    const float * ffn_routed_norm;  // F32 [768]
    const void  * ffn_up_exps;      // MXFP4 [768, 4096, 512]
    size_t        ffn_up_exps_nb1;
    size_t        ffn_up_exps_nb2;
    const void  * ffn_down_exps;    // MXFP4 [4096, 768, 512]
    size_t        ffn_down_exps_nb1;
    size_t        ffn_down_exps_nb2;

    // Optional 3D FP16 LoRAs on MXFP4 routed experts
    void *        exp_up_lora_a;    // [768, r_exp, 512] half
    void *        exp_up_lora_b;    // [r_exp, 4096, 512] half
    int           exp_up_lora_r;
    float         exp_up_lora_scale;
    void *        exp_down_lora_a;  // [4096, r_exp, 512] half
    void *        exp_down_lora_b;  // [r_exp, 768, 512] half
    int           exp_down_lora_r;
    float         exp_down_lora_scale;

    // Optional per-layer steering vector [D] F32
    const float * cvec;
};

struct nemochonk_baton_mtp_rider_desc {
    int   enable;
    int   mtp_only;
    int   do_step;
    int   zero_grad_before;
    int   reset_opt;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float max_grad_norm;

    const float * enorm;            // F32 [D]
    const float * hnorm;            // F32 [D]
    const float * shared_head_norm; // F32 [D]
    uint64_t      dft_lora_version;
    // blk.40 layer descriptor (eh_proj [6144 -> 3072] stored in NB_PROJ_GATE!)
    nemochonk_baton_layer_desc layer40;

    // Output stats populated by ggml_cuda_nemochonk_rl_baton_step
    int32_t  out_ran;
    uint64_t out_opt_step;
    double   out_loss;
    double   out_grad_norm;
    int32_t  out_found_inf;
    int64_t  out_ntok;
    double   out_elapsed_ms;
};

struct nemochonk_baton_model_desc {
    int   n_layer;          // 40
    int   D;                // 3072
    int   V;                // 262144
    int   n_stream;         // 3
    int   H_mqa;            // 16
    int   Hd_mqa;           // 256
    int   idx_n_head;       // 4
    int   idx_head_dim;     // 128
    int   idx_top_k;        // 2048
    int   ssm_h;            // 24
    int   ssm_d;            // 128
    int   ssm_v;            // 64
    int   ssm_r;            // 3
    int   ssm_k_conv;       // 4
    float ssm_decay_min;    // e.g. 0.0 (inactive) or negative clamp
    int   n_expert;         // 512
    int   n_expert_used;    // 10
    int   moe_latent;       // 768
    int   moe_ff;           // 4096
    int   dense_ff;         // 12288
    float expert_w_scale;   // 3.16
    int   expert_w_norm;    // 1
    int   router_bias_on_logits; // 0 ("score") or 1 ("logit")
    float rms_eps;          // 1e-5
    float ln_eps;           // 1e-6
    float relu_clamp;       // 16.0

    const void  * tok_embd_bf16; // BF16 [V, D]
    const float * hc_head_read;  // F32 [3]
    const float * output_norm;   // F32 [D]
    const void  * output_w_bf16; // BF16 [V, D]

    uint64_t lora_version;
    const nemochonk_baton_layer_desc * layers;
    nemochonk_baton_mtp_rider_desc   * mtp; // nullable: detached blk.40 MTP drafter LoRA rider
    int mqa_kv_f8_e4m3;                     // 1 when ctx_tgt runs -ctk f8_e4m3 -ctv f8_e4m3 (exact STE forward/backward parity)
};

bool ggml_cuda_nemochonk_rl_baton_step(
    ggml_backend_t                     backend,
    const nemochonk_baton_model_desc * model,
    const volta_baton_episode_desc   * episodes,
    int32_t                            n_episodes,
    const volta_baton_step_cfg       * cfg,
    volta_baton_step_result          * out);

bool ggml_cuda_nemochonk_rl_baton_fd_check(
    ggml_backend_t                     backend,
    const nemochonk_baton_model_desc * model,
    const volta_baton_episode_desc   * ep,
    int32_t                            leg_len,
    float                              fd_eps,
    volta_baton_fd_result            * out);

// Copy unscaled FP32 accumulated gradient (grad / loss_scale) for the LoRA tensor at f16_ptr to host dst.
// Returns false if f16_ptr is not found or numel mismatches.
bool ggml_cuda_nemochonk_rl_baton_copy_grad(
    ggml_backend_t backend,
    const void   * f16_ptr,
    float        * dst_host_f32,
    int64_t        numel,
    double       * out_loss_scale);
