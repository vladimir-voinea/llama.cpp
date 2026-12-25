#pragma once

#include "ggml-backend.h"
#include "ggml-kq-mask.h"
#include "ggml.h"

#include <cstdint>

// Compute exact full-vocab log-sum-exp for each row of t_logits ([n_vocab, n_rows] F32) on GPU,
// and optionally per-row target log-probabilities (logits[row, tgt_ids[row]] - lse[row]).
// Transfers only n_rows * 4 bytes D2H (zero full-vocab copy). Works on sm_70 and sm_50.
bool ggml_cuda_rl_full_vocab_lse(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    int n_rows,
    float * lse_host_out,
    const int32_t * tgt_ids_host,
    float * tgt_lp_host_out);

// Gather exact full-vocab policy log-probs lp_pol[q] = t_logits[rows[q], tok_ids[q]] - lse[rows[q]]
// for n_queries committed tokens in one tiny kernel launch + n_queries * 4 bytes D2H.
bool ggml_cuda_rl_gather_lp_pol(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    const float * lse_host,
    const int32_t * rows_host,
    const int32_t * tok_ids_host,
    int n_queries,
    float * lp_pol_host_out);

struct ggml_cuda_rl_sample_req {
    int32_t dev_row;
    int32_t top_k;
    int32_t min_keep;
    int32_t stage_order;
    float   temp;
    float   top_p;
    float   min_p;
    float   pad0;
    double  u_rand;
};

struct ggml_cuda_rl_sample_out {
    int32_t tok_id;
    int32_t overflow;
    float   lp_pol;
    float   prob_smp;
};

// Batch GPU greedy / (top_k, top_p, min_p, temp) exact sampler over full-vocab t_logits (or d_logits_snap).
bool ggml_cuda_rl_sample_rows(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    const float * lse_host,
    const ggml_cuda_rl_sample_req * reqs_host,
    int n_queries,
    ggml_cuda_rl_sample_out * outs_host);

// Returns true iff d_logits_snap currently holds a valid device snapshot of [0 .. n_rows) for t_logits.
bool ggml_cuda_rl_has_logits_snap(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    int n_rows);

// Copy a single row dev_row [0 .. snap_rows) from the dedicated d_logits_snap GPU snapshot to host dst_host
// (never reading raw t_logits->data, which child speculative or subsequent ubatch schedulers may overwrite).
bool ggml_cuda_rl_copy_snap_row(
    ggml_backend_t backend,
    const ggml_tensor * t_logits,
    int dev_row,
    float * dst_host,
    int n_vocab);

// Release transient LSE, d_logits_snap, & KQ_mask mirror GPU scratch before full-pool Baton backward.
void ggml_cuda_rl_release_lse_scratch(ggml_backend_t backend);

// Returns true when interrupt-driven OS blocking sync (LLAMA_CUDA_BLOCKING_SYNC=1) is enabled.
bool ggml_cuda_blocking_sync_enabled();

// Synchronize `backend`'s active stream using interrupt-driven `cudaEventBlockingSync` when enabled
// (eliminating 97% CPU spin-wait on 1-core GPU VMs without touching common-context.cuh ABI).
void ggml_cuda_backend_synchronize_stream(ggml_backend_t backend);

// Fill FlashAttention KQ_mask ([n_kv, n_tps, 1, n_stream] F16 or F32) directly on GPU in <0.05 ms,
// eliminating 2.00 GiB CUDA_Host pinned RAM + 100% of PCIe H2D mask copies + multi-core CPU mask work.
bool ggml_cuda_fill_kq_mask(
    ggml_backend_t backend,
    struct ggml_tensor * dst,
    const struct ggml_kq_mask_fill_params * params);
