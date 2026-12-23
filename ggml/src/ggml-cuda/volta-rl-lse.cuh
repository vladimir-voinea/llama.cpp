#pragma once

#include "ggml-backend.h"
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
