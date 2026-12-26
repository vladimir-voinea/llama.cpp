#pragma once

#include "common-context.cuh"
#include "ggml.h"

// Hint stored in dst->op_params[2] on GGML_OP_MUL_MAT for MTP draft lm_head
// (allows draft-only Q4 quantization while keeping target trunk verification 100% bit-exact BF16).
static constexpr int32_t GGML_HINT_MTP_DRAFT_LM_HEAD = 0x4D545034; // "MTP4"

// Try to execute a BF16 MUL_MAT on SM120/SM121 (Blackwell / GB10) using:
//  1) Draft-only asymmetric INT4 (G=64) lm_head when dst->op_params[2] == GGML_HINT_MTP_DRAFT_LM_HEAD
//     and MTP_DRAFT_LM_HEAD_Q4 != 0 (exact target distribution preserved via MTP verification).
//  2) Lossless 12-bit BF16 weight packing (1.5 B/param, 100% bit-identical BF16 reconstruction
//     in registers) for ne11 in [1, SM121_BF16_PACK12_MAX_M] when SM121_BF16_PACK12 != 0.
// Returns true if executed, false to fall back to standard mmvf/mmf/cuBLAS.
bool ggml_cuda_sm121_bf16p12_try_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Evict any cached pack12 or draft-Q4 sidecar entries whose source pointer falls in [base, base + size).
void ggml_cuda_sm121_bf16p12_invalidate_range(const void * base, size_t size);
