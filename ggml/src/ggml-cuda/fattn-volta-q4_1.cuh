#pragma once

#include "common.cuh"
#include "common-context.cuh"

bool ggml_cuda_fattn_mma_volta_q4_1_supported(int cc, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_mma_f16_volta_q4_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_fattn_mma_sm80_f16_try_active(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_volta_fattn_q4_1_reset_mask_cache(int device);

void ggml_cuda_volta_fattn_q4_1_free_mask_cache(int device);
