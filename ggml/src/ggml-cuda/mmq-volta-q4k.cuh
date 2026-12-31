#pragma once

#include "common.cuh"
#include "common-context.cuh"

#include <cstddef>
#include <cstdint>

bool ggml_cuda_should_use_volta_q4k(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    int cc);

void ggml_cuda_mul_mat_volta_q4k(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);

bool ggml_cuda_should_use_volta_q4k_swiglu(
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    int cc);

bool ggml_cuda_should_use_volta_q4k_multi_mm(
    const ggml_tensor * const * src0s,
    const ggml_tensor * src1,
    int n_mats,
    int cc);

bool ggml_cuda_mul_mat_volta_q4k_multi_mm(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * const * src0s,
    const ggml_tensor * src1,
    ggml_tensor * const * dsts,
    int n_mats);

bool ggml_cuda_mul_mat_volta_q4k_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    ggml_tensor * dst);

void ggml_cuda_volta_q4k_invalidate_range(const void * ptr, size_t nbytes);

void ggml_cuda_volta_q4k_reset_b16_cache(int device);

void ggml_cuda_volta_q4k_invalidate_b16_ptr(int device, const void * dst_data);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
const half * ggml_cuda_volta_q4k_lookup_small_b16(int device, const void * src1_tensor, const void * src1_data, int N, int K);
const half * ggml_cuda_volta_q4k_lookup_b16(int device, cudaStream_t stream, const void * src1_tensor, const void * src1_data, int N, int K);
#endif

bool ggml_cuda_volta_bf16_is_f16(const void * ptr);

bool ggml_cuda_volta_bf16_ensure_f16(const ggml_tensor * src0, int cc, cudaStream_t stream);

bool ggml_cuda_volta_q4k_can_repack(const ggml_tensor * src0, int cc);

bool ggml_cuda_volta_q4k_is_repacked(const void * ptr, int * out_M, int * out_nb_row);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_volta_q4k_dequant_repacked_f16(
    const void * vx,
    half * y,
    int64_t k,
    cudaStream_t stream);

bool ggml_cuda_volta_q4k_dequant_repacked_f32(
    const void * vx,
    float * y,
    int64_t k,
    cudaStream_t stream);

void ggml_cuda_volta_q4k_fwd_exact_k_f16(
    const void * W_repacked,
    const half * X_f16,
    float * Y_f32,
    int M, int N, int K,
    cudaStream_t stream);

bool ggml_cuda_volta_q4k_ensure_repacked(
    ggml_backend_t backend,
    const ggml_tensor * src0);
#endif
