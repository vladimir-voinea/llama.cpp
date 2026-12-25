#pragma once

#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Volta sm_70 Native Q4_K Backward dX Kernel (Zero Weight Duplication)
//
// Forward:  Y[T, M] = X[T, K] @ W[M, K]^T
// Backward: dX[T, K] = dY[T, M] @ W[M, K]   (row-major [T, K], contiguous K)
//
// Operates directly on the existing in-place repacked `tile_q4k_r32` buffer
// used by `mmq-volta-q4k.cu` (exact 144 B/block, 0 extra VRAM).
// ---------------------------------------------------------------------------

struct __align__(128) volta_tile_q4k_r32 {
    uint4 hdr[32];
    uint4 q[4][2][32];
};

// Required scratch floats for split-M reduction (0 when split_m == 1)
size_t volta_q4k_bwd_dx_workspace_floats(int T, int M, int K, int * out_split_m = nullptr);

// dX[T, K] = dY[T, M] @ W[M, K]  (dY in FP16, dX in FP32; optional accumulate dX += ...)
void volta_q4k_bwd_dx_f16(
    const volta_tile_q4k_r32 * W_repacked,
    const half * dY,
    float * dX,
    float * workspace,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream);

// dX[T, K] = dY[T, M] @ W[M, K]  (dY in FP32, dX in FP32; optional accumulate dX += ...)
void volta_q4k_bwd_dx_f32(
    const volta_tile_q4k_r32 * W_repacked,
    const float * dY,
    float * dX,
    float * workspace,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Ampere / Hopper / Blackwell (cc >= 800, e.g. sm_120 G4) Raw block_q4_K
// High-Throughput Tensor-Core Forward & Backward (Zero Weight Repack!)
//
// Operates directly on standard GGML block_q4_K weights (leaving native sm_120
// MMQ forward untouched) via chunked on-the-fly Q4_K -> FP16 dequant into a
// single reused scratch buffer + cuBLAS FP16->FP32 Tensor-Core GEMM.
// ---------------------------------------------------------------------------
void sm80_q4k_fwd_f16(
    cublasHandle_t handle,
    const void * W_q4k_raw,
    const half * X_f16,
    float * Y_f32,
    half * W_f16_buf,
    size_t W_f16_buf_elems,
    int M, int T, int K,
    cudaStream_t stream);

void sm80_q4k_bwd_dx_f16(
    cublasHandle_t handle,
    const void * W_q4k_raw,
    const half * dY_f16,
    float * dX_f32,
    half * W_f16_buf,
    size_t W_f16_buf_elems,
    int T, int M, int K,
    bool add_to_out,
    cudaStream_t stream);
