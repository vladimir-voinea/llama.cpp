#pragma once

#include "common-context.cuh"

// Optional dynamic NCCL tensor-parallel collective ops (dlopen("libnccl.so.2")).
// Controlled by env vars:
//   LLAMA_TP_SIZE        (default 1; >1 enables TP)
//   LLAMA_TP_RANK        (0..TP_SIZE-1)
//   LLAMA_TP_MASTER_ADDR (e.g. <roce-ip>)
//   LLAMA_TP_MASTER_PORT (e.g. 29581)

int  ggml_cuda_tp_size();
int  ggml_cuda_tp_rank();
bool ggml_cuda_tp_ensure_init(int device_id);

bool ggml_cuda_internal_tp_allreduce_supported(const ggml_tensor * op);
void ggml_cuda_op_tp_allreduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_tp_allgather_supported(const ggml_tensor * op);
void ggml_cuda_op_tp_allgather(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Low-latency TCP_NODELAY control-plane broadcast (rank 0 -> ranks 1..world-1).
// Returns true on success. Safe to call on CPU thread before launching graph.
bool ggml_cuda_internal_tp_embd_supported(const ggml_tensor * op);
void ggml_cuda_op_tp_embd(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tp_ctrl_bcast(void * buf, size_t nbytes);
