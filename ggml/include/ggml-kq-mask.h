#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Per-stream KV cell metadata mirror descriptor for GPU-resident KQ_mask generation.
struct ggml_kq_mask_stream_cells {
    uint64_t                 cells_uid;     // monotonic UID (rotates on reset / resize / copy_seq_from)
    uint64_t                 mut_gen;       // monotonic cell mutation generation
    uint32_t                 n_cells;       // total KV cells in stream (pos.size())
    uint32_t                 used_max_p1;   // cells.used_max_p1()
    uint32_t                 max_seq_seen;  // 1 + highest seq_id ever inserted (<= 256)
    uint32_t                 n_dirty_words; // dirty 64-cell word count since last GPU sync
    const uint32_t         * dirty_words;   // [n_dirty_words] word indices (cell >> 6)
    const int32_t          * host_pos;      // [n_cells] llama_pos (-1 when empty)
    const uint64_t * const * seq_bits_ptrs; // [max_seq_seen] pointers to uint64_t[n_words] or NULL
    void (*ack_synced)(void * user_ctx, uint64_t synced_gen);
    void                   * ack_user_ctx;
};

struct ggml_kq_mask_query_meta {
    int32_t stream_cells_idx; // index into streams[] (0 for kv_unified)
    int32_t seq_id;           // ubatch->seq_id[r][0]
    int32_t p1;               // query pos (already resolved for block_uniform)
    int32_t seq_pos_min;      // min batch position for seq_id
    int32_t row_slice_idx;    // s = r / n_tps (for host_rows + s * n_kv when host_rows != NULL)
    int32_t pad0;
};

struct ggml_kq_mask_fill_params {
    const struct ggml_kq_mask_stream_cells * streams;
    int32_t                                  n_streams_cells;
    const struct ggml_kq_mask_query_meta   * queries;
    int32_t                                  n_tokens;            // total query rows (n_stream * n_tps)
    int64_t                                  n_kv;                // dst->ne[0]
    int64_t                                  n_stream_mask;       // dst->ne[3]
    const int32_t                          * host_rows;           // optional [n_kv * n_stream_mask], NULL when dense
    uint32_t                                 n_swa;
    int32_t                                  swa_type;            // 0=NONE, 1=STANDARD, 2=CHUNKED, 3=SYMMETRIC
    int32_t                                  causal;              // 0 or 1
    int32_t                                  non_causal_swa_full; // 1 iff (!causal && non_causal_type == SWA_FULL)
};

typedef bool (*ggml_cuda_fill_kq_mask_fn_t)(
    ggml_backend_t backend,
    struct ggml_tensor * dst,
    const struct ggml_kq_mask_fill_params * params);

#ifdef __cplusplus
}
#endif
