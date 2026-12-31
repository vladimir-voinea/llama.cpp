#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "nemochonk-rl-ops.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // Fast block-level -INF mask pre-check (skips 50%-87.5% of blocks in causal & --kv-unified multi-session)
    if constexpr (TOKENS_PER_BLOCK >= 4) {
        bool local_unmasked = false;
        const int total_m = TOKENS_PER_BLOCK * K_VECS_PER_BLOCK;
        for (int idx = tid; idx < total_m; idx += THREADS_PER_BLOCK) {
            const int r = idx / K_VECS_PER_BLOCK;
            const int c = idx % K_VECS_PER_BLOCK;
            const int ib = start_batch + r;
            const int ik = start_kv + c;
            if (ib < n_batch && ik < n_kv) {
                const half * m_base = (const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3);
                if (__half2float(__ldg(&m_base[ik])) > -65000.0f) {
                    local_unmasked = true;
                }
            }
        }
        if (!__syncthreads_or(local_unmasked)) {
            for (int idx = tid; idx < total_m; idx += THREADS_PER_BLOCK) {
                const int r = idx / K_VECS_PER_BLOCK;
                const int c = idx % K_VECS_PER_BLOCK;
                const int ib = start_batch + r;
                const int ik = start_kv + c;
                if (ib < n_batch && ik < n_kv) {
                    const half * m_base = (const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3);
                    float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
                    dst_base[ik] = __half2float(__ldg(&m_base[ik]));
                }
            }
            return;
        }
    }

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(k_row) + c4);
                lo = *reinterpret_cast<const half2 *>(&raw.x);
                hi = *reinterpret_cast<const half2 *>(&raw.y);
            } else if constexpr (TYPE_K == GGML_TYPE_F8_E4M3) {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t *>(k_row) + c4);
                const ggml_fp8_e4m3_t * fp8 = reinterpret_cast<const ggml_fp8_e4m3_t *>(&raw);
                lo = __halves2half2(ggml_cuda_cast<half>(fp8[0]), ggml_cuda_cast<half>(fp8[1]));
                hi = __halves2half2(ggml_cuda_cast<half>(fp8[2]), ggml_cuda_cast<half>(fp8[3]));
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = __ldg(reinterpret_cast<const float4 *>(k_row) + c4);
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

// High-throughput Tensor-Core (mma.m16n8k16 FP16->FP32) Lightning Indexer for N_HEAD=4, N_EMBD=128, n_batch>=16:
// Tiles BT=32 tokens x BKV=64 keys with 4 warps (each warp owns 16 tokens x 32 keys), staging K ONCE across
// all 32 tokens and all 4 heads + block-level -INF mask early skip (50-87.5% skip on causal & unified KV).
template <ggml_type TYPE_K, int N_HEAD = 4>
__launch_bounds__(128, 3)
static __global__ void lightning_indexer_kernel_mma_tok(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W, const half * __restrict__ M, float * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        const int32_t * __restrict__ kv_rows = nullptr, size_t nbr1 = 0, int64_t n_kv_cache = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int BT  = 32;
    constexpr int BKV = 64;
    constexpr int D   = 128;
    constexpr int DP  = 136; // +8 half padding for bank-conflict-free ldmatrix

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = (warp << 5) | lane;
    const int start_kv    = blockIdx.x * BKV;
    const int start_batch = blockIdx.y * BT;
    const int i_stream    = blockIdx.z;

    // 1. Block-level -INF mask skip (128 threads x 16 halfs = full 32x64 tile in 1 pass!)
    {
        const int r   = tid >> 2;        // 0..31 token
        const int c16 = (tid & 3) << 4;  // 0, 16, 32, 48 key
        const int ib  = start_batch + r;
        bool local_unmasked = false;
        half m_reg[16];
        if (ib < n_batch) {
            const half * m_row = (const half *) ((const char *) M + ib * nbm1 + (i_stream % nem3) * nbm3);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int ik = start_kv + c16 + j;
                if (ik < n_kv) {
                    const half mv = __ldg(&m_row[ik]);
                    m_reg[j] = mv;
                    if (__half2float(mv) > -65000.0f) {
                        local_unmasked = true;
                    }
                }
            }
        }
        if (!__syncthreads_or(local_unmasked)) {
            if (ib < n_batch) {
                float * dst_row = (float *) ((char *) dst + ib * nb1 + i_stream * nb3);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int ik = start_kv + c16 + j;
                    if (ik < n_kv) {
                        dst_row[ik] = __half2float(m_reg[j]);
                    }
                }
            }
            return;
        }
    }

    __shared__ half  sK[BKV][DP];
    __shared__ half  sQ[BT][DP];
    __shared__ float sW[N_HEAD][BT];

    // 2. Stage W[N_HEAD][32]
    for (int i = tid; i < N_HEAD * BT; i += 128) {
        const int h = i >> 5;
        const int r = i & 31;
        const int ib = start_batch + r;
        sW[h][r] = (ib < n_batch) ? __ldg((const float *) ((const char *) W + ib * nbw1 + i_stream * nbw3) + h) : 0.0f;
    }

    // 3. Stage K[64][128] ONCE across all 32 tokens and all 4 heads!
    //    64 * (128/4) = 2048 vec4s / 128 threads = 16 iterations/thread
    for (int i = tid; i < BKV * (D / 4); i += 128) {
        const int r  = i >> 5;
        const int c4 = i & 31;
        const int ik = start_kv + r;
        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        int64_t k_idx = ik;
        int64_t k_str = i_stream;
        if (kv_rows != nullptr && ik < n_kv) {
            k_idx = __ldg((const int32_t *) ((const char *) kv_rows + i_stream * nbr1) + ik);
            k_str = 0;
        }
        if (ik < n_kv && k_idx >= 0 && (kv_rows == nullptr || k_idx < n_kv_cache)) {
            const char * k_row = K + (size_t) k_idx * nbk2 + k_str * nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(k_row) + c4);
                lo = *reinterpret_cast<const half2 *>(&raw.x);
                hi = *reinterpret_cast<const half2 *>(&raw.y);
            } else if constexpr (TYPE_K == GGML_TYPE_F8_E4M3) {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t *>(k_row) + c4);
                const ggml_fp8_e4m3_t * fp8 = reinterpret_cast<const ggml_fp8_e4m3_t *>(&raw);
                lo = __halves2half2(ggml_cuda_cast<half>(fp8[0]), ggml_cuda_cast<half>(fp8[1]));
                hi = __halves2half2(ggml_cuda_cast<half>(fp8[2]), ggml_cuda_cast<half>(fp8[3]));
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = __ldg(reinterpret_cast<const float4 *>(k_row) + c4);
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = __floats2half2_rn(v.x, v.y);
                hi = __floats2half2_rn(v.z, v.w);
            }
        }
        *reinterpret_cast<half2 *>(&sK[r][(c4 << 2) + 0]) = lo;
        *reinterpret_cast<half2 *>(&sK[r][(c4 << 2) + 2]) = hi;
    }

    const int w_t = (warp >> 1) * 16; // 0 or 16
    const int w_k = (warp & 1)  * 32; // 0 or 32
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;
    const int g  = lane >> 2;
    const int t2 = (lane & 3) << 1;

    float score[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
    }

    // 4. Loop over all 4 heads: load Q_h[32][128], run 4x8=32 mma.m16n8k16 per warp, ReLU*W in registers!
#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
        if (h > 0) __syncthreads();
        for (int i = tid; i < BT * (D / 4); i += 128) {
            const int r  = i >> 5;
            const int c4 = i & 31;
            const int ib = start_batch + r;
            half2 lo = make_half2(0.0f, 0.0f);
            half2 hi = lo;
            if (ib < n_batch) {
                const float4 qv = __ldg(reinterpret_cast<const float4 *>((const char *) Q + h * nbq1 + ib * nbq2 + i_stream * nbq3) + c4);
                lo = __floats2half2_rn(qv.x, qv.y);
                hi = __floats2half2_rn(qv.z, qv.w);
            }
            *reinterpret_cast<half2 *>(&sQ[r][(c4 << 2) + 0]) = lo;
            *reinterpret_cast<half2 *>(&sQ[r][(c4 << 2) + 2]) = hi;
        }
        __syncthreads();

        float qk[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            qk[nt][0] = qk[nt][1] = qk[nt][2] = qk[nt][3] = 0.0f;
        }

        if (start_batch + w_t < n_batch) {
#pragma unroll
            for (int k16 = 0; k16 < D; k16 += 16) {
                uint32_t a0, a1, a2, a3;
                const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[w_t + a_row][k16 + a_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[w_k + nt * 8 + b_row][k16 + b_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(qk[nt][0]), "+f"(qk[nt][1]), "+f"(qk[nt][2]), "+f"(qk[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }

            const float w0 = sW[h][w_t + g];
            const float w1 = sW[h][w_t + g + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                score[nt][0] = fmaf(fmaxf(qk[nt][0], 0.0f), w0, score[nt][0]);
                score[nt][1] = fmaf(fmaxf(qk[nt][1], 0.0f), w0, score[nt][1]);
                score[nt][2] = fmaf(fmaxf(qk[nt][2], 0.0f), w1, score[nt][2]);
                score[nt][3] = fmaf(fmaxf(qk[nt][3], 0.0f), w1, score[nt][3]);
            }
        }
    }

    // 5. Add mask and write coalesced float pairs to dst
    const int ib0 = start_batch + w_t + g;
    const int ib1 = ib0 + 8;
    const half  * m0 = (ib0 < n_batch) ? (const half  *) ((const char *) M   + ib0 * nbm1 + (i_stream % nem3) * nbm3) : nullptr;
    const half  * m1 = (ib1 < n_batch) ? (const half  *) ((const char *) M   + ib1 * nbm1 + (i_stream % nem3) * nbm3) : nullptr;
    float       * d0 = (ib0 < n_batch) ? (float       *) ((char       *) dst + ib0 * nb1  + i_stream * nb3)           : nullptr;
    float       * d1 = (ib1 < n_batch) ? (float       *) ((char       *) dst + ib1 * nb1  + i_stream * nb3)           : nullptr;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int ik0 = start_kv + w_k + nt * 8 + t2;
        if (d0) {
            if (ik0     < n_kv) d0[ik0]     = score[nt][0] + __half2float(__ldg(&m0[ik0]));
            if (ik0 + 1 < n_kv) d0[ik0 + 1] = score[nt][1] + __half2float(__ldg(&m0[ik0 + 1]));
        }
        if (d1) {
            if (ik0     < n_kv) d1[ik0]     = score[nt][2] + __half2float(__ldg(&m1[ik0]));
            if (ik0 + 1 < n_kv) d1[ik0 + 1] = score[nt][3] + __half2float(__ldg(&m1[ik0 + 1]));
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, kv_rows, nbr1, n_kv_cache);
    NO_DEVICE_CODE;
#endif
}

// Ultra-fast Tensor-Core (mma.m16n8k16 FP16->FP32) Lightning Indexer for small decode batches (1 <= n_batch <= 8,
// N_HEAD=4, N_EMBD=128, F8_E4M3 | F16): packs 4 tokens x 4 heads = 16 query rows into ONE m16n8k16 tile,
// computes all 4 heads x 4 tokens x 64 keys in 16 MMAs/warp, and reduces all 4 heads directly in registers
// via 2 warp shuffles (^4, ^8) with ZERO SMEM epilogue and ONLY ONE __syncthreads()!
template <ggml_type TYPE_K>
__launch_bounds__(128, 4)
static __global__ void lightning_indexer_kernel_mma_small(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W, const half * __restrict__ M, float * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        const int32_t * __restrict__ kv_rows = nullptr, size_t nbr1 = 0, int64_t n_kv_cache = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int BT  = 4;
    constexpr int BKV = 64;
    constexpr int D   = 128;
    constexpr int DP  = 136;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = (warp << 5) | lane;
    const int start_kv    = blockIdx.x * BKV;
    const int start_batch = blockIdx.y * BT;
    const int i_stream    = blockIdx.z;
    const int m_stream    = i_stream % (int) nem3;

    // 1. Block-level -INF mask skip with vectorized float4 -INF stores on skipped blocks
    {
        bool local_unmasked = false;
        half m0_v = __float2half(-INFINITY), m1_v = __float2half(-INFINITY);
        const int idx0 = tid;
        const int idx1 = tid + 128;
        const int r0 = idx0 >> 6, c0 = idx0 & 63;
        const int r1 = idx1 >> 6, c1 = idx1 & 63;
        const int ib0 = start_batch + r0, ik0 = start_kv + c0;
        const int ib1 = start_batch + r1, ik1 = start_kv + c1;
        if (ib0 < n_batch && ik0 < n_kv) {
            const half * mr = (const half *) ((const char *) M + ib0 * nbm1 + m_stream * nbm3);
            m0_v = __ldg(&mr[ik0]);
            if (__half2float(m0_v) > -65000.0f) local_unmasked = true;
        }
        if (ib1 < n_batch && ik1 < n_kv) {
            const half * mr = (const half *) ((const char *) M + ib1 * nbm1 + m_stream * nbm3);
            m1_v = __ldg(&mr[ik1]);
            if (__half2float(m1_v) > -65000.0f) local_unmasked = true;
        }
        if (!__syncthreads_or(local_unmasked)) {
            if (start_kv + BKV <= n_kv && ((nb1 & 15u) == 0) && ((nb3 & 15u) == 0)) {
                // 4 rows x 16 float4s = 64 float4 stores across 128 threads -> 1 store for tid < 64!
                if (tid < 64) {
                    const int rb = tid >> 4;
                    const int c4 = (tid & 15) << 2;
                    const int ib = start_batch + rb;
                    if (ib < n_batch) {
                        float * dr = (float *) ((char *) dst + ib * nb1 + i_stream * nb3);
                        *reinterpret_cast<float4 *>(&dr[start_kv + c4]) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    }
                }
            } else {
                if (ib0 < n_batch && ik0 < n_kv) {
                    float * dr = (float *) ((char *) dst + ib0 * nb1 + i_stream * nb3);
                    dr[ik0] = __half2float(m0_v);
                }
                if (ib1 < n_batch && ik1 < n_kv) {
                    float * dr = (float *) ((char *) dst + ib1 * nb1 + i_stream * nb3);
                    dr[ik1] = __half2float(m1_v);
                }
            }
            return;
        }
    }

    __shared__ half  sK[BKV][DP];
    __shared__ half  sQ[16][DP];
    __shared__ float sW[16];

    // 2. Stage W[4 tokens * 4 heads], Q[16][128], and K[64][128] before ONE __syncthreads()!
    if (tid < 16) {
        const int b = tid >> 2;
        const int h = tid & 3;
        const int ib = start_batch + b;
        sW[tid] = (ib < n_batch) ? __ldg((const float *) ((const char *) W + ib * nbw1 + i_stream * nbw3) + h) : 0.0f;
    }

    for (int i = tid; i < 16 * (D / 4); i += 128) {
        const int row = i >> 5;
        const int c4  = i & 31;
        const int b   = row >> 2;
        const int h   = row & 3;
        const int ib  = start_batch + b;
        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (ib < n_batch) {
            const float4 qv = __ldg(reinterpret_cast<const float4 *>((const char *) Q + h * nbq1 + ib * nbq2 + i_stream * nbq3) + c4);
            lo = __floats2half2_rn(qv.x, qv.y);
            hi = __floats2half2_rn(qv.z, qv.w);
        }
        *reinterpret_cast<half2 *>(&sQ[row][(c4 << 2) + 0]) = lo;
        *reinterpret_cast<half2 *>(&sQ[row][(c4 << 2) + 2]) = hi;
    }

    if constexpr (TYPE_K == GGML_TYPE_F8_E4M3) {
        // 16B vectorized uint4 loads (16 FP8 values/load -> 4 iterations/thread!) + hardware E4M3x2->FP16x2
        for (int i = tid; i < BKV * (D / 16); i += 128) {
            const int r   = i >> 3;
            const int c16 = (i & 7) << 4;
            const int ik  = start_kv + r;
            half2 h[8];
            int64_t k_idx = ik;
            int64_t k_str = i_stream;
            if (kv_rows != nullptr && ik < n_kv) {
                k_idx = __ldg((const int32_t *) ((const char *) kv_rows + i_stream * nbr1) + ik);
                k_str = 0;
            }
            if (ik < n_kv && k_idx >= 0 && (kv_rows == nullptr || k_idx < n_kv_cache)) {
                const char * k_row = K + (size_t) k_idx * nbk2 + k_str * nbk3;
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(k_row) + (i & 7));
                const uint32_t w[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                    h[2 * j + 0] = static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[j] & 0xFFFFu), __NV_E4M3));
                    h[2 * j + 1] = static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[j] >> 16),      __NV_E4M3));
#else
                    const ggml_fp8_e4m3_t * fp8 = reinterpret_cast<const ggml_fp8_e4m3_t *>(&w[j]);
                    h[2 * j + 0] = __halves2half2(ggml_cuda_cast<half>(fp8[0]), ggml_cuda_cast<half>(fp8[1]));
                    h[2 * j + 1] = __halves2half2(ggml_cuda_cast<half>(fp8[2]), ggml_cuda_cast<half>(fp8[3]));
#endif
                }
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = z;
            }
            *reinterpret_cast<uint4 *>(&sK[r][c16 + 0]) = *reinterpret_cast<const uint4 *>(&h[0]);
            *reinterpret_cast<uint4 *>(&sK[r][c16 + 8]) = *reinterpret_cast<const uint4 *>(&h[4]);
        }
    } else {
        // 16B vectorized uint4 loads (8 FP16 values/load -> 8 iterations/thread!)
        for (int i = tid; i < BKV * (D / 8); i += 128) {
            const int r  = i >> 4;
            const int c8 = (i & 15) << 3;
            const int ik = start_kv + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            int64_t k_idx = ik;
            int64_t k_str = i_stream;
            if (kv_rows != nullptr && ik < n_kv) {
                k_idx = __ldg((const int32_t *) ((const char *) kv_rows + i_stream * nbr1) + ik);
                k_str = 0;
            }
            if (ik < n_kv && k_idx >= 0 && (kv_rows == nullptr || k_idx < n_kv_cache)) {
                const char * k_row = K + (size_t) k_idx * nbk2 + k_str * nbk3;
                v = __ldg(reinterpret_cast<const uint4 *>(k_row) + (i & 15));
            }
            *reinterpret_cast<uint4 *>(&sK[r][c8]) = v;
        }
    }
    __syncthreads();

    // 3. Each of 4 warps computes 16 query rows (4 tokens x 4 heads) x 16 keys (2 N-tiles) via 16 MMAs!
    const int w_k   = warp * 16;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;

    float qk[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
#pragma unroll
    for (int k16 = 0; k16 < D; k16 += 16) {
        uint32_t a0, a1, a2, a3;
        const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[a_row][k16 + a_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t b0, b1;
            const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[w_k + nt * 8 + b_row][k16 + b_col]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(b_addr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(qk[nt][0]), "+f"(qk[nt][1]), "+f"(qk[nt][2]), "+f"(qk[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    // 4. ReLU * W + in-register 4-head reduction across g = (lane>>2) via ^4 and ^8 shuffles!
    const int g  = lane >> 2;        // 0..7 -> row0 = g (b=0..1, h=g&3), row1 = g+8 (b=2..3, h=g&3)
    const int t2 = (lane & 3) << 1;  // 0, 2, 4, 6
    const float w0 = sW[g];
    const float w1 = sW[g + 8];

    float s00 = fmaxf(qk[0][0], 0.0f) * w0;
    float s01 = fmaxf(qk[0][1], 0.0f) * w0;
    float s02 = fmaxf(qk[0][2], 0.0f) * w1;
    float s03 = fmaxf(qk[0][3], 0.0f) * w1;
    float s10 = fmaxf(qk[1][0], 0.0f) * w0;
    float s11 = fmaxf(qk[1][1], 0.0f) * w0;
    float s12 = fmaxf(qk[1][2], 0.0f) * w1;
    float s13 = fmaxf(qk[1][3], 0.0f) * w1;

    s00 += __shfl_xor_sync(0xFFFFFFFFu, s00, 4); s00 += __shfl_xor_sync(0xFFFFFFFFu, s00, 8);
    s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 4); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 8);
    s02 += __shfl_xor_sync(0xFFFFFFFFu, s02, 4); s02 += __shfl_xor_sync(0xFFFFFFFFu, s02, 8);
    s03 += __shfl_xor_sync(0xFFFFFFFFu, s03, 4); s03 += __shfl_xor_sync(0xFFFFFFFFu, s03, 8);
    s10 += __shfl_xor_sync(0xFFFFFFFFu, s10, 4); s10 += __shfl_xor_sync(0xFFFFFFFFu, s10, 8);
    s11 += __shfl_xor_sync(0xFFFFFFFFu, s11, 4); s11 += __shfl_xor_sync(0xFFFFFFFFu, s11, 8);
    s12 += __shfl_xor_sync(0xFFFFFFFFu, s12, 4); s12 += __shfl_xor_sync(0xFFFFFFFFu, s12, 8);
    s13 += __shfl_xor_sync(0xFFFFFFFFu, s13, 4); s13 += __shfl_xor_sync(0xFFFFFFFFu, s13, 8);

    // 5. Lanes with (g & 3) == 0 hold the exact 4-head sums for tokens (b0 = g>>2) and (b1 = 2 + (g>>2))!
    if ((g & 3) == 0) {
        const int ib0 = start_batch + (g >> 2);
        const int ib1 = ib0 + 2;
        const int ik0 = start_kv + w_k + t2;
        const int ik1 = ik0 + 8;
        if (ib0 < n_batch) {
            const half * m0 = (const half *) ((const char *) M   + ib0 * nbm1 + m_stream * nbm3);
            float      * d0 = (float      *) ((char       *) dst + ib0 * nb1  + i_stream * nb3);
            if (ik0     < n_kv) d0[ik0]     = s00 + __half2float(__ldg(&m0[ik0]));
            if (ik0 + 1 < n_kv) d0[ik0 + 1] = s01 + __half2float(__ldg(&m0[ik0 + 1]));
            if (ik1     < n_kv) d0[ik1]     = s10 + __half2float(__ldg(&m0[ik1]));
            if (ik1 + 1 < n_kv) d0[ik1 + 1] = s11 + __half2float(__ldg(&m0[ik1 + 1]));
        }
        if (ib1 < n_batch) {
            const half * m1 = (const half *) ((const char *) M   + ib1 * nbm1 + m_stream * nbm3);
            float      * d1 = (float      *) ((char       *) dst + ib1 * nb1  + i_stream * nb3);
            if (ik0     < n_kv) d1[ik0]     = s02 + __half2float(__ldg(&m1[ik0]));
            if (ik0 + 1 < n_kv) d1[ik0 + 1] = s03 + __half2float(__ldg(&m1[ik0 + 1]));
            if (ik1     < n_kv) d1[ik1]     = s12 + __half2float(__ldg(&m1[ik1]));
            if (ik1 + 1 < n_kv) d1[ik1 + 1] = s13 + __half2float(__ldg(&m1[ik1 + 1]));
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, kv_rows, nbr1, n_kv_cache);
    NO_DEVICE_CODE;
#endif
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

#define LIGHTNING_INDEXER_TILE_CASE(tokens_per_block, n_embd, n_head, K, type_K)                             \
    if (K->type == (type_K)) {                                                                               \
        lightning_indexer_kernel_tile<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, tokens_per_block, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                                              \
            q_d, k_d, w_d, m_d, dst_d,                                                                       \
            n_stream, n_batch, n_kv,                                                                         \
            nb1, nb2, nb3,                                                                                   \
            nbq1, nbq2, nbq3,                                                                                \
            nbk1, nbk2, nbk3,                                                                                \
            nbw1, nbw2, nbw3,                                                                                \
            nbm1, nbm2, nbm3,                                                                                \
            nem3                                                                                             \
        );                                                                                                   \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * w       = dst->src[2]; // weights
    const ggml_tensor * m       = dst->src[3]; // mask
    const ggml_tensor * kv_rows = dst->src[4]; // optional per-slice KV cell lists [n_kv_rows, n_stream]

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);
    if (kv_rows != nullptr) {
        GGML_ASSERT(kv_rows->type == GGML_TYPE_I32);
        GGML_ASSERT(kv_rows->nb[0] == sizeof(int32_t));
        GGML_ASSERT(k->ne[3] == 1);
        GGML_ASSERT(kv_rows->ne[0] == m->ne[0] && kv_rows->ne[1] == q->ne[3]);
    }

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = kv_rows ? (int) kv_rows->ne[0] : (int) k->ne[2];
    const int64_t n_kv_cache    = k->ne[2];
    const int32_t * kv_rows_d   = kv_rows ? (const int32_t *) kv_rows->data : nullptr;
    const size_t nbr1           = kv_rows ? kv_rows->nb[1] : 0;

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (ggml_cuda_rl_exact_k_mode() != 1 && ampere_mma_available(cc) && n_embd == 128 && n_head == 8 &&
               (k->type == GGML_TYPE_F8_E4M3 || k->type == GGML_TYPE_F16)) {
        const dim3 block(32, 4);
        const dim3 grid((unsigned int)((n_kv + 63) / 64), (unsigned int)((n_batch + 31) / 32), (unsigned int) n_stream);
        if (k->type == GGML_TYPE_F8_E4M3) {
            lightning_indexer_kernel_mma_tok<GGML_TYPE_F8_E4M3, 8><<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                kv_rows_d, nbr1, n_kv_cache);
        } else {
            lightning_indexer_kernel_mma_tok<GGML_TYPE_F16, 8><<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                kv_rows_d, nbr1, n_kv_cache);
        }
    } else if (ggml_cuda_rl_exact_k_mode() != 1 && ampere_mma_available(cc) && n_embd == 128 && n_head == 4 && n_batch >= 9 &&
               (k->type == GGML_TYPE_F8_E4M3 || k->type == GGML_TYPE_F16)) {
        // Tensor-Core FP16->FP32 token-tiled indexer (32 tokens x 64 keys x 4 heads, 9x faster on long prefill & B>=4 mtp!)
        const dim3 block(32, 4);
        const dim3 grid((unsigned int)((n_kv + 63) / 64), (unsigned int)((n_batch + 31) / 32), (unsigned int) n_stream);
        if (k->type == GGML_TYPE_F8_E4M3) {
            lightning_indexer_kernel_mma_tok<GGML_TYPE_F8_E4M3><<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                kv_rows_d, nbr1, n_kv_cache);
        } else {
            lightning_indexer_kernel_mma_tok<GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                kv_rows_d, nbr1, n_kv_cache);
        }
    } else if (ggml_cuda_rl_exact_k_mode() != 1 && ampere_mma_available(cc) && n_embd == 128 && n_head == 4 && n_batch >= 1 && n_batch <= 8 &&
               (k->type == GGML_TYPE_F8_E4M3 || k->type == GGML_TYPE_F16)) {
        // Tensor-Core FP16->FP32 packed 4-token x 4-head = 16-row indexer (16 MMAs/warp, 0 SMEM epilogue, HBM roofline at 250K!)
        const dim3 block(32, 4);
        const dim3 grid((unsigned int)((n_kv + 63) / 64), (unsigned int)((n_batch + 3) / 4), (unsigned int) n_stream);
        if (k->type == GGML_TYPE_F8_E4M3) {
            lightning_indexer_kernel_mma_small<GGML_TYPE_F8_E4M3><<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                kv_rows_d, nbr1, n_kv_cache);
        } else {
            lightning_indexer_kernel_mma_small<GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                kv_rows_d, nbr1, n_kv_cache);
        }
    } else if (ggml_cuda_rl_exact_k_mode() != 1 && n_embd == 128 && n_head == 4 && n_batch >= 2 && n_batch <= 4) {
        // Specialized 4-token tile (4 warps, 0-shuffle, 2 keys/thread, direct uint32 FP8->half2): cuts dead warps at B=1 mtp=2!
        constexpr int WARPS_PER_BLOCK = 4;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + 3) / 4;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_TILE_CASE(4, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (ggml_cuda_rl_exact_k_mode() != 1 && n_embd == 128 && n_head == 4 && n_batch >= 5) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_TILE_CASE(LIGHTNING_INDEXER_TILE_TOKENS, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (ggml_cuda_rl_exact_k_mode() != 1 && n_embd == 128 && n_head == 4 && n_batch == 1) {
        // 1-token tile (MTP draft / B=1 mtp=0): 2 warps = 64 threads, 1 key/thread, 0 shuffles, 1 barrier!
        constexpr int WARPS_PER_BLOCK = 2;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, 1, n_stream);

        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_TILE_CASE(1, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 8 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_internal_lightning_indexer_rows_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * q       = op->src[0];
    const ggml_tensor * k       = op->src[1];
    const ggml_tensor * w       = op->src[2];
    const ggml_tensor * m       = op->src[3];
    const ggml_tensor * kv_rows = op->src[4];
    if (!q || !k || !w || !m || !kv_rows) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!ampere_mma_available(cc) || ggml_cuda_rl_exact_k_mode() == 1) {
        return false;
    }
    if (q->ne[0] != 128 || (q->ne[1] != 4 && q->ne[1] != 8) || q->ne[2] < 1 || k->ne[3] != 1) {
        return false;
    }
    if (k->type != GGML_TYPE_F8_E4M3 && k->type != GGML_TYPE_F16) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16 || kv_rows->type != GGML_TYPE_I32) {
        return false;
    }
    if (kv_rows->nb[0] != sizeof(int32_t) || kv_rows->ne[0] != m->ne[0] || kv_rows->ne[1] != q->ne[3]) {
        return false;
    }
    return ggml_cuda_lightning_indexer_supported(device, op);
}
