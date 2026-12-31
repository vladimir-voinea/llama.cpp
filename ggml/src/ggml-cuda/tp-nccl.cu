#include "tp-nccl.cuh"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

// Minimal ABI-compatible subset of NCCL 2.x (matches $HOME/nccl-src/build/include/nccl.h).
constexpr int TP_NCCL_UNIQUE_ID_BYTES = 128;
struct tp_nccl_unique_id {
    char internal[TP_NCCL_UNIQUE_ID_BYTES];
};
struct ncclComm;
using tp_nccl_comm_t = ncclComm *;

enum tp_nccl_result_t { tp_nccl_success = 0 };
enum tp_nccl_dtype_t {
    tp_nccl_float16  = 6,
    tp_nccl_float32  = 7,
    tp_nccl_bfloat16 = 9,
};
enum tp_nccl_redop_t { tp_nccl_sum = 0 };

using fn_get_unique_id_t = tp_nccl_result_t (*)(tp_nccl_unique_id *);
using fn_comm_init_rank_t = tp_nccl_result_t (*)(tp_nccl_comm_t *, int, tp_nccl_unique_id, int);
using fn_allreduce_t = tp_nccl_result_t (*)(const void *, void *, size_t, tp_nccl_dtype_t, tp_nccl_redop_t, tp_nccl_comm_t, cudaStream_t);
using fn_allgather_t = tp_nccl_result_t (*)(const void *, void *, size_t, tp_nccl_dtype_t, tp_nccl_comm_t, cudaStream_t);
using fn_get_error_str_t = const char * (*)(tp_nccl_result_t);

struct tp_state {
    std::mutex mu;
    bool initialized = false;
    int tp_size = 1;
    int tp_rank = 0;

    void * dl = nullptr;
    fn_get_unique_id_t get_unique_id = nullptr;
    fn_comm_init_rank_t comm_init_rank = nullptr;
    fn_allreduce_t allreduce = nullptr;
    fn_allgather_t allgather = nullptr;
    fn_get_error_str_t get_error_str = nullptr;
    tp_nccl_comm_t comm = nullptr;

    // Persistent TCP_NODELAY control sockets (rank 0 holds peer fds, workers hold fd to rank 0).
    std::vector<int> peer_fds;
    int master_fd = -1;
};

tp_state & state() {
    static tp_state s;
    return s;
}

int env_int(const char * key, int def) {
    const char * v = std::getenv(key);
    return (v && v[0]) ? std::atoi(v) : def;
}

const char * env_str(const char * key, const char * def) {
    const char * v = std::getenv(key);
    return (v && v[0]) ? v : def;
}

bool send_all(int fd, const void * buf, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += r;
        n -= (size_t) r;
    }
    return true;
}

bool recv_all(int fd, void * buf, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(buf);
#ifdef TCP_QUICKACK
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += r;
        n -= (size_t) r;
    }
#ifdef TCP_QUICKACK
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return true;
}

void set_nodelay(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
}

bool load_nccl_symbols(tp_state & s) {
    const char * candidates[] = {
        std::getenv("LLAMA_NCCL_PATH"),
        "$HOME/nccl-2.30.7/libnccl.so.2.30.7",
        "libnccl.so.2",
        "libnccl.so",
    };
    for (const char * path : candidates) {
        if (!path || !path[0]) continue;
        s.dl = ::dlopen(path, RTLD_NOW | RTLD_GLOBAL);
        if (s.dl) {
            fprintf(stderr, "llama-tp: loaded NCCL from %s\n", path);
            break;
        }
    }
    if (!s.dl) {
        fprintf(stderr, "llama-tp: dlopen libnccl failed: %s\n", ::dlerror());
        return false;
    }
    s.get_unique_id  = (fn_get_unique_id_t)  ::dlsym(s.dl, "ncclGetUniqueId");
    s.comm_init_rank = (fn_comm_init_rank_t) ::dlsym(s.dl, "ncclCommInitRank");
    s.allreduce      = (fn_allreduce_t)      ::dlsym(s.dl, "ncclAllReduce");
    s.allgather      = (fn_allgather_t)      ::dlsym(s.dl, "ncclAllGather");
    s.get_error_str  = (fn_get_error_str_t)  ::dlsym(s.dl, "ncclGetErrorString");
    return s.get_unique_id && s.comm_init_rank && s.allreduce && s.allgather && s.get_error_str;
}

bool tcp_rendezvous(tp_state & s, tp_nccl_unique_id & uid) {
    const char * addr_str = env_str("LLAMA_TP_MASTER_ADDR", "<roce-ip>");
    const int port = env_int("LLAMA_TP_MASTER_PORT", 29581);

    if (s.tp_rank == 0) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) return false;
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t) port);
        if (::inet_pton(AF_INET, addr_str, &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
        if (::bind(lfd, (sockaddr *) &addr, sizeof(addr)) != 0 || ::listen(lfd, s.tp_size) != 0) {
            fprintf(stderr, "llama-tp: bind/listen %s:%d failed: %s\n", addr_str, port, std::strerror(errno));
            ::close(lfd);
            return false;
        }
        fprintf(stderr, "llama-tp: rank 0 listening on %s:%d for %d peers\n", addr_str, port, s.tp_size - 1);
        for (int i = 0; i < s.tp_size - 1; ++i) {
            int pfd = ::accept(lfd, nullptr, nullptr);
            if (pfd < 0) {
                ::close(lfd);
                return false;
            }
            set_nodelay(pfd);
            if (!send_all(pfd, uid.internal, sizeof(uid.internal))) {
                ::close(pfd);
                ::close(lfd);
                return false;
            }
            uint8_t ack = 0;
            if (!recv_all(pfd, &ack, 1) || ack != 1) {
                ::close(pfd);
                ::close(lfd);
                return false;
            }
            s.peer_fds.push_back(pfd);
        }
        ::close(lfd);
        return true;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) port);
    if (::inet_pton(AF_INET, addr_str, &addr.sin_addr) != 1) {
        fprintf(stderr, "llama-tp: invalid LLAMA_TP_MASTER_ADDR=%s\n", addr_str);
        return false;
    }
    for (int attempt = 0; attempt < 300; ++attempt) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0 && ::connect(fd, (sockaddr *) &addr, sizeof(addr)) == 0) {
            set_nodelay(fd);
            if (!recv_all(fd, uid.internal, sizeof(uid.internal))) {
                ::close(fd);
                return false;
            }
            uint8_t ack = 1;
            if (!send_all(fd, &ack, 1)) {
                ::close(fd);
                return false;
            }
            s.master_fd = fd;
            return true;
        }
        if (fd >= 0) ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    fprintf(stderr, "llama-tp: rank %d timed out connecting to %s:%d\n", s.tp_rank, addr_str, port);
    return false;
}

bool to_nccl_dtype(ggml_type t, tp_nccl_dtype_t & out) {
    switch (t) {
        case GGML_TYPE_F32:  out = tp_nccl_float32;  return true;
        case GGML_TYPE_BF16: out = tp_nccl_bfloat16; return true;
        case GGML_TYPE_F16:  out = tp_nccl_float16;  return true;
        default: return false;
    }
}

} // namespace

int ggml_cuda_tp_size() {
    static const int sz = env_int("LLAMA_TP_SIZE", 1);
    return sz;
}

int ggml_cuda_tp_rank() {
    static const int rk = env_int("LLAMA_TP_RANK", 0);
    return rk;
}

bool ggml_cuda_tp_ensure_init(int device_id) {
    tp_state & s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.initialized) {
        return s.comm != nullptr || s.tp_size <= 1;
    }
    s.tp_size = ggml_cuda_tp_size();
    s.tp_rank = ggml_cuda_tp_rank();
    s.initialized = true;
    if (s.tp_size <= 1) {
        return true;
    }
    if (!load_nccl_symbols(s)) {
        return false;
    }
    CUDA_CHECK(cudaSetDevice(device_id));
    tp_nccl_unique_id uid{};
    if (s.tp_rank == 0) {
        tp_nccl_result_t r = s.get_unique_id(&uid);
        if (r != tp_nccl_success) {
            fprintf(stderr, "llama-tp: ncclGetUniqueId failed: %s\n", s.get_error_str(r));
            return false;
        }
    }
    if (!tcp_rendezvous(s, uid)) {
        return false;
    }
    tp_nccl_result_t r = s.comm_init_rank(&s.comm, s.tp_size, uid, s.tp_rank);
    if (r != tp_nccl_success) {
        fprintf(stderr, "llama-tp: ncclCommInitRank failed: %s\n", s.get_error_str(r));
        return false;
    }
    fprintf(stderr, "llama-tp: rank %d/%d initialized on CUDA device %d\n", s.tp_rank, s.tp_size, device_id);
    return true;
}

bool ggml_cuda_internal_tp_allreduce_supported(const ggml_tensor * op) {
    tp_nccl_dtype_t dt;
    return op->src[0] != nullptr && op->type == op->src[0]->type && to_nccl_dtype(op->type, dt);
}

__global__ void k_tp_f32_to_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

__global__ void k_tp_bf16_to_f32(const __nv_bfloat16 * __restrict__ src, float * __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __bfloat162float(src[i]);
    }
}

void ggml_cuda_op_tp_allreduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_tp_size() <= 1) {
        if (dst->src[0]->data != dst->data) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, dst->src[0]->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        return;
    }
    GGML_ASSERT(ggml_cuda_tp_ensure_init(ctx.device));
    tp_nccl_dtype_t dt;
    GGML_ASSERT(to_nccl_dtype(dst->type, dt));
    const void * sendbuf = dst->src[0]->data;
    void * recvbuf = dst->data;
    const size_t count = (size_t) ggml_nelements(dst);
    // BF16 wire reduction: cuts RoCE bytes 2x (M=4: 90.1 KB -> 45.0 KB, matching vLLM RowParallelLinear BF16 AR!).
    static const bool ar_bf16 = (env_int("LLAMA_TP_AR_BF16", 1) != 0);
    if (ar_bf16 && dst->type == GGML_TYPE_F32 && count > 0) {
        static __nv_bfloat16 * s_ar_tmp = nullptr;
        static size_t s_ar_cap = 0;
        const size_t need = count * sizeof(__nv_bfloat16);
        if (s_ar_cap < need) {
            const size_t alloc_bytes = need > (32u << 20) ? need : (32u << 20);
            CUDA_CHECK(cudaMalloc(&s_ar_tmp, alloc_bytes));
            s_ar_cap = alloc_bytes;
        }
        const unsigned int blk = 256u;
        const unsigned int grd = (unsigned int) ((count + blk - 1) / blk);
        k_tp_f32_to_bf16<<<grd, blk, 0, ctx.stream()>>>((const float *) sendbuf, s_ar_tmp, count);
        tp_nccl_result_t r = state().allreduce(s_ar_tmp, s_ar_tmp, count, tp_nccl_bfloat16, tp_nccl_sum, state().comm, ctx.stream());
        static bool tp_diag_ar = false; if (!tp_diag_ar) { tp_diag_ar = true; fprintf(stderr, "CUDA TP AR BF16 HIT rank=%d count=%zu\n", ggml_cuda_tp_rank(), count); }
        GGML_ASSERT(r == tp_nccl_success);
        k_tp_bf16_to_f32<<<grd, blk, 0, ctx.stream()>>>(s_ar_tmp, (float *) recvbuf, count);
        return;
    }
    tp_nccl_result_t r = state().allreduce(sendbuf, recvbuf, count, dt, tp_nccl_sum, state().comm, ctx.stream());
    GGML_ASSERT(r == tp_nccl_success);
}

bool ggml_cuda_internal_tp_allgather_supported(const ggml_tensor * op) {
    tp_nccl_dtype_t dt;
    return op->src[0] != nullptr && op->type == op->src[0]->type && to_nccl_dtype(op->type, dt);
}

__global__ void k_tp_ag_unpack_f32(
        const float * __restrict__ tmp,
        float       * __restrict__ out,
        int64_t n_local,
        int64_t n_rows,
        int tp_size) {
    // tmp layout from ncclAllGather: [tp_size, n_rows, n_local]
    // out layout expected by ggml:     [n_rows, tp_size, n_local]
    const int64_t r = blockIdx.x;
    const int64_t row = blockIdx.y;
    const int64_t src_off = (r * n_rows + row) * n_local;
    const int64_t dst_off = (row * (int64_t) tp_size + r) * n_local;
    const float * sp = tmp + src_off;
    float * dp = out + dst_off;
    const int64_t n4 = n_local >> 2;
    const float4 * sp4 = (const float4 *) sp;
    float4 * dp4 = (float4 *) dp;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dp4[i] = sp4[i];
    }
    for (int64_t i = (n4 << 2) + threadIdx.x; i < n_local; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

struct tp_pair {
    float val;
    int32_t idx;
};

__global__ void k_tp_local_topk16_f32(
        const float * __restrict__ src,
        tp_pair     * __restrict__ out,
        int64_t n_local,
        int64_t tok_offset) {
    // One block (256 threads) per row; extracts exact top-16 (val, global_idx) into out[row * 16].
    constexpr int K = 16;
    const int64_t row = blockIdx.x;
    const float * rsrc = src + row * n_local;

    // Each thread tracks a single best candidate per round? Better: top-4 in regs? No, simple & exact:
    // Use shared mem for 256-thread argmax repeated 16 times? Even faster: each thread keeps local top-16 in regs or
    // 16 rounds of block argmax over 65536? 16 scans would read 4 MB; instead, sort/merge local best per thread!
    // One scan! Keep thread's top-2? Actually 16 passes over L1/L2 is 4 MB / 4 TB/s = 1 us? No, 1 block only!
    // Better: launch 1 block per row using warp-local top-16? Wait: 256 threads = 8 warps, each warp keeps top-16 in regs?
    // Cleanest & zero-bug single-scan: each thread keeps top-16 is too many regs, so do 2-phase:
    // Phase A: each thread finds its own best (max_v, max_i) across its 256 elements (1 pass, coalesced).
    // Wait: a single thread could hold 2 of the top-16. So track top-16 by writing top-K per warp?
    // Simplest exact 1-block single-scan: keep top-16 in __shared__ with a min-heap / sorted array? No, contention.
    // Instead: maintain s_vals[256] of each thread's MAX, reduce 16 times? Wait: if thread t holds 2 of top-16, we can
    // mask out picked idx and let ONLY thread t rescan? No, even simpler: pick global max, ONLY that thread updates its max!
    // Wait: 16 iterations of (256-thread reduction) in shared mem is tiny (~1 us), and ONLY the 1 winning thread rescans 256 floats!
    // Actually we can skip the rescan with a 16-entry sorted buffer per thread? No, 16-element insertion on 256 vals is ~50 cycles if thresholded!
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_win_tid;
    __shared__ float s_win_val;
    __shared__ int32_t s_win_idx;

    // Maintain a sorted top-16? Use a tiny per-thread exclusion bit or just mask by global picked indices!
    // At step k, only 16 previously picked indices exist -> storing s_picked[16] in shared mem makes rescan skip picked ones!
    __shared__ int32_t s_picked[K];
    if (threadIdx.x == 0) {
        s_win_tid = -1;
    }

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int64_t i = threadIdx.x; i < n_local; i += blockDim.x) {
        const float v = rsrc[i];
        if (v > best_v) { best_v = v; best_i = (int32_t) i; }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        // Block-wide argmax over 256 threads
        float tv = s_val[threadIdx.x];
        int32_t ti = s_idx[threadIdx.x];
        int32_t tt = threadIdx.x;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, tv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ti, off);
            int32_t ot = __shfl_down_sync(0xFFFFFFFFu, tt, off);
            if (ov > tv) { tv = ov; ti = oi; tt = ot; }
        }
        __shared__ float w_val[8];
        __shared__ int32_t w_idx[8];
        __shared__ int32_t w_tid[8];
        if ((threadIdx.x & 31) == 0) {
            w_val[threadIdx.x >> 5] = tv;
            w_idx[threadIdx.x >> 5] = ti;
            w_tid[threadIdx.x >> 5] = tt;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gv = w_val[0]; int32_t gi = w_idx[0]; int32_t gt = w_tid[0];
            for (int w = 1; w < 8; ++w) {
                if (w_val[w] > gv) { gv = w_val[w]; gi = w_idx[w]; gt = w_tid[w]; }
            }
            s_win_val = gv;
            s_win_idx = gi;
            s_win_tid = gt;
            s_picked[k] = gi;
            out[row * K + k] = tp_pair{ gv, (int32_t) (tok_offset + gi) };
        }
        __syncthreads();
        // Only the winning thread rescans its own 256 strided elements (in L1/L2 cache!).
        if (k + 1 < K && (int32_t) threadIdx.x == s_win_tid) {
            float nv = -INFINITY;
            int32_t ni = 0;
            for (int64_t i = threadIdx.x; i < n_local; i += blockDim.x) {
                bool skip = false;
                for (int p = 0; p <= k; ++p) {
                    if (s_picked[p] == (int32_t) i) { skip = true; break; }
                }
                if (skip) continue;
                const float v = rsrc[i];
                if (v > nv) { nv = v; ni = (int32_t) i; }
            }
            s_val[threadIdx.x] = nv;
            s_idx[threadIdx.x] = ni;
        }
        __syncthreads();
    }
}

__global__ void k_tp_fill_neginf_f32(float * __restrict__ out, int64_t n) {
    const int64_t n4 = n >> 2;
    float4 * out4 = (float4 *) out;
    const float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        out4[i] = v;
    }
    for (int64_t i = (n4 << 2) + (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        out[i] = -INFINITY;
    }
}

__global__ void k_tp_scatter_topk16_f32(
        const tp_pair * __restrict__ gathered,
        float         * __restrict__ out,
        int64_t n_rows,
        int64_t n_vocab,
        int tp_size) {
    // gathered layout: [tp_size, n_rows, 16]
    const int64_t r   = blockIdx.x;
    const int64_t row = blockIdx.y;
    const int k = threadIdx.x;
    if (k < 16) {
        const tp_pair p = gathered[(r * n_rows + row) * 16 + k];
        if (p.idx >= 0 && p.idx < n_vocab && p.val > -1e37f) {
            out[row * n_vocab + p.idx] = p.val;
        }
    }
}

void ggml_cuda_op_tp_allgather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_tp_size() <= 1) {
        if (dst->src[0]->data != dst->data) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, dst->src[0]->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        return;
    }
    GGML_ASSERT(ggml_cuda_tp_ensure_init(ctx.device));
    tp_nccl_dtype_t dt;
    GGML_ASSERT(to_nccl_dtype(dst->type, dt));
    const void * sendbuf = dst->src[0]->data;
    void * recvbuf = dst->data;
    const int64_t n_local = dst->src[0]->ne[0];
    const int64_t n_rows  = ggml_nelements(dst->src[0]) / n_local;
    const size_t sendcount = (size_t) ggml_nelements(dst->src[0]);
    // Exact draft-only top-16 AllGather: 128 B/row/rank instead of 256 KB/row/rank (2048x less RoCE wire traffic!).
    static const bool draft_topk16 = (env_int("LLAMA_TP_DRAFT_TOPK16", 1) != 0);
    if (draft_topk16 && dst->src[0] && dst->src[0]->op == GGML_OP_MUL_MAT && dst->src[0]->op_params[2] == 0x4D545034 && dst->type == GGML_TYPE_F32 && n_rows >= 1 && n_rows <= 64) {
        const int tp_size = ggml_cuda_tp_size();
        const int tp_rank = ggml_cuda_tp_rank();
        const int64_t n_vocab = n_local * (int64_t) tp_size;
        static tp_pair * s_tk_send = nullptr;
        static tp_pair * s_tk_recv = nullptr;
        static int64_t s_tk_rows = 0;
        if (s_tk_rows < n_rows) {
            const int64_t alloc_rows = 64;
            CUDA_CHECK(cudaMalloc(&s_tk_send, (size_t) alloc_rows * 16 * sizeof(tp_pair)));
            CUDA_CHECK(cudaMalloc(&s_tk_recv, (size_t) alloc_rows * 16 * (size_t) tp_size * sizeof(tp_pair)));
            s_tk_rows = alloc_rows;
        }
        k_tp_local_topk16_f32<<<(unsigned) n_rows, 256, 0, ctx.stream()>>>(
                (const float *) sendbuf, s_tk_send, n_local, (int64_t) tp_rank * n_local);
        tp_nccl_result_t r = state().allgather(s_tk_send, s_tk_recv, (size_t) n_rows * 16 * 2, tp_nccl_float32, state().comm, ctx.stream());
        GGML_ASSERT(r == tp_nccl_success);
        const int64_t n_total = n_rows * n_vocab;
        const unsigned int g_fill = (unsigned int) ((n_total / 4 + 255) / 256);
        k_tp_fill_neginf_f32<<<g_fill > 1024u ? 1024u : g_fill, 256, 0, ctx.stream()>>>((float *) recvbuf, n_total);
        dim3 g_scat((unsigned) tp_size, (unsigned) n_rows, 1);
        k_tp_scatter_topk16_f32<<<g_scat, 32, 0, ctx.stream()>>>(s_tk_recv, (float *) recvbuf, n_rows, n_vocab, tp_size);
        return;
    }
    if (n_rows <= 1) {
        tp_nccl_result_t r = state().allgather(sendbuf, recvbuf, sendcount, dt, state().comm, ctx.stream());
        GGML_ASSERT(r == tp_nccl_success);
        return;
    }
    // Single coalesced ncclAllGather into reusable device scratch, then unpack [tp, rows, n_local] -> [rows, tp, n_local].
    const size_t total_bytes = ggml_nbytes(dst);
    static void * s_ag_tmp = nullptr;
    static size_t s_ag_cap = 0;
    if (s_ag_cap < total_bytes) {
        // Never cudaFree a buffer that a captured CUDA Graph may still reference; allocate 64 MiB upfront.
        const size_t alloc_bytes = total_bytes > (64u << 20) ? total_bytes : (64u << 20);
        CUDA_CHECK(cudaMalloc(&s_ag_tmp, alloc_bytes));
        s_ag_cap = alloc_bytes;
    }
    tp_nccl_result_t r = state().allgather(sendbuf, s_ag_tmp, sendcount, dt, state().comm, ctx.stream());
    GGML_ASSERT(r == tp_nccl_success);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    dim3 grid((unsigned) ggml_cuda_tp_size(), (unsigned) n_rows, 1);
    k_tp_ag_unpack_f32<<<grid, 256, 0, ctx.stream()>>>(
            (const float *) s_ag_tmp, (float *) recvbuf, n_local, n_rows, ggml_cuda_tp_size());
}

__global__ void k_tp_vocab_embed_bf16(
        const __nv_bfloat16 * __restrict__ embd,
        const int32_t       * __restrict__ tokens,
        float               * __restrict__ out,
        int64_t n_embd,
        int64_t n_vocab_local,
        int64_t tok_offset,
        int64_t n_tokens) {
    const int64_t t = blockIdx.x;
    if (t >= n_tokens) return;
    const int64_t local_id = (int64_t) tokens[t] - tok_offset;
    float * row_out = out + t * n_embd;
    if (local_id < 0 || local_id >= n_vocab_local) {
        for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            row_out[i] = 0.0f;
        }
        return;
    }
    const __nv_bfloat16 * row_in = embd + local_id * n_embd;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        row_out[i] = __bfloat162float(row_in[i]);
    }
}

bool ggml_cuda_internal_tp_embd_supported(const ggml_tensor * op) {
    return op->type == GGML_TYPE_F32 &&
           op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_BF16 &&
           op->src[1] != nullptr && op->src[1]->type == GGML_TYPE_I32;
}

void ggml_cuda_op_tp_embd(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * embd   = dst->src[0];
    const ggml_tensor * tokens = dst->src[1];
    const int64_t n_embd        = embd->ne[0];
    const int64_t n_vocab_local = embd->ne[1];
    const int64_t n_tokens      = tokens->ne[0];
    const int tp_rank = ggml_cuda_tp_rank();
    const int64_t tok_offset = (int64_t) tp_rank * n_vocab_local;
    if (n_tokens > 0) {
        k_tp_vocab_embed_bf16<<<(unsigned) n_tokens, 256, 0, ctx.stream()>>>(
                (const __nv_bfloat16 *) embd->data,
                (const int32_t *) tokens->data,
                (float *) dst->data,
                n_embd, n_vocab_local, tok_offset, n_tokens);
    }
}

bool ggml_cuda_tp_ctrl_bcast(void * buf, size_t nbytes) {
    tp_state & s = state();
    if (s.tp_size <= 1) {
        return true;
    }
    if (s.tp_rank == 0) {
        for (int pfd : s.peer_fds) {
            if (!send_all(pfd, buf, nbytes)) return false;
        }
        return true;
    }
    return recv_all(s.master_fd, buf, nbytes);
}

extern "C" {
int  llama_tp_c_size() { return ggml_cuda_tp_size(); }
int  llama_tp_c_rank() { return ggml_cuda_tp_rank(); }
int  llama_tp_c_init(int device_id) { return ggml_cuda_tp_ensure_init(device_id) ? 1 : 0; }
int  llama_tp_c_bcast(void * buf, size_t nbytes) { return ggml_cuda_tp_ctrl_bcast(buf, nbytes) ? 1 : 0; }
}
