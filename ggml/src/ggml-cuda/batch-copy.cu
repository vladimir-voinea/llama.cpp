#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

namespace {

// Persistent per-device double-buffered pinned mapped staging pool.
// Eliminates expensive per-checkpoint cudaHostRegister/cudaHostUnregister + cudaMallocHost stalls.
struct ggml_cuda_batch_copy_pool {
    static constexpr size_t STAGE_BYTES = 8 * 1024 * 1024; // 8 MiB x 2 = 16 MiB pinned host RAM
    static constexpr size_t MAX_DESC    = 16384;

    bool initialized = false;
    bool failed      = false;
    unsigned char * h_stage[2] = {nullptr, nullptr};
    unsigned char * d_stage[2] = {nullptr, nullptr};
    ggml_cuda_batch_copy_descriptor * h_desc[2] = {nullptr, nullptr};
    ggml_cuda_batch_copy_descriptor * d_desc[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};

    bool ensure_init(int device) {
        if (initialized) {
            return true;
        }
        if (failed) {
            return false;
        }
        ggml_cuda_set_device(device);
        for (int b = 0; b < 2; ++b) {
            if (cudaHostAlloc((void **) &h_stage[b], STAGE_BYTES, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void **) &d_stage[b], h_stage[b], 0) != cudaSuccess ||
                cudaHostAlloc((void **) &h_desc[b], MAX_DESC * sizeof(ggml_cuda_batch_copy_descriptor), cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc((void **) &d_desc[b], MAX_DESC * sizeof(ggml_cuda_batch_copy_descriptor)) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                cleanup();
                failed = true;
                return false;
            }
        }
        initialized = true;
        return true;
    }

    void cleanup() {
        for (int b = 0; b < 2; ++b) {
            if (ev[b])      { cudaEventDestroy(ev[b]); ev[b] = nullptr; }
            if (d_desc[b])  { cudaFree(d_desc[b]); d_desc[b] = nullptr; }
            if (h_desc[b])  { cudaFreeHost(h_desc[b]); h_desc[b] = nullptr; }
            if (h_stage[b]) { cudaFreeHost(h_stage[b]); h_stage[b] = nullptr; d_stage[b] = nullptr; }
        }
        initialized = false;
    }

    ~ggml_cuda_batch_copy_pool() {
        // Process teardown may already have destroyed CUDA context; skip unsafe CUDA calls on exit.
    }
};

std::mutex g_batch_copy_mutex;
std::array<ggml_cuda_batch_copy_pool, GGML_CUDA_MAX_DEVICES> g_batch_copy_pools;

} // namespace
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;

    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    const size_t n_reads = ranges.size();
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }

    std::lock_guard<std::mutex> lock(g_batch_copy_mutex);
    auto & pool = g_batch_copy_pools[device];
    if (!pool.ensure_init(device)) {
        return false;
    }

    ggml_cuda_set_device(device);
    cudaStream_t stream = cudaStreamPerThread;
    const size_t nsm = ggml_cuda_info().devices[device].nsm;
    const int threads = 256;

    // 1. Small reads: double-buffered persistent pinned mapped staging + batch-copy kernel.
    if (n_reads_small >= min_batch_reads) {
        struct copy_back_item {
            void * dst;
            size_t stage_off;
            size_t size;
        };
        std::vector<copy_back_item> pending[2];
        bool in_flight[2] = {false, false};
        int cur = 0;
        size_t stage_off = 0;
        size_t desc_cnt  = 0;

        auto drain_d2h = [&](int b) {
            if (!in_flight[b]) {
                return;
            }
            CUDA_CHECK(cudaEventSynchronize(pool.ev[b]));
            for (const auto & it : pending[b]) {
                std::memcpy(it.dst, pool.h_stage[b] + it.stage_off, it.size);
            }
            pending[b].clear();
            in_flight[b] = false;
        };

        auto flush_chunk = [&]() {
            if (desc_cnt == 0) {
                return;
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + desc_cnt - 1) / desc_cnt));
            const dim3 blocks((unsigned int) desc_cnt, (unsigned int) blocks_per_copy);
            CUDA_CHECK(cudaMemcpyAsync(pool.d_desc[cur], pool.h_desc[cur],
                    desc_cnt * sizeof(ggml_cuda_batch_copy_descriptor), cudaMemcpyHostToDevice, stream));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, stream>>>(pool.d_desc[cur], desc_cnt);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(pool.ev[cur], stream));
            in_flight[cur] = true;

            // Switch to alternate buffer and wait/copy-back previous while GPU processes cur.
            cur ^= 1;
            stage_off = 0;
            desc_cnt  = 0;
            if (to_host) {
                drain_d2h(cur);
            } else if (in_flight[cur]) {
                CUDA_CHECK(cudaEventSynchronize(pool.ev[cur]));
                in_flight[cur] = false;
            }
        };

        for (size_t i = 0; i < n_tensors; ++i) {
            const size_t sz = sizes[i];
            if (sz == 0 || sz > max_kernel_read_bytes) {
                continue;
            }
            const size_t aligned_off = (stage_off + 15u) & ~size_t(15u);
            if (desc_cnt >= ggml_cuda_batch_copy_pool::MAX_DESC ||
                aligned_off + sz > ggml_cuda_batch_copy_pool::STAGE_BYTES) {
                flush_chunk();
            }
            const size_t off = (stage_off + 15u) & ~size_t(15u);
            auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
            if (to_host) {
                pool.h_desc[cur][desc_cnt++] = {tensor, pool.d_stage[cur] + off, sz};
                pending[cur].push_back({const_cast<void *>(data[i]), off, sz});
            } else {
                std::memcpy(pool.h_stage[cur] + off, data[i], sz);
                pool.h_desc[cur][desc_cnt++] = {pool.d_stage[cur] + off, tensor, sz};
            }
            stage_off = off + sz;
        }
        flush_chunk();
        if (to_host) {
            drain_d2h(cur ^ 1);
            drain_d2h(cur);
        } else {
            for (int b = 0; b < 2; ++b) {
                if (in_flight[b]) {
                    CUDA_CHECK(cudaEventSynchronize(pool.ev[b]));
                    in_flight[b] = false;
                }
            }
        }
    }

    // 2. Large reads (or all reads when n_reads_small < min_batch_reads):
    // Pack multiple tensors up to STAGE_BYTES (8 MiB) per double-buffered pinned DMA wave.
    {
        struct dma_back_item {
            void * dst;
            size_t stage_off;
            size_t size;
        };
        std::vector<dma_back_item> pending_dma[2];
        pending_dma[0].reserve(64);
        pending_dma[1].reserve(64);
        bool in_flight[2] = {false, false};
        int cur = 0;
        size_t stage_off = 0;

        auto drain_dma = [&](int b) {
            if (!in_flight[b]) {
                return;
            }
            CUDA_CHECK(cudaEventSynchronize(pool.ev[b]));
            if (to_host) {
                for (const auto & it : pending_dma[b]) {
                    std::memcpy(it.dst, pool.h_stage[b] + it.stage_off, it.size);
                }
                pending_dma[b].clear();
            }
            in_flight[b] = false;
        };

        auto flush_dma = [&]() {
            if (stage_off == 0) {
                return;
            }
            CUDA_CHECK(cudaEventRecord(pool.ev[cur], stream));
            in_flight[cur] = true;
            cur ^= 1;
            stage_off = 0;
            drain_dma(cur);
        };

        for (size_t i = 0; i < n_tensors; ++i) {
            const size_t sz = sizes[i];
            if (sz == 0 || (n_reads_small >= min_batch_reads && sz <= max_kernel_read_bytes)) {
                continue;
            }
            const auto * host_base = (const unsigned char *) data[i];
            auto * host_mut = (unsigned char *) const_cast<void *>(data[i]);
            auto * dev_base = (unsigned char *) tensors[i]->data + offsets[i];
            size_t off = 0;
            while (off < sz) {
                const size_t aligned_off = (stage_off + 63u) & ~size_t(63u);
                if (aligned_off >= ggml_cuda_batch_copy_pool::STAGE_BYTES) {
                    flush_dma();
                    continue;
                }
                const size_t avail = ggml_cuda_batch_copy_pool::STAGE_BYTES - aligned_off;
                const size_t chunk = std::min(sz - off, avail);
                if (to_host) {
                    CUDA_CHECK(cudaMemcpyAsync(pool.h_stage[cur] + aligned_off, dev_base + off, chunk, cudaMemcpyDeviceToHost, stream));
                    pending_dma[cur].push_back({host_mut + off, aligned_off, chunk});
                } else {
                    std::memcpy(pool.h_stage[cur] + aligned_off, host_base + off, chunk);
                    CUDA_CHECK(cudaMemcpyAsync(dev_base + off, pool.h_stage[cur] + aligned_off, chunk, cudaMemcpyHostToDevice, stream));
                }
                stage_off = aligned_off + chunk;
                off += chunk;
                if (stage_off >= ggml_cuda_batch_copy_pool::STAGE_BYTES) {
                    flush_dma();
                }
            }
        }
        flush_dma();
        drain_dma(cur ^ 1);
        drain_dma(cur);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}
