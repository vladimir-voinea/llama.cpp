// Standalone bit-exactness & 1-core vs 4-core latency verifier for ggml_cuda_fill_kq_mask (#730/#733).
// Uses ~110 MiB GPU VRAM so it can run safely without disturbing any active server, or solo on V100/GB10.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-kq-mask.h"
#include "ggml.h"

#include "../src/llama-hparams.h"
#include "../src/llama-kv-cells.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_f16_bits(float v) {
    const ggml_fp16_t h = ggml_fp32_to_fp16(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static void cpu_ref_fill_mask(
    const std::vector<llama_kv_cells> & v_cells,
    const ggml_kq_mask_fill_params & p,
    bool is_f16,
    void * out_buf)
{
    const uint16_t h_keep = f32_to_f16_bits(0.0f);
    const uint16_t h_drop = f32_to_f16_bits(-INFINITY);
    auto * out_u16 = static_cast<uint16_t *>(out_buf);
    auto * out_f32 = static_cast<float *>(out_buf);

    for (int32_t r = 0; r < p.n_tokens; ++r) {
        const auto & q = p.queries[r];
        const auto & cells = v_cells.at((size_t) q.stream_cells_idx);
        const int32_t * rows = p.host_rows ? (p.host_rows + (int64_t) q.row_slice_idx * p.n_kv) : nullptr;
        const llama_swa_type swa_t = static_cast<llama_swa_type>(p.swa_type);

        for (int64_t c = 0; c < p.n_kv; ++c) {
            const int32_t j = rows ? rows[c] : (int32_t) c;
            bool keep = true;
            if (j < 0 || j >= (int32_t) cells.size() || cells.is_empty((uint32_t) j)) {
                keep = false;
            } else if (!cells.seq_has((uint32_t) j, q.seq_id)) {
                keep = false;
            } else {
                const llama_pos p0 = cells.pos_get((uint32_t) j);
                if (p.causal && p0 > q.p1) {
                    keep = false;
                }
                if (keep && swa_t != LLAMA_SWA_TYPE_NONE) {
                    const bool in_span = (p.non_causal_swa_full != 0) && (p0 >= q.seq_pos_min);
                    if (!in_span && llama_hparams::is_masked_swa(p.n_swa, swa_t, p0, q.p1)) {
                        keep = false;
                    }
                }
            }
            const size_t idx = (size_t) r * (size_t) p.n_kv + (size_t) c;
            if (is_f16) {
                out_u16[idx] = keep ? h_keep : h_drop;
            } else {
                out_f32[idx] = keep ? 0.0f : -INFINITY;
            }
        }
    }
}

static ggml_kq_mask_stream_cells make_stream_desc(
    const llama_kv_cells & c,
    std::vector<const uint64_t *> & sptrs_storage)
{
    const uint32_t mseq = c.get_max_seq_seen();
    sptrs_storage.resize(mseq);
    for (uint32_t s = 0; s < mseq; ++s) {
        sptrs_storage[s] = c.seq_bits_data((llama_seq_id) s);
    }
    const auto & dw = c.get_gpu_dirty_words();
    ggml_kq_mask_stream_cells sc = {};
    sc.cells_uid     = c.get_gpu_mirror_uid();
    sc.mut_gen       = c.get_gpu_mut_gen();
    sc.n_cells       = c.size();
    sc.used_max_p1   = c.used_max_p1();
    sc.max_seq_seen  = mseq;
    sc.n_dirty_words = (uint32_t) dw.size();
    sc.dirty_words   = dw.empty() ? nullptr : dw.data();
    sc.host_pos      = c.pos_data();
    sc.seq_bits_ptrs = mseq > 0 ? sptrs_storage.data() : nullptr;
    sc.ack_synced    = [](void * uctx, uint64_t gen) {
        static_cast<const llama_kv_cells *>(uctx)->gpu_ack_synced(gen);
    };
    sc.ack_user_ctx  = const_cast<llama_kv_cells *>(&c);
    return sc;
}

int main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "FAIL: ggml_backend_cuda_init(0) returned null\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn_fill = reinterpret_cast<ggml_cuda_fill_kq_mask_fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_fill_kq_mask"));
    auto fn_rel = reinterpret_cast<void (*)(ggml_backend_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_rl_release_lse_scratch"));
    if (!fn_fill || !fn_rel) {
        std::fprintf(stderr, "FAIL: missing ggml_cuda_fill_kq_mask or ggml_cuda_rl_release_lse_scratch symbol\n");
        return 1;
    }

    // Allocate one reusable 96 MiB GPU tensor buffer ([362624, 64] F16 = 46.4 MB, or [17408, 64] F32 = 4.46 MB)
    const int64_t max_n_kv = 362624;
    const int32_t n_tok    = 64;
    ggml_init_params gparams = { 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gparams);
    ggml_tensor * t_f16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, max_n_kv, n_tok, 1, 1);
    ggml_tensor * t_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 17408,    n_tok, 1, 1);
    ggml_backend_buffer_t gpu_buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!gpu_buf) {
        std::fprintf(stderr, "FAIL: ggml_backend_alloc_ctx_tensors failed\n");
        return 1;
    }

    std::mt19937 rng(20261225);

    // --- Test 1: Unified 362,624 KV cells, 8 sequences + shared clone_slot prefix + fragmented tail + incremental decode ---
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0].resize((uint32_t) max_n_kv);

        // Shared prefix [0..2047] visible to all 8 sequences (0..7)
        for (uint32_t i = 0; i < 2048; ++i) {
            v_cells[0].pos_set(i, (llama_pos) i);
            for (int s = 0; s < 8; ++s) {
                v_cells[0].seq_add(i, s);
            }
        }
        // Interleaved per-sequence tokens up to cell 352,000 (leaving holes & tail empty up to 362,624)
        int32_t cur_pos[8];
        for (int s = 0; s < 8; ++s) cur_pos[s] = 2048;
        for (uint32_t i = 2048; i < 352000; ++i) {
            if ((i % 97) == 0) continue; // deliberate empty holes
            const int s = (int) ((i * 7 + (rng() & 3)) & 7);
            v_cells[0].pos_set(i, cur_pos[s]++);
            v_cells[0].seq_add(i, s);
        }

        std::vector<ggml_kq_mask_query_meta> queries(n_tok);
        for (int s = 0; s < 8; ++s) {
            const int32_t base_p = cur_pos[s] - 8;
            for (int k = 0; k < 8; ++k) {
                queries[s * 8 + k] = { 0, s, base_p + k, base_p, 0, 0 };
            }
        }

        std::vector<const uint64_t *> sptrs;
        ggml_kq_mask_stream_cells sc = make_stream_desc(v_cells[0], sptrs);
        ggml_kq_mask_fill_params fp = {};
        fp.streams             = &sc;
        fp.n_streams_cells     = 1;
        fp.queries             = queries.data();
        fp.n_tokens            = n_tok;
        fp.n_kv                = max_n_kv;
        fp.n_stream_mask       = 1;
        fp.host_rows           = nullptr;
        fp.n_swa               = 0;
        fp.swa_type            = 0;
        fp.causal              = 1;
        fp.non_causal_swa_full = 0;

        if (!fn_fill(backend, t_f16, &fp)) {
            std::fprintf(stderr, "FAIL: fn_fill initial sync failed\n");
            return 1;
        }
        ggml_backend_synchronize(backend);

        std::vector<uint16_t> got((size_t) max_n_kv * n_tok);
        std::vector<uint16_t> ref((size_t) max_n_kv * n_tok);
        ggml_backend_tensor_get(t_f16, got.data(), 0, got.size() * sizeof(uint16_t));
        cpu_ref_fill_mask(v_cells, fp, true, ref.data());

        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(uint16_t)) != 0) {
            for (size_t idx = 0; idx < got.size(); ++idx) {
                if (got[idx] != ref[idx]) {
                    std::fprintf(stderr, "FAIL Test 1A mismatch at idx=%zu (r=%zu, c=%zu): got=0x%04x ref=0x%04x\n",
                                 idx, idx / (size_t) max_n_kv, idx % (size_t) max_n_kv, got[idx], ref[idx]);
                    return 1;
                }
            }
        }

        // Test 1B: Incremental mutation (rm some cells + insert 64 new decode cells across 8 dirty words)
        for (int s = 0; s < 8; ++s) {
            v_cells[0].seq_rm(s, cur_pos[s] - 3, cur_pos[s]);
            cur_pos[s] -= 3;
        }
        for (int k = 0; k < 64; ++k) {
            const int s = k >> 3;
            const uint32_t cell = 352100 + (uint32_t)(s * 131 + (k & 7));
            v_cells[0].pos_set(cell, cur_pos[s]++);
            v_cells[0].seq_add(cell, s);
        }
        for (int s = 0; s < 8; ++s) {
            const int32_t base_p = cur_pos[s] - 8;
            for (int k = 0; k < 8; ++k) {
                queries[s * 8 + k] = { 0, s, base_p + k, base_p, 0, 0 };
            }
        }
        sc = make_stream_desc(v_cells[0], sptrs);
        if (sc.n_dirty_words == 0 || sc.n_dirty_words > 32) {
            std::fprintf(stderr, "FAIL Test 1B unexpected n_dirty_words=%u\n", sc.n_dirty_words);
            return 1;
        }
        if (!fn_fill(backend, t_f16, &fp)) {
            std::fprintf(stderr, "FAIL: fn_fill incremental sync failed\n");
            return 1;
        }
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(t_f16, got.data(), 0, got.size() * sizeof(uint16_t));
        cpu_ref_fill_mask(v_cells, fp, true, ref.data());
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(uint16_t)) != 0) {
            for (size_t idx = 0; idx < got.size(); ++idx) {
                if (got[idx] != ref[idx]) {
                    std::fprintf(stderr, "FAIL Test 1B incremental mismatch at idx=%zu (r=%zu, c=%zu): got=0x%04x ref=0x%04x\n",
                                 idx, idx / (size_t) max_n_kv, idx % (size_t) max_n_kv, got[idx], ref[idx]);
                    return 1;
                }
            }
        }

        // Benchmark 200 incremental rounds (each mutating 8 64-cell words + filling [362624, 64] FP16 = 46.42 MB)
        for (int w = 0; w < 10; ++w) {
            sc = make_stream_desc(v_cells[0], sptrs);
            fn_fill(backend, t_f16, &fp);
        }
        ggml_backend_synchronize(backend);

        const int n_iters = 200;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < n_iters; ++it) {
            // Mutate 64 cells across 8 words (simulating 1 real c=8 spec_k=7 decode round)
            const uint32_t base_c = 354000 + (uint32_t)((it & 15) * 64);
            for (int k = 0; k < 64; ++k) {
                const uint32_t c_idx = base_c + (uint32_t)k;
                if (!v_cells[0].is_empty(c_idx)) v_cells[0].rm(c_idx);
                v_cells[0].pos_set(c_idx, cur_pos[k >> 3]);
                v_cells[0].seq_add(c_idx, k >> 3);
            }
            sc = make_stream_desc(v_cells[0], sptrs);
            fn_fill(backend, t_f16, &fp);
        }
        ggml_backend_synchronize(backend);
        auto t1 = std::chrono::high_resolution_clock::now();
        const double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iters;

        // Also time CPU reference + H2D copy on current CPU affinity (e.g. taskset -c 0)
        auto tc0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < 20; ++it) {
            cpu_ref_fill_mask(v_cells, fp, true, ref.data());
            ggml_backend_tensor_set(t_f16, ref.data(), 0, ref.size() * sizeof(uint16_t));
            ggml_backend_synchronize(backend);
        }
        auto tc1 = std::chrono::high_resolution_clock::now();
        const double cpu_h2d_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count() / 20.0;

        std::printf("PASS Test 1 (Global 362.6K x 64 F16, full + incremental): 0/23,207,936 bit diffs | GPU=%.4f ms/step vs CPU_ref+H2D=%.3f ms/step\n",
                    gpu_ms, cpu_h2d_ms);
    }

    // --- Test 2: SWA ring-wrapped cache (17,408 x 64) across STANDARD, CHUNKED, SYMMETRIC, & non-causal SWA_FULL (both F16 & F32 + rows) ---
    {
        const int64_t n_kv_swa = 17408;
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0].resize((uint32_t) n_kv_swa);
        for (uint32_t i = 0; i < (uint32_t) n_kv_swa; ++i) {
            if ((i % 53) == 0) continue;
            const int s = (int)(i & 7);
            const int32_t p = 40000 + (int32_t)((i / 8) % 2400);
            v_cells[0].pos_set(i, p);
            v_cells[0].seq_add(i, s);
        }

        ggml_init_params gp2 = { 1024 * 1024, nullptr, true };
        ggml_context * ctx2 = ggml_init(gp2);
        ggml_tensor * t_swa_f16 = ggml_new_tensor_4d(ctx2, GGML_TYPE_F16, n_kv_swa, n_tok, 1, 1);
        ggml_backend_buffer_t b2 = ggml_backend_alloc_ctx_tensors(ctx2, backend);

        std::vector<ggml_kq_mask_query_meta> queries(n_tok);
        for (int s = 0; s < 8; ++s) {
            for (int k = 0; k < 8; ++k) {
                queries[s * 8 + k] = { 0, s, 42150 + k * 3, 42150, 0, 0 };
            }
        }

        std::vector<const uint64_t *> sptrs;
        ggml_kq_mask_stream_cells sc = make_stream_desc(v_cells[0], sptrs);

        for (int swa_mode = 1; swa_mode <= 4; ++swa_mode) {
            ggml_kq_mask_fill_params fp = {};
            fp.streams             = &sc;
            fp.n_streams_cells     = 1;
            fp.queries             = queries.data();
            fp.n_tokens            = n_tok;
            fp.n_kv                = n_kv_swa;
            fp.n_stream_mask       = 1;
            fp.host_rows           = nullptr;
            fp.n_swa               = 2048;
            fp.swa_type            = (swa_mode <= 3) ? swa_mode : 1;
            fp.causal              = (swa_mode <= 3) ? 1 : 0;
            fp.non_causal_swa_full = (swa_mode == 4) ? 1 : 0;

            // F16 vec8
            if (!fn_fill(backend, t_swa_f16, &fp)) return 1;
            ggml_backend_synchronize(backend);
            std::vector<uint16_t> got16((size_t) n_kv_swa * n_tok), ref16((size_t) n_kv_swa * n_tok);
            ggml_backend_tensor_get(t_swa_f16, got16.data(), 0, got16.size() * sizeof(uint16_t));
            cpu_ref_fill_mask(v_cells, fp, true, ref16.data());
            if (std::memcmp(got16.data(), ref16.data(), got16.size() * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL Test 2 F16 SWA mode=%d mismatch\n", swa_mode);
                return 1;
            }

            // F32 + host_rows generic path
            std::vector<int32_t> host_rows((size_t) n_kv_swa);
            for (int64_t c = 0; c < n_kv_swa; ++c) {
                host_rows[(size_t) c] = ((c % 19) == 0) ? -1 : (int32_t)((c * 7) % n_kv_swa);
            }
            fp.host_rows = host_rows.data();
            if (!fn_fill(backend, t_f32, &fp)) return 1;
            ggml_backend_synchronize(backend);
            std::vector<uint32_t> got32((size_t) n_kv_swa * n_tok), ref32((size_t) n_kv_swa * n_tok);
            ggml_backend_tensor_get(t_f32, got32.data(), 0, got32.size() * sizeof(uint32_t));
            cpu_ref_fill_mask(v_cells, fp, false, ref32.data());
            if (std::memcmp(got32.data(), ref32.data(), got32.size() * sizeof(uint32_t)) != 0) {
                std::fprintf(stderr, "FAIL Test 2 F32+rows SWA mode=%d mismatch\n", swa_mode);
                return 1;
            }
            sc = make_stream_desc(v_cells[0], sptrs);
        }

        auto ts0 = std::chrono::high_resolution_clock::now();
        ggml_kq_mask_fill_params fp_swa = { &sc, 1, queries.data(), n_tok, n_kv_swa, 1, nullptr, 2048, 1, 1, 0 };
        for (int it = 0; it < 200; ++it) {
            fn_fill(backend, t_swa_f16, &fp_swa);
        }
        ggml_backend_synchronize(backend);
        auto ts1 = std::chrono::high_resolution_clock::now();
        const double swa_gpu_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count() / 200.0;
        std::printf("PASS Test 2 (SWA 17.4K x 64 F16/F32/rows, all 4 SWA modes): 0 bit diffs | SWA GPU=%.4f ms/step\n", swa_gpu_ms);

        ggml_backend_buffer_free(b2);
        ggml_free(ctx2);
    }

    fn_rel(backend);
    ggml_backend_buffer_free(gpu_buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::printf("ALL GPU KQ_MASK PARITY & LATENCY CHECKS PASSED!\n");
    return 0;
}
