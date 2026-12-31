#include "server-context.h"
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "../../src/llama-kv-cache.h"
#include "../../src/llama-kv-cache-iswa.h" 
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    if (params.speculative.adaptive_spec_enabled()) {
        result.total = std::min<int32_t>(params.n_batch, params.speculative.adaptive_max_total_outputs(params.n_parallel));
    }

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// Strictly validate and extract device pointers for global Q4_1 KV cache rows [0, need_tokens)
// when they match seq_id's identity-mapped cells (cell idx == pos) and Baton's FWHT<128>/<64> layout.
static bool server_extract_fwd_q4_1_kv_cache(
        llama_context * ctx,
        llama_seq_id seq_id,
        int32_t need_tokens,
        std::vector<const void *> & k_ptrs,
        std::vector<const void *> & v_ptrs,
        int32_t & max_tokens) {
    k_ptrs.clear();
    v_ptrs.clear();
    max_tokens = 0;
    if (!ctx || seq_id < 0 || need_tokens <= 0) return false;
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) return false;

    llama_kv_cache * kv = nullptr;
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        kv = iswa->get_base();
    } else if (auto * plain = dynamic_cast<llama_kv_cache *>(mem)) {
        kv = plain;
    }
    if (!kv) return false;
    if (kv->type_k() != GGML_TYPE_Q4_1 || kv->type_v() != GGML_TYPE_Q4_1) return false;
    if (kv->get_v_trans()) return false;
    if (kv->get_n_rot_k() != 128 || kv->get_n_rot_v() != 64) return false;

    const auto * model = llama_get_model(ctx);
    if (!model) return false;
    const int n_layer = llama_model_n_layer(model);
    const int H_kv    = llama_model_n_head_kv(model);
    const int Hd      = 128; // matches Volta Baton FWHT<128> / Q4_1 FA Hd=128 contract
    if (n_layer <= 0 || H_kv <= 0) return false;
    const size_t expected_row_bytes = (size_t)H_kv * (size_t)(Hd / 32) * 20ULL; // sizeof(block_q4_1) == 20
    const int64_t expected_ne0      = (int64_t)H_kv * (int64_t)Hd;

    const uint32_t stream_id = kv->get_stream(seq_id);
    const auto & cells = kv->get_cells(seq_id);
    if ((int64_t)cells.size() < need_tokens) return false;
    for (int32_t t = 0; t < need_tokens; ++t) {
        if (!cells.seq_has((uint32_t)t, seq_id) ||
            cells.pos_get((uint32_t)t) != (llama_pos)t) {
            return false;
        }
    }

    const auto layer_ids = kv->get_layer_ids();
    k_ptrs.assign((size_t)n_layer, nullptr);
    v_ptrs.assign((size_t)n_layer, nullptr);
    int32_t min_ne1 = need_tokens;
    int n_found = 0;
    for (uint32_t lid : layer_ids) {
        const int il = (int)lid;
        if (il < 0 || il >= n_layer) continue;
        ggml_tensor * k_t = kv->get_k_storage(il);
        ggml_tensor * v_t = kv->get_v_storage(il);
        if (!k_t || !v_t || !k_t->data || !v_t->data || !k_t->buffer || !v_t->buffer) return false;
        if (ggml_backend_buffer_is_host(k_t->buffer) || ggml_backend_buffer_is_host(v_t->buffer)) return false;
        if (k_t->type != GGML_TYPE_Q4_1 || v_t->type != GGML_TYPE_Q4_1) return false;
        if (k_t->ne[0] != expected_ne0 || v_t->ne[0] != expected_ne0) return false;
        if (k_t->nb[1] != expected_row_bytes || v_t->nb[1] != expected_row_bytes) return false;
        if (k_t->ne[1] < need_tokens || v_t->ne[1] < need_tokens) return false;
        if ((int64_t)stream_id >= k_t->ne[2] || (int64_t)stream_id >= v_t->ne[2]) return false;
        k_ptrs[il] = static_cast<const char *>(k_t->data) + (size_t)stream_id * k_t->nb[2];
        v_ptrs[il] = static_cast<const char *>(v_t->data) + (size_t)stream_id * v_t->nb[2];
        min_ne1 = std::min<int32_t>(min_ne1, (int32_t)std::min(k_t->ne[1], v_t->ne[1]));
        ++n_found;
    }
    if (n_found == 0) return false;
    max_tokens = min_ne1;
    return true;
}

// Host-RAM snapshot of Global Q4_1 KV cache rows [0, out_n_tokens) for seq_id (even when cells are
// interleaved across c=8..24 co-batched slots), reusing any matching prefix snapshot [0, reuse_n)
// directly in host RAM and coalescing GPU D2H reads across nearby interleaved cells into <= ~26
// contiguous DMA transfers (< 5 ms instead of 3,793 ms across 130,000 tiny cudaMemcpy calls!).
static bool server_snapshot_seq_q4_1_kv(
        llama_context * ctx,
        llama_seq_id seq_id,
        int32_t max_pos_limit,
        std::vector<std::vector<uint8_t>> & out_k,
        std::vector<std::vector<uint8_t>> & out_v,
        int32_t & out_n_tokens,
        size_t & out_total_bytes,
        const std::vector<std::vector<uint8_t>> * prev_k = nullptr,
        const std::vector<std::vector<uint8_t>> * prev_v = nullptr,
        int32_t prev_reuse_tokens = 0) {
    out_k.clear();
    out_v.clear();
    out_n_tokens = 0;
    out_total_bytes = 0;
    if (!ctx || seq_id < 0 || max_pos_limit <= 0) return false;
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) return false;

    llama_kv_cache * kv = nullptr;
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        kv = iswa->get_base();
    } else if (auto * plain = dynamic_cast<llama_kv_cache *>(mem)) {
        kv = plain;
    }
    if (!kv) return false;
    if (kv->type_k() != GGML_TYPE_Q4_1 || kv->type_v() != GGML_TYPE_Q4_1) return false;
    if (kv->get_v_trans()) return false;
    if (kv->get_n_rot_k() != 128 || kv->get_n_rot_v() != 64) return false;

    const auto * model = llama_get_model(ctx);
    if (!model) return false;
    const int n_layer = llama_model_n_layer(model);
    const int H_kv    = llama_model_n_head_kv(model);
    const int Hd      = 128;
    if (n_layer <= 0 || H_kv <= 0) return false;
    const size_t expected_row_bytes = (size_t)H_kv * (size_t)(Hd / 32) * 20ULL;
    const int64_t expected_ne0      = (int64_t)H_kv * (int64_t)Hd;

    const uint32_t stream_id = kv->get_stream(seq_id);
    const auto & cells = kv->get_cells(seq_id);
    if (cells.used_max_p1() == 0) return false;

    std::vector<int32_t> pos_to_cell;
    cells.fill_pos_to_cell(seq_id, max_pos_limit, pos_to_cell);
    int32_t M = 0;
    while (M < max_pos_limit && pos_to_cell[(size_t)M] >= 0) {
        ++M;
    }
    if (M <= 0) return false;

    int32_t reuse_n = 0;
    if (prev_k && prev_v && prev_reuse_tokens > 0 &&
        (int) prev_k->size() == n_layer && (int) prev_v->size() == n_layer) {
        reuse_n = std::min<int32_t>(M, prev_reuse_tokens);
    }

    struct cell_pos_pair { int32_t cell; int32_t pos; };
    struct dma_span { int32_t cell0; int32_t cell_end; size_t pair_beg; size_t pair_end; };
    std::vector<cell_pos_pair> needed;
    std::vector<dma_span> spans;
    int32_t max_span_cells = 0;
    if (reuse_n < M) {
        needed.reserve((size_t)(M - reuse_n));
        for (int32_t t = reuse_n; t < M; ++t) {
            needed.push_back({ pos_to_cell[(size_t)t], t });
        }
        std::sort(needed.begin(), needed.end(), [](const cell_pos_pair & a, const cell_pos_pair & b) {
            return a.cell < b.cell;
        });
        // Merge interleaved cells separated by <= 2048 cells (<= 320 KB gap, up to 32768 cells = 5.1 MB staging)
        // so 5,000 tiny 3-cell PCIe round-trips collapse into 1-4 contiguous DMA transfers per layer!
        static constexpr int32_t kMaxGapCells  = 2048;
        static constexpr int32_t kMaxSpanCells = 32768;
        for (size_t i = 0; i < needed.size(); ) {
            const int32_t c0 = needed[i].cell;
            int32_t c_end    = c0 + 1;
            size_t j         = i + 1;
            while (j < needed.size()) {
                const int32_t cn = needed[j].cell;
                if (cn - c_end > kMaxGapCells || (cn + 1 - c0) > kMaxSpanCells) {
                    break;
                }
                c_end = std::max<int32_t>(c_end, cn + 1);
                ++j;
            }
            spans.push_back({ c0, c_end, i, j });
            max_span_cells = std::max<int32_t>(max_span_cells, c_end - c0);
            i = j;
        }
    }

    std::vector<uint8_t> stage_buf((size_t) std::max<int32_t>(1, max_span_cells) * expected_row_bytes);
    const auto layer_ids = kv->get_layer_ids();
    out_k.resize((size_t)n_layer);
    out_v.resize((size_t)n_layer);
    int n_found = 0;
    size_t tot_b = 0;
    for (uint32_t lid : layer_ids) {
        const int il = (int)lid;
        if (il < 0 || il >= n_layer) continue;
        ggml_tensor * k_t = kv->get_k_storage(il);
        ggml_tensor * v_t = kv->get_v_storage(il);
        if (!k_t || !v_t || !k_t->data || !v_t->data || !k_t->buffer || !v_t->buffer) return false;
        if (k_t->type != GGML_TYPE_Q4_1 || v_t->type != GGML_TYPE_Q4_1) return false;
        if (k_t->ne[0] != expected_ne0 || v_t->ne[0] != expected_ne0) return false;
        if (k_t->nb[1] != expected_row_bytes || v_t->nb[1] != expected_row_bytes) return false;
        if ((int64_t)stream_id >= k_t->ne[2] || (int64_t)stream_id >= v_t->ne[2]) return false;

        auto & dst_k = out_k[(size_t)il];
        auto & dst_v = out_v[(size_t)il];
        dst_k.resize((size_t)M * expected_row_bytes);
        dst_v.resize((size_t)M * expected_row_bytes);

        int32_t layer_reused = 0;
        if (reuse_n > 0) {
            const size_t reuse_b = (size_t)reuse_n * expected_row_bytes;
            if ((*prev_k)[(size_t)il].size() >= reuse_b && (*prev_v)[(size_t)il].size() >= reuse_b) {
                std::memcpy(dst_k.data(), (*prev_k)[(size_t)il].data(), reuse_b);
                std::memcpy(dst_v.data(), (*prev_v)[(size_t)il].data(), reuse_b);
                layer_reused = reuse_n;
            }
        }
        const size_t k_s_off = (size_t)stream_id * k_t->nb[2];
        const size_t v_s_off = (size_t)stream_id * v_t->nb[2];
        if (layer_reused < reuse_n) {
            // Fallback for any layer missing from prev snapshot
            for (int32_t t = layer_reused; t < reuse_n; ++t) {
                const size_t dst_off = (size_t)t * expected_row_bytes;
                const size_t cell_off = (size_t)pos_to_cell[(size_t)t] * expected_row_bytes;
                ggml_backend_tensor_get(k_t, dst_k.data() + dst_off, k_s_off + cell_off, expected_row_bytes);
                ggml_backend_tensor_get(v_t, dst_v.data() + dst_off, v_s_off + cell_off, expected_row_bytes);
            }
        }
        for (const auto & sp : spans) {
            const size_t span_b = (size_t)(sp.cell_end - sp.cell0) * expected_row_bytes;
            ggml_backend_tensor_get(k_t, stage_buf.data(), k_s_off + (size_t)sp.cell0 * expected_row_bytes, span_b);
            for (size_t pi = sp.pair_beg; pi < sp.pair_end; ++pi) {
                const size_t src_off = (size_t)(needed[pi].cell - sp.cell0) * expected_row_bytes;
                const size_t dst_off = (size_t)needed[pi].pos * expected_row_bytes;
                std::memcpy(dst_k.data() + dst_off, stage_buf.data() + src_off, expected_row_bytes);
            }
            ggml_backend_tensor_get(v_t, stage_buf.data(), v_s_off + (size_t)sp.cell0 * expected_row_bytes, span_b);
            for (size_t pi = sp.pair_beg; pi < sp.pair_end; ++pi) {
                const size_t src_off = (size_t)(needed[pi].cell - sp.cell0) * expected_row_bytes;
                const size_t dst_off = (size_t)needed[pi].pos * expected_row_bytes;
                std::memcpy(dst_v.data() + dst_off, stage_buf.data() + src_off, expected_row_bytes);
            }
        }
        tot_b += 2ULL * (size_t)M * expected_row_bytes;
        ++n_found;
    }
    if (n_found == 0) {
        out_k.clear();
        out_v.clear();
        return false;
    }
    out_n_tokens    = M;
    out_total_bytes = tot_b;
    return true;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        std::vector<float> * out_probs = nullptr) {
    if (out_probs) {
        out_probs->clear();
        out_probs->reserve(idxs.size());
    }
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    auto push_prob_for = [&](llama_token tok_id) {
        if (!out_probs) {
            return;
        }
        const auto * cur_p = common_sampler_get_candidates(smpl, false);
        float p_id = 0.0f;
        if (cur_p) {
            if (cur_p->selected >= 0 && (size_t) cur_p->selected < cur_p->size && cur_p->data[cur_p->selected].id == tok_id) {
                p_id = cur_p->data[cur_p->selected].p;
            } else {
                for (size_t k = 0; k < cur_p->size; ++k) {
                    if (cur_p->data[k].id == tok_id) {
                        p_id = cur_p->data[k].p;
                        break;
                    }
                }
            }
        }
        out_probs->push_back(p_id);
    };

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        push_prob_for(draft[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    push_prob_for(id);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_mbatch {
    std::shared_ptr<mtmd_batch> batch;
    size_t first = 0;
    size_t last = 0;

    bool contains(size_t idx) const {
        return batch && first <= idx && idx <= last;
    }
};

struct server_media : common_batch::embd_source {
    std::shared_ptr<mtmd_batch> batch;
    const mtmd_input_chunk * chunk;
    llama_pos pos;
    const mtmd_image_tokens * image;

    server_media(const server_mbatch & src, const mtmd_input_chunk * chunk, llama_pos pos, bool mrope) :
        batch(src.batch), chunk(chunk), pos(pos), image(mrope ? mtmd_input_chunk_get_tokens_image(chunk) : nullptr) {}

    int32_t transfer(llama_batch_ext * dst, llama_seq_id seq_id, int32_t offset, int32_t n) const override {
        return mtmd_batch_transfer_output(batch.get(), chunk, dst, seq_id, pos, offset, n);
    }

    void add(common_batch & dst, int32_t row, size_t width, llama_seq_id seq_id, bool output) const {
        const llama_pos p = pos + row;
        llama_pos positions[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (image) {
            const auto v = mtmd_image_tokens_get_decoder_pos(image, pos, row);
            positions[0] = v.t;
            positions[1] = v.y;
            positions[2] = v.x;
            positions[3] = v.z;
        }
        dst.add_embd(*this, row, width, positions, seq_id, output);
    }
};

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1;
        const server_media * media = nullptr;
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row
    std::deque<server_media> media;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool add_media(int32_t id_slot, const server_media & src, bool output) {
        const size_t n = mtmd_input_chunk_get_n_tokens(src.chunk);
        if (n > (size_t) (n_tokens_alloc - size())) {
            return false;
        }
        media.push_back(src);
        for (size_t i = 0; i < n; ++i) {
            tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, {}, output, true });
            tokens.back().i_embd = i;
            tokens.back().media = &media.back();
        }
        return true;
    }

    bool has_embd() const {
        return !embd.empty() || !media.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        media.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = size() - 1; i >= n; --i) {
            if (tokens[i].media && tokens[i].i_embd == 0) {
                media.pop_back();
            } else if (!tokens[i].media && tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.media) {
                t.media->add(view, t.i_embd, n_embd, t.id_slot, t.output);
            } else if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    server_mbatch mbatch;

    struct async_mtmd_state {
        std::future<std::pair<int32_t, server_mbatch>> fut;
        bool    pending = false;
        int32_t pos0    = -1;

        async_mtmd_state() = default;
        async_mtmd_state(async_mtmd_state &&) noexcept = default;
        async_mtmd_state & operator=(async_mtmd_state &&) noexcept = default;
        ~async_mtmd_state() { cancel(); }

        void cancel() {
            if (fut.valid()) {
                fut.wait();
                fut = {};
            }
            pending = false;
            pos0    = -1;
        }
        bool is_ready() const {
            return pending && fut.valid() &&
                   fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        }
        bool is_inflight() const {
            return pending && fut.valid() &&
                   fut.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
        }
    } async_mtmd;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // Rolling neural draft acceptance throttle (c=1..2 DFlash-2 7 <-> 3 during low-hit [THINK])
    float   spec_neural_ema_acc   = 0.55f;
    int32_t spec_neural_steps     = 0;
    bool    spec_neural_throttled = false;

    void reset_spec_neural_throttle() {
        spec_neural_ema_acc   = 0.55f;
        spec_neural_steps     = 0;
        spec_neural_throttled = false;
    }

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;
    std::vector<float> rl_lp_pol;
    std::vector<float> rl_lp_smp;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();
        async_mtmd.cancel();
        rl_mm_sigs.clear();
        ema_prefill_ms_per_tok = 0.0;
        ema_prefill_n_past     = 0;
        turn_cached_prefix     = 0;
        mtmd_chunk_idx         = -1;
        mtmd_chunk_row_off     = 0;
        mtmd_chunk_pos_end     = 0;

        shares_cells = false;
    }

    double    ema_prefill_ms_per_tok = 0.0;
    int32_t   ema_prefill_n_past     = 0;
    int32_t   turn_cached_prefix     = 0;
    int32_t   mtmd_chunk_idx         = -1;
    int32_t   mtmd_chunk_row_off     = 0;
    llama_pos mtmd_chunk_pos_end     = 0;

    struct rl_mm_sig {
        int32_t pos = 0;
        int32_t n_tok = 0;
        uint64_t hash = 0;
    };
    std::vector<rl_mm_sig> rl_mm_sigs;

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;
    int64_t t_task_launched_us = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        t_task_launched_us = 0;
        reset_spec_neural_throttle();

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        rl_lp_pol.clear();
        rl_lp_smp.clear();
        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();

        async_mtmd.cancel();
        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch = {};
        mtmd_chunk_idx     = -1;
        mtmd_chunk_row_off = 0;
        mtmd_chunk_pos_end = 0;

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        if (!task || !other_slot.task) {
            return false;
        }

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;
        other.prompt.lora = prompt.lora;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.rl_mm_sigs = rl_mm_sigs;
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, server_mbatch & cache, size_t idx, int max_chunks = INT32_MAX) {
    if (cache.contains(idx)) {
        return 0;
    }
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mtmd::batch_ptr mbatch(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible (capped to 1 chunk on mixed decode+prefill ticks so ViT never stalls active decode!)
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0 && n_added < max_chunks) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        if (res == 0) {
            n_added++;
            idx_cur = next_idx;
        }
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    cache = {};
    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    cache = { std::move(mbatch), idx, idx_cur };
    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, server_mbatch & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    const llama_pos pos = slot.prompt.tokens.pos_next();
    struct cb_data_t {
        const server_slot & slot;
        server_media media;
    } data = { slot, { mbatch, chunk.get(), pos, mtmd_decode_use_mrope(mctx) } };

    static mtmd_helper_post_decode_range_callback cb = [](int32_t offset, int32_t n, void * user_data) {
        const auto & data = *static_cast<cb_data_t *>(user_data);
        common_batch batch(data.slot.ctx_tgt);
        const size_t width = llama_model_n_embd_inp(llama_get_model(data.slot.ctx_tgt));
        for (int32_t i = 0; i < n; ++i) {
            data.media.add(batch, offset + i, width, data.slot.id, false);
        }
        try {
            return common_speculative_process(data.slot.spec, batch) ? 0 : 1;
        } catch (const std::exception & e) {
            SLT_ERR(data.slot, "failed to process speculative batch: %s\n", e.what());
            return -1;
        }
    };

    llama_pos new_n_past;
    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
    return mtmd_helper_decode_batch_chunk(mctx, slot.ctx_tgt, chunk.get(), mbatch.batch.get(), pos, slot.id,
            llama_n_batch(slot.ctx_tgt), &new_n_past, slot.spec ? cb : nullptr, &data);
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    // Thread-safe LRU cache for server-side /rl/encode_image embeddings (referenced by mm_id across /rl/rollout, /rl/teacher_lp, /rl/baton_step)
    struct rl_mm_cache_entry {
        int32_t  n_tok  = 0;
        int32_t  n_embd = 0;
        int32_t  n_rows = 0;
        int32_t  n_cols = 0;
        uint64_t hash   = 0;
        std::shared_ptr<const std::vector<float>> embd;
    };
    std::mutex rl_mm_cache_mtx;
    std::unordered_map<std::string, rl_mm_cache_entry> rl_mm_cache;
    std::deque<std::string> rl_mm_cache_lru;
    size_t rl_mm_cache_bytes = 0;

    static size_t detect_rl_mm_cache_max_bytes() {
        const char * e_mb = std::getenv("LLAMA_RL_MM_CACHE_MAX_MB");
        if (e_mb && std::atoi(e_mb) > 0) {
            return (size_t) std::atoi(e_mb) * (1024ULL * 1024ULL);
        }
        // Auto-cap to 2,048 MiB on <16 GiB host-RAM VMs (e.g. 10.95 GiB gpu1) and 16,384 MiB on larger hosts.
        size_t mem_total_kb = 0;
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t val = 0;
        while (f >> key >> val) {
            if (key == "MemTotal:") {
                mem_total_kb = val;
                break;
            }
            std::string rest;
            std::getline(f, rest);
        }
        if (mem_total_kb > 0 && mem_total_kb < (16ULL * 1024ULL * 1024ULL)) {
            return 2048ULL * 1024ULL * 1024ULL;
        }
        return 16384ULL * 1024ULL * 1024ULL;
    }

    void rl_mm_cache_put(const std::string & id, int32_t n_tok, int32_t n_embd, int32_t n_rows, int32_t n_cols, uint64_t hash, std::vector<float> && vec) {
        static const size_t max_entries = []() -> size_t {
            const char * e = std::getenv("LLAMA_RL_MM_CACHE_MAX");
            if (e && std::atoi(e) > 0) return (size_t) std::atoi(e);
            return 4096;
        }();
        static const size_t max_bytes = detect_rl_mm_cache_max_bytes();
        const size_t entry_bytes = vec.size() * sizeof(float);
        bool evicted_any = false;
        {
            std::lock_guard<std::mutex> lk(rl_mm_cache_mtx);
            auto it_existing = rl_mm_cache.find(id);
            if (it_existing != rl_mm_cache.end()) {
                const size_t old_b = it_existing->second.embd ? it_existing->second.embd->size() * sizeof(float) : 0;
                rl_mm_cache_bytes = (rl_mm_cache_bytes >= old_b) ? (rl_mm_cache_bytes - old_b) : 0;
                auto it_q = std::find(rl_mm_cache_lru.begin(), rl_mm_cache_lru.end(), id);
                if (it_q != rl_mm_cache_lru.end()) {
                    rl_mm_cache_lru.erase(it_q);
                }
            }
            rl_mm_cache_lru.push_back(id);
            rl_mm_cache[id] = rl_mm_cache_entry { n_tok, n_embd, n_rows, n_cols, hash, std::make_shared<std::vector<float>>(std::move(vec)) };
            rl_mm_cache_bytes += entry_bytes;

            while (rl_mm_cache_lru.size() > 1 &&
                   (rl_mm_cache_lru.size() > max_entries || rl_mm_cache_bytes > max_bytes)) {
                const std::string & ev_id = rl_mm_cache_lru.front();
                auto it_ev = rl_mm_cache.find(ev_id);
                if (it_ev != rl_mm_cache.end()) {
                    const size_t ev_b = it_ev->second.embd ? it_ev->second.embd->size() * sizeof(float) : 0;
                    rl_mm_cache_bytes = (rl_mm_cache_bytes >= ev_b) ? (rl_mm_cache_bytes - ev_b) : 0;
                    rl_mm_cache.erase(it_ev);
                    evicted_any = true;
                }
                rl_mm_cache_lru.pop_front();
            }
        }
#if defined(__GLIBC__)
        if (evicted_any) {
            malloc_trim(0);
        }
#else
        (void) evicted_any;
#endif
    }

    bool rl_mm_cache_get(const std::string & id, rl_mm_cache_entry & out) {
        std::lock_guard<std::mutex> lk(rl_mm_cache_mtx);
        auto it = rl_mm_cache.find(id);
        if (it == rl_mm_cache.end()) return false;
        if (!rl_mm_cache_lru.empty() && rl_mm_cache_lru.back() != id) {
            auto it_q = std::find(rl_mm_cache_lru.begin(), rl_mm_cache_lru.end(), id);
            if (it_q != rl_mm_cache_lru.end()) {
                rl_mm_cache_lru.erase(it_q);
                rl_mm_cache_lru.push_back(id);
            }
        }
        out = it->second;
        return true;
    }

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // Cached end-of-thinking / channel-exit token IDs for O(1) instant neural draft snap-back
    llama_token tok_think_end_1 = LLAMA_TOKEN_NULL;
    llama_token tok_think_end_2 = LLAMA_TOKEN_NULL;
    llama_token tok_think_end_3 = LLAMA_TOKEN_NULL;
    llama_token tok_think_end_4 = LLAMA_TOKEN_NULL;
    llama_token tok_think_end_5 = LLAMA_TOKEN_NULL;

    inline bool is_think_exit_token(llama_token t) const {
        return t >= 0 && (
            t == tok_think_end_1 ||
            t == tok_think_end_2 ||
            t == tok_think_end_3 ||
            t == tok_think_end_4 ||
            t == tok_think_end_5);
    }

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;
    int32_t mixed_decode_streak = 0;
    double  accum_decode_ms     = 0.0;
    double  last_mixed_prefill_ms = 0.0;
    double  ema_prefill_floor_ms  = 0.0;
    double  global_base_prefill_ms_per_tok = 0.0;
    bool    tick_was_mixed_prefill = false;
    bool    tick_had_generating    = false;
    int32_t tick_prefill_tokens    = 0;
    int32_t tick_prefill_n_past    = 0;
    int32_t short_pre_burst        = 0;
    int32_t bulk_srpf_streak       = 0;
    int32_t bulk_srpf_slot         = -1;
    int64_t t_last_interactive_pre_us = 0;
    server_slot * tick_prefill_slot = nullptr;

    int32_t compute_mixed_prefill_step_cap(
            server_slot & slot,
            int32_t n_past_cur,
            int32_t n_ubatch,
            int32_t max_chunk,
            bool heavy_backlog = false,
            bool is_warm_interactive = false,
            double cold_age_boost_s = 0.0) {
        static const double env_target_ms = []() -> double {
            if (const char * e = std::getenv("LLAMA_MIXED_PREFILL_TARGET_MS"); e && e[0]) {
                return std::clamp<double>(std::atof(e), 15.0, 1000.0);
            }
            return 75.0;
        }();
        if (slot.ema_prefill_n_past > 0 && n_past_cur + 4096 < slot.ema_prefill_n_past) {
            slot.ema_prefill_ms_per_tok = 0.0;
            slot.ema_prefill_n_past     = 0;
        }
        const double prior_ms = 0.18 + 0.000008 * (double) std::max<int32_t>(0, n_past_cur);
        double est_ms_per_tok = prior_ms;
        if (slot.ema_prefill_ms_per_tok > 0.0) {
            if (n_past_cur <= slot.ema_prefill_n_past + 8192) {
                est_ms_per_tok = slot.ema_prefill_ms_per_tok;
            } else {
                const double depth_delta_ms = 0.000008 * (double) (n_past_cur - slot.ema_prefill_n_past);
                est_ms_per_tok = std::max(prior_ms, slot.ema_prefill_ms_per_tok + depth_delta_ms);
            }
        } else if (global_base_prefill_ms_per_tok > 0.0) {
            est_ms_per_tok = std::max(prior_ms, global_base_prefill_ms_per_tok + 0.000008 * (double) std::max<int32_t>(0, n_past_cur));
        }
        // Enforce sub-220ms mixed-tick prefill slices whenever active decode slots exist (#1220 Fix 1 / #1338):
        (void) heavy_backlog;
        (void) cold_age_boost_s;
        const double target_ms_cur = is_warm_interactive
            ? std::max<double>(env_target_ms, 220.0)
            : std::max<double>(env_target_ms, 180.0);
        const double eff_total_target_ms = std::max<double>(target_ms_cur, 1.25 * ema_prefill_floor_ms);
        const double net_budget_ms       = std::max<double>(20.0, eff_total_target_ms - 0.85 * ema_prefill_floor_ms);
        const int32_t raw_cap = (int32_t) (net_budget_ms / std::max<double>(0.05, est_ms_per_tok));
        const int32_t base_depth_max = (n_past_cur <= 65536)
            ? (is_warm_interactive ? 512 : 384)
            : ((n_past_cur <= 131072)
                ? 256
                : (is_warm_interactive ? 192 : 128));
        const int32_t depth_max_cap = (max_chunk > 512)
            ? std::max<int32_t>(base_depth_max, max_chunk)
            : base_depth_max;
        const int32_t hi_lim  = std::min<int32_t>(depth_max_cap, is_warm_interactive ? n_ubatch : max_chunk);
        const int32_t hi_cap  = std::max<int32_t>(16, std::min<int32_t>(n_ubatch, hi_lim));
        int32_t depth_min_cap = (n_past_cur <= 65536) ? 256
                              : (n_past_cur <= 131072) ? 128 : 128;
        if (is_warm_interactive && n_past_cur <= 131072) {
            depth_min_cap = std::max<int32_t>(depth_min_cap, 256);
        }
        const int32_t lo_cap  = std::min<int32_t>(hi_cap, depth_min_cap);
        return std::clamp<int32_t>(((raw_cap + 8) / 16) * 16, lo_cap, hi_cap);
    }

    std::mutex rl_mctx_mtx;
    std::unordered_map<llama_token, std::vector<float>> rl_tok_embd_cache;

    const float * get_rl_tok_embd_f32(llama_token tok, int32_t n_embd_inp) {
        if (!model_tgt || n_embd_inp <= 0) {
            return nullptr;
        }
        auto it = rl_tok_embd_cache.find(tok);
        if (it != rl_tok_embd_cache.end() && (int32_t) it->second.size() == n_embd_inp) {
            return it->second.data();
        }
        std::vector<float> row((size_t) n_embd_inp, 0.0f);
        if (!llama_model_get_tok_embd_f32(model_tgt, tok, row.data(), n_embd_inp)) {
            return nullptr;
        }
        auto [ins_it, _] = rl_tok_embd_cache.emplace(tok, std::move(row));
        return ins_it->second.data();
    }
    uint64_t gen_lora_rr_cursor = 0;
    int32_t  gen_lora_streak    = 0;
    uint64_t pre_lora_rr_cursor = 0;
    int32_t  pre_lora_streak    = 0;
    int32_t  incompat_pre_streak = 0;
    bool     force_incompat_prefill_tick = false;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;
    int rl_lora_idx = -1; // index into params_base.lora_adapters for mutable GPU RL LoRA

    uint64_t get_rl_lora_version() const {
        if (rl_lora_idx >= 0 && (size_t) rl_lora_idx < params_base.lora_adapters.size() && params_base.lora_adapters[rl_lora_idx].ptr) {
            return llama_adapter_lora_get_version(params_base.lora_adapters[rl_lora_idx].ptr);
        }
        return 0;
    }

    // Persistent /rl/teacher_lp LCP prefix cache (KV + PARTIAL_ONLY SWA checkpoints in host RAM)
    struct rl_teacher_pfx_ckpt {
        int32_t              n_tokens = 0;
        std::vector<uint8_t> swa_data;
    };
    struct rl_teacher_pfx_cache {
        llama_seq_id                        seq_id       = -1;
        bool                                use_lora     = false;
        uint64_t                            lora_version = 0;
        bool                                has_steer    = false;
        std::vector<llama_token>            ids;
        std::vector<server_slot::rl_mm_sig> mm_sigs;
        std::vector<rl_teacher_pfx_ckpt>    ckpts;
        void clear() {
            seq_id = -1;
            use_lora = false;
            lora_version = 0;
            has_steer = false;
            ids.clear();
            mm_sigs.clear();
            ckpts.clear();
        }
    } rl_teacher_pfx;

    // 0-VRAM host-RAM LRU cache of exact forward Global Q4_1 KV rows across c=1..8 rollout & teacher episodes.
    // Survives Baton KV suspension (cleared ONLY when LoRA weights/scales change) so PASS 1 replays exact forward Q4_1 KV!
    struct rl_fwd_q4_1_snapshot_entry {
        bool                                use_lora     = false;
        uint64_t                            lora_version = 0;
        int32_t                             n_tokens     = 0;
        size_t                              total_bytes  = 0;
        std::vector<llama_token>            ids;
        std::vector<server_slot::rl_mm_sig> mm_sigs;
        std::vector<std::vector<uint8_t>>   k_bytes;
        std::vector<std::vector<uint8_t>>   v_bytes;
    };
    std::deque<rl_fwd_q4_1_snapshot_entry> rl_fwd_q4_1_snapshots;
    size_t rl_fwd_q4_1_snapshots_bytes = 0;

    static size_t rl_fwd_q4_1_snap_cap_bytes() {
        static size_t cap = []() -> size_t {
            const char * e = std::getenv("LLAMA_RL_FWD_KV_SNAP_MIB");
            if (e && e[0]) {
                const long v = std::atol(e);
                return (v > 0) ? ((size_t)v << 20) : 0ULL;
            }
            return 768ULL << 20; // 768 MiB host RAM default (0 MiB GPU VRAM; holds 8x ~5.7K-tok c=8 episodes)
        }();
        return cap;
    }

    static int32_t rl_match_ids_and_mm_lcp(
            const llama_token * ep_ids,
            int32_t ep_n,
            const std::vector<server_slot::rl_mm_sig> & ep_mm,
            const std::vector<llama_token> & snap_ids,
            const std::vector<server_slot::rl_mm_sig> & snap_mm,
            int32_t snap_n) {
        const int32_t lim = std::min<int32_t>({ ep_n, snap_n, (int32_t)snap_ids.size() });
        int32_t lcp = 0;
        while (lcp < lim && ep_ids[lcp] == snap_ids[(size_t)lcp]) {
            ++lcp;
        }
        size_t ia = 0, ib = 0;
        while (ia < snap_mm.size() && snap_mm[ia].pos < lcp &&
               ib < ep_mm.size()   && ep_mm[ib].pos   < lcp) {
            if (snap_mm[ia].pos   == ep_mm[ib].pos &&
                snap_mm[ia].n_tok == ep_mm[ib].n_tok &&
                snap_mm[ia].hash  == ep_mm[ib].hash) {
                if (snap_mm[ia].pos + snap_mm[ia].n_tok > lcp) {
                    lcp = snap_mm[ia].pos;
                    break;
                }
                ++ia; ++ib;
            } else {
                lcp = std::min<int32_t>(lcp, std::min(snap_mm[ia].pos, ep_mm[ib].pos));
                break;
            }
        }
        if (ia < snap_mm.size() && snap_mm[ia].pos < lcp) {
            lcp = std::min<int32_t>(lcp, snap_mm[ia].pos);
        }
        if (ib < ep_mm.size() && ep_mm[ib].pos < lcp) {
            lcp = std::min<int32_t>(lcp, ep_mm[ib].pos);
        }
        return std::max<int32_t>(0, lcp);
    }

    void clear_rl_fwd_q4_1_snapshots() {
        rl_fwd_q4_1_snapshots.clear();
        rl_fwd_q4_1_snapshots_bytes = 0;
    }

    void record_rl_fwd_q4_1_snapshot(
            llama_seq_id seq_id,
            const std::vector<llama_token> & full_ids,
            const std::vector<server_slot::rl_mm_sig> & mm_sigs,
            bool use_lora,
            uint64_t lora_ver,
            bool prefer_existing) {
        const size_t cap_b = rl_fwd_q4_1_snap_cap_bytes();
        if (!ctx_tgt || cap_b == 0 || full_ids.empty()) return;
        const int32_t want_n = (int32_t)full_ids.size();
        const rl_fwd_q4_1_snapshot_entry * best_prev = nullptr;
        int32_t best_prev_lcp = 0;
        for (const auto & e : rl_fwd_q4_1_snapshots) {
            if (e.use_lora == use_lora && e.lora_version == lora_ver && e.n_tokens > 0) {
                const int32_t lcp = rl_match_ids_and_mm_lcp(full_ids.data(), want_n, mm_sigs, e.ids, e.mm_sigs, e.n_tokens);
                if (prefer_existing && e.n_tokens >= want_n && lcp >= want_n) {
                    return; // keep original /rl/rollout Q4_1 KV snapshot intact!
                }
                if (lcp > best_prev_lcp) {
                    best_prev_lcp = lcp;
                    best_prev     = &e;
                }
            }
        }

        rl_fwd_q4_1_snapshot_entry ent;
        if (!server_snapshot_seq_q4_1_kv(
                ctx_tgt, seq_id, want_n, ent.k_bytes, ent.v_bytes, ent.n_tokens, ent.total_bytes,
                best_prev ? &best_prev->k_bytes : nullptr,
                best_prev ? &best_prev->v_bytes : nullptr,
                best_prev_lcp)) {
            return;
        }
        if (ent.total_bytes == 0 || ent.total_bytes > cap_b || ent.n_tokens <= 0) {
            return;
        }
        ent.use_lora     = use_lora;
        ent.lora_version = lora_ver;
        ent.ids.assign(full_ids.begin(), full_ids.begin() + ent.n_tokens);
        for (const auto & ms : mm_sigs) {
            if (ms.pos + ms.n_tok <= ent.n_tokens) {
                ent.mm_sigs.push_back(ms);
            }
        }

        // Evict any earlier shorter-or-equal prefix snapshot of the same trajectory (deduplicates multi-turn agent steps!)
        for (auto it = rl_fwd_q4_1_snapshots.begin(); it != rl_fwd_q4_1_snapshots.end(); ) {
            if (it->use_lora == use_lora && it->lora_version == lora_ver && it->n_tokens <= ent.n_tokens &&
                rl_match_ids_and_mm_lcp(ent.ids.data(), ent.n_tokens, ent.mm_sigs, it->ids, it->mm_sigs, it->n_tokens) == it->n_tokens) {
                rl_fwd_q4_1_snapshots_bytes = (rl_fwd_q4_1_snapshots_bytes >= it->total_bytes)
                    ? (rl_fwd_q4_1_snapshots_bytes - it->total_bytes) : 0;
                it = rl_fwd_q4_1_snapshots.erase(it);
            } else {
                ++it;
            }
        }
        while (!rl_fwd_q4_1_snapshots.empty() && rl_fwd_q4_1_snapshots_bytes + ent.total_bytes > cap_b) {
            const size_t fb = rl_fwd_q4_1_snapshots.front().total_bytes;
            rl_fwd_q4_1_snapshots_bytes = (rl_fwd_q4_1_snapshots_bytes >= fb) ? (rl_fwd_q4_1_snapshots_bytes - fb) : 0;
            rl_fwd_q4_1_snapshots.pop_front();
        }
        rl_fwd_q4_1_snapshots_bytes += ent.total_bytes;
        rl_fwd_q4_1_snapshots.push_back(std::move(ent));
    }

    // Persistent KV/sched suspension state across consecutive do_step=0 Baton backward segments
    bool rl_baton_kv_suspended_tgt = false;
    bool rl_baton_kv_suspended_dft = false;

    void ensure_rl_baton_kv_resumed() {
        if (!rl_baton_kv_suspended_tgt && !rl_baton_kv_suspended_dft) return;
        rl_teacher_pfx.clear();
        if (rl_baton_kv_suspended_tgt) {
            llama_resume_after_rl_baton(ctx_tgt);
            batch.view = common_batch(ctx_tgt);
            rl_baton_kv_suspended_tgt = false;
        }
        if (rl_baton_kv_suspended_dft) {
            ctx_dft = spec_init ? spec_init->resume_context() : nullptr;
            params_base.speculative.draft.ctx_dft = ctx_dft;
            if (ctx_dft) {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            }
            rl_baton_kv_suspended_dft = false;
        }
        for (auto & s : slots) {
            s.ctx_dft = ctx_dft;
            s.mem.init(ctx_tgt, ctx_dft);
            s.spec = spec.get();
        }
        SRV_INF("%s", "[rl-baton] resumed idle KV/sched after Baton backward\n");
    }

    void maybe_suspend_idle_kv_for_rl_baton() {
        bool any_active_slot = false;
        for (const auto & s : slots) {
            if (s.is_processing()) { any_active_slot = true; break; }
        }
        if (rl_baton_kv_suspended_tgt || any_active_slot) return;
        llama_adapter_lora_evict_all_idle_ondemand();
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_t gpu_dev = nullptr;
        for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
            ggml_backend_dev_t dev_i = ggml_backend_dev_get(di);
            if (dev_i && ggml_backend_dev_type(dev_i) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_dev = dev_i;
                ggml_backend_dev_memory(dev_i, &free_b, &total_b);
                break;
            }
        }
        const size_t suspend_thresh = (total_b > (40ULL << 30)) ? (4096ULL << 20) : (5120ULL << 20);
        if (total_b > 0 && free_b < suspend_thresh) {
            clear_all_caches_for_rl();
            if (spec_init && spec && ctx_dft) {
                spec.reset();
                spec_init->suspend_context();
                ctx_dft = nullptr;
                params_base.speculative.draft.ctx_dft = nullptr;
                rl_baton_kv_suspended_dft = true;
            }
            llama_suspend_for_rl_baton(ctx_tgt);
            rl_baton_kv_suspended_tgt = true;
            for (auto & s : slots) {
                s.ctx_dft = nullptr;
                s.spec    = nullptr;
            }
            size_t free_after = 0, total_after = 0;
            if (gpu_dev) {
                ggml_backend_dev_memory(gpu_dev, &free_after, &total_after);
            }
            SRV_INF("[rl-baton] suspended idle KV/sched for Baton backward (free_vram=%.2f GiB -> %.2f GiB)\n",
                    (double) free_b / (1024.0 * 1024.0 * 1024.0),
                    (double) free_after / (1024.0 * 1024.0 * 1024.0));
        }
    }

    static uint64_t rl_hash_f32_fnv1a(const float * data, size_t n_floats) {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t * p = reinterpret_cast<const uint8_t *>(data);
        const size_t n_bytes = n_floats * sizeof(float);
        const size_t n_words = n_bytes / 8;
        for (size_t i = 0; i < n_words; ++i) {
            uint64_t w = 0;
            std::memcpy(&w, p + i * 8, 8);
            h ^= w;
            h *= 1099511628211ULL;
        }
        for (size_t i = n_words * 8; i < n_bytes; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    void clear_all_caches_for_rl() {
        rl_teacher_pfx.clear();
        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_clear();
                slot.preempt_checkpoints.clear();
                slot.preempt_tokens.clear();
                slot.preempt_tokens.shrink_to_fit();
                slot.spec_ckpt.clear();
            }
        }
        if (prompt_cache) {
            prompt_cache->states.clear();
        }
#if defined(__GLIBC__)
        // Immediately return freed PARTIAL_ONLY SWA checkpoint pages (~2.5-3.8 GiB) to the OS
        // before /rl/baton_step allocates 546 MiB h_grad_saved on tight-RAM VMs (#735).
        malloc_trim(0);
#endif
    }

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    // keeps the prompts for the next start, the idle slots included
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
        for (auto & s : slots) {
            s.async_mtmd.cancel();
        }
        flush_prompt_cache();

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage, also read by --moe-cache-fit as its margin
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && (params_base.fit_params || params_base.moe_cache_fit) && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        tok_think_end_1 = LLAMA_TOKEN_NULL;
        tok_think_end_2 = LLAMA_TOKEN_NULL;
        tok_think_end_3 = LLAMA_TOKEN_NULL;
        tok_think_end_4 = LLAMA_TOKEN_NULL;
        tok_think_end_5 = LLAMA_TOKEN_NULL;
        if (const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt)) {
            const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
            for (int vid = 0; vid < n_vocab_tgt; ++vid) {
                const char * txt = llama_vocab_get_text(vocab_tgt, vid);
                if (!txt) {
                    continue;
                }
                if (std::strcmp(txt, "[/THINK]") == 0) {
                    tok_think_end_1 = vid;
                } else if (std::strcmp(txt, "</think>") == 0) {
                    tok_think_end_2 = vid;
                } else if (std::strcmp(txt, "<|end_thought|>") == 0) {
                    tok_think_end_3 = vid;
                } else if (std::strcmp(txt, "<|eom|>") == 0) {
                    tok_think_end_4 = vid;
                } else if (std::strcmp(txt, "<|eot|>") == 0) {
                    tok_think_end_5 = vid;
                }
            }
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            const bool has_ckpts = params_base.n_ctx_checkpoints > 0;
            const auto is_supported = [has_ckpts](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
                       type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                       (type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && has_ckpts);
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                queue_tasks.pop_deferred_tasks(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);

            if (!params_base.cache_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_disk_max_size_mib < 0 ? 0 : params_base.cache_disk_max_size_mib);

                SRV_WRN("%s", "--cache-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_disk_path.empty()) {
                SRV_WRN("%s", "--cache-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema,
                /* prompt_hints          */ params_base.prompt_hints,
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

            res.push_back(info);
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // Zero-copy (<0.1 ms, 0 RAM memcpy) prefix cloning from an IDLE warm slot into an empty/lower-LCP slot:
    void try_donate_from_idle_slot(server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return;
        }
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return;
        }
        const int32_t n_have = are_lora_equal(slot.prompt.lora, task_loras)
            ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;
        server_slot * best_donor = nullptr;
        int32_t best_n_donor = 0;
        for (auto & other : slots) {
            if (other.is_processing() || other.id == slot.id || other.prompt.n_tokens() <= 0) {
                continue;
            }
            if (!are_lora_equal(other.prompt.lora, task_loras)) {
                continue;
            }
            const int32_t n_donor = other.prompt.get_shareable_prefix(task.tokens, share_prompt_exact);
            if (n_donor >= (int32_t) task.tokens.size()) {
                continue;
            }
            if (n_donor < n_have + std::max<int32_t>(512, slot_sched.n_donor_min)) {
                continue;
            }
            if (n_donor > best_n_donor) {
                best_n_donor = n_donor;
                best_donor   = &other;
            }
        }
        if (best_donor != nullptr) {
            SLT_INF(slot, "zero-copy sharing %d prefix tokens from idle slot %d (n_have = %d, donor_tokens = %d)\n",
                    best_n_donor, best_donor->id, n_have, best_donor->prompt.n_tokens());
            best_donor->copy_prefix_to(slot, best_n_donor, share_prompt_exact);
        }
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, clear ONLY if saved!
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing() && slot.prompt.n_tokens() > 0) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                const bool saved = slot.prompt_save(*prompt_cache);
                if (saved) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();

                    if (params_base.kv_unified) {
                        // [TAG_IDLE_SLOT_CLEAR] — NEVER clear an idle warm slot unless prompt_save() succeeded!
                        slot.prompt_clear();
                    }
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        if (slot.prompt.n_tokens() > 0) {
            slot.prompt_save(*prompt_cache);
        }

        const auto lora = get_task_lora(task);
        const bool cache_has_better = prompt_cache->has_better(slot.prompt, task.tokens, lora, slot.n_ctx);

        if (cache_has_better) {
            if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                slot.prompt_clear();

                const bool has_guaranteed_per_slot_kv =
                    params_base.kv_unified_per_slot > 0 &&
                    (int64_t) llama_n_ctx(ctx_tgt) >= (int64_t) slots.size() * (int64_t) params_base.kv_unified_per_slot;
                if (params_base.kv_unified && params_base.cache_idle_slots && !has_guaranteed_per_slot_kv &&
                    prompt_cache->has_better(slot.prompt, task.tokens, lora, slot.n_ctx)) {
                    cache_idle_slots(slot.id);

                    SLT_INF(slot, "%s", "retrying prompt restore after clearing saved idle slots\n");

                    if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                        slot.prompt_clear();
                    }
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));
        slot.t_task_launched_us = ggml_time_us();

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens || slot.task->params.rl_logprobs) {
            slot.generated_tokens.push_back(result.tok);
        }
        if (slot.task->params.rl_logprobs) {
            slot.rl_lp_pol.push_back(result.rl_lp_pol);
            slot.rl_lp_smp.push_back(result.rl_lp_smp);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk,
        // except for /rl/rollout (rl_logprobs=true) which emits full comp_ids/text in the terminal 'done' event
        if (slot.task->params.stream && !slot.task->params.rl_logprobs) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;
        res->rl_logprobs           = slot.task->params.rl_logprobs;
        res->rl_lora_version       = get_rl_lora_version();
        if (slot.task->params.rl_logprobs) {
            const int32_t n_snap_toks = slot.prompt.n_tokens();
            if (n_snap_toks > 0) {
                std::vector<llama_token> snap_ids((size_t)n_snap_toks);
                for (int32_t ti = 0; ti < n_snap_toks; ++ti) {
                    snap_ids[(size_t)ti] = slot.prompt.tokens[ti];
                }
                bool slot_has_lora = false;
                for (const auto & ad : slot.lora) {
                    if (ad.ptr && std::isfinite(ad.scale) && ad.scale != 0.0f) {
                        slot_has_lora = true;
                        break;
                    }
                }
                record_rl_fwd_q4_1_snapshot(
                    slot.id, snap_ids, slot.rl_mm_sigs, slot_has_lora, res->rl_lora_version, /*prefer_existing=*/false);
            }
            res->rl_lp_pol = std::move(slot.rl_lp_pol);
            res->rl_lp_smp = std::move(slot.rl_lp_smp);
        }

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max, bool is_user_start = false) {
        const int id_task = slot.task->id;
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
        std::shared_ptr<common_prompt_checkpoint> recycled_ckpt;

        // Deduplicate intra-turn non-user-start (near_prompt_end / turn-tail) checkpoints from the same id_task
        // within checkpoint_min_step BEFORE checking n_ctx_checkpoints capacity (#1123 Bug B).
        if (!is_user_start) {
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                const auto & cur = **it;
                if (cur.id_task == id_task && !cur.is_user_start &&
                    cur.n_tokens + params_base.checkpoint_min_step > n_tokens_new) {
                    SLT_TRC(slot, "superseding intra-turn tail checkpoint (n_tokens = %" PRId64 " -> %" PRId64 ")\n",
                            cur.n_tokens, n_tokens_new);
                    auto victim = std::move(*it);
                    it = slot.prompt.checkpoints.erase(it);
                    if (!recycled_ckpt && victim.use_count() == 1) {
                        recycled_ckpt = std::const_pointer_cast<common_prompt_checkpoint>(std::move(victim));
                    }
                } else {
                    ++it;
                }
            }
        }

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    auto victim = std::move(*it);
                    it = slot.prompt.checkpoints.erase(it);
                    if (!recycled_ckpt && victim.use_count() == 1) {
                        recycled_ckpt = std::const_pointer_cast<common_prompt_checkpoint>(std::move(victim));
                    }
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed; recycle unshared buffer capacity in-place
            // to avoid repeated 118 MiB munmap/mmap + 30K kernel soft page faults per checkpoint.
            auto victim = std::move(slot.prompt.checkpoints.front());
            slot.prompt.checkpoints.pop_front();

            SLT_TRC(slot, "recycling old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    victim->pos_min, victim->pos_max, victim->n_tokens, (float) victim->size() / 1024 / 1024);

            if (!recycled_ckpt && victim.use_count() == 1) {
                recycled_ckpt = std::const_pointer_cast<common_prompt_checkpoint>(std::move(victim));
            }
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    auto victim = std::move(*it);
                    it = slot.prompt.checkpoints.erase(it);
                    if (!recycled_ckpt && victim.use_count() == 1) {
                        recycled_ckpt = std::const_pointer_cast<common_prompt_checkpoint>(std::move(victim));
                    }
                } else {
                    ++it;
                }
            }
        }

        // Server-wide checkpoint RAM cap + live /proc/meminfo MemAvailable floor (#1251 / #1252)
        {
            static const size_t env_max_ckpt_bytes = []() -> size_t {
                int64_t mib = 2560;
                if (const char * e = std::getenv("LLAMA_MAX_CKPT_RAM_MIB"); e && e[0]) {
                    mib = std::max<int64_t>(0, std::atoll(e));
                }
                return (size_t) mib * 1024ull * 1024ull;
            }();
            static const int64_t env_min_avail_mib = []() -> int64_t {
                int64_t mib = 0;
                if (const char * e = std::getenv("LLAMA_CKPT_MIN_AVAIL_MIB"); e && e[0]) {
                    mib = std::max<int64_t>(0, std::atoll(e));
                }
                return mib;
            }();
            auto read_mem_avail_mib = []() -> int64_t {
#ifdef __linux__
                std::ifstream mf("/proc/meminfo");
                std::string k;
                int64_t val_kb = -1;
                std::string unit;
                while (mf >> k >> val_kb >> unit) {
                    if (k == "MemAvailable:") {
                        return val_kb / 1024;
                    }
                }
#endif
                return INT64_MAX;
            };
            size_t total_bytes   = 0;
            size_t max_one_bytes = 0;
            for (const auto & s : slots) {
                for (const auto & cp : s.prompt.checkpoints) {
                    if (cp) {
                        const size_t sz = cp->size();
                        total_bytes += sz;
                        if (sz > max_one_bytes) {
                            max_one_bytes = sz;
                        }
                    }
                }
            }
            const size_t est_one = max_one_bytes > 0 ? max_one_bytes : (128ull * 1024ull * 1024ull);
            auto evict_one_global = [&](bool allow_last) -> bool {
                server_slot * best_s = nullptr;
                int64_t best_tok = INT64_MAX;
                for (auto & s : slots) {
                    if (s.prompt.checkpoints.empty()) {
                        continue;
                    }
                    if (!allow_last && s.prompt.checkpoints.size() <= 1 && &s != &slot) {
                        continue;
                    }
                    const int64_t nt = s.prompt.checkpoints.front()->n_tokens;
                    if (nt < best_tok) {
                        best_tok = nt;
                        best_s = &s;
                    }
                }
                if (!best_s) {
                    return false;
                }
                auto victim = std::move(best_s->prompt.checkpoints.front());
                const size_t vsz = victim ? victim->size() : 0;
                best_s->prompt.checkpoints.pop_front();
                if (total_bytes >= vsz) {
                    total_bytes -= vsz;
                }
                if (!recycled_ckpt && victim && victim.use_count() == 1) {
                    recycled_ckpt = std::const_pointer_cast<common_prompt_checkpoint>(std::move(victim));
                }
                return true;
            };
            while (env_max_ckpt_bytes > 0 && (total_bytes + (recycled_ckpt ? 0 : est_one)) > env_max_ckpt_bytes) {
                if (!evict_one_global(false) && !evict_one_global(true)) {
                    break;
                }
            }
            if (env_min_avail_mib > 0 && !recycled_ckpt) {
                while (read_mem_avail_mib() < env_min_avail_mib) {
                    if (!evict_one_global(false) && !evict_one_global(true)) {
                        break;
                    }
                    if (recycled_ckpt) {
                        break;
                    }
                }
                if (!recycled_ckpt && read_mem_avail_mib() < env_min_avail_mib) {
                    SLT_WRN(slot, "skipping checkpoint allocation at n_tokens = %" PRId64 " because MemAvailable < %" PRId64 " MiB\n",
                            n_tokens_new, env_min_avail_mib);
                    return;
                }
            }
        }

        auto ckpt = recycled_ckpt ? std::move(recycled_ckpt) : std::make_shared<common_prompt_checkpoint>();
        ckpt->data_spec.clear();
        auto & cur = *ckpt;

        cur.id_task = id_task;
        cur.is_user_start = is_user_start;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    auto donor = find_donor(*slot, task);
                    if (donor.id_slot != -1) {
                        server_slot & slot_donor_chk = *get_slot_by_id(donor.id_slot);
                        if (!slot_donor_chk.is_processing()) {
                            SLT_INF(*slot, "zero-copy sharing %d prefix tokens from idle donor slot %d (donor_tokens = %d)\n",
                                    donor.n_tokens, slot_donor_chk.id, slot_donor_chk.prompt.n_tokens());
                            slot_donor_chk.copy_prefix_to(*slot, donor.n_tokens, share_prompt_exact);
                            donor = {};
                        }
                    } else {
                        try_donate_from_idle_slot(*slot, task);
                    }

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                        slot->prompt.lora   = slot->lora;
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    clear_rl_fwd_q4_1_snapshots();
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_LORA_INIT:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        ensure_rl_baton_kv_resumed();
                        const auto & p = task.rl_payload;
                        const int32_t  r_att = p.value("r_att", 32);
                        const int32_t  r_ffn = p.value("r_ffn", r_att);
                        const int32_t  r_exp = p.value("r_exp", 0);
                        const float    alpha = p.value("alpha", (float) std::max({r_att, r_ffn, r_exp}));
                        const uint64_t seed  = p.value("seed",  (uint64_t) 0);
                        const float    scale = p.value("scale", 1.0f);
                        const std::string dt_s = p.value("dtype", std::string("f16"));
                        const ggml_type dtype = (dt_s == "f32") ? GGML_TYPE_F32 : GGML_TYPE_F16;

                        // Replace existing mutable RL LoRA if already created
                        if (rl_lora_idx >= 0 && (size_t) rl_lora_idx < params_base.lora_adapters.size()) {
                            llama_adapter_lora * old_ptr = params_base.lora_adapters[rl_lora_idx].ptr;
                            params_base.lora_adapters[rl_lora_idx].ptr   = nullptr;
                            params_base.lora_adapters[rl_lora_idx].scale = 0.0f;
                            std::vector<common_adapter_lora_info> empty_loras;
                            common_set_adapter_lora(ctx_tgt, empty_loras);
                            if (old_ptr) {
                                llama_adapter_lora_free(old_ptr);
                            }
                        }

                        llama_adapter_lora * adapter = llama_adapter_lora_init_rl_ext(model_tgt, r_att, r_ffn, r_exp, alpha, seed, dtype);
                        if (!adapter) {
                            throw std::runtime_error("llama_adapter_lora_init_rl_ext failed");
                        }

                        common_adapter_lora_info info;
                        info.path  = "<rl-mutable-lora>";
                        info.scale = scale;
                        info.ptr   = adapter;
                        if (rl_lora_idx >= 0 && (size_t) rl_lora_idx < params_base.lora_adapters.size()) {
                            params_base.lora_adapters[rl_lora_idx] = info;
                        } else {
                            rl_lora_idx = (int) params_base.lora_adapters.size();
                            params_base.lora_adapters.push_back(info);
                        }
                        for (auto & s : slots) { s.lora = params_base.lora_adapters; }
                        common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                        clear_rl_fwd_q4_1_snapshots();
                        clear_all_caches_for_rl();

                        uint64_t n_tensors = 0, n_params = 0, n_bytes = 0;
                        llama_adapter_lora_get_stats(adapter, &n_tensors, &n_params, &n_bytes);
                        res->data = json {
                            {"ok",           true},
                            {"lora_id",      rl_lora_idx},
                            {"lora_version", llama_adapter_lora_get_version(adapter)},
                            {"alpha",        llama_adapter_lora_get_alpha(adapter)},
                            {"scale",        scale},
                            {"n_tensors",    n_tensors},
                            {"n_params",     n_params},
                            {"vram_mib",     (double) n_bytes / (1024.0 * 1024.0)},
                        };
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_LORA_LOAD:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    std::string tmp_b64_path;
                    struct tmp_guard {
                        std::string & p;
                        ~tmp_guard() {
                            if (!p.empty()) {
                                std::error_code ec;
                                std::filesystem::remove(p, ec);
                            }
                        }
                    } guard{tmp_b64_path};
                    try {
                        ensure_rl_baton_kv_resumed();
                        const auto & p = task.rl_payload;
                        std::string path = p.value("path", std::string(""));
                        if (p.contains("gguf_b64") && p.at("gguf_b64").is_string() && !p.at("gguf_b64").get<std::string>().empty()) {
                            auto raw = rl_base64_decode(p.at("gguf_b64").get<std::string>());
                            if (raw.empty()) {
                                throw std::runtime_error("empty gguf_b64 in /rl/lora/load");
                            }
                            tmp_b64_path = (std::filesystem::temp_directory_path() /
                                ("llama_rl_lora_" + std::to_string(ggml_time_us()) + "_" + std::to_string(task.id) + ".gguf")).string();
                            std::ofstream ofs(tmp_b64_path, std::ios::binary);
                            if (!ofs) {
                                throw std::runtime_error("failed to write temp LoRA GGUF: " + tmp_b64_path);
                            }
                            ofs.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize) raw.size());
                            ofs.close();
                            if (!ofs) {
                                throw std::runtime_error("short write on temp LoRA GGUF: " + tmp_b64_path);
                            }
                            path = tmp_b64_path;
                        }
                        if (path.empty()) {
                            throw std::runtime_error("/rl/lora/load requires 'path' or 'gguf_b64'");
                        }
                        const bool has_scale   = p.contains("scale");
                        const float scale      = has_scale ? p.at("scale").get<float>() : 1.0f;

                        if (rl_lora_idx >= 0 && (size_t) rl_lora_idx < params_base.lora_adapters.size() && params_base.lora_adapters[rl_lora_idx].ptr) {
                            auto * adapter = params_base.lora_adapters[rl_lora_idx].ptr;
                            if (!llama_adapter_lora_reload_inplace(adapter, path.c_str())) {
                                throw std::runtime_error("llama_adapter_lora_reload_inplace failed for " + path);
                            }
                            if (has_scale) {
                                params_base.lora_adapters[rl_lora_idx].scale = scale;
                                for (auto & s : slots) { s.lora = params_base.lora_adapters; }
                                common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                            }
                            clear_rl_fwd_q4_1_snapshots();
                            clear_all_caches_for_rl();
                            res->data = json {
                                {"ok",           true},
                                {"inplace",      true},
                                {"lora_id",      rl_lora_idx},
                                {"lora_version", llama_adapter_lora_get_version(adapter)},
                                {"alpha",        llama_adapter_lora_get_alpha(adapter)},
                                {"scale",        params_base.lora_adapters[rl_lora_idx].scale},
                            };
                        } else {
                            // First load when /rl/lora/init wasn't called yet
                            auto * adapter = llama_adapter_lora_init(model_tgt, path.c_str());
                            if (!adapter) {
                                throw std::runtime_error("llama_adapter_lora_init failed for " + path);
                            }
                            common_adapter_lora_info info;
                            info.path  = path;
                            info.scale = scale;
                            info.ptr   = adapter;
                            rl_lora_idx = (int) params_base.lora_adapters.size();
                            params_base.lora_adapters.push_back(info);
                            for (auto & s : slots) { s.lora = params_base.lora_adapters; }
                            common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                            clear_rl_fwd_q4_1_snapshots();
                            clear_all_caches_for_rl();
                            res->data = json {
                                {"ok",           true},
                                {"inplace",      false},
                                {"lora_id",      rl_lora_idx},
                                {"lora_version", llama_adapter_lora_get_version(adapter)},
                                {"alpha",        llama_adapter_lora_get_alpha(adapter)},
                                {"scale",        scale},
                            };
                        }
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_LORA_EXPORT:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        const auto & p = task.rl_payload;
                        const std::string path = p.at("path").get<std::string>();
                        if (rl_lora_idx < 0 || (size_t) rl_lora_idx >= params_base.lora_adapters.size() || !params_base.lora_adapters[rl_lora_idx].ptr) {
                            throw std::runtime_error("no active RL LoRA adapter initialized");
                        }
                        auto * adapter = params_base.lora_adapters[rl_lora_idx].ptr;
                        if (!llama_adapter_lora_export_gguf(adapter, path.c_str())) {
                            throw std::runtime_error("llama_adapter_lora_export_gguf failed for " + path);
                        }
                        uint64_t fbytes = 0;
                        if (std::filesystem::exists(path)) {
                            fbytes = (uint64_t) std::filesystem::file_size(path);
                        }
                        res->data = json {
                            {"ok",           true},
                            {"path",         path},
                            {"lora_version", llama_adapter_lora_get_version(adapter)},
                            {"bytes",        fbytes},
                        };
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_STEERING_SET:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        const auto & p = task.rl_payload;
                        if (!p.contains("vectors") || p.at("vectors").empty()) {
                            llama_set_adapter_cvec(ctx_tgt, nullptr, 0, 0, -1, -1);
                            res->data = json {{"ok", true}, {"cleared", true}};
                        } else {
                            const int32_t n_embd  = llama_model_n_embd(model_tgt);
                            const int32_t n_layer = llama_model_n_layer(model_tgt);
                            std::vector<float> buf((size_t)(n_layer - 1) * (size_t)n_embd, 0.0f);
                            int32_t il_min = n_layer, il_max = 0;
                            for (auto it = p.at("vectors").begin(); it != p.at("vectors").end(); ++it) {
                                const int32_t il = std::stoi(it.key());
                                if (il < 1 || il >= n_layer) {
                                    throw std::runtime_error("steering layer index out of range [1, n_layer-1]: " + it.key());
                                }
                                auto bytes = rl_base64_decode(it.value().get<std::string>());
                                if (bytes.size() != (size_t) n_embd * sizeof(float)) {
                                    throw std::runtime_error("steering vector byte length mismatch at layer " + it.key());
                                }
                                std::memcpy(buf.data() + (size_t)(il - 1) * (size_t)n_embd, bytes.data(), bytes.size());
                                il_min = std::min(il_min, il);
                                il_max = std::max(il_max, il);
                            }
                            if (llama_set_adapter_cvec(ctx_tgt, buf.data(), buf.size(), n_embd, il_min, il_max) != 0) {
                                throw std::runtime_error("llama_set_adapter_cvec failed");
                            }
                            res->data = json {{"ok", true}, {"il_start", il_min}, {"il_end", il_max}};
                        }
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_TEACHER_LP:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    const int64_t t0 = ggml_time_us();
                    try {
                        const auto & p = task.rl_payload;
                        const auto ids = p.at("ids").get<std::vector<llama_token>>();
                        if (ids.size() < 2) {
                            throw std::runtime_error("ids must have length >= 2");
                        }
                        const size_t N = ids.size() - 1;
                        std::vector<uint8_t> mask;
                        if (p.contains("train_mask_b64")) {
                            mask = rl_base64_decode(p.at("train_mask_b64").get<std::string>());
                        } else if (p.contains("train_mask")) {
                            const auto mv = p.at("train_mask").get<std::vector<int>>();
                            mask.resize(mv.size());
                            for (size_t i = 0; i < mv.size(); ++i) mask[i] = mv[i] ? 1 : 0;
                        } else {
                            mask.assign(N, 1);
                        }
                        if (mask.size() != N) {
                            throw std::runtime_error("train_mask length must equal len(ids) - 1");
                        }

                        const bool use_lora = p.value("use_lora", false);
                        const int32_t leg_req = p.value("leg_len", 512);
                        const int32_t leg_len = std::max<int32_t>(1, std::min<int32_t>(leg_req, (int32_t) llama_n_ubatch(ctx_tgt)));

                        // Guard against concurrent rollout slot interference & active slot-0 KV/GDN wipe:
                        // refuse with HTTP 409 if any rollout slot is actively generating (unless explicitly
                        // overridden), and ALWAYS pick an idle slot rather than blindly clearing slots[0].
                        bool any_slot_active = false;
                        ensure_rl_baton_kv_resumed();
                        int  idle_slot_idx   = -1;
                        for (size_t si = 0; si < slots.size(); ++si) {
                            if (slots[si].is_processing()) {
                                any_slot_active = true;
                            } else {
                                if (rl_teacher_pfx.seq_id >= 0 && slots[si].id == rl_teacher_pfx.seq_id) {
                                    idle_slot_idx = (int) si;
                                } else if (idle_slot_idx < 0) {
                                    idle_slot_idx = (int) si;
                                }
                            }
                        }
                        if (any_slot_active && !p.value("allow_concurrent_with_active_slots", false)) {
                            res->data = json {
                                {"ok",          false},
                                {"http_status", 409},
                                {"error",       "refusing /rl/teacher_lp while rollout slots are actively generating"},
                            };
                            queue_results.send(std::move(res));
                            break;
                        }
                        if (!slots.empty() && idle_slot_idx < 0) {
                            res->data = json {
                                {"ok",          false},
                                {"http_status", 409},
                                {"error",       "no idle slot available for /rl/teacher_lp"},
                            };
                            queue_results.send(std::move(res));
                            break;
                        }

                        const llama_seq_id seq_id = (idle_slot_idx >= 0) ? (llama_seq_id) slots[idle_slot_idx].id : 0;
                        if (idle_slot_idx >= 0) {
                            // Clear slot prompt metadata WITHOUT calling mem.seq_rm(id, -1, -1) yet so rl_teacher_pfx can reuse seq_id KV!
                            slots[idle_slot_idx].prompt.clear();
                            slots[idle_slot_idx].rl_mm_sigs.clear();
                            slots[idle_slot_idx].shares_cells = false;
                        }

                        // Configure LoRA (NO_LORA when use_lora=false) and disable backend sampler on seq 0
                        auto saved_loras = params_base.lora_adapters;
                        if (!use_lora) {
                            std::vector<common_adapter_lora_info> no_loras;
                            common_set_adapter_lora(ctx_tgt, no_loras);
                        } else {
                            common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                        }
                        llama_set_sampler(ctx_tgt, seq_id, nullptr);

                        // Optional temporary steering vectors for this teacher scoring call
                        bool temp_steer = false;
                        if (p.contains("steering_vectors") && !p.at("steering_vectors").empty()) {
                            const int32_t n_embd  = llama_model_n_embd(model_tgt);
                            const int32_t n_layer = llama_model_n_layer(model_tgt);
                            std::vector<float> sbuf((size_t)(n_layer - 1) * (size_t)n_embd, 0.0f);
                            int32_t il_min = n_layer, il_max = 0;
                            for (auto it = p.at("steering_vectors").begin(); it != p.at("steering_vectors").end(); ++it) {
                                const int32_t il = std::stoi(it.key());
                                auto bytes = rl_base64_decode(it.value().get<std::string>());
                                if (il >= 1 && il < n_layer && bytes.size() == (size_t) n_embd * sizeof(float)) {
                                    std::memcpy(sbuf.data() + (size_t)(il - 1) * (size_t)n_embd, bytes.data(), bytes.size());
                                    il_min = std::min(il_min, il);
                                    il_max = std::max(il_max, il);
                                }
                            }
                            if (il_min <= il_max) {
                                llama_set_adapter_cvec(ctx_tgt, sbuf.data(), sbuf.size(), n_embd, il_min, il_max);
                                temp_steer = true;
                            }
                        }

                        const bool prev_lse = llama_get_rl_capture_lse(ctx_tgt);
                        llama_set_rl_capture_lse(ctx_tgt, true);

                        // Parse optional multimodal embedding spans (exact parity with /rl/rollout & /rl/baton_step!)
                        const int32_t n_embd_inp = llama_model_n_embd_inp(model_tgt);
                        std::vector<server_task::rl_mm_span_owned> mm_spans;
                        if (p.contains("mm_spans") && p.at("mm_spans").is_array()) {
                            for (const auto & sj : p.at("mm_spans")) {
                                server_task::rl_mm_span_owned sp;
                                sp.pos   = sj.at("pos").get<int32_t>();
                                sp.n_tok = sj.at("n_tok").get<int32_t>();
                                if (sp.n_tok <= 0) continue;
                                if (sj.contains("mm_id")) {
                                    rl_mm_cache_entry ent;
                                    const std::string mid = sj.at("mm_id").get<std::string>();
                                    const int32_t mm_off = sj.value("mm_off", 0);
                                    if (!rl_mm_cache_get(mid, ent) || mm_off < 0 || mm_off + sp.n_tok > ent.n_tok || ent.n_embd != n_embd_inp) {
                                        throw std::runtime_error("mm_id not found or shape mismatch in /rl/teacher_lp: " + mid);
                                    }
                                    sp.hash = ent.hash ^ ((uint64_t) mm_off * 1099511628211ULL);
                                    const float * src = ent.embd->data() + (size_t) mm_off * (size_t) n_embd_inp;
                                    sp.embd.assign(src, src + (size_t) sp.n_tok * (size_t) n_embd_inp);
                                } else {
                                    auto raw = rl_base64_decode(sj.at("embd_f32_b64").get<std::string>());
                                    if (raw.size() != (size_t) sp.n_tok * (size_t) n_embd_inp * sizeof(float)) {
                                        throw std::runtime_error("mm_spans embd_f32_b64 size mismatch in /rl/teacher_lp");
                                    }
                                    sp.embd.resize((size_t) sp.n_tok * (size_t) n_embd_inp);
                                    std::memcpy(sp.embd.data(), raw.data(), raw.size());
                                    sp.hash = rl_hash_f32_fnv1a(sp.embd.data(), sp.embd.size());
                                }
                                mm_spans.push_back(std::move(sp));
                            }
                            std::sort(mm_spans.begin(), mm_spans.end(),
                                [](const auto & a, const auto & b) { return a.pos < b.pos; });
                        }

                        // Build sorted mm_sigs & find first_masked_pos (strictly <= P_hit so all masked positions produce logits!)
                        std::vector<server_slot::rl_mm_sig> cur_mm_sigs;
                        cur_mm_sigs.reserve(mm_spans.size());
                        for (const auto & sp : mm_spans) {
                            cur_mm_sigs.push_back(server_slot::rl_mm_sig{ sp.pos, sp.n_tok, sp.hash });
                        }
                        size_t first_masked_pos = N;
                        for (size_t i = 0; i < N; ++i) {
                            if (mask[i] != 0) { first_masked_pos = i; break; }
                        }

                        // Attempt LCP prefix reuse on seq_id (direct trim OR PARTIAL_ONLY SWA checkpoint restore + trim)
                        auto * mem = llama_get_memory(ctx_tgt);
                        size_t P_hit = 0;
                        std::vector<rl_teacher_pfx_ckpt> active_ckpts;
                        const uint64_t cur_lora_ver = get_rl_lora_version();
                        if (!temp_steer &&
                            rl_teacher_pfx.seq_id == seq_id &&
                            !rl_teacher_pfx.has_steer &&
                            rl_teacher_pfx.use_lora == use_lora &&
                            rl_teacher_pfx.lora_version == cur_lora_ver &&
                            !rl_teacher_pfx.ids.empty() &&
                            N > 1 &&
                            llama_memory_seq_pos_max(mem, seq_id) == (llama_pos)(rl_teacher_pfx.ids.size() - 1)) {
                            size_t lcp = std::min({ rl_teacher_pfx.ids.size(), first_masked_pos, N - 1 });
                            size_t mi = 0;
                            while (mi < lcp && ids[mi] == rl_teacher_pfx.ids[mi]) ++mi;
                            lcp = mi;
                            // Clamp lcp at earliest mm_span divergence
                            size_t ia = 0, ib = 0;
                            while (ia < rl_teacher_pfx.mm_sigs.size() && (size_t) rl_teacher_pfx.mm_sigs[ia].pos < lcp &&
                                   ib < cur_mm_sigs.size() && (size_t) cur_mm_sigs[ib].pos < lcp) {
                                if (rl_teacher_pfx.mm_sigs[ia].pos   == cur_mm_sigs[ib].pos &&
                                    rl_teacher_pfx.mm_sigs[ia].n_tok == cur_mm_sigs[ib].n_tok &&
                                    rl_teacher_pfx.mm_sigs[ia].hash  == cur_mm_sigs[ib].hash) {
                                    ++ia; ++ib;
                                } else {
                                    lcp = std::min<size_t>(lcp, (size_t) std::min(rl_teacher_pfx.mm_sigs[ia].pos, cur_mm_sigs[ib].pos));
                                    break;
                                }
                            }
                            if (ia < rl_teacher_pfx.mm_sigs.size() && (size_t) rl_teacher_pfx.mm_sigs[ia].pos < lcp) {
                                lcp = std::min<size_t>(lcp, (size_t) rl_teacher_pfx.mm_sigs[ia].pos);
                            }
                            if (ib < cur_mm_sigs.size() && (size_t) cur_mm_sigs[ib].pos < lcp) {
                                lcp = std::min<size_t>(lcp, (size_t) cur_mm_sigs[ib].pos);
                            }
                            // Never split an mm_span at lcp
                            for (const auto & sp : mm_spans) {
                                if ((size_t) sp.pos < lcp && lcp < (size_t)(sp.pos + sp.n_tok)) {
                                    lcp = (size_t) sp.pos;
                                    break;
                                }
                            }
                            if (lcp > 0) {
                                const llama_pos pos_min_cur = llama_memory_seq_pos_min(mem, seq_id);
                                const bool swa_covers_lcp = (n_swa <= 0) ||
                                    (pos_min_cur >= 0 && pos_min_cur <= std::max<llama_pos>(0, (llama_pos) lcp - n_swa));
                                if (swa_covers_lcp && llama_memory_seq_rm(mem, seq_id, (llama_pos) lcp, -1)) {
                                    P_hit = lcp;
                                    for (const auto & ck : rl_teacher_pfx.ckpts) {
                                        if ((size_t) ck.n_tokens <= P_hit) active_ckpts.push_back(ck);
                                    }
                                } else {
                                    // Hybrid SWA evicted earlier positions: restore highest PARTIAL_ONLY checkpoint <= lcp, then trim Global KV!
                                    for (auto it = rl_teacher_pfx.ckpts.rbegin(); it != rl_teacher_pfx.ckpts.rend(); ++it) {
                                        if ((size_t) it->n_tokens <= lcp && !it->swa_data.empty()) {
                                            const size_t n_set = llama_state_seq_set_data_ext(
                                                ctx_tgt, it->swa_data.data(), it->swa_data.size(),
                                                seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                            const bool rm_ok = (n_set == it->swa_data.size()) ? llama_memory_seq_rm(mem, seq_id, (llama_pos) it->n_tokens, -1) : false;
                                            if (rm_ok) {
                                                P_hit = (size_t) it->n_tokens;
                                                for (const auto & ck : rl_teacher_pfx.ckpts) {
                                                    if ((size_t) ck.n_tokens <= P_hit) active_ckpts.push_back(ck);
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (P_hit == 0) {
                            llama_memory_seq_rm(mem, seq_id, -1, -1);
                            rl_teacher_pfx.clear();
                            active_ckpts.clear();
                        }

                        // Plan PARTIAL_ONLY SWA checkpoints at pure-prompt boundary (first_masked_pos) + 16K milestones (max 4 ckpts)
                        std::vector<size_t> ckpt_targets;
                        if (!temp_steer) {
                            auto inside_mm = [&](size_t pos) -> bool {
                                for (const auto & sp : mm_spans) {
                                    if ((size_t) sp.pos < pos && pos < (size_t)(sp.pos + sp.n_tok)) return true;
                                }
                                return false;
                            };
                            auto has_ckpt_at = [&](size_t pos) -> bool {
                                for (const auto & ck : active_ckpts) if ((size_t) ck.n_tokens == pos) return true;
                                return false;
                            };
                            for (size_t mp = 16384; mp < first_masked_pos && ckpt_targets.size() < 3; mp += 16384) {
                                if (mp > P_hit && !inside_mm(mp) && !has_ckpt_at(mp)) ckpt_targets.push_back(mp);
                            }
                            if (first_masked_pos > P_hit && first_masked_pos < N && !inside_mm(first_masked_pos) && !has_ckpt_at(first_masked_pos)) {
                                ckpt_targets.push_back(first_masked_pos);
                            }
                            std::sort(ckpt_targets.begin(), ckpt_targets.end());
                        }
                        size_t ckpt_tidx = 0;
                        auto maybe_save_ckpt = [&](size_t cur_s) {
                            while (ckpt_tidx < ckpt_targets.size() && ckpt_targets[ckpt_tidx] < cur_s) ++ckpt_tidx;
                            if (ckpt_tidx < ckpt_targets.size() && ckpt_targets[ckpt_tidx] == cur_s) {
                                const size_t sz = llama_state_seq_get_size_ext(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                if (sz > 0 && sz <= (512ULL << 20)) {
                                    rl_teacher_pfx_ckpt ck;
                                    ck.n_tokens = (int32_t) cur_s;
                                    ck.swa_data.resize(sz);
                                    const size_t got = llama_state_seq_get_data_ext(ctx_tgt, ck.swa_data.data(), sz, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                    if (got == sz) {
                                        if (active_ckpts.size() >= 4) active_ckpts.erase(active_ckpts.begin());
                                        active_ckpts.push_back(std::move(ck));
                                    }
                                }
                                ++ckpt_tidx;
                            }
                        };

                        const int32_t max_out = std::max<int32_t>(1, std::min<int32_t>(
                                (int32_t) params_base.n_outputs_max,
                                (int32_t) params_base.n_outputs_max_per_seq));
                        std::vector<float> out_lps;
                        llama_batch b = llama_batch_init(leg_len, 0, 1);
                        size_t mm_idx = 0;

                        auto cleanup_err = [&](const std::string & msg) {
                            llama_batch_free(b);
                            llama_set_rl_capture_lse(ctx_tgt, prev_lse);
                            if (temp_steer) llama_set_adapter_cvec(ctx_tgt, nullptr, 0, 0, -1, -1);
                            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
                            rl_teacher_pfx.clear();
                            common_set_adapter_lora(ctx_tgt, saved_loras);
                            throw std::runtime_error(msg);
                        };

                        for (size_t s = P_hit; s < N; ) {
                            while (mm_idx < mm_spans.size() && (size_t)(mm_spans[mm_idx].pos + mm_spans[mm_idx].n_tok) <= s) {
                                ++mm_idx;
                            }
                            if (mm_idx < mm_spans.size() && (size_t) mm_spans[mm_idx].pos == s) {
                                // Decode multimodal embedding span via b.embd (exact same as /rl/rollout!)
                                const auto & sp = mm_spans[mm_idx];
                                const size_t sp_end = std::min<size_t>(N, (size_t)(sp.pos + sp.n_tok));
                                size_t cur = s;
                                while (cur < sp_end) {
                                    int32_t chunk_n = (int32_t) std::min<size_t>((size_t) leg_len, sp_end - cur);
                                    std::vector<int32_t> q_rows;
                                    std::vector<llama_token> q_tgts;
                                    int32_t T = 0, n_out = 0;
                                    while (T < chunk_n) {
                                        const bool want = (mask[cur + (size_t) T] != 0);
                                        if (want && n_out >= max_out) break;
                                        if (want) {
                                            q_rows.push_back(T);
                                            q_tgts.push_back(ids[cur + (size_t) T + 1]);
                                            ++n_out;
                                        }
                                        ++T;
                                    }
                                    llama_batch eb = llama_batch_init(T, n_embd_inp, 1);
                                    std::memcpy(eb.embd, sp.embd.data() + (cur - (size_t) sp.pos) * (size_t) n_embd_inp,
                                                (size_t) T * (size_t) n_embd_inp * sizeof(float));
                                    for (int32_t j = 0; j < T; ++j) {
                                        eb.pos[j]      = (llama_pos)(cur + (size_t) j);
                                        eb.n_seq_id[j] = 1;
                                        eb.seq_id[j][0]= seq_id;
                                        eb.logits[j]   = (mask[cur + (size_t) j] != 0) ? 1 : 0;
                                    }
                                    eb.n_tokens = T;
                                    const int rc = llama_decode(ctx_tgt, eb);
                                    llama_batch_free(eb);
                                    if (rc != 0) {
                                        cleanup_err("llama_decode (embd) failed during /rl/teacher_lp with rc=" + std::to_string(rc));
                                    }
                                    if (!q_rows.empty()) {
                                        const size_t base = out_lps.size();
                                        out_lps.resize(base + q_rows.size());
                                        if (!llama_eval_rl_target_logprobs(ctx_tgt, q_rows.data(), q_tgts.data(), (int32_t) q_rows.size(), out_lps.data() + base)) {
                                            cleanup_err("llama_eval_rl_target_logprobs failed on embd span");
                                        }
                                    }
                                    cur += (size_t) T;
                                }
                                s = sp_end;
                                ++mm_idx;
                                maybe_save_ckpt(s);
                                continue;
                            }

                            size_t next_stop = (mm_idx < mm_spans.size()) ? std::min<size_t>(N, (size_t) mm_spans[mm_idx].pos) : N;
                            while (ckpt_tidx < ckpt_targets.size() && ckpt_targets[ckpt_tidx] <= s) ++ckpt_tidx;
                            if (ckpt_tidx < ckpt_targets.size()) {
                                next_stop = std::min(next_stop, ckpt_targets[ckpt_tidx]);
                            }
                            const size_t next_mm = next_stop;
                            std::vector<int32_t> q_rows;
                            std::vector<llama_token> q_tgts;
                            q_rows.reserve((size_t) std::min(leg_len, max_out));
                            q_tgts.reserve((size_t) std::min(leg_len, max_out));

                            int32_t T = 0;
                            int32_t n_out = 0;
                            while (T < leg_len && (s + (size_t) T) < next_mm) {
                                const bool want = (mask[s + (size_t) T] != 0);
                                if (want && n_out >= max_out) {
                                    break;
                                }
                                b.token[T]     = ids[s + (size_t) T];
                                b.pos[T]       = (llama_pos)(s + (size_t) T);
                                b.n_seq_id[T]  = 1;
                                b.seq_id[T][0] = seq_id;
                                b.logits[T]    = want ? 1 : 0;
                                if (want) {
                                    q_rows.push_back(T);
                                    q_tgts.push_back(ids[s + (size_t) T + 1]);
                                    ++n_out;
                                }
                                ++T;
                            }
                            b.n_tokens = T;
                            s += (size_t) T;

                            const int rc = llama_decode(ctx_tgt, b);
                            if (rc != 0) {
                                cleanup_err("llama_decode failed during /rl/teacher_lp with rc=" + std::to_string(rc));
                            }

                            if (!q_rows.empty()) {
                                const size_t base = out_lps.size();
                                out_lps.resize(base + q_rows.size());
                                if (!llama_eval_rl_target_logprobs(ctx_tgt, q_rows.data(), q_tgts.data(), (int32_t) q_rows.size(), out_lps.data() + base)) {
                                    cleanup_err("llama_eval_rl_target_logprobs failed");
                                }
                            }
                            maybe_save_ckpt(s);
                        }

                        llama_batch_free(b);
                        llama_set_rl_capture_lse(ctx_tgt, prev_lse);
                        if (temp_steer) {
                            llama_set_adapter_cvec(ctx_tgt, nullptr, 0, 0, -1, -1);
                            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
                            rl_teacher_pfx.clear();
                        } else {
                            // Retain seq_id KV + PARTIAL_ONLY SWA checkpoints for next /rl/teacher_lp LCP reuse!
                            rl_teacher_pfx.seq_id       = seq_id;
                            rl_teacher_pfx.use_lora     = use_lora;
                            rl_teacher_pfx.lora_version = cur_lora_ver;
                            rl_teacher_pfx.has_steer    = false;
                            rl_teacher_pfx.ids.assign(ids.begin(), ids.begin() + N);
                            rl_teacher_pfx.mm_sigs      = std::move(cur_mm_sigs);
                            rl_teacher_pfx.ckpts        = std::move(active_ckpts);
                            record_rl_fwd_q4_1_snapshot(
                                seq_id, rl_teacher_pfx.ids, rl_teacher_pfx.mm_sigs, use_lora, cur_lora_ver, /*prefer_existing=*/true);
                        }
                        common_set_adapter_lora(ctx_tgt, saved_loras);

                        const double elapsed_ms = (double)(ggml_time_us() - t0) / 1000.0;
                        res->data = json {
                            {"ok",                 true},
                            {"n_asst",             out_lps.size()},
                            {"use_lora",           use_lora},
                            {"lora_version",       get_rl_lora_version()},
                            {"prefix_cache_hits",  P_hit},
                            {"elapsed_ms",         elapsed_ms},
                            {"teacher_lp_f32_b64", rl_base64_encode(out_lps.data(), out_lps.size() * sizeof(float))},
                        };
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_BATON_STEP:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        const auto & p = task.rl_payload;
                        if (!p.contains("episodes") || !p.at("episodes").is_array() || p.at("episodes").empty()) {
                            throw std::runtime_error("episodes must be a non-empty array");
                        }

                        auto parse_f32_arr = [&](const json & obj, const char * b64_key, const char * arr_key, std::vector<float> & dst) {
                            if (obj.contains(b64_key) && obj.at(b64_key).is_string() && !obj.at(b64_key).get<std::string>().empty()) {
                                auto raw = rl_base64_decode(obj.at(b64_key).get<std::string>());
                                if (raw.size() % sizeof(float) != 0) throw std::runtime_error(std::string("bad byte len for ") + b64_key);
                                dst.resize(raw.size() / sizeof(float));
                                std::memcpy(dst.data(), raw.data(), raw.size());
                            } else if (obj.contains(arr_key) && obj.at(arr_key).is_array()) {
                                dst = obj.at(arr_key).get<std::vector<float>>();
                            }
                        };

                        struct owned_ep {
                            std::vector<int32_t> ids;
                            std::vector<uint8_t> mask;
                            std::vector<float>   lp_pol;
                            std::vector<float>   lp_smp;
                            std::vector<float>   adv;
                            std::vector<std::vector<uint8_t>> mm_bytes;
                            std::vector<std::shared_ptr<const std::vector<float>>> mm_shared;
                            std::vector<llama_rl_baton_mm_span> mm_spans;
                            std::vector<server_slot::rl_mm_sig> mm_sigs;
                        };
                        const auto & ep_arr = p.at("episodes");
                        std::vector<owned_ep> owned(ep_arr.size());
                        std::vector<llama_rl_baton_episode> c_eps(ep_arr.size());
                        int64_t total_active = 0;

                        for (size_t i = 0; i < ep_arr.size(); ++i) {
                            const auto & ej = ep_arr[i];
                            auto & oe = owned[i];
                            oe.ids = ej.at("ids").get<std::vector<int32_t>>();
                            if (oe.ids.size() < 2) throw std::runtime_error("episode ids must have len >= 2");
                            const size_t N = oe.ids.size() - 1;
                            if (ej.contains("train_mask_b64")) {
                                oe.mask = rl_base64_decode(ej.at("train_mask_b64").get<std::string>());
                            } else if (ej.contains("train_mask")) {
                                const auto mv = ej.at("train_mask").get<std::vector<int>>();
                                oe.mask.resize(mv.size());
                                for (size_t k = 0; k < mv.size(); ++k) oe.mask[k] = mv[k] ? 1 : 0;
                            } else {
                                oe.mask.assign(N, 1);
                            }
                            if (oe.mask.size() != N) throw std::runtime_error("train_mask len must equal len(ids)-1");
                            int32_t n_asst = 0;
                            for (auto m : oe.mask) if (m) ++n_asst;
                            total_active += n_asst;

                            parse_f32_arr(ej, "lp_pol_f32_b64", "lp_pol", oe.lp_pol);
                            parse_f32_arr(ej, "lp_smp_f32_b64", "lp_smp", oe.lp_smp);
                            parse_f32_arr(ej, "adv_f32_b64",    "adv",    oe.adv);

                            int32_t n_packed = 0;
                            if (!oe.adv.empty()) {
                                if ((int32_t)oe.adv.size() == n_asst && n_asst != (int32_t)N) n_packed = n_asst;
                                else if (oe.adv.size() == N) n_packed = 0;
                                else if ((int32_t)oe.adv.size() == n_asst) n_packed = n_asst;
                                else throw std::runtime_error("adv length must equal n_asst or len(ids)-1");
                            }

                            if (ej.contains("mm_spans") && ej.at("mm_spans").is_array()) {
                                const auto & mms = ej.at("mm_spans");
                                const int32_t n_embd_inp = llama_model_n_embd_inp(model_tgt);
                                oe.mm_bytes.reserve(mms.size());
                                oe.mm_shared.reserve(mms.size());
                                oe.mm_spans.reserve(mms.size());
                                for (const auto & sj : mms) {
                                    llama_rl_baton_mm_span sp{};
                                    sp.pos   = sj.at("pos").get<int32_t>();
                                    sp.n_tok = sj.at("n_tok").get<int32_t>();
                                    uint64_t sig_h = 0;
                                    if (sj.contains("mm_id")) {
                                        rl_mm_cache_entry ent;
                                        const std::string mid = sj.at("mm_id").get<std::string>();
                                        const int32_t mm_off = sj.value("mm_off", 0);
                                        if (!rl_mm_cache_get(mid, ent) || mm_off < 0 || mm_off + sp.n_tok > ent.n_tok || ent.n_embd != n_embd_inp) {
                                            throw std::runtime_error("mm_id not found or shape mismatch in /rl/baton_step: " + mid);
                                        }
                                        oe.mm_shared.push_back(ent.embd);
                                        sp.embd_f32 = oe.mm_shared.back()->data() + (size_t) mm_off * (size_t) n_embd_inp;
                                        sig_h = ent.hash ^ ((uint64_t) mm_off * 1099511628211ULL);
                                    } else if (sj.contains("embd_f32_b64")) {
                                        oe.mm_bytes.push_back(rl_base64_decode(sj.at("embd_f32_b64").get<std::string>()));
                                        sp.embd_f32 = reinterpret_cast<const float *>(oe.mm_bytes.back().data());
                                        if (sp.n_tok > 0 && oe.mm_bytes.back().size() == (size_t) sp.n_tok * (size_t) n_embd_inp * sizeof(float)) {
                                            sig_h = rl_hash_f32_fnv1a(sp.embd_f32, (size_t) sp.n_tok * (size_t) n_embd_inp);
                                        }
                                    } else if (sj.contains("embd_f16_b64")) {
                                        oe.mm_bytes.push_back(rl_base64_decode(sj.at("embd_f16_b64").get<std::string>()));
                                        sp.embd_f16 = oe.mm_bytes.back().data();
                                    }
                                    oe.mm_spans.push_back(sp);
                                    if (sp.n_tok > 0) {
                                        oe.mm_sigs.push_back(server_slot::rl_mm_sig{ sp.pos, sp.n_tok, sig_h });
                                    }
                                }
                                std::sort(oe.mm_sigs.begin(), oe.mm_sigs.end(),
                                    [](const auto & a, const auto & b) { return a.pos < b.pos; });
                            }

                            c_eps[i] = llama_rl_baton_episode {
                                /*.ids           =*/ oe.ids.data(),
                                /*.seq_len       =*/ (int32_t) oe.ids.size(),
                                /*.train_mask    =*/ oe.mask.data(),
                                /*.lp_pol        =*/ oe.lp_pol.empty() ? nullptr : oe.lp_pol.data(),
                                /*.lp_smp        =*/ oe.lp_smp.empty() ? nullptr : oe.lp_smp.data(),
                                /*.adv           =*/ oe.adv.empty()    ? nullptr : oe.adv.data(),
                                /*.n_asst_packed =*/ n_packed,
                                /*.ref_exact_lp  =*/ nullptr,
                                /*.mm_spans      =*/ oe.mm_spans.empty() ? nullptr : oe.mm_spans.data(),
                                /*.n_mm_spans    =*/ (int32_t) oe.mm_spans.size(),
                            };
                        }

                        llama_rl_baton_step_cfg cfg{};
                        cfg.ntok_total       = p.value("ntok_total", (int32_t) std::max<int64_t>(total_active, 1));
                        cfg.leg_len          = p.value("leg_len", 512);
                        cfg.tis              = p.value("tis", 2.0f);
                        cfg.use_is           = p.value("use_is", true) ? 1 : 0;
                        cfg.lr               = p.value("lr", 3e-5f);
                        cfg.beta1            = p.value("beta1", 0.9f);
                        cfg.beta2            = p.value("beta2", 0.95f);
                        cfg.eps              = p.value("eps", 1e-8f);
                        cfg.weight_decay     = p.value("weight_decay", 0.0f);
                        cfg.max_grad_norm    = p.value("max_grad_norm", 1.0f);
                        cfg.do_step          = p.value("do_step", true) ? 1 : 0;
                        cfg.zero_grad_before = p.value("zero_grad_before", true) ? 1 : 0;
                        cfg.reset_opt        = p.value("reset_opt", false) ? 1 : 0;

                        // Fail fast before Chunk 0 / KV suspend if no usable active RL LoRA adapter is attached (#455/#astra2).
                        if (!p.value("allow_no_lora", false)) {
                            if (rl_lora_idx < 0 || (size_t) rl_lora_idx >= params_base.lora_adapters.size()) {
                                throw std::runtime_error("no active RL LoRA adapter attached to context");
                            }
                            const auto & _rl_ad = params_base.lora_adapters[rl_lora_idx];
                            if (!_rl_ad.ptr || !std::isfinite(_rl_ad.scale) || _rl_ad.scale == 0.0f) {
                                throw std::runtime_error("active RL LoRA adapter is null or has zero/non-finite scale");
                            }
                            int _n_active_loras = 0;
                            for (const auto & _ad : params_base.lora_adapters) {
                                if (_ad.ptr && std::isfinite(_ad.scale) && _ad.scale != 0.0f) ++_n_active_loras;
                            }
                            if (_n_active_loras != 1) {
                                throw std::runtime_error("expected exactly 1 active LoRA adapter for RL backward");
                            }
                        }
                        // Ensure active LoRAs are attached to ctx_tgt
                        common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);

                        llama_rl_baton_step_result bres{};
                        {
                            // Keep KV/sched suspended ONCE across consecutive do_step=0 segments (zero suspend/resume churn!),
                            // and resume cleanly on do_step!=0, /rl/baton_grads_export, /rl/teacher_lp, LoRA reload, or next rollout.
                            maybe_suspend_idle_kv_for_rl_baton();

                            int n_active_loras_cur = 0;
                            for (const auto & _ad : params_base.lora_adapters) {
                                if (_ad.ptr && std::isfinite(_ad.scale) && _ad.scale != 0.0f) ++n_active_loras_cur;
                            }
                            const bool has_active_lora = (n_active_loras_cur > 0);
                            const uint64_t cur_lora_ver = get_rl_lora_version();

                            auto find_best_q4_1_snap = [&](size_t ei, std::vector<const void *> & k_ptrs, std::vector<const void *> & v_ptrs, int32_t & max_toks) -> bool {
                                k_ptrs.clear();
                                v_ptrs.clear();
                                max_toks = 0;
                                const int32_t ep_n = std::max<int32_t>(0, c_eps[ei].seq_len - 1);
                                if (ep_n <= 0) return false;
                                const rl_fwd_q4_1_snapshot_entry * best_e = nullptr;
                                int32_t best_lcp = 0;
                                for (const auto & snap : rl_fwd_q4_1_snapshots) {
                                    if (snap.use_lora != has_active_lora || snap.lora_version != cur_lora_ver) continue;
                                    const int32_t lcp = rl_match_ids_and_mm_lcp(
                                        c_eps[ei].ids, ep_n, owned[ei].mm_sigs, snap.ids, snap.mm_sigs, snap.n_tokens);
                                    if (lcp >= best_lcp && lcp > 0) {
                                        best_lcp = lcp;
                                        best_e = &snap;
                                    }
                                }
                                if (best_e && best_lcp > 0 && best_e->k_bytes.size() == best_e->v_bytes.size() && !best_e->k_bytes.empty()) {
                                    const size_t nl = best_e->k_bytes.size();
                                    k_ptrs.assign(nl, nullptr);
                                    v_ptrs.assign(nl, nullptr);
                                    for (size_t il = 0; il < nl; ++il) {
                                        if (!best_e->k_bytes[il].empty() && !best_e->v_bytes[il].empty()) {
                                            k_ptrs[il] = best_e->k_bytes[il].data();
                                            v_ptrs[il] = best_e->v_bytes[il].data();
                                        }
                                    }
                                    max_toks = best_lcp;
                                    return true;
                                }
                                if (!rl_baton_kv_suspended_tgt && !rl_teacher_pfx.has_steer &&
                                    rl_teacher_pfx.seq_id >= 0 && !rl_teacher_pfx.ids.empty() &&
                                    rl_teacher_pfx.use_lora == has_active_lora &&
                                    rl_teacher_pfx.lora_version == cur_lora_ver) {
                                    const int32_t lcp = rl_match_ids_and_mm_lcp(
                                        c_eps[ei].ids, ep_n, owned[ei].mm_sigs,
                                        rl_teacher_pfx.ids, rl_teacher_pfx.mm_sigs, (int32_t)rl_teacher_pfx.ids.size());
                                    if (lcp > 0 && server_extract_fwd_q4_1_kv_cache(
                                            ctx_tgt, rl_teacher_pfx.seq_id, lcp, k_ptrs, v_ptrs, max_toks)) {
                                        max_toks = std::min<int32_t>(max_toks, lcp);
                                        return max_toks > 0;
                                    }
                                }
                                return false;
                            };

                            std::vector<std::vector<const void *>> ep_k_ptrs(c_eps.size()), ep_v_ptrs(c_eps.size());
                            std::vector<int32_t> ep_max_toks(c_eps.size(), 0);
                            bool any_snap_hit = false;
                            for (size_t ei = 0; ei < c_eps.size(); ++ei) {
                                if (find_best_q4_1_snap(ei, ep_k_ptrs[ei], ep_v_ptrs[ei], ep_max_toks[ei])) {
                                    any_snap_hit = true;
                                }
                            }

                            bool baton_ok = true;
                            if (!any_snap_hit) {
                                baton_ok = llama_rl_baton_step(ctx_tgt, c_eps.data(), (int32_t) c_eps.size(), &cfg, &bres) && bres.ok;
                            } else {
                                double agg_loss = 0.0, agg_kl1_num = 0.0, agg_kl3_num = 0.0, agg_clip_num = 0.0;
                                double agg_max_abs = 0.0, agg_elapsed_ms = 0.0;
                                int64_t agg_ntok = 0, agg_seq_toks = 0;
                                int32_t agg_legs_g = 0, agg_legs_ng = 0, agg_pfx = 0;
                                llama_rl_baton_step_result last_r{};
                                for (size_t ei = 0; ei < c_eps.size(); ++ei) {
                                    llama_rl_baton_step_cfg ep_cfg = cfg;
                                    ep_cfg.zero_grad_before = (ei == 0) ? cfg.zero_grad_before : 0;
                                    ep_cfg.reset_opt        = (ei == 0) ? cfg.reset_opt        : 0;
                                    ep_cfg.do_step          = (ei + 1 == c_eps.size()) ? cfg.do_step : 0;
                                    if (ep_max_toks[ei] > 0) {
                                        llama_rl_baton_set_fwd_kv_cache(ctx_tgt, ep_k_ptrs[ei].data(), ep_v_ptrs[ei].data(), ep_max_toks[ei]);
                                    } else {
                                        llama_rl_baton_set_fwd_kv_cache(ctx_tgt, nullptr, nullptr, 0);
                                    }
                                    llama_rl_baton_step_result er{};
                                    const bool ok_i = llama_rl_baton_step(ctx_tgt, &c_eps[ei], 1, &ep_cfg, &er) && er.ok;
                                    llama_rl_baton_set_fwd_kv_cache(ctx_tgt, nullptr, nullptr, 0);
                                    if (!ok_i) {
                                        bres = er;
                                        baton_ok = false;
                                        break;
                                    }
                                    last_r = er;
                                    agg_loss       += er.loss;
                                    agg_kl1_num    += er.mismatch_kl_k1 * (double)er.ntok;
                                    agg_kl3_num    += er.kl_k3          * (double)er.ntok;
                                    agg_clip_num   += er.tis_clip_frac  * (double)er.ntok;
                                    agg_max_abs     = std::max(agg_max_abs, er.mismatch_max_abs);
                                    agg_ntok       += er.ntok;
                                    agg_seq_toks   += std::max<int32_t>(0, c_eps[ei].seq_len - 1);
                                    agg_legs_g     += er.legs_grad;
                                    agg_legs_ng    += er.legs_nograd;
                                    agg_pfx        += er.prefix_cache_hits;
                                    agg_elapsed_ms += er.elapsed_ms;
                                }
                                if (baton_ok) {
                                    bres                   = last_r;
                                    bres.loss              = agg_loss;
                                    bres.mismatch_kl_k1    = (agg_ntok > 0) ? (agg_kl1_num  / (double)agg_ntok) : 0.0;
                                    bres.kl_k3             = (agg_ntok > 0) ? (agg_kl3_num  / (double)agg_ntok) : 0.0;
                                    bres.tis_clip_frac     = (agg_ntok > 0) ? (agg_clip_num / (double)agg_ntok) : 0.0;
                                    bres.mismatch_max_abs  = agg_max_abs;
                                    bres.ntok              = agg_ntok;
                                    bres.legs_grad         = agg_legs_g;
                                    bres.legs_nograd       = agg_legs_ng;
                                    bres.prefix_cache_hits = agg_pfx;
                                    bres.elapsed_ms        = agg_elapsed_ms;
                                    bres.bwd_tok_s         = (agg_elapsed_ms > 0.0) ? ((double)agg_seq_toks / (agg_elapsed_ms * 1e-3)) : 0.0;
                                }
                            }
                            if (!baton_ok) {
                                ensure_rl_baton_kv_resumed();
                                throw std::runtime_error(bres.err[0] ? std::string(bres.err) : std::string("llama_rl_baton_step failed"));
                            }
                        }

                        if (cfg.do_step) {
                            ensure_rl_baton_kv_resumed();
                            if (!bres.found_inf) {
                                clear_rl_fwd_q4_1_snapshots();
                                clear_all_caches_for_rl();
                            }
                        }

                        res->data = json {
                            {"ok",                true},
                            {"lora_version",      get_rl_lora_version()},
                            {"opt_step",          bres.opt_step},
                            {"loss",              bres.loss},
                            {"grad_norm",         bres.grad_norm},
                            {"loss_scale",        bres.loss_scale},
                            {"found_inf",         bres.found_inf != 0},
                            {"mismatch_kl_k1",    bres.mismatch_kl_k1},
                            {"kl_k3",             bres.kl_k3},
                            {"mismatch_max_abs",  bres.mismatch_max_abs},
                            {"tis_clip_frac",     bres.tis_clip_frac},
                            {"ntok",              bres.ntok},
                            {"legs_grad",         bres.legs_grad},
                            {"legs_nograd",       bres.legs_nograd},
                            {"prefix_cache_hits", bres.prefix_cache_hits},
                            {"elapsed_ms",        bres.elapsed_ms},
                            {"bwd_tok_s",         bres.bwd_tok_s},
                        };
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_BATON_FD_CHECK:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        const auto & p = task.rl_payload;
                        auto ids = p.at("ids").get<std::vector<int32_t>>();
                        if (ids.size() < 2) throw std::runtime_error("ids must have len >= 2");
                        const size_t N = ids.size() - 1;
                        std::vector<uint8_t> mask;
                        if (p.contains("train_mask_b64")) {
                            mask = rl_base64_decode(p.at("train_mask_b64").get<std::string>());
                        } else if (p.contains("train_mask")) {
                            auto mv = p.at("train_mask").get<std::vector<int>>();
                            mask.resize(mv.size());
                            for (size_t k = 0; k < mv.size(); ++k) mask[k] = mv[k] ? 1 : 0;
                        } else {
                            mask.assign(N, 1);
                        }
                        std::vector<float> adv;
                        if (p.contains("adv_f32_b64")) {
                            auto raw = rl_base64_decode(p.at("adv_f32_b64").get<std::string>());
                            adv.resize(raw.size() / sizeof(float));
                            std::memcpy(adv.data(), raw.data(), raw.size());
                        } else if (p.contains("adv")) {
                            adv = p.at("adv").get<std::vector<float>>();
                        } else {
                            adv.assign(N, 1.0f);
                        }
                        int32_t n_asst = 0;
                        for (auto m : mask) if (m) ++n_asst;
                        int32_t n_packed = ((int32_t)adv.size() == n_asst && n_asst != (int32_t)N) ? n_asst : 0;

                        llama_rl_baton_episode ep{};
                        ep.ids           = ids.data();
                        ep.seq_len       = (int32_t) ids.size();
                        ep.train_mask    = mask.data();
                        ep.adv           = adv.data();
                        ep.n_asst_packed = n_packed;

                        const int32_t leg_len = p.value("leg_len", 512);
                        const float   fd_eps  = p.value("fd_eps", 2e-2f);

                        common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                        maybe_suspend_idle_kv_for_rl_baton();
                        llama_rl_baton_fd_result fres{};
                        const bool fd_ok = llama_rl_baton_fd_check(ctx_tgt, &ep, leg_len, fd_eps, &fres) && fres.ok;
                        ensure_rl_baton_kv_resumed();
                        if (!fd_ok) {
                            throw std::runtime_error(fres.err[0] ? std::string(fres.err) : std::string("fd_check failed"));
                        }
                        json layers_j = json::array();
                        for (int i = 0; i < fres.n_checked; ++i) {
                            layers_j.push_back(json {
                                {"layer",    fres.layer_idx[i]},
                                {"ana_grad", fres.layer_ana_grad[i]},
                                {"fd_grad",  fres.layer_fd_grad[i]},
                                {"rel_err",  fres.layer_rel_err[i]},
                            });
                        }
                        res->data = json {
                            {"ok",          true},
                            {"n_checked",   fres.n_checked},
                            {"max_rel_err", fres.max_rel_err},
                            {"layers",      layers_j},
                        };
                    } catch (const std::exception & e) {
                        ensure_rl_baton_kv_resumed();
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_BATON_GRADS_EXPORT:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    std::string tmp_grad_path;
                    struct tmp_guard {
                        std::string & p;
                        ~tmp_guard() {
                            if (!p.empty()) {
                                std::error_code ec;
                                std::filesystem::remove(p, ec);
                            }
                        }
                    } guard{tmp_grad_path};
                    try {
                        const auto & p = task.rl_payload;
                        const bool return_b64 = p.value("return_b64", false);
                        std::string path = p.value("path", std::string(""));
                        if (path.empty()) {
                            if (!return_b64) {
                                throw std::runtime_error("/rl/baton_grads_export requires 'path' or 'return_b64': true");
                            }
                            tmp_grad_path = (std::filesystem::temp_directory_path() /
                                ("llama_rl_grads_" + std::to_string(ggml_time_us()) + "_" + std::to_string(task.id) + ".gguf")).string();
                            path = tmp_grad_path;
                        }
                        common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                        double grad_norm = 0.0;
                        int32_t found_inf = 0;
                        int32_t n_tensors = 0;
                        char err[256] = {};
                        if (!llama_rl_baton_export_grads_gguf(ctx_tgt, path.c_str(), &grad_norm, &found_inf, &n_tensors, err, sizeof(err))) {
                            throw std::runtime_error(err[0] ? std::string(err) : std::string("llama_rl_baton_export_grads_gguf failed"));
                        }
                        uint64_t fbytes = std::filesystem::exists(path) ? (uint64_t) std::filesystem::file_size(path) : 0;
                        std::string b64_out;
                        if (return_b64 && fbytes > 0) {
                            std::ifstream ifs(path, std::ios::binary);
                            std::vector<uint8_t> raw((size_t) fbytes);
                            if (!ifs || !ifs.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) fbytes)) {
                                throw std::runtime_error("failed reading exported grads GGUF for return_b64");
                            }
                            b64_out = rl_base64_encode(raw.data(), raw.size());
                        }
                        res->data = json {
                            {"ok",        true},
                            {"path",      tmp_grad_path.empty() ? path : std::string("")},
                            {"n_tensors", n_tensors},
                            {"bytes",     fbytes},
                            {"grad_norm", grad_norm},
                            {"found_inf", found_inf != 0},
                        };
                        if (return_b64) {
                            res->data["gguf_b64"] = std::move(b64_out);
                        }
                        ensure_rl_baton_kv_resumed();
                    } catch (const std::exception & e) {
                        ensure_rl_baton_kv_resumed();
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_ENCODE_IMAGE:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        if (!mctx) {
                            throw std::runtime_error("mmproj is not loaded on this llama-server (--mmproj required)");
                        }
                        const auto & p = task.rl_payload;
                        const auto img_raw = rl_base64_decode(p.at("image_b64").get<std::string>());
                        if (img_raw.empty()) {
                            throw std::runtime_error("empty image_b64");
                        }
                        const size_t strip_r_req = (size_t) std::max(0, p.value("strip_rows", 0));
                        const size_t strip_c_req = (size_t) std::max(0, p.value("strip_cols", 0));
                        const bool cache_only_req = p.value("cache_only", false);
                        {
                            uint64_t h_probe = 14695981039346656037ULL;
                            for (uint8_t b : img_raw) { h_probe ^= b; h_probe *= 1099511628211ULL; }
                            if (strip_r_req > 0 && strip_c_req > 0) {
                                h_probe ^= (0x5354524950ULL ^ (strip_r_req << 16) ^ strip_c_req);
                                h_probe *= 1099511628211ULL;
                            }
                            char id_probe[24];
                            std::snprintf(id_probe, sizeof(id_probe), "%016llx", (unsigned long long) h_probe);
                            const std::string mm_id_probe(id_probe);
                            rl_mm_cache_entry hit_ent;
                            if (rl_mm_cache_get(mm_id_probe, hit_ent) && hit_ent.embd && !hit_ent.embd->empty()) {
                                res->data = json {
                                    {"ok",         true},
                                    {"mm_id",      mm_id_probe},
                                    {"n_rows",     hit_ent.n_rows},
                                    {"n_cols",     hit_ent.n_cols},
                                    {"n_tok",      hit_ent.n_tok},
                                    {"n_embd",     hit_ent.n_embd},
                                    {"cache_hit",  true},
                                };
                                if (!cache_only_req) {
                                    res->data["embd_f32_b64"] = rl_base64_encode(hit_ent.embd->data(), hit_ent.embd->size() * sizeof(float));
                                }
                                queue_results.send(std::move(res));
                                break;
                            }
                        }
                        auto bwrap = mtmd_helper_bitmap_init_from_buf(mctx, img_raw.data(), img_raw.size(), false, init_opt);
                        if (!bwrap.bitmap) {
                            throw std::runtime_error("mtmd_helper_bitmap_init_from_buf failed to decode image");
                        }
                        mtmd::bitmap_ptr bmp(bwrap.bitmap);
                        const std::string marker = get_media_marker();
                        mtmd_input_text inp_txt = {
                            marker.c_str(),
                            marker.size(),
                            /* add_special */   false,
                            /* parse_special */ true,
                        };
                        mtmd::input_chunks chunks(mtmd_input_chunks_init());
                        const mtmd_bitmap * bmp_arr[1] = { bmp.get() };
                        if (mtmd_tokenize(mctx, chunks.ptr.get(), &inp_txt, bmp_arr, 1) != 0) {
                            throw std::runtime_error("mtmd_tokenize failed for /rl/encode_image");
                        }
                        const mtmd_input_chunk * img_chunk = nullptr;
                        for (size_t ci = 0; ci < chunks.size(); ++ci) {
                            const auto * ch = chunks[ci];
                            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                                img_chunk = ch;
                                break;
                            }
                        }
                        if (!img_chunk) {
                            throw std::runtime_error("no MTMD_INPUT_CHUNK_TYPE_IMAGE produced");
                        }
                        if (mtmd_encode_chunk(mctx, img_chunk) != 0) {
                            throw std::runtime_error("mtmd_encode_chunk failed");
                        }
                        const auto * img_toks = mtmd_input_chunk_get_tokens_image(img_chunk);
                        const size_t nx = mtmd_image_tokens_get_nx(img_toks);
                        const size_t ny = mtmd_image_tokens_get_ny(img_toks);
                        const size_t n_tok = mtmd_input_chunk_get_n_tokens(img_chunk);
                        const int32_t n_embd = llama_model_n_embd_inp(model_tgt);
                        const float * embd = mtmd_get_output_embd(mctx);
                        if (!embd || n_tok == 0 || n_embd <= 0) {
                            throw std::runtime_error("mtmd_get_output_embd returned empty buffer");
                        }
                        const size_t strip_r = (size_t) std::max(0, p.value("strip_rows", 0));
                        const size_t strip_c = (size_t) std::max(0, p.value("strip_cols", 0));
                        const bool do_strip = (strip_r > 0 && strip_c > 0 && n_tok == strip_r * strip_c + strip_r - 1);
                        size_t n_rows_out = ny;
                        size_t n_cols_out = nx;
                        size_t n_tok_out = n_tok;
                        std::vector<float> cached_vec;
                        if (do_strip) {
                            n_rows_out = strip_r;
                            n_cols_out = strip_c;
                            n_tok_out = strip_r * strip_c;
                            cached_vec.resize(n_tok_out * (size_t) n_embd);
                            for (size_t r = 0; r < strip_r; ++r) {
                                std::memcpy(
                                    cached_vec.data() + (r * strip_c) * (size_t) n_embd,
                                    embd + (r * (strip_c + 1)) * (size_t) n_embd,
                                    strip_c * (size_t) n_embd * sizeof(float));
                            }
                        } else {
                            cached_vec.assign(embd, embd + n_tok * (size_t) n_embd);
                        }
                        const size_t n_floats_out = cached_vec.size();
                        uint64_t h = 14695981039346656037ULL;
                        for (uint8_t b : img_raw) { h ^= b; h *= 1099511628211ULL; }
                        if (do_strip) { h ^= (0x5354524950ULL ^ (strip_r << 16) ^ strip_c); h *= 1099511628211ULL; }
                        char id_buf[24];
                        std::snprintf(id_buf, sizeof(id_buf), "%016llx", (unsigned long long) h);
                        const std::string mm_id(id_buf);
                        const bool cache_only = p.value("cache_only", false);
                        std::string b64_out;
                        if (!cache_only) {
                            b64_out = rl_base64_encode(cached_vec.data(), n_floats_out * sizeof(float));
                        }
                        rl_mm_cache_put(mm_id, (int32_t) n_tok_out, n_embd, (int32_t) n_rows_out, (int32_t) n_cols_out, h, std::move(cached_vec));
                        res->data = json {
                            {"ok",     true},
                            {"mm_id",  mm_id},
                            {"n_rows", n_rows_out},
                            {"n_cols", n_cols_out},
                            {"n_tok",  n_tok_out},
                            {"n_embd", n_embd},
                        };
                        if (!cache_only) {
                            res->data["embd_f32_b64"] = std::move(b64_out);
                        }
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_RL_CLONE_SLOT:
                {
                    auto res = std::make_unique<server_task_result_rl_json>();
                    res->id = task.id;
                    try {
                        ensure_rl_baton_kv_resumed();
                        rl_teacher_pfx.clear();
                        const auto & p = task.rl_payload;
                        const int src_id = p.at("src_slot").get<int>();
                        if (src_id < 0 || src_id >= (int) slots.size()) {
                            throw std::runtime_error("invalid src_slot");
                        }
                        auto & src = slots[src_id];
                        if (src.is_processing()) {
                            throw std::runtime_error("src_slot is currently processing");
                        }
                        if (src.prompt.n_tokens() <= 0) {
                            throw std::runtime_error("src_slot has empty KV cache");
                        }
                        std::vector<int> dst_ids;
                        for (const auto & v : p.at("dst_slots")) {
                            const int d = v.get<int>();
                            if (d < 0 || d >= (int) slots.size()) {
                                throw std::runtime_error("invalid dst_slot " + std::to_string(d));
                            }
                            if (d == src_id) {
                                continue;
                            }
                            if (slots[d].is_processing()) {
                                throw std::runtime_error("dst_slot " + std::to_string(d) + " is currently processing");
                            }
                            if (std::find(dst_ids.begin(), dst_ids.end(), d) == dst_ids.end()) {
                                dst_ids.push_back(d);
                            }
                        }

                        const int64_t t0_us = ggml_time_us();
                        std::vector<uint8_t> spec_state;
                        if (spec) {
                            common_speculative_get_state(spec.get(), src.id, spec_state);
                        }

                        for (int d : dst_ids) {
                            auto & dst = slots[d];
                            src.copy_prompt_to(dst);
                            dst.lora       = src.lora;
                            dst.rl_mm_sigs = src.rl_mm_sigs;
                            if (spec && !spec_state.empty()) {
                                common_speculative_set_state(spec.get(), dst.id, spec_state);
                            }
                        }

                        // Flush deferred KV/indexer stream copies synchronously so dst slots are
                        // independent immediately and elapsed_ms reflects true GPU copy latency.
                        if (!dst_ids.empty()) {
                            if (ctx_tgt) {
                                llama_memory_update(ctx_tgt, false);
                            }
                            if (ctx_dft) {
                                llama_memory_update(ctx_dft, false);
                            }
                        }

                        const double elapsed_ms = double(ggml_time_us() - t0_us) * 1e-3;
                        res->data = json {
                            {"ok",         true},
                            {"src_slot",   src_id},
                            {"dst_slots",  dst_ids},
                            {"n_tokens",   src.prompt.n_tokens()},
                            {"elapsed_ms", elapsed_ms},
                        };
                    } catch (const std::exception & e) {
                        res->data = json {{"ok", false}, {"error", e.what()}};
                    }
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate_from(std::vector<server_slot> & slots, int32_t start_idx, std::function<void(server_slot &, int32_t)> callback) {
        const int32_t n = (int32_t) slots.size();
        if (n <= 0) {
            return;
        }
        const int32_t base = ((start_idx % n) + n) % n;
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t step = 0; step < n; ++step) {
                const int32_t idx = (base + step) % n;
                auto & slot = slots[idx];
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot, idx);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                ensure_rl_baton_kv_resumed();
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        const int64_t t_tick_wall_start = ggml_time_us();
        tick_was_mixed_prefill = false;
        tick_had_generating    = false;
        tick_prefill_tokens    = 0;
        tick_prefill_n_past    = 0;
        tick_prefill_slot      = nullptr;

        // note: TTS slots bypass the shared batch entirely
        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            struct rl_skip_logits_guard {
                llama_context * ctx;
                ~rl_skip_logits_guard() {
                    if (ctx) llama_set_rl_skip_host_logits(ctx, false);
                }
            } skip_logits_guard{ ctx_tgt };

            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }

        // Update measured wall-clock adaptive mixed-prefill & decode duty-cycle state (#1123 Bug C):
        if (tick_was_mixed_prefill && tick_prefill_tokens > 0) {
            static const double env_target_ms_upd = []() -> double {
                if (const char * e = std::getenv("LLAMA_MIXED_PREFILL_TARGET_MS"); e && e[0]) {
                    return std::clamp<double>(std::atof(e), 15.0, 1000.0);
                }
                return 75.0;
            }();
            llama_synchronize(ctx_tgt);
            const double dt_ms = std::max<double>(0.5, (ggml_time_us() - t_tick_wall_start) / 1000.0);
            last_mixed_prefill_ms = dt_ms;
            accum_decode_ms       = 0.0;
            if (tick_prefill_tokens <= 256 && tick_prefill_n_past <= 32768) {
                const double cand_floor = dt_ms * ((tick_prefill_tokens <= 64) ? 0.90 : 0.72);
                ema_prefill_floor_ms = (ema_prefill_floor_ms > 0.0)
                    ? ((cand_floor < ema_prefill_floor_ms)
                        ? (0.5 * ema_prefill_floor_ms + 0.5 * cand_floor)
                        : (0.9 * ema_prefill_floor_ms + 0.1 * cand_floor))
                    : cand_floor;
            } else if (ema_prefill_floor_ms <= 0.0) {
                ema_prefill_floor_ms = std::min<double>(dt_ms * 0.60, 180.0);
            }
            if (tick_prefill_tokens >= 64) {
                const double net_dt_ms = std::max<double>(2.0, dt_ms - 0.85 * ema_prefill_floor_ms);
                const double sample_ms_per_tok = net_dt_ms / (double) tick_prefill_tokens;
                if (tick_prefill_slot) {
                    auto & ps = *tick_prefill_slot;
                    ps.ema_prefill_ms_per_tok = (ps.ema_prefill_ms_per_tok > 0.0)
                        ? (0.6 * ps.ema_prefill_ms_per_tok + 0.4 * sample_ms_per_tok)
                        : sample_ms_per_tok;
                    ps.ema_prefill_n_past = tick_prefill_n_past;
                }
                if (tick_prefill_n_past < 8192) {
                    global_base_prefill_ms_per_tok = (global_base_prefill_ms_per_tok > 0.0)
                        ? (0.7 * global_base_prefill_ms_per_tok + 0.3 * sample_ms_per_tok)
                        : sample_ms_per_tok;
                }
            }
        } else if (tick_had_generating) {
            static const double env_max_decode_wait_ms = []() -> double {
                if (const char * e = std::getenv("LLAMA_MIXED_MAX_DECODE_WAIT_MS"); e && e[0]) {
                    return std::clamp<double>(std::atof(e), 50.0, 15000.0);
                }
                return 4000.0;
            }();
            const double dt_ms = std::max<double>(0.1, (ggml_time_us() - t_tick_wall_start) / 1000.0);
            accum_decode_ms = std::min<double>(env_max_decode_wait_ms, accum_decode_ms + dt_ms);
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        bool has_gen_any = false;
        bool has_pre_any = false;
        bool has_ready_pre_any = false;
        bool has_warm_interactive_pre = false;
        bool has_recent_warm_sibling  = false;
        bool has_tool_turnaround_sibling = false;
        int32_t min_pending_pre_rem   = INT32_MAX;
        int64_t total_prefill_backlog = 0;
        const int64_t t_sched_now_us  = ggml_time_us();

        auto classify_prompt_slot = [](const server_slot & s, int32_t & out_rem, int32_t & out_n_past, bool & out_interactive) -> bool {
            out_rem = -1;
            out_n_past = 0;
            out_interactive = false;
            if (!s.is_processing() || !s.task || s.task->type == SERVER_TASK_TYPE_TTS ||
                s.task->type == SERVER_TASK_TYPE_REALTIME || s.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                return false;
            }
            const int32_t tot = s.task->n_tokens();
            int32_t base_cached = 0;
            if (s.state == SLOT_STATE_PROCESSING_PROMPT) {
                out_n_past  = s.prompt.n_tokens() + std::max<int32_t>(0, s.mtmd_chunk_row_off);
                base_cached = std::max<int32_t>(s.turn_cached_prefix, (int32_t) s.stats.n_prompt_cached);
                out_rem     = std::max<int32_t>(1, tot - out_n_past);
            } else if (s.state == SLOT_STATE_STARTED) {
                if (s.prompt.n_tokens() > 0) {
                    base_cached = (int32_t) s.prompt.tokens.get_common_prefix(s.task->tokens);
                }
                out_n_past = base_cached;
                out_rem    = std::max<int32_t>(1, tot - base_cached);
            } else {
                return false;
            }
            const float f_keep = (tot > 0) ? ((float) base_cached / (float) tot) : 0.0f;
            const int32_t init_delta = std::max<int32_t>(1, tot - base_cached);
            // #1338(1): Any warm conversation delta (f_keep >= 0.55 and delta <= 64K, or <= 4K delta on >= 512 cached
            // prefix, or short <= 4K prompt) ALWAYS preempts cold bulk prefills 100% exclusively from start to finish!
            const bool is_warm_session_delta =
                (base_cached >= 1024 && f_keep >= 0.55f && init_delta <= 131072) ||
                (base_cached >= 512  && init_delta <= 4096);
            out_interactive = (tot <= 4096) || is_warm_session_delta;
            return true;
        };

        int32_t active_or_warm_slots = 0;
        int32_t min_gen_tokens       = INT32_MAX;
        double  max_cold_wait_s      = 0.0;
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() && slot.prompt.n_tokens() >= 2048 &&
                slot.t_last_used > 0 && (t_sched_now_us - slot.t_last_used) < 3000000LL) {
                has_tool_turnaround_sibling = true;
            }
            if (!slot.is_processing() && slot.prompt.n_tokens() >= 4096 &&
                slot.t_last_used > 0 && (t_sched_now_us - slot.t_last_used) < 60LL * 1000000LL) {
                has_recent_warm_sibling = true;
                ++active_or_warm_slots;
            }
            if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }
            ++active_or_warm_slots;
            if (slot.state == SLOT_STATE_GENERATING || slot.state == SLOT_STATE_DONE_PROMPT) {
                has_gen_any    = true;
                min_gen_tokens = std::min<int32_t>(min_gen_tokens, (int32_t) slot.stats.n_gen);
            } else if (slot.task->type != SERVER_TASK_TYPE_TRANSCRIBE_RT &&
                       (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_PREEMPTED)) {
                has_pre_any = true;
                const bool blocked_on_async_mm = (slot.state == SLOT_STATE_PROCESSING_PROMPT &&
                    slot.async_mtmd.is_inflight() && slot.async_mtmd.pos0 == slot.prompt.n_tokens());
                if (!blocked_on_async_mm) {
                    has_ready_pre_any = true;
                }
                int32_t rem = 0, np = 0;
                bool is_inter = false;
                if (classify_prompt_slot(slot, rem, np, is_inter)) {
                    min_pending_pre_rem    = std::min<int32_t>(min_pending_pre_rem, rem);
                    total_prefill_backlog += (int64_t) rem;
                    if (is_inter) {
                        has_warm_interactive_pre = true;
                        t_last_interactive_pre_us = t_sched_now_us;
                    } else if (slot.t_task_launched_us > 0 && t_sched_now_us > slot.t_task_launched_us) {
                        max_cold_wait_s = std::max<double>(max_cold_wait_s, (double) (t_sched_now_us - slot.t_task_launched_us) * 1e-6);
                    }
                }
            }
        });

        // Wall-clock time-budgeted adaptive mixed prefill + backlog-aware decode duty cycle (#1123 / #1199 / #1203):
        static const int32_t env_decode_prio_steps = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_DECODE_PRIO_STEPS"); e && e[0]) {
                return std::atoi(e);
            }
            return -1;
        }();
        static const int32_t env_mixed_prefill_chunk = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_MIXED_PREFILL_CHUNK"); e && e[0]) {
                return std::max<int32_t>(16, std::atoi(e));
            }
            return 512;
        }();
        static const int32_t env_mixed_decode_duty_pct = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_MIXED_DECODE_DUTY_PCT"); e && e[0]) {
                return std::clamp<int32_t>(std::atoi(e), 0, 95);
            }
            return 82;
        }();
        static const bool env_burst_decode_duty_explicit = []() -> bool {
            const char * e = std::getenv("LLAMA_MIXED_BURST_DECODE_DUTY_PCT");
            return (e && e[0]);
        }();
        static const int32_t env_burst_decode_duty_pct = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_MIXED_BURST_DECODE_DUTY_PCT"); e && e[0]) {
                return std::clamp<int32_t>(std::atoi(e), 0, 95);
            }
            return 83;
        }();
        static const int32_t env_burst_gen_toks = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_MIXED_BURST_GEN_TOKS"); e && e[0]) {
                return std::max<int32_t>(0, std::atoi(e));
            }
            return 600;
        }();
        static const int32_t env_heavy_backlog_toks = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_MIXED_HEAVY_BACKLOG_TOKS"); e && e[0]) {
                return std::max<int32_t>(2048, std::atoi(e));
            }
            return 65536;
        }();
        static const int32_t env_heavy_decode_duty_pct = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_MIXED_HEAVY_DECODE_DUTY_PCT"); e && e[0]) {
                return std::clamp<int32_t>(std::atoi(e), 0, 90);
            }
            return 80;
        }();
        static const bool env_prefill_fifo = []() -> bool {
            if (const char * e = std::getenv("LLAMA_PREFILL_SCHED"); e && e[0]) {
                return (std::strcmp(e, "fifo") == 0 || std::strcmp(e, "rr") == 0);
            }
            return false;
        }();
        static const double env_max_decode_wait_ms = []() -> double {
            if (const char * e = std::getenv("LLAMA_MIXED_MAX_DECODE_WAIT_MS"); e && e[0]) {
                return std::clamp<double>(std::atof(e), 50.0, 15000.0);
            }
            return 4000.0;
        }();
        static const int32_t env_lora_rr_quantum = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_LORA_RR_QUANTUM"); e && e[0]) {
                return std::max<int32_t>(1, std::atoi(e));
            }
            return 8;
        }();
        const bool heavy_prefill_backlog = (total_prefill_backlog > (int64_t) env_heavy_backlog_toks);
        const bool in_interactive_gen_burst = (has_gen_any && min_gen_tokens <= env_burst_gen_toks);
        // #1333 / #1338(3): Keep active generating tabs strictly at full decode duty regardless of cold-tab wait_s!
        const double eff_cold_age_boost_s = 0.0;
        const int32_t eff_burst_duty_pct = env_burst_decode_duty_explicit
            ? env_burst_decode_duty_pct
            : ((env_mixed_decode_duty_pct < 82) ? env_mixed_decode_duty_pct : env_burst_decode_duty_pct);
        const int32_t base_decode_duty_pct = (env_mixed_decode_duty_pct <= 0)
            ? 0
            : (has_warm_interactive_pre
                ? std::min<int32_t>(env_mixed_decode_duty_pct, std::max<int32_t>(std::min<int32_t>(78, env_mixed_decode_duty_pct), env_heavy_decode_duty_pct))
                : (in_interactive_gen_burst
                    ? std::max<int32_t>(env_mixed_decode_duty_pct, eff_burst_duty_pct)
                    : (heavy_prefill_backlog
                        ? std::min<int32_t>(env_mixed_decode_duty_pct, env_heavy_decode_duty_pct)
                        : env_mixed_decode_duty_pct)));
        static const bool rl_cobatch_prompt_explicit = []() -> bool {
            const char * e = std::getenv("LLAMA_COBATCH_PROMPT_MAX");
            return (e && e[0]);
        }();
        static const int32_t rl_cobatch_prompt_env = []() -> int32_t {
            const char * e = std::getenv("LLAMA_COBATCH_PROMPT_MAX");
            return (e && e[0]) ? std::max<int32_t>(0, std::atoi(e)) : 512;
        }();
        const int32_t eff_decode_duty_pct = base_decode_duty_pct;
        const bool mixed_duty_enabled = (eff_decode_duty_pct > 0) && (env_decode_prio_steps != 0);
        const bool rl_throughput_prefill = !mixed_duty_enabled || (env_mixed_decode_duty_pct <= 25) || env_prefill_fifo;
        const int32_t rl_cobatch_prompt_cap = rl_cobatch_prompt_explicit
            ? rl_cobatch_prompt_env
            : (rl_throughput_prefill ? 0 : 512);
        const double mixed_duty_ratio = (eff_decode_duty_pct > 0)
            ? ((double) eff_decode_duty_pct / (double) (100 - eff_decode_duty_pct))
            : 0.0;

        bool defer_generating = false;
        bool block_prefill_this_tick = false;
        if (!has_gen_any) {
            mixed_decode_streak   = 0;
            accum_decode_ms       = 0.0;
            last_mixed_prefill_ms = 0.0;
            force_incompat_prefill_tick = false;
        } else if (force_incompat_prefill_tick && has_ready_pre_any && params_base.cont_batching) {
            force_incompat_prefill_tick = false;
            defer_generating = true;
        } else if (has_gen_any && has_ready_pre_any && params_base.cont_batching && mixed_duty_enabled) {
            const double eff_wait_cap_ms = (has_warm_interactive_pre && min_pending_pre_rem <= 512 && short_pre_burst < 4)
                ? std::min<double>(env_max_decode_wait_ms, 180.0)
                : ((has_warm_interactive_pre && min_pending_pre_rem <= 4096)
                    ? std::min<double>(env_max_decode_wait_ms, 950.0)
                    : env_max_decode_wait_ms);
            const double req_decode_ms = (last_mixed_prefill_ms > 0.0)
                ? std::clamp<double>(mixed_duty_ratio * last_mixed_prefill_ms, 25.0, eff_wait_cap_ms)
                : 0.0;
            if (last_mixed_prefill_ms > 0.0 && (mixed_decode_streak < 1 || accum_decode_ms < req_decode_ms)) {
                ++mixed_decode_streak;
                block_prefill_this_tick = true;
            } else {
                mixed_decode_streak = 0;
                defer_generating = true;
            }
        } else if (has_gen_any && has_ready_pre_any && params_base.cont_batching && (rl_cobatch_prompt_cap <= 0 || rl_throughput_prefill)) {
            // #1464: NEVER mix multi-slot decode + 2048-tok prefill inside one unified-KV ubatch (avoids
            // llama_kv_cache::get_n_kv_slices union-slice fallback across 1.3M+ KV cells!). Alternate pure
            // single-slot n_ubatch MMA prefill ticks with pure uniform DFlash-2 decode ticks even at duty=0.
            const double req_decode_ms = (last_mixed_prefill_ms > 0.0)
                ? std::clamp<double>(0.25 * last_mixed_prefill_ms, 20.0, 250.0)
                : 0.0;
            if (last_mixed_prefill_ms > 0.0 && (mixed_decode_streak < 1 || accum_decode_ms < req_decode_ms)) {
                ++mixed_decode_streak;
                block_prefill_this_tick = true;
            } else {
                mixed_decode_streak = 0;
                defer_generating = true;
            }
        } else {
            mixed_decode_streak = 0;
            if (!has_pre_any) {
                last_mixed_prefill_ms = 0.0;
            }
            force_incompat_prefill_tick = false;
        }

        auto enqueue_generating_slots = [&]() {
            // Pass 1 (O(n_parallel)): collect all generating slots co-batched in this exact tick
            // with round-robin multi-LoRA fairness (#896: zero order change when all slots share a LoRA,
            // rotates after `env_lora_rr_quantum` ticks only when `!can_batch_with` skipped a generating slot).
            bool skipped_incompat_gen = false;
            int32_t first_incompat_gen_idx = -1;
            const int32_t n_slots_tot = (int32_t) slots.size();
            const int32_t rr_start = (n_slots_tot > 0) ? (int32_t)(gen_lora_rr_cursor % (uint64_t) n_slots_tot) : 0;
            iterate_from(slots, rr_start, [&](server_slot & slot, int32_t slot_vec_idx) {
                if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                if (slot.audio_stream && !slot_audio_step(slot)) {
                    return; // waiting for audio, or the stream ended
                }

                // check if we can batch this slot with the previous one
                if (!slot_batched) {
                    slot_batched = &slot;
                } else if (!slot_batched->can_batch_with(slot)) {
                    skipped_incompat_gen = true;
                    if (first_incompat_gen_idx < 0) {
                        first_incompat_gen_idx = slot_vec_idx;
                    }
                    return;
                }

                generating.push_back(&slot);
            });
            if (skipped_incompat_gen) {
                if (++gen_lora_streak >= env_lora_rr_quantum && first_incompat_gen_idx >= 0) {
                    gen_lora_rr_cursor = (uint64_t) first_incompat_gen_idx;
                    gen_lora_streak = 0;
                }
            } else {
                gen_lora_streak = 0;
                if (generating.empty()) {
                    gen_lora_rr_cursor = 0;
                }
            }

            // #1312(1a): If any slot in a co-batched tick (generating.size() >= 2) holds a leftover 1-tick
            // speculative checkpoint replay (!spec_draft.empty()), isolate matching-length replay slot(s) on this
            // single tick so split_equal / DFlash-2 never splits into 2 ubatches!
            if (spec && generating.size() >= 2) {
                size_t replay_len = 0;
                for (const server_slot * s_g : generating) {
                    if (!s_g->spec_draft.empty()) {
                        replay_len = s_g->spec_draft.size();
                        break;
                    }
                }
                if (replay_len > 0) {
                    std::vector<server_slot *> replay_only;
                    for (server_slot * s_g : generating) {
                        if (s_g->spec_draft.size() == replay_len) {
                            replay_only.push_back(s_g);
                        }
                    }
                    if (!replay_only.empty()) {
                        generating   = std::move(replay_only);
                        slot_batched = generating.front();
                    }
                }
            }

            if (spec && !generating.empty()) {
                const bool adaptive_spec = params_base.speculative.adaptive_spec_enabled();
                const bool co_prefill_this_tick = has_pre_any && !block_prefill_this_tick;
                const int32_t n_gen_tick    = (int32_t) generating.size();
                const int32_t n_active_tick = n_gen_tick + (co_prefill_this_tick ? 1 : 0);

                int32_t tick_dft_max = -1;
                int32_t tick_sfx_max = 0;
                if (adaptive_spec) {
                    tick_dft_max = params_base.speculative.adaptive_neural_for_c(n_active_tick);
                    tick_sfx_max = co_prefill_this_tick ? 0 : params_base.speculative.adaptive_suffix_for_c(n_active_tick);

                    // Rolling DFlash-2 acceptance throttle at c=1..2: drop neural k (7 -> 3) during sustained
                    // low-hit-rate free-form [THINK] spans while leaving O(1) suffix lookup unthrottled at c=1.
                    static const int32_t env_dflash_throttle_en = common_params_speculative::env_int_clamped("LLAMA_SPEC_DFLASH_THROTTLE", 1, 0, 1);
                    static const int32_t env_dflash_throttle_k  = common_params_speculative::env_int_clamped("LLAMA_SPEC_DFLASH_THROTTLE_K", 3, 1, 15);
                    if (env_dflash_throttle_en && params_base.speculative.has_dflash() && n_active_tick <= 2 && tick_dft_max > env_dflash_throttle_k) {
                        bool any_fresh = false;
                        bool all_throttled = true;
                        for (const server_slot * s_chk : generating) {
                            if (s_chk->spec_draft.empty() && s_chk->get_n_draft_max() > 0) {
                                any_fresh = true;
                                if (!s_chk->spec_neural_throttled) {
                                    all_throttled = false;
                                    break;
                                }
                            }
                        }
                        if (any_fresh && all_throttled) {
                            tick_dft_max = std::min<int32_t>(tick_dft_max, env_dflash_throttle_k);
                        }
                    }

                    // When >=2 slots are co-batched, require equal draft lengths across all slots so target
                    // equal_seqs ubatches and DFlash-2 uniform block sizes never split into multiple passes.
                    if (n_gen_tick >= 2) {
                        int32_t min_slot_cap = tick_dft_max;
                        bool any_replay = false;
                        for (const server_slot * s_chk : generating) {
                            if (!s_chk->spec_draft.empty()) {
                                any_replay = true;
                            }
                            min_slot_cap = std::min<int32_t>(min_slot_cap, s_chk->get_n_draft_max());
                        }
                        tick_dft_max = std::max<int32_t>(0, min_slot_cap);
                        if (tick_sfx_max > tick_dft_max) {
                            tick_sfx_max = tick_dft_max;
                        }
                        if (any_replay || tick_sfx_max != tick_dft_max || tick_dft_max <= 0) {
                            tick_sfx_max = 0;
                        }
                    }
                }

                const bool needs_prompt_copy = common_speculative_needs_prompt(spec.get());

                iterate(generating, [&](server_slot & slot) {
                    common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                    const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                    const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                    const int n_draft_max = slot.get_n_draft_max();

                    if (n_draft_max > 0) {
                        GGML_ASSERT(slot.can_speculate());

                        // stale candidates: a replay never reads them, a new draft refills them
                        slot.spec_draft_q.clear();

                        if (!slot.spec_draft.empty()) {
                            // we have a previous (partial) draft to reuse
                            if (use_ckpt_tgt) {
                                GGML_ASSERT(!slot.spec_ckpt.empty());
                            }
                        } else {
                            GGML_ASSERT(slot.spec_i_batch.empty());

                            slot.spec_ckpt.update_pos(
                                    slot.prompt.n_tokens(),
                                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                            if (use_ckpt_dft) {
                                slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                            }

                            if (needs_prompt_copy) {
                                slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                            } else {
                                slot.spec_prompt.clear();
                            }

                            const bool spec_reject = slot.use_spec_rejection();
                            const int32_t eff_dft = tick_dft_max >= 0 ? std::min<int32_t>(n_draft_max, tick_dft_max) : n_draft_max;
                            const int32_t eff_sfx = std::min<int32_t>(n_draft_max, tick_sfx_max);

                            common_speculative_get_draft_params(spec.get(), slot.id) = {
                                /* .drafting         = */ (eff_dft > 0 || eff_sfx > 0),
                                /* .n_max            = */ eff_dft,
                                /* .pos0             = */ slot.prompt.tokens.pos_next(),
                                /* .id_last          = */ slot.sampled,
                                /* .prompt           = */ &slot.spec_prompt,
                                /* .result           = */ &slot.spec_draft,
                                /* .result_q         = */ spec_reject ? &slot.spec_draft_q : nullptr,
                                /* .temp             = */ slot.task->params.sampling.temp,
                                /* .seed             = */ slot.task->params.sampling.seed,
                                /* .n_max_lookup     = */ eff_sfx,
                                /* .lookup_exact_len = */ (n_gen_tick >= 2),
                                /* .prompt_live      = */ &slot.prompt.tokens.get_tokens_raw(),
                            };

                            if (eff_dft > 0 || eff_sfx > 0) {
                                drafting.push_back(&slot);
                            }
                        }
                    }
                });
            }

            // generate the actual drafts (if any)
            if (!drafting.empty()) {
                queue_tasks.yield_to_queue([&]() {
                    common_speculative_draft(spec.get());
                });
            }

            // #1312(1b): Enforce strict uniform (1 + min_drafted) verify length across all co-batched generating
            // slots (generating.size() >= 2) so equal_seqs ubatches & CUDA Graphs NEVER split into 2 passes!
            if (generating.size() >= 2) {
                size_t min_drafted = SIZE_MAX;
                for (const server_slot * s_g : generating) {
                    min_drafted = std::min<size_t>(min_drafted, s_g->spec_draft.size());
                }
                if (min_drafted < SIZE_MAX) {
                    for (server_slot * s_g : generating) {
                        if (s_g->spec_draft.size() > min_drafted) {
                            s_g->spec_draft.resize(min_drafted);
                            if (!s_g->spec_draft_q.empty()) {
                                s_g->spec_draft_q.resize(min_drafted);
                            }
                        }
                    }
                }
            }

            // make checkpoints if needed
            iterate(drafting, [&](server_slot & slot) {
                auto & draft = slot.spec_draft;
                auto & ckpt  = slot.spec_ckpt;

                slot.stats.n_draft_tokens += draft.size();

                // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                if (ctx_dft) {
                    if (use_ckpt_dft) {
                        GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    }

                    const llama_pos rm_from = (!use_ckpt_dft && common_speculative_has_drafted_pos0(spec.get(), slot.id))
                        ? (ckpt.pos_max + 2)
                        : (ckpt.pos_max + 1);
                    if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, rm_from, -1)) {
                        GGML_ABORT("failed to remove sequence %d\n", slot.id);
                    }
                }

                if (!draft.empty()) {
                    const bool use_ckpt_tgt =
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                       (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                    const bool use_ckpt_dft =
                       (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                    if (use_ckpt_tgt) {
                        ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                        SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                                ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                                (float) ckpt.size() / 1024 / 1024,
                                (float) ckpt.data_dft.size() / 1024 / 1024);
                    }

                    if (use_ckpt_dft) {
                        ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    }
                }
            });

            // update the batch with the sampled/drafted tokens
            iterate(generating, [&](server_slot & slot) {
                slot.handle_last_sampled_token(batch);
            });
        };

        if (!defer_generating) {
            enqueue_generating_slots();
            tick_had_generating = !generating.empty();
            // #1312(2) / #1464: Keep decode ticks 100% pure decode even if a new HTTP prompt request arrived mid-tick
            // inside yield_to_queue during common_speculative_draft (prevents multi-seq union-slice fattn & Graph breaks)!
            if (tick_had_generating && ((mixed_duty_enabled && env_decode_prio_steps != 0) || rl_cobatch_prompt_cap <= 0 || rl_throughput_prefill)) {
                block_prefill_this_tick = true;
            }
        }

        // process in chunks of params.n_batch; when decode/speculative slots are already in `batch`
        // (batch.size() > 0), cap co-batched prompt tokens so the step remains a single ubatch
        // (`is_single_ubatch == true`), preserving GPU-resident RL sampling (`0 MB` PCIe D2H) and
        // full DFlash-2 batch speculation without multi-ubatch head-of-line stalls (#717 Bug B),
        // while keeping co-batched prompt rows bounded (<= 512 by default) even when `-ub 2048` is used.
        static const int32_t rl_interleave_chunk = []() -> int32_t {
            if (const char * e = std::getenv("LLAMA_RL_PREFILL_CHUNK"); e && e[0]) {
                return std::max<int32_t>(0, std::atoi(e));
            }
            return 0;
        }();
        const int32_t max_mixed_chunk_cfg = (rl_interleave_chunk > 0) ? rl_interleave_chunk : env_mixed_prefill_chunk;
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
        const int32_t init_mixed_cap = (rl_throughput_prefill || has_warm_interactive_pre || heavy_prefill_backlog || eff_cold_age_boost_s > 90.0)
            ? std::min(n_batch, n_ubatch)
            : std::min<int32_t>(std::min(n_batch, n_ubatch), max_mixed_chunk_cfg);
        int32_t n_batch_prompt_limit = (batch.size() > 0)
            ? std::min(std::min(n_batch, n_ubatch), (int32_t) batch.size() + rl_cobatch_prompt_cap)
            : ((defer_generating || rl_throughput_prefill)
                ? init_mixed_cap
                : n_batch);
        int32_t rl_prefill_budget = block_prefill_this_tick
            ? 0
            : (defer_generating
                ? init_mixed_cap
                : (!generating.empty()
                    ? ((rl_cobatch_prompt_cap <= 0) ? 0 : ((rl_interleave_chunk > 0) ? rl_interleave_chunk : std::max<int32_t>(1, n_batch_prompt_limit - (int32_t) batch.size())))
                    : (rl_throughput_prefill ? init_mixed_cap : INT32_MAX)));
        bool mixed_budget_sized_to_slot = false;

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch_prompt_limit
        if (!block_prefill_this_tick && (params_base.cont_batching || batch.size() == 0)) {
            bool add_ok = true; // false means the batch is full, skip remaining slots
            bool skipped_incompat_pre = false;
            int32_t first_incompat_pre_idx = -1;
            int32_t last_prefilled_slot_vec_idx = -1;
            bool lead_slot_selected = false;
            bool lead_slot_is_interactive = false;
            const int32_t n_slots_tot = (int32_t) slots.size();
            int32_t pre_rr_start = (n_slots_tot > 0) ? (int32_t)(pre_lora_rr_cursor % (uint64_t) n_slots_tot) : 0;
            // Universal Shortest-Remaining-Prefill-First (SRPF) (#1199 / #1203):
            if (n_slots_tot > 1) {
                int32_t best_inter_cand      = -1;
                int32_t best_inter_rem       = INT32_MAX;
                int32_t best_bulk_cand       = -1;
                int32_t best_bulk_rem        = INT32_MAX;
                int32_t first_unstarted_bulk = -1;
                int32_t rr_next_bulk_cand    = -1;
                int32_t oldest_ready_cand    = -1;
                int32_t oldest_ready_task_id = INT32_MAX;
                int32_t oldest_any_cand      = -1;
                int32_t oldest_any_task_id   = INT32_MAX;
                int32_t mid_mm_cand          = -1;
                int32_t n_bulk_cands         = 0;
                bool    has_warm_donor_ready = false;
                for (int32_t s_i = 0; s_i < n_slots_tot; ++s_i) {
                    if (slots[s_i].prompt.n_tokens() >= 16384) {
                        has_warm_donor_ready = true;
                        break;
                    }
                }
                for (int32_t off = 0; off < n_slots_tot; ++off) {
                    const int32_t cand = (pre_rr_start + off) % n_slots_tot;
                    int32_t r = -1, np = 0;
                    bool is_inter = false;
                    if (!classify_prompt_slot(slots[cand], r, np, is_inter) || r <= 0) {
                        continue;
                    }
                    if (slot_batched && !slot_batched->can_batch_with(slots[cand])) {
                        continue;
                    }
                    const bool cand_mm_inflight = slots[cand].async_mtmd.is_inflight();
                    const int32_t cand_tid = slots[cand].task ? slots[cand].task->id : INT32_MAX;
                    if (mid_mm_cand < 0 && slots[cand].state == SLOT_STATE_PROCESSING_PROMPT &&
                        slots[cand].mtmd_chunk_row_off > 0 && !cand_mm_inflight) {
                        mid_mm_cand = cand;
                    }
                    if (!cand_mm_inflight && cand_tid < oldest_ready_task_id) {
                        oldest_ready_task_id = cand_tid;
                        oldest_ready_cand    = cand;
                    }
                    if (cand_tid < oldest_any_task_id) {
                        oldest_any_task_id = cand_tid;
                        oldest_any_cand    = cand;
                    }
                    if (is_inter) {
                        if (!cand_mm_inflight && r < best_inter_rem) {
                            best_inter_rem  = r;
                            best_inter_cand = cand;
                        }
                    } else {
                        ++n_bulk_cands;
                        if (first_unstarted_bulk < 0 && slots[cand].state == SLOT_STATE_STARTED) {
                            first_unstarted_bulk = cand;
                        }
                        if (rr_next_bulk_cand < 0 && cand != bulk_srpf_slot && !cand_mm_inflight) {
                            rr_next_bulk_cand = cand;
                        }
                        if (!cand_mm_inflight && r < best_bulk_rem) {
                            best_bulk_rem  = r;
                            best_bulk_cand = cand;
                        } else if (best_bulk_cand < 0 && r < best_bulk_rem) {
                            best_bulk_rem  = r;
                            best_bulk_cand = cand;
                        }
                    }
                }
                if (rl_throughput_prefill) {
                    // #1455: Strict oldest-pending task.id FIFO (+ round-robin cursor tie-break) in RL throughput mode —
                    // prevents slots 0..7 from ever cutting ahead of slots 8..23!
                    const int32_t chosen_fifo = (mid_mm_cand >= 0) ? mid_mm_cand
                        : ((oldest_ready_cand >= 0) ? oldest_ready_cand : oldest_any_cand);
                    if (chosen_fifo >= 0) {
                        pre_rr_start   = chosen_fifo;
                        bulk_srpf_slot = chosen_fifo;
                    }
                    short_pre_burst  = 0;
                    bulk_srpf_streak = 0;
                } else if (best_inter_cand >= 0) {
                    pre_rr_start = best_inter_cand;
                    ++short_pre_burst;
                } else if (first_unstarted_bulk >= 0 && (has_warm_donor_ready || bulk_srpf_streak >= 6)) {
                    pre_rr_start     = first_unstarted_bulk;
                    short_pre_burst  = 0;
                    bulk_srpf_slot   = first_unstarted_bulk;
                    bulk_srpf_streak = 1;
                } else if (best_bulk_cand >= 0) {
                    // #1333 / #1338(2): Strict one-at-a-time SRPF across cold bulk prefills — finish the shortest
                    // remaining cold tab 100% to completion first (zero bulk_quantum=1 round-robin splitting!).
                    const bool stick_mid_mm = (bulk_srpf_slot >= 0 && bulk_srpf_slot < n_slots_tot &&
                        slots[bulk_srpf_slot].is_processing() &&
                        slots[bulk_srpf_slot].state == SLOT_STATE_PROCESSING_PROMPT &&
                        slots[bulk_srpf_slot].mtmd_chunk_row_off > 0 &&
                        (!slot_batched || slot_batched->can_batch_with(slots[bulk_srpf_slot])));
                    const int32_t chosen_bulk = stick_mid_mm ? bulk_srpf_slot : best_bulk_cand;
                    pre_rr_start = chosen_bulk;
                    if (bulk_srpf_slot == chosen_bulk) {
                        ++bulk_srpf_streak;
                    } else {
                        bulk_srpf_slot   = chosen_bulk;
                        bulk_srpf_streak = 1;
                    }
                    short_pre_burst = 0;
                }
            }

            iterate_from(slots, pre_rr_start, [&](server_slot & slot, int32_t slot_vec_idx) {
                if (!add_ok || batch.size() >= n_batch_prompt_limit || rl_prefill_budget <= 0) {
                    return; // batch or time-slice budget is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    if (slot.task->type != SERVER_TASK_TYPE_TRANSCRIBE_RT &&
                        (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_PREEMPTED)) {
                        skipped_incompat_pre = true;
                        if (first_incompat_pre_idx < 0) {
                            first_incompat_pre_idx = slot_vec_idx;
                        }
                    }
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    int32_t slot_rem_cls = -1, slot_np_cls = 0;
                    bool slot_is_inter = false;
                    classify_prompt_slot(slot, slot_rem_cls, slot_np_cls, slot_is_inter);
                    if (lead_slot_selected) {
                        // #1464: Under RL throughput / unified-KV prefill, strictly keep 1 prompt sequence per ubatch
                        // (ubatch.n_seqs_unq == 1) so llama_kv_cache::get_n_kv_slices never merges multi-slot KV spans!
                        if (rl_throughput_prefill || lead_slot_is_interactive || !slot_is_inter || slot_np_cls > 32768 || batch.size() >= 512) {
                            return;
                        }
                    } else {
                        lead_slot_selected       = true;
                        lead_slot_is_interactive = slot_is_inter;
                        if (!rl_throughput_prefill && !has_gen_any && !defer_generating && !slot_is_inter && has_tool_turnaround_sibling) {
                            n_batch_prompt_limit = std::min<int32_t>(n_batch_prompt_limit, std::min<int32_t>(512, n_ubatch));
                            rl_prefill_budget    = std::min<int32_t>(rl_prefill_budget,    std::min<int32_t>(512, n_ubatch));
                        } else if (!rl_throughput_prefill && !has_gen_any && !defer_generating && !slot_is_inter &&
                            slot_np_cls > 163840 && (active_or_warm_slots > 1 || has_recent_warm_sibling)) {
                            n_batch_prompt_limit = std::min<int32_t>(n_batch_prompt_limit, std::max<int32_t>(1024, n_ubatch));
                        }
                    }

                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.mtmd_chunk_idx     = -1;
                        slot.mtmd_chunk_row_off = 0;
                        slot.mtmd_chunk_pos_end = 0;
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                if (can_share_prompt && can_share_task(*slot.task) && !lora_all_alora(slot.lora)) {
                                    const int32_t n_have_cur = are_lora_equal(slot.prompt.lora, slot.lora)
                                        ? slot.prompt.get_shareable_prefix(input_tokens, share_prompt_exact) : 0;
                                    if (n_have_cur < 4096) {
                                        server_slot * best_donor_lazy = nullptr;
                                        int32_t best_n_donor_lazy = 0;
                                        for (auto & other : slots) {
                                            if (other.id == slot.id || other.mtmd_chunk_row_off > 0 || other.prompt.n_tokens() < 2048) {
                                                continue;
                                            }
                                            if (!are_lora_equal(other.prompt.lora, slot.lora)) {
                                                continue;
                                            }
                                            const llama_pos pmax_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), other.id);
                                            if (pmax_tgt < 0) {
                                                continue;
                                            }
                                            if (ctx_dft && llama_memory_seq_pos_min(llama_get_memory(ctx_dft), other.id) < 0) {
                                                continue;
                                            }
                                            const int32_t n_donor = other.prompt.get_shareable_prefix(input_tokens, share_prompt_exact);
                                            if (n_donor <= 0 || n_donor >= (int32_t) input_tokens.size() || n_donor > (int32_t) pmax_tgt) {
                                                continue;
                                            }
                                            if (!slot.task->rl_mm_spans.empty() && slot.task->rl_mm_spans[0].pos < n_donor) {
                                                continue;
                                            }
                                            if (!other.rl_mm_sigs.empty() && other.rl_mm_sigs[0].pos < n_donor) {
                                                continue;
                                            }
                                            if (n_donor < n_have_cur + std::max<int32_t>(1024, slot_sched.n_donor_min)) {
                                                continue;
                                            }
                                            if (n_donor > best_n_donor_lazy) {
                                                best_n_donor_lazy = n_donor;
                                                best_donor_lazy   = &other;
                                            }
                                        }
                                        if (best_donor_lazy != nullptr) {
                                            SLT_INF(slot, "lazy zero-copy sharing %d prefix tokens from slot %d (n_have = %d, donor_tokens = %d)\n",
                                                    best_n_donor_lazy, best_donor_lazy->id, n_have_cur, best_donor_lazy->prompt.n_tokens());
                                            best_donor_lazy->copy_prefix_to(slot, best_n_donor_lazy, share_prompt_exact);
                                        }
                                    }
                                }

                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // Clamp n_past if pre-encoded RL multimodal spans (rl_mm_spans) differ from cached slot.rl_mm_sigs!
                                if (!slot.rl_mm_sigs.empty() || !slot.task->rl_mm_spans.empty()) {
                                    size_t ia = 0, ib = 0;
                                    while (ia < slot.rl_mm_sigs.size() && slot.rl_mm_sigs[ia].pos < n_past) {
                                        if (ib >= slot.task->rl_mm_spans.size()) {
                                            n_past = std::min(n_past, slot.rl_mm_sigs[ia].pos);
                                            break;
                                        }
                                        const auto & a = slot.rl_mm_sigs[ia];
                                        const auto & b = slot.task->rl_mm_spans[ib];
                                        if (a.pos != b.pos || a.n_tok != b.n_tok || a.hash != b.hash) {
                                            n_past = std::min(n_past, std::min(a.pos, b.pos));
                                            break;
                                        }
                                        if (a.pos + a.n_tok > n_past) {
                                            n_past = a.pos;
                                            break;
                                        }
                                        ++ia;
                                        ++ib;
                                    }
                                    if (ib < slot.task->rl_mm_spans.size() && slot.task->rl_mm_spans[ib].pos < n_past) {
                                        n_past = std::min(n_past, slot.task->rl_mm_spans[ib].pos);
                                    }
                                }

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !slot.shares_cells;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);
                        slot.turn_cached_prefix = n_past;
                        while (!slot.rl_mm_sigs.empty() && slot.rl_mm_sigs.back().pos + slot.rl_mm_sigs.back().n_tok > n_past) {
                            slot.rl_mm_sigs.pop_back();
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // Size mixed-prefill slice dynamically to LLAMA_MIXED_PREFILL_TARGET_MS (#1123 Bug C).
                    // Avoid over-splitting routine small tool outputs that nearly fit in one target-ms batch!
                    if (!rl_throughput_prefill && (defer_generating || !generating.empty()) && !mixed_budget_sized_to_slot && rl_prefill_budget > 0) {
                        mixed_budget_sized_to_slot = true;
                        const int32_t eff_n_past_slot = slot.prompt.n_tokens() + std::max<int32_t>(0, slot.mtmd_chunk_row_off);
                        const int32_t rem_all = std::max<int32_t>(0, slot.task->n_tokens() - eff_n_past_slot);
                        const bool is_fast_turnaround_delta = slot_is_inter && (rem_all <= 4096);
                        int32_t dyn_cap = compute_mixed_prefill_step_cap(
                            slot, eff_n_past_slot, n_ubatch, max_mixed_chunk_cfg,
                            heavy_prefill_backlog, is_fast_turnaround_delta, eff_cold_age_boost_s);
                        if (is_fast_turnaround_delta) {
                            const int32_t warm_delta_floor = (eff_n_past_slot <= 131072) ? 512 : 256;
                            dyn_cap = std::max<int32_t>(dyn_cap, std::min<int32_t>(n_ubatch, warm_delta_floor));
                        }
                        const int32_t rem_to_ckpt = std::max<int32_t>(0, rem_all - 24);
                        const int32_t single_pass_absorb_floor = is_fast_turnaround_delta
                            ? ((eff_n_past_slot <= 131072) ? 640 : 512)
                            : ((eff_n_past_slot <= 131072) ? 256 : 160);
                        const int32_t max_absorb  = std::min<int32_t>(
                            n_ubatch,
                            std::max<int32_t>(single_pass_absorb_floor, dyn_cap + std::max<int32_t>(24, dyn_cap / 2)));
                        if (rem_all > 0 && rem_all <= 24) {
                            dyn_cap = std::max<int32_t>(dyn_cap, rem_all);
                        } else if (rem_to_ckpt > dyn_cap && rem_to_ckpt <= max_absorb) {
                            dyn_cap = rem_to_ckpt;
                        } else if (rem_all > dyn_cap && rem_all <= max_absorb) {
                            dyn_cap = rem_all;
                        }
                        rl_prefill_budget = std::min<int32_t>(rl_prefill_budget, dyn_cap);
                        if (defer_generating) {
                            n_batch_prompt_limit = std::min<int32_t>(n_batch_prompt_limit, rl_prefill_budget);
                        }
                        tick_prefill_slot   = &slot;
                        tick_prefill_n_past = eff_n_past_slot;
                    }

                    // truncate any tokens that are beyond n_past for this slot (preserving in-progress sub-sliced mtmd rows, #1246!)
                    llama_pos p0 = slot.prompt.tokens.pos_next();
                    if (slot.mtmd_chunk_idx == slot.prompt.n_tokens() && slot.mtmd_chunk_row_off > 0) {
                        p0 = std::max<llama_pos>(p0, slot.mtmd_chunk_pos_end);
                    } else {
                        slot.mtmd_chunk_idx     = -1;
                        slot.mtmd_chunk_row_off = 0;
                        slot.mtmd_chunk_pos_end = 0;
                    }

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    if (rl_teacher_pfx.seq_id == slot.id) {
                        rl_teacher_pfx.clear();
                    }
                    slot.mem.seq_rm(slot.id, p0, -1);

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd  = false;
                    bool has_rl_mm = false;
                    const bool is_mixed_prefill_tick  = (has_gen_any || defer_generating || !generating.empty());
                    const bool is_sliced_prefill_tick = is_mixed_prefill_tick || (!slot_is_inter && has_tool_turnaround_sibling);
                    bool slot_has_pending_before_mm = false;
                    for (const auto & bt : batch.tokens) {
                        if (bt.id_slot == slot.id) {
                            slot_has_pending_before_mm = true;
                            break;
                        }
                    }

                    // Fused /v1/chat/completions mtmd strip batcher (#1123 Bug A & Bug B)
                    while (!slot_has_pending_before_mm && rl_prefill_budget > 0) {
                        const int32_t cur_pos0 = slot.prompt.n_tokens();
                        if (
                            cur_pos0 >= slot.task->n_tokens() ||
                            input_tokens[cur_pos0] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_pos0 == slot.n_tokens_split
                        ) {
                            break;
                        }

                        const auto & first_chunk = input_tokens.find_chunk(cur_pos0);
                        const bool use_mrope = mtmd_decode_use_mrope(slot.mctx);
                        const bool can_fuse_mtmd = !is_enc_dec && !mtmd_decode_use_non_causal(slot.mctx, first_chunk.get());

                        if (!can_fuse_mtmd) {
                            metrics_pre_decode();
                            common_set_adapter_lora(ctx_tgt, slot.lora);
                            llama_set_embeddings(ctx_tgt, slot.need_embd());
                            size_t n_tokens_out = 0;
                            int32_t res = 0;
                            queue_tasks.yield_to_queue([&]() {
                                std::lock_guard<std::mutex> lk(rl_mctx_mtx);
                                res = process_mtmd_chunk(slot, slot.mbatch, cur_pos0, n_tokens_out);
                            });
                            if (res != 0) {
                                SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }
                            metrics_queue_prompt(n_tokens_out);
                            slot.stats.n_prompt_processed += n_tokens_out;
                            slot.stats.update_prompt_last();
                            slot.prompt.tokens.push_back_placeholder(first_chunk.get());
                            n_empty_consecutive = 0;
                            has_mtmd = true;
                            if (is_mixed_prefill_tick) {
                                tick_was_mixed_prefill = true;
                                tick_prefill_tokens   += (int32_t) n_tokens_out;
                                tick_prefill_slot      = &slot;
                                rl_prefill_budget      = 0;
                                break;
                            }
                            continue;
                        }

                        int32_t enc_res = 0;
                        if (!slot.mbatch.contains((size_t) cur_pos0)) {
                            if (slot.async_mtmd.pending && slot.async_mtmd.pos0 != cur_pos0) {
                                slot.async_mtmd.cancel();
                            }
                            if (slot.async_mtmd.pending) {
                                if (is_mixed_prefill_tick && !slot.async_mtmd.is_ready()) {
                                    rl_prefill_budget = 0;
                                    break;
                                }
                                auto [rc, mb] = slot.async_mtmd.fut.get();
                                slot.async_mtmd.pending = false;
                                slot.async_mtmd.pos0    = -1;
                                enc_res = rc;
                                if (rc == 0) {
                                    slot.mbatch = std::move(mb);
                                }
                            } else if (is_mixed_prefill_tick) {
                                slot.async_mtmd.pos0    = cur_pos0;
                                slot.async_mtmd.pending = true;
                                slot.async_mtmd.fut     = std::async(std::launch::async,
                                    [this, slot_ptr = &slot, cur_pos0]() -> std::pair<int32_t, server_mbatch> {
                                        std::lock_guard<std::mutex> lk(rl_mctx_mtx);
                                        server_mbatch tmp;
                                        const int32_t rc = encode_mtmd_chunk(*slot_ptr, tmp, (size_t) cur_pos0, 1);
                                        return { rc, std::move(tmp) };
                                    });
                                rl_prefill_budget = 0;
                                break;
                            } else {
                                const int max_mm_chunks = is_sliced_prefill_tick ? 1 : INT32_MAX;
                                queue_tasks.yield_to_queue([&]() {
                                    std::lock_guard<std::mutex> lk(rl_mctx_mtx);
                                    enc_res = encode_mtmd_chunk(slot, slot.mbatch, (size_t) cur_pos0, max_mm_chunks);
                                });
                            }
                        }
                        if (enc_res != 0) {
                            SLT_ERR(slot, "failed to encode mtmd chunk, res = %d\n", enc_res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        const int32_t step_cap = is_sliced_prefill_tick
                            ? std::min<int32_t>(n_ubatch, std::max<int32_t>(16, rl_prefill_budget))
                            : n_ubatch;
                        const int32_t n_embd_inp  = llama_model_n_embd_inp(model_tgt);
                        const int32_t n_task_toks = slot.task->n_tokens();

                        common_batch cbatch(slot.ctx_tgt);
                        std::deque<server_media> fused_media;
                        struct mtmd_fused_op { bool is_chunk; size_t token_idx; llama_token tok; };
                        std::vector<mtmd_fused_op> ops;

                        int32_t   cur   = cur_pos0;
                        int32_t   cn    = 0;
                        llama_pos p_cur = slot.prompt.tokens.pos_next();
                        bool      had_last_logits = false;
                        bool      partial_chunk = false;
                        bool      completed_partial_chunk = false;
                        int32_t   partial_chunk_idx = -1;
                        int32_t   partial_next_row_off = 0;

                        while (cur < n_task_toks && (cn == 0 || cn < step_cap)) {
                            if (slot.n_tokens_split >= 0 && cur >= slot.n_tokens_split) {
                                break;
                            }
                            if (input_tokens[cur] != LLAMA_TOKEN_NULL) {
                                break;
                            }
                            if (!slot.mbatch.contains((size_t) cur)) {
                                break;
                            }
                            const auto & ch = input_tokens.find_chunk(cur);
                            if (mtmd_decode_use_non_causal(slot.mctx, ch.get())) {
                                break;
                            }
                            const int32_t   ch_n     = (int32_t) mtmd_input_chunk_get_n_tokens(ch.get());
                            const llama_pos ch_n_pos = mtmd_input_chunk_get_n_pos(ch.get());
                            const int32_t   r0       = (cur == cur_pos0 && slot.mtmd_chunk_idx == cur_pos0)
                                ? std::clamp<int32_t>(slot.mtmd_chunk_row_off, 0, ch_n)
                                : 0;
                            const int32_t   rem_rows = ch_n - r0;
                            if (rem_rows <= 0) {
                                slot.mtmd_chunk_idx     = -1;
                                slot.mtmd_chunk_row_off = 0;
                                slot.mtmd_chunk_pos_end = 0;
                                break;
                            }
                            if (is_sliced_prefill_tick && rem_rows > (step_cap - cn)) {
                                if (cn > 0) {
                                    break;
                                }
                                const int32_t take_rows = std::max<int32_t>(16, std::min<int32_t>(rem_rows, step_cap));
                                fused_media.emplace_back(slot.mbatch, ch.get(), p_cur, use_mrope);
                                for (int32_t r = r0; r < r0 + take_rows; ++r) {
                                    const bool is_last  = ((cur + r) == (n_task_toks - 1));
                                    const bool want_out = slot.need_embd() || is_last;
                                    if (is_last && !slot.need_embd()) {
                                        had_last_logits = true;
                                    }
                                    fused_media.back().add(cbatch, r, (size_t) n_embd_inp, slot.id, want_out);
                                }
                                partial_chunk        = true;
                                partial_chunk_idx    = cur_pos0;
                                partial_next_row_off = r0 + take_rows;
                                cn += take_rows;
                                break;
                            }
                            if (cn > 0 && (cn + rem_rows) > step_cap) {
                                break;
                            }
                            fused_media.emplace_back(slot.mbatch, ch.get(), p_cur, use_mrope);
                            for (int32_t r = r0; r < ch_n; ++r) {
                                const bool is_last = ((cur + r) == (n_task_toks - 1));
                                const bool want_out = slot.need_embd() || is_last;
                                if (is_last && !slot.need_embd()) {
                                    had_last_logits = true;
                                }
                                fused_media.back().add(cbatch, r, (size_t) n_embd_inp, slot.id, want_out);
                            }
                            ops.push_back({ true, (size_t) cur, LLAMA_TOKEN_NULL });
                            cur   += ch_n;
                            cn    += rem_rows;
                            p_cur += ch_n_pos;
                            if (r0 > 0) {
                                completed_partial_chunk = true;
                                break;
                            }
                            if (slot.n_tokens_split >= 0 && cur >= slot.n_tokens_split) {
                                break;
                            }

                            int32_t next_mm_pos = -1;
                            for (int32_t la = 1; la <= 16 && (cur + la) < n_task_toks; ++la) {
                                if (slot.n_tokens_split >= 0 && (cur + la) > slot.n_tokens_split) break;
                                if (input_tokens[cur + la - 1] == LLAMA_TOKEN_NULL) break;
                                if (!slot.task->rl_mm_spans.empty() && slot.task->find_rl_mm_span(cur + la - 1) != nullptr) break;
                                if (input_tokens[cur + la] == LLAMA_TOKEN_NULL) {
                                    next_mm_pos = cur + la;
                                    break;
                                }
                            }
                            const int32_t bridge_len = (next_mm_pos > cur) ? (next_mm_pos - cur) : 0;
                            const int32_t bridge_lim = std::min<int32_t>(n_ubatch, std::max<int32_t>(step_cap, cn + 2));
                            if (bridge_len > 0 && (cn + bridge_len) <= bridge_lim) {
                                bool bridge_ok = true;
                                std::vector<const float *> bridge_ptrs;
                                bridge_ptrs.reserve((size_t) bridge_len);
                                for (int32_t bp = cur; bp < next_mm_pos; ++bp) {
                                    const llama_token btok = input_tokens[bp];
                                    const float * te = (btok != LLAMA_TOKEN_NULL) ? get_rl_tok_embd_f32(btok, n_embd_inp) : nullptr;
                                    if (!te) { bridge_ok = false; break; }
                                    bridge_ptrs.push_back(te);
                                }
                                if (bridge_ok) {
                                    for (int32_t bi = 0; bi < bridge_len; ++bi) {
                                        const llama_pos p_b = p_cur + bi;
                                        const llama_pos pos_arr[GGML_MROPE_SECTIONS] = { p_b, p_b, p_b, p_b };
                                        cbatch.add_embd({ bridge_ptrs[bi], 1, (size_t) n_embd_inp }, pos_arr, slot.id, slot.need_embd());
                                        ops.push_back({ false, (size_t) (cur + bi), input_tokens[cur + bi] });
                                    }
                                    cur   += bridge_len;
                                    cn    += bridge_len;
                                    p_cur += bridge_len;
                                    continue;
                                }
                            }
                            break;
                        }

                        if (cn <= 0) {
                            break;
                        }

                        metrics_pre_decode();
                        common_set_adapter_lora(ctx_tgt, slot.lora);
                        llama_set_embeddings(ctx_tgt, slot.need_embd());
                        const int32_t max_sub = std::min<int32_t>(n_ubatch, llama_n_batch(ctx_tgt));
                        int32_t dec_res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            for (int32_t off = 0; off < cbatch.size(); off += max_sub) {
                                const int32_t sub_n = std::min<int32_t>(max_sub, cbatch.size() - off);
                                dec_res = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, cbatch.get_sub_batch(off, sub_n));
                                if (dec_res != 0) break;
                                if (slot.spec) {
                                    common_batch sub_spec(slot.ctx_tgt);
                                    sub_spec.n_pos = cbatch.n_pos;
                                    sub_spec.tokens.assign(cbatch.tokens.begin() + off, cbatch.tokens.begin() + off + sub_n);
                                    if (had_last_logits && (off + sub_n == cbatch.size()) && !sub_spec.tokens.empty()) {
                                        sub_spec.tokens.back().output = false;
                                    }
                                    if (!common_speculative_process(slot.spec, sub_spec)) {
                                        dec_res = -2;
                                        break;
                                    }
                                }
                            }
                        });

                        if (dec_res != 0) {
                            SLT_ERR(slot, "failed to decode fused mtmd batch, res = %d\n", dec_res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        for (const auto & op : ops) {
                            if (op.is_chunk) {
                                const auto & ch = input_tokens.find_chunk(op.token_idx);
                                slot.prompt.tokens.push_back_placeholder(ch.get());
                            } else {
                                slot.prompt.tokens.push_back(op.tok);
                            }
                        }
                        if (partial_chunk) {
                            llama_pos max_p0_end = slot.mtmd_chunk_pos_end;
                            for (const auto & tk : cbatch.tokens) {
                                max_p0_end = std::max<llama_pos>(max_p0_end, tk.pos[0] + 1);
                            }
                            slot.mtmd_chunk_idx     = partial_chunk_idx;
                            slot.mtmd_chunk_row_off = partial_next_row_off;
                            slot.mtmd_chunk_pos_end = max_p0_end;
                        } else if (completed_partial_chunk) {
                            slot.mtmd_chunk_idx     = -1;
                            slot.mtmd_chunk_row_off = 0;
                            slot.mtmd_chunk_pos_end = 0;
                        }

                        metrics_queue_prompt(cn);
                        slot.stats.n_prompt_processed += cn;
                        slot.stats.update_prompt_last();
                        n_empty_consecutive = 0;
                        has_mtmd = true;

                        if (is_mixed_prefill_tick) {
                            tick_was_mixed_prefill = true;
                            tick_prefill_tokens   += cn;
                            tick_prefill_slot      = &slot;
                            rl_prefill_budget      = 0;
                            break;
                        }
                        if (is_sliced_prefill_tick) {
                            rl_prefill_budget = 0;
                            break;
                        }
                    }

                    // Process pre-encoded /rl/rollout multimodal embedding spans (exact parity with /rl/teacher_lp & /rl/baton_step!)
                    if (!slot.task->rl_mm_spans.empty()) {
                        bool slot_has_pending = false;
                        for (const auto & bt : batch.tokens) {
                            if (bt.id_slot == slot.id) {
                                slot_has_pending = true;
                                break;
                            }
                        }
                        while (!slot_has_pending && rl_prefill_budget > 0) {
                            const int32_t cur_pos0 = slot.prompt.n_tokens();
                            if (slot.task->find_rl_mm_span(cur_pos0) == nullptr) break;
                            common_set_adapter_lora(ctx_tgt, slot.lora);
                            const int32_t n_embd_inp = llama_model_n_embd_inp(model_tgt);
                            const int32_t step_cap = is_mixed_prefill_tick
                                ? std::min<int32_t>(n_ubatch, std::max<int32_t>(16, rl_prefill_budget))
                                : n_ubatch;
                            if (step_cap <= 0) break;

                            std::vector<float> fused_embd;
                            fused_embd.reserve((size_t) std::min<int32_t>(step_cap, 1024) * (size_t) n_embd_inp);
                            struct completed_span_sig { int32_t pos; int32_t n_tok; uint64_t hash; };
                            std::vector<completed_span_sig> done_sigs;

                            int32_t cur = cur_pos0;
                            int32_t cn  = 0;
                            const int32_t n_task_toks = slot.task->n_tokens();

                            while (cn < step_cap && cur < n_task_toks) {
                                const auto * sp = slot.task->find_rl_mm_span(cur);
                                if (sp) {
                                    const int32_t off  = cur - sp->pos;
                                    const int32_t take = std::min<int32_t>(step_cap - cn, sp->n_tok - off);
                                    if (take <= 0) break;
                                    const float * src = sp->embd.data() + (size_t) off * (size_t) n_embd_inp;
                                    fused_embd.insert(fused_embd.end(), src, src + (size_t) take * (size_t) n_embd_inp);
                                    cur += take;
                                    cn  += take;
                                    if (cur == sp->pos + sp->n_tok) {
                                        done_sigs.push_back({sp->pos, sp->n_tok, sp->hash});
                                    } else {
                                        break;
                                    }
                                    continue;
                                }
                                int32_t next_sp_pos = -1;
                                for (int32_t la = 1; la <= 16 && (cur + la) < n_task_toks; ++la) {
                                    if (input_tokens[cur + la - 1] == LLAMA_TOKEN_NULL) break;
                                    if (slot.task->find_rl_mm_span(cur + la) != nullptr) {
                                        next_sp_pos = cur + la;
                                        break;
                                    }
                                }
                                if (next_sp_pos > cur && (cn + (next_sp_pos - cur)) <= step_cap) {
                                    bool bridge_ok = true;
                                    for (int32_t bp = cur; bp < next_sp_pos; ++bp) {
                                        const llama_token btok = input_tokens[bp];
                                        const float * te = (btok != LLAMA_TOKEN_NULL) ? get_rl_tok_embd_f32(btok, n_embd_inp) : nullptr;
                                        if (!te) { bridge_ok = false; break; }
                                        fused_embd.insert(fused_embd.end(), te, te + n_embd_inp);
                                    }
                                    if (!bridge_ok) {
                                        fused_embd.resize((size_t) cn * (size_t) n_embd_inp);
                                        break;
                                    }
                                    cn += (next_sp_pos - cur);
                                    cur = next_sp_pos;
                                    continue;
                                }
                                break;
                            }

                            if (cn <= 0) break;
                            const llama_pos p_cur0 = slot.prompt.tokens.pos_next();
                            llama_batch eb = llama_batch_init(cn, n_embd_inp, 1);
                            std::memcpy(eb.embd, fused_embd.data(), (size_t) cn * (size_t) n_embd_inp * sizeof(float));
                            for (int32_t j = 0; j < cn; ++j) {
                                eb.pos[j]       = p_cur0 + j;
                                eb.n_seq_id[j]  = 1;
                                eb.seq_id[j][0] = slot.id;
                                eb.logits[j]    = ((cur_pos0 + j) == (n_task_toks - 1)) ? 1 : 0;
                            }
                            eb.n_tokens = cn;
                            const int rc = llama_decode(ctx_tgt, eb);
                            llama_batch_free(eb);
                            if (rc != 0) {
                                send_error(slot, "llama_decode failed on rl_mm_span", ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }
                            if (slot.spec) {
                                common_batch sbatch(slot.ctx_tgt);
                                for (int32_t j = 0; j < cn; ++j) {
                                    const llama_pos p_j = p_cur0 + j;
                                    sbatch.add_embd(
                                        { fused_embd.data() + (size_t) j * (size_t) n_embd_inp, 1, (size_t) n_embd_inp },
                                        &p_j,
                                        slot.id,
                                        false);
                                }
                                if (!common_speculative_process(slot.spec, sbatch)) {
                                    send_error(slot, "failed to process speculative batch on rl_mm_span", ERROR_TYPE_SERVER);
                                    slot.release();
                                    return;
                                }
                            }
                            for (int32_t j = 0; j < cn; ++j) {
                                slot.prompt.tokens.push_back(input_tokens[cur_pos0 + j]);
                            }
                            for (const auto & ds : done_sigs) {
                                slot.rl_mm_sigs.push_back({ds.pos, ds.n_tok, ds.hash});
                            }
                            if (rl_prefill_budget < INT32_MAX) {
                                rl_prefill_budget = std::max<int32_t>(0, rl_prefill_budget - cn);
                            }
                            slot.stats.n_prompt_processed += cn;
                            slot.stats.update_prompt_last();
                            n_empty_consecutive = 0;
                            has_rl_mm = true;
                            if (is_mixed_prefill_tick) {
                                tick_was_mixed_prefill = true;
                                tick_prefill_tokens   += cn;
                                tick_prefill_slot      = &slot;
                                rl_prefill_budget      = 0;
                                break;
                            }
                        }
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // On pure-SWA partial-rm transformers (e.g. Muse Glimmer 1.5, n_swa_reuse = 2048),
                    // Global KV supports exact partial seq_rm and any prior checkpoint with valid SWA state
                    // satisfies cur.pos_min < pos_eval - n_swa + 2 for all future turns. Enforce a minimum
                    // checkpoint stride (default n_swa_reuse / 2 = 1024 tokens) and collapse redundant
                    // {last_user_pos, 24 + n_ubatch, 24} multi-splits so 100-330 token tool turns run in a
                    // single unsplit prefill pass without churning 118 MiB checkpoints twice per turn.
                    const bool pure_swa_part =
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                        n_swa_reuse > 0;
                    static const int32_t env_swa_ckpt_stride = []() -> int32_t {
                        if (const char * e = std::getenv("LLAMA_SWA_CKPT_STRIDE"); e && e[0]) {
                            return std::max<int32_t>(0, std::atoi(e));
                        }
                        return -1;
                    }();
                    const int32_t swa_ckpt_stride = pure_swa_part
                        ? (env_swa_ckpt_stride >= 0
                            ? env_swa_ckpt_stride
                            : std::clamp<int32_t>(n_swa_reuse / 2, 256, std::max<int32_t>(256, params_base.checkpoint_min_step)))
                        : 0;
                    const bool has_any_mm = has_mtmd || has_rl_mm;
                    const int32_t end_ckpt_offset = std::min(n_batch, 24);
                    const int32_t cold_swa_safety_offset = (pure_swa_part && slot.prompt.checkpoints.empty() &&
                        params_base.n_ctx_checkpoints >= 2 && slot.task->n_tokens() >= 8192)
                        ? std::max<int32_t>(4128, params_base.checkpoint_min_step + 64) : 0;
                    const int64_t end_ckpt_pos    = std::max<int64_t>(0, (int64_t) slot.task->n_tokens() - end_ckpt_offset);
                    const int64_t last_ckpt_ntok  = slot.prompt.checkpoints.empty() ? -1 : slot.prompt.checkpoints.back()->n_tokens;
                    bool has_uncheckpointed_media = has_any_mm;
                    if (!has_uncheckpointed_media && (input_tokens.has_mtmd || !slot.task->rl_mm_spans.empty())) {
                        for (int32_t mp = (int32_t) std::max<int64_t>(0, last_ckpt_ntok); mp < slot.task->n_tokens(); ++mp) {
                            if (input_tokens[mp] == LLAMA_TOKEN_NULL ||
                                (!slot.task->rl_mm_spans.empty() && slot.task->find_rl_mm_span(mp) != nullptr)) {
                                has_uncheckpointed_media = true;
                                break;
                            }
                        }
                    }
                    const bool want_end_ckpt = !pure_swa_part ||
                        slot.prompt.checkpoints.empty() ||
                        has_uncheckpointed_media ||
                        end_ckpt_pos >= last_ckpt_ntok + swa_ckpt_stride;

                    const int32_t rem_after_mtmd = slot.task->n_tokens() - slot.prompt.n_tokens();
                    const bool defer_post_mtmd_tail_for_ckpt =
                        has_any_mm && do_checkpoint && want_end_ckpt && rem_after_mtmd > 0 && rem_after_mtmd <= end_ckpt_offset;

                    // add prompt tokens for processing in the current batch
                    while (!defer_post_mtmd_tail_for_ckpt &&
                           slot.prompt.n_tokens() < slot.task->n_tokens() &&
                           batch.size() < n_batch_prompt_limit &&
                           rl_prefill_budget > 0) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }
                        if (!slot.task->rl_mm_spans.empty() && slot.task->find_rl_mm_span(slot.prompt.n_tokens()) != nullptr) {
                            break; // end of text chunk before pre-encoded RL mm_span
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);
                        if (rl_prefill_budget < INT32_MAX) {
                            --rl_prefill_budget;
                        }

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;
                            const bool due_by_step = checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step;

                            if (!pure_swa_part ? (pos == last_user_pos || due_by_step)
                                               : (due_by_step && (end_ckpt_pos - pos >= swa_ckpt_stride))) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 24 + n_ubatch (non-pure-SWA recurrent/hybrid only)
                        //  - 24  (safely precedes <|eom|><|start|>assistant to=self<|message|> / <|thought|> role headers
                        //         so stripping assistant reasoning on the next turn ALWAYS hits ckpt.n_tokens <= lcp; #717 Bug A!)
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint && want_end_ckpt) {
                            bool should_break = false;
                            if (!pure_swa_part) {
                                const int n_last_0 = std::min(n_batch, 24 + n_ubatch);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last_0) {
                                    should_break = true;
                                }
                            } else if (cold_swa_safety_offset > 0 && slot.task->n_tokens() == slot.prompt.n_tokens() + cold_swa_safety_offset) {
                                should_break = true;
                            }
                            if (!should_break && slot.task->n_tokens() == slot.prompt.n_tokens() + end_ckpt_offset) {
                                should_break = true;
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;
                    if (is_mixed_prefill_tick && n_tokens_cur > 0) {
                        tick_was_mixed_prefill = true;
                        tick_prefill_tokens   += (int32_t) n_tokens_cur;
                        tick_prefill_slot      = &slot;
                        rl_prefill_budget      = 0; // strictly 1 prefill slot per mixed tick!
                    }

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const int rem_start = slot.task->n_tokens() - n_tokens_start;
                    const bool post_mtmd_tail =
                        rem_start > 0 && rem_start <= end_ckpt_offset &&
                        n_tokens_start > 0 && (
                            input_tokens[n_tokens_start - 1] == LLAMA_TOKEN_NULL ||
                            (!slot.task->rl_mm_spans.empty() && slot.task->find_rl_mm_span(n_tokens_start - 1) != nullptr));
                    const bool at_ckpt_boundary = want_end_ckpt && (
                        (!pure_swa_part && rem_start == std::min(n_batch, 24 + n_ubatch)) ||
                        (cold_swa_safety_offset > 0 && rem_start == cold_swa_safety_offset) ||
                        (rem_start == end_ckpt_offset) ||
                        post_mtmd_tail);

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool due_by_min_step =
                        slot.prompt.checkpoints.empty() ||
                        n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step;
                    const bool is_user_ckpt = is_user_start && (
                        !pure_swa_part
                            ? (n_tokens_start == last_user_pos || due_by_min_step)
                            : (due_by_min_step && (end_ckpt_pos - n_tokens_start >= swa_ckpt_stride)));

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;
                        slot.reset_spec_neural_throttle();

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts an eligible user
                        // message or lands on an active turn-end checkpoint boundary.
                        if (!(pure_swa_part ? is_user_ckpt : is_user_start) && !at_ckpt_boundary) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks, or when 0 tokens were added in this pass
                    do_checkpoint = do_checkpoint && !has_any_mm && (n_tokens_cur > 0);

                    // no need to create checkpoints that are too close together, unless at an eligible turn boundary
                    do_checkpoint = do_checkpoint && (
                            is_user_ckpt ||
                            at_ckpt_boundary ||
                            (pure_swa_part ? (slot.prompt.checkpoints.empty() && slot.prompt.n_tokens() == slot.task->n_tokens())
                                           : due_by_min_step));
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max, is_user_start);
                    }
                }

                last_prefilled_slot_vec_idx = slot_vec_idx;

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });

            if (skipped_incompat_pre && first_incompat_pre_idx >= 0) {
                if (!generating.empty()) {
                    if (++incompat_pre_streak >= env_lora_rr_quantum) {
                        pre_lora_rr_cursor = (uint64_t) first_incompat_pre_idx;
                        incompat_pre_streak = 0;
                        force_incompat_prefill_tick = true;
                    }
                } else if (++pre_lora_streak >= 1) {
                    pre_lora_rr_cursor = (uint64_t) first_incompat_pre_idx;
                    pre_lora_streak = 0;
                }
            } else {
                incompat_pre_streak = 0;
                pre_lora_streak = 0;
                if (!has_pre_any) {
                    pre_lora_rr_cursor = 0;
                } else if (last_prefilled_slot_vec_idx >= 0 && (rl_throughput_prefill || !add_ok || batch.size() >= n_batch_prompt_limit || rl_prefill_budget <= 0) && n_slots_tot > 0) {
                    // Strict round-robin prefill fairness across homogeneous same-LoRA slots (#936 / #1455)
                    pre_lora_rr_cursor = (uint64_t)((last_prefilled_slot_vec_idx + 1) % n_slots_tot);
                }
            }
        }

        if (defer_generating && batch.size() == 0) {
            block_prefill_this_tick = true;
            enqueue_generating_slots();
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            int32_t res = 0;
            if (!slot.mbatch.contains(cur_token_idx)) {
                // encode on the worker thread, so we can still handle metrics tasks
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
            }

            const int32_t n_batch_before = batch.size();
            if (res != 0 || !batch.add_media(slot.id, { slot.mbatch, chunk.get(), slot.prompt.tokens.pos_next(), mtmd_decode_use_mrope(slot.mctx) }, slot.need_embd())) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        server_slot * victim = get_slot_by_id(id_victim);

        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_i_batch.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED) {
            victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
            victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
            victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
        }

        metrics.n_kv_preempted++;
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        victim->state         = SLOT_STATE_PREEMPTED;
        victim->preempt_epoch = n_slot_release;

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        bool want_rl_lse = false;
        bool can_gpu_fast_all = has_output;
        const bool has_synth = spec && !common_speculative_get_synth_probs(spec.get()).empty();
        for (const auto & slot : slots) {
            if (!slot.is_processing()) continue;
            if (slot.task && slot.task->params.rl_logprobs) {
                want_rl_lse = true;
            }
            if (can_gpu_fast_all) {
                if (!slot.task || slot.task->is_parent() ||
                        slot.task->type == SERVER_TASK_TYPE_EMBEDDING ||
                        slot.task->type == SERVER_TASK_TYPE_RERANK ||
                        slot.task->type == SERVER_TASK_TYPE_DECISION ||
                        slot.task->params.sampling.n_probs > 0 ||
                        has_synth || slot.spec_is_replay ||
                        (slot.use_spec_rejection() && !slot.spec_draft_q.empty()) ||
                        !slot.smpl || !common_sampler_get_gpu_fast_params(slot.smpl.get(), nullptr, nullptr)) {
                    can_gpu_fast_all = false;
                }
            }
        }
        llama_set_rl_capture_lse(ctx_tgt, want_rl_lse);
        llama_set_rl_skip_host_logits(ctx_tgt, can_gpu_fast_all);

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        // Pre-sample non-speculative & speculative generating slots on GPU (1 tiny kernel + <2 KiB D2H,
        // skipping 51.72 MB PCIe full-vocab logit transfer and 70+ ms 4-core CPU 202k-vocab sorts!).
        struct nonspec_sample_job {
            server_slot * slot;
            int tok_idx;
            llama_token id = LLAMA_TOKEN_NULL;
            bool from_gpu  = false;
            float lp_pol   = 0.0f;
            float prob_smp = 1.0f;
        };
        std::vector<nonspec_sample_job> nonspec_jobs;
        for (auto & slot : slots) {
            if (!is_inside_view(slot.i_batch)) continue;
            const bool will_sample =
                (slot.state == SLOT_STATE_GENERATING) ||
                (slot.state == SLOT_STATE_DONE_PROMPT &&
                 slot.task->type != SERVER_TASK_TYPE_EMBEDDING &&
                 slot.task->type != SERVER_TASK_TYPE_RERANK &&
                 slot.task->type != SERVER_TASK_TYPE_DECISION);
            if (!will_sample) continue;
            if (slot.can_speculate() && !slot.spec_draft.empty()) continue;
            nonspec_jobs.push_back({ &slot, slot.i_batch - off, LLAMA_TOKEN_NULL, false, 0.0f, 1.0f });
        }

        struct spec_verify_job {
            server_slot * slot;
            std::vector<int32_t> spec_i_batch;
            common_sampler_ptr smpl_save;
            std::vector<llama_token> accepted;
            std::vector<float> spec_out_probs;
            std::vector<float> spec_lp_pol;
            bool from_gpu = false;
        };
        std::vector<spec_verify_job> spec_jobs;
        std::unordered_map<int, size_t> spec_job_idx;
        if (spec) {
            for (auto & slot : slots) {
                if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                        slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                    continue;
                }
                spec_job_idx[slot.id] = spec_jobs.size();
                spec_jobs.push_back({ &slot, std::move(slot.spec_i_batch), nullptr, {}, {}, {}, false });
            }
        }

        bool ran_gpu_batch_sample = false;
        if (!nonspec_jobs.empty() || !spec_jobs.empty()) {
            const bool has_synth_now = spec && !common_speculative_get_synth_probs(spec.get()).empty();
            bool all_gpu_ok = !has_synth_now;
            std::vector<int32_t>                 gpu_bidxs;
            std::vector<llama_rl_gpu_sample_req> gpu_reqs;
            std::vector<uint8_t>                 ns_has_dist(nonspec_jobs.size(), 0);
            std::vector<uint8_t>                 sp_has_dist(spec_jobs.size(), 0);
            std::vector<size_t>                  sp_q_off   (spec_jobs.size(), 0);

            if (all_gpu_ok) {
                gpu_bidxs.reserve(nonspec_jobs.size() + spec_jobs.size() * 16);
                gpu_reqs .reserve(nonspec_jobs.size() + spec_jobs.size() * 16);

                for (size_t k = 0; k < nonspec_jobs.size(); ++k) {
                    llama_rl_gpu_sample_req req = {};
                    bool has_dist = false;
                    if (!common_sampler_get_gpu_fast_params(nonspec_jobs[k].slot->smpl.get(), &req, &has_dist)) {
                        all_gpu_ok = false;
                        break;
                    }
                    if (has_dist) {
                        if (!common_sampler_gpu_peek_uniforms(nonspec_jobs[k].slot->smpl.get(), 1, &req.u_rand)) {
                            all_gpu_ok = false;
                            break;
                        }
                    }
                    ns_has_dist[k] = has_dist ? 1 : 0;
                    gpu_bidxs.push_back(nonspec_jobs[k].tok_idx);
                    gpu_reqs .push_back(req);
                }
            }
            if (all_gpu_ok) {
                for (size_t k = 0; k < spec_jobs.size(); ++k) {
                    auto & slot = *spec_jobs[k].slot;
                    if (slot.spec_is_replay || (slot.use_spec_rejection() && !slot.spec_draft_q.empty())) {
                        all_gpu_ok = false;
                        break;
                    }
                    llama_rl_gpu_sample_req base_req = {};
                    bool has_dist = false;
                    if (!common_sampler_get_gpu_fast_params(slot.smpl.get(), &base_req, &has_dist)) {
                        all_gpu_ok = false;
                        break;
                    }
                    const size_t n_q = spec_jobs[k].spec_i_batch.size();
                    std::vector<double> u_vec(n_q, 0.0);
                    if (has_dist) {
                        if (!common_sampler_gpu_peek_uniforms(slot.smpl.get(), (int32_t) n_q, u_vec.data())) {
                            all_gpu_ok = false;
                            break;
                        }
                    }
                    sp_has_dist[k] = has_dist ? 1 : 0;
                    sp_q_off[k]    = gpu_reqs.size();
                    for (size_t i = 0; i < n_q; ++i) {
                        llama_rl_gpu_sample_req r_i = base_req;
                        r_i.u_rand = u_vec[i];
                        gpu_bidxs.push_back(spec_jobs[k].spec_i_batch[i]);
                        gpu_reqs .push_back(r_i);
                    }
                }
            }

            if (all_gpu_ok && !gpu_reqs.empty()) {
                scoped_timer timer(t_sampl, n_sampl);
                std::vector<llama_rl_gpu_sample_out> gpu_outs(gpu_reqs.size());
                if (llama_eval_rl_gpu_sample(ctx_tgt, gpu_bidxs.data(), gpu_reqs.data(), (int32_t) gpu_reqs.size(), gpu_outs.data())) {
                    ran_gpu_batch_sample = true;
                    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);

                    for (size_t k = 0; k < nonspec_jobs.size(); ++k) {
                        auto & jb = nonspec_jobs[k];
                        const auto & out = gpu_outs[k];
                        if (out.overflow == 0) {
                            if (ns_has_dist[k]) {
                                common_sampler_gpu_commit_draws(jb.slot->smpl.get(), 1);
                            }
                            jb.id       = out.tok_id;
                            jb.lp_pol   = out.lp_pol;
                            jb.prob_smp = out.prob_smp;
                            jb.from_gpu = true;
                        } else {
                            jb.id = common_sampler_sample(jb.slot->smpl.get(), jb.slot->ctx_tgt, jb.tok_idx);
                        }
                    }

                    for (size_t k = 0; k < spec_jobs.size(); ++k) {
                        auto & jb   = spec_jobs[k];
                        auto & slot = *jb.slot;
                        jb.smpl_save.reset(common_sampler_clone(slot.smpl.get()));
                        const auto & draft = slot.spec_draft;
                        const size_t n_q   = jb.spec_i_batch.size();
                        GGML_ASSERT(n_q == draft.size() + 1);
                        jb.accepted.reserve(n_q);
                        jb.spec_out_probs.reserve(n_q);
                        jb.spec_lp_pol.reserve(n_q);
                        jb.from_gpu = true;

                        size_t i = 0;
                        for (; i < draft.size(); ++i) {
                            const auto & out = gpu_outs[sp_q_off[k] + i];
                            llama_token id;
                            if (out.overflow == 0) {
                                if (sp_has_dist[k]) {
                                    common_sampler_gpu_commit_draws(slot.smpl.get(), 1);
                                }
                                id = out.tok_id;
                                jb.spec_out_probs.push_back(out.prob_smp);
                                jb.spec_lp_pol   .push_back(out.lp_pol);
                            } else {
                                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, jb.spec_i_batch[i], false);
                                float p_id = 0.0f;
                                const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), false);
                                if (cur_p) {
                                    if (cur_p->selected >= 0 && (size_t) cur_p->selected < cur_p->size && cur_p->data[cur_p->selected].id == id) {
                                        p_id = cur_p->data[cur_p->selected].p;
                                    } else {
                                        for (size_t c = 0; c < cur_p->size; ++c) {
                                            if (cur_p->data[c].id == id) { p_id = cur_p->data[c].p; break; }
                                        }
                                    }
                                }
                                jb.spec_out_probs.push_back(p_id);
                                jb.spec_lp_pol   .push_back(slot.task->params.rl_logprobs ? llama_get_rl_lp_pol_ith(slot.ctx_tgt, jb.spec_i_batch[i], id) : 0.0f);
                            }
                            common_sampler_accept(slot.smpl.get(), id, true);
                            jb.accepted.push_back(id);
                            if (draft[i] != id || (llama_vocab_is_eog(vocab_tgt, id) && i + 1 < draft.size())) {
                                break;
                            }
                        }
                        if (i == draft.size()) {
                            const auto & out = gpu_outs[sp_q_off[k] + i];
                            llama_token id;
                            if (out.overflow == 0) {
                                if (sp_has_dist[k]) {
                                    common_sampler_gpu_commit_draws(slot.smpl.get(), 1);
                                }
                                id = out.tok_id;
                                jb.spec_out_probs.push_back(out.prob_smp);
                                jb.spec_lp_pol   .push_back(out.lp_pol);
                            } else {
                                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, jb.spec_i_batch[i], false);
                                float p_id = 0.0f;
                                const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), false);
                                if (cur_p) {
                                    if (cur_p->selected >= 0 && (size_t) cur_p->selected < cur_p->size && cur_p->data[cur_p->selected].id == id) {
                                        p_id = cur_p->data[cur_p->selected].p;
                                    } else {
                                        for (size_t c = 0; c < cur_p->size; ++c) {
                                            if (cur_p->data[c].id == id) { p_id = cur_p->data[c].p; break; }
                                        }
                                    }
                                }
                                jb.spec_out_probs.push_back(p_id);
                                jb.spec_lp_pol   .push_back(slot.task->params.rl_logprobs ? llama_get_rl_lp_pol_ith(slot.ctx_tgt, jb.spec_i_batch[i], id) : 0.0f);
                            }
                            common_sampler_accept(slot.smpl.get(), id, true);
                            jb.accepted.push_back(id);
                        }
                    }
                }
            }
        }

        std::unordered_map<int, size_t> nonspec_job_idx;
        for (size_t k = 0; k < nonspec_jobs.size(); ++k) {
            nonspec_job_idx[nonspec_jobs[k].slot->id] = k;
        }
        if (!ran_gpu_batch_sample && nonspec_jobs.size() > 1) {
            scoped_timer timer(t_sampl, n_sampl);
            llama_synchronize(ctx_tgt);
            (void) llama_get_logits_ith(ctx_tgt, nonspec_jobs[0].tok_idx);
            common_parallel_for((int) nonspec_jobs.size(), [&](int k) {
                auto & jb = nonspec_jobs[k];
                jb.id = common_sampler_sample(jb.slot->smpl.get(), jb.slot->ctx_tgt, jb.tok_idx);
            });
        }

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            const nonspec_sample_job * p_ns_job = nullptr;
            auto it_pre = nonspec_job_idx.find(slot.id);
            if (it_pre != nonspec_job_idx.end() && nonspec_jobs[it_pre->second].id != LLAMA_TOKEN_NULL) {
                p_ns_job = &nonspec_jobs[it_pre->second];
                id = p_ns_job->id;
            } else {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);
            if (slot.spec_neural_throttled && is_think_exit_token(id)) {
                slot.reset_spec_neural_throttle();
            }

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (slot.task->params.rl_logprobs) {
                if (p_ns_job && p_ns_job->from_gpu) {
                    result.rl_lp_pol = p_ns_job->lp_pol;
                    result.rl_lp_smp = (slot.task->params.sampling.temp <= 0.0f)
                        ? 0.0f
                        : std::log(std::max(p_ns_job->prob_smp, 1e-30f));
                } else {
                    result.rl_lp_pol = llama_get_rl_lp_pol_ith(slot.ctx_tgt, tok_idx, result.tok);
                    if (slot.task->params.sampling.temp <= 0.0f) {
                        result.rl_lp_smp = 0.0f;
                    } else {
                        float p_smp = 0.0f;
                        const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), false);
                        if (cur_p) {
                            if (cur_p->selected >= 0 && (size_t) cur_p->selected < cur_p->size && cur_p->data[cur_p->selected].id == result.tok) {
                                p_smp = cur_p->data[cur_p->selected].p;
                            } else {
                                for (size_t k = 0; k < cur_p->size; ++k) {
                                    if (cur_p->data[k].id == result.tok) { p_smp = cur_p->data[k].p; break; }
                                }
                            }
                        }
                        result.rl_lp_smp = std::log(std::max(p_smp, 1e-30f));
                    }
                }
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        if (!ran_gpu_batch_sample && spec && spec_jobs.size() > 1) {
            llama_synchronize(ctx_tgt);
            (void) llama_get_logits_ith(ctx_tgt, spec_jobs[0].spec_i_batch[0]);
            const auto & synth_probs = common_speculative_get_synth_probs(spec.get());
            common_parallel_for((int) spec_jobs.size(), [&](int k) {
                auto & jb = spec_jobs[k];
                auto & slot = *jb.slot;
                jb.smpl_save.reset(common_sampler_clone(slot.smpl.get()));
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();
                std::vector<float> * p_out_probs = slot.task->params.rl_logprobs ? &jb.spec_out_probs : nullptr;
                if (!synth_probs.empty()) {
                    jb.accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, jb.spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    jb.accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, jb.spec_i_batch, slot.spec_draft, p_out_probs);
                } else if (use_rejection) {
                    jb.accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, jb.spec_i_batch, slot.spec_draft, slot.spec_draft_q, false, p_out_probs);
                } else {
                    jb.accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, jb.spec_i_batch, slot.spec_draft, false, p_out_probs);
                }
            });
        }

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            auto it_sj = spec_job_idx.find(slot.id);
            if (it_sj == spec_job_idx.end()) {
                return;
            }
            auto & sj = spec_jobs[it_sj->second];

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(sj.spec_i_batch);

            // verify and try to accept the draft
            std::vector<float> spec_out_probs;
            std::vector<float> spec_lp_pol;
            bool spec_from_gpu = sj.from_gpu;
            bool was_lookup = false;
            {
                common_sampler_ptr smpl_save;
                std::vector<llama_token> accepted;
                if (!sj.accepted.empty()) {
                    smpl_save      = std::move(sj.smpl_save);
                    accepted       = std::move(sj.accepted);
                    spec_out_probs = std::move(sj.spec_out_probs);
                    spec_lp_pol    = std::move(sj.spec_lp_pol);
                } else {
                    smpl_save.reset(common_sampler_clone(slot.smpl.get()));

                    GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                    GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                    const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                    // drafters that fill no distribution fall back here
                    const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                    std::vector<float> * p_out_probs = slot.task->params.rl_logprobs ? &spec_out_probs : nullptr;
                    if (!synth_probs.empty()) {
                        // synthetic acceptance replaces verification entirely, so it comes first
                        accepted = server_sample_and_accept_synth(
                                slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                                synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                    } else if (slot.spec_is_replay) {
                        accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, p_out_probs);
                    } else if (use_rejection) {
                        accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q, false, p_out_probs);
                    } else {
                        accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, false, p_out_probs);
                    }
                }

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                was_lookup = common_speculative_last_was_lookup(spec.get(), slot.id);
                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            const bool was_replay = slot.spec_is_replay;
            size_t n_accepted = ids.size() - 1;
            if (was_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            if (!was_replay && n_draft > 0 && params_base.speculative.adaptive_spec_enabled() && params_base.speculative.has_dflash()) {
                static const int32_t env_thr_steps   = common_params_speculative::env_int_clamped("LLAMA_SPEC_THROTTLE_STEPS", 6, 2, 64);
                static const int32_t env_thr_low_pct = common_params_speculative::env_int_clamped("LLAMA_SPEC_THROTTLE_LOW_PCT", 25, 1, 90);
                const float low_thold = 0.01f * (float) env_thr_low_pct;

                bool exit_think = false;
                for (const llama_token tok_chk : ids) {
                    if (is_think_exit_token(tok_chk)) {
                        exit_think = true;
                        break;
                    }
                }

                if (exit_think || (was_lookup && n_accepted >= 2)) {
                    slot.reset_spec_neural_throttle();
                } else if (!was_lookup) {
                    const float step_acc = (float) n_accepted / (float) n_draft;
                    slot.spec_neural_ema_acc = 0.75f * slot.spec_neural_ema_acc + 0.25f * step_acc;
                    slot.spec_neural_steps++;

                    if (slot.spec_neural_throttled) {
                        if (n_accepted == n_draft || slot.spec_neural_ema_acc >= 0.50f) {
                            slot.reset_spec_neural_throttle();
                        }
                    } else if (slot.spec_neural_steps >= env_thr_steps && slot.spec_neural_ema_acc < low_thold) {
                        slot.spec_neural_throttled = true;
                    }
                }
            }

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                if (slot.task->params.rl_logprobs) {
                    if (spec_from_gpu && i < spec_lp_pol.size()) {
                        result.rl_lp_pol = spec_lp_pol[i];
                    } else {
                        result.rl_lp_pol = llama_get_rl_lp_pol_ith(slot.ctx_tgt, spec_i_batch[i], result.tok);
                    }
                    if (slot.task->params.sampling.temp <= 0.0f) {
                        result.rl_lp_smp = 0.0f;
                    } else {
                        float p_smp = (i < spec_out_probs.size()) ? spec_out_probs[i] : 0.0f;
                        if (p_smp <= 0.0f) {
                            const float * probs_arr = llama_get_sampled_probs_ith(slot.ctx_tgt, spec_i_batch[i]);
                            const llama_token * cands_arr = llama_get_sampled_candidates_ith(slot.ctx_tgt, spec_i_batch[i]);
                            const uint32_t n_p = llama_get_sampled_probs_count_ith(slot.ctx_tgt, spec_i_batch[i]);
                            if (probs_arr && cands_arr && n_p > 0) {
                                for (uint32_t k = 0; k < n_p; ++k) {
                                    if (cands_arr[k] == result.tok) { p_smp = probs_arr[k]; break; }
                                }
                            }
                        }
                        result.rl_lp_smp = std::log(std::max(p_smp, 1e-30f));
                    }
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ": keep-alive\n\n"; // flush HTTP 200 SSE headers + initial heartbeat comment (#1311(a))
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ": keep-alive\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files,
            meta->chat_params.force_pure_content);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    auto make_rl_simple_handler = [this](server_task_type ttype) -> server_http_context::handler_t {
        return [this, ttype](const server_http_req & req) {
            auto res = create_response();
            json body = req.body.empty() ? json::object() : json::parse(req.body);
            auto & rd = res->rd;
            {
                server_task task(ttype);
                task.id = rd.get_new_id();
                task.rl_payload = std::move(body);
                rd.post_task(std::move(task));
            }
            auto result = rd.next(req.should_stop);
            if (!result) {
                GGML_ASSERT(req.should_stop());
                return res;
            }
            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }
            json out_j = result->to_json();
            res->ok(out_j);
            if (out_j.is_object() && out_j.contains("http_status") && out_j["http_status"].is_number_integer()) {
                res->status = out_j["http_status"].get<int>();
            }
            return res;
        };
    };

    this->post_rl_lora_init    = make_rl_simple_handler(SERVER_TASK_TYPE_RL_LORA_INIT);
    this->post_rl_lora_load    = make_rl_simple_handler(SERVER_TASK_TYPE_RL_LORA_LOAD);
    this->post_rl_lora_export  = make_rl_simple_handler(SERVER_TASK_TYPE_RL_LORA_EXPORT);
    this->post_rl_steering_set = make_rl_simple_handler(SERVER_TASK_TYPE_RL_STEERING_SET);
    this->post_rl_teacher_lp   = make_rl_simple_handler(SERVER_TASK_TYPE_RL_TEACHER_LP);
    this->post_rl_baton_step     = make_rl_simple_handler(SERVER_TASK_TYPE_RL_BATON_STEP);
    this->post_rl_baton_fd_check = make_rl_simple_handler(SERVER_TASK_TYPE_RL_BATON_FD_CHECK);
    this->post_rl_baton_grads_export = make_rl_simple_handler(SERVER_TASK_TYPE_RL_BATON_GRADS_EXPORT);
    this->post_rl_encode_image       = make_rl_simple_handler(SERVER_TASK_TYPE_RL_ENCODE_IMAGE);
    this->post_rl_clone_slot         = make_rl_simple_handler(SERVER_TASK_TYPE_RL_CLONE_SLOT);

    this->post_rl_rollout = [this](const server_http_req & req) {
        auto res = create_response();
        res->set_req(&req);
        try {
            const json body = json::parse(req.body);
            const bool stream = body.value("stream", false);
            json cmpl_req = json::object();
            if (body.contains("prompt_ids")) {
                cmpl_req["prompt"] = body.at("prompt_ids");
            } else if (body.contains("prompt")) {
                cmpl_req["prompt"] = body.at("prompt");
            } else {
                res->error(format_error_response("Missing 'prompt_ids' or 'prompt'", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const int n_cmpl = std::max(1, body.value("n", 1));
            cmpl_req["n_predict"]          = body.value("max_tokens", body.value("n_predict", 256));
            cmpl_req["temperature"]        = body.value("temperature", 1.0f);
            cmpl_req["top_p"]              = body.value("top_p", 0.95f);
            cmpl_req["top_k"]              = body.value("top_k", 64);
            cmpl_req["min_p"]              = body.value("min_p", 0.0f);
            cmpl_req["seed"]               = body.value("seed", (int) LLAMA_DEFAULT_SEED);
            cmpl_req["cache_prompt"]       = body.value("save_cache", true);
            cmpl_req["return_tokens"]      = true;
            cmpl_req["rl_return_logprobs"] = true;
            cmpl_req["stream"]             = stream;
            if (body.contains("stop")) {
                cmpl_req["stop"] = body.at("stop");
            }
            if (body.contains("id_slot")) {
                cmpl_req["id_slot"] = body.at("id_slot");
            }
            if (body.contains("use_lora") && !body.at("use_lora").get<bool>()) {
                cmpl_req["lora"] = json::array(); // all adapters scale=0.0 (NO_LORA)
            } else if (body.contains("lora")) {
                cmpl_req["lora"] = body.at("lora");
            }

            // Tokenize prompt once and dispatch n_cmpl completion tasks with native sibling prefix-sharing + DFlash-2
            auto prompt_tokens = tokenize_input_prompts(
                ctx_server.vocab,
                ctx_server.mctx,
                cmpl_req.at("prompt"),
                /*add_special=*/ false,
                /*parse_special=*/ true,
                ctx_server.init_opt);
            if (prompt_tokens.empty()) {
                res->error(format_error_response("Empty prompt", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const auto prompt_id_vec = prompt_tokens[0].get_text_tokens();

            auto & rd = res->rd;
            std::vector<server_task> tasks;
            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id      = rd.get_new_id();
            task.index   = 0;
            task.id_slot = body.value("id_slot", -1);
            task.tokens  = std::move(prompt_tokens[0]);
            task.params  = server_schema::eval_llama_cmpl_schema(
                ctx_server.vocab,
                params,
                meta->logit_bias_eog,
                cmpl_req);
            task.params.n_cmpl        = n_cmpl;
            task.params.return_tokens = true;
            task.params.rl_logprobs   = true;
            task.params.stream        = stream;
            if (body.contains("use_lora") && !body.at("use_lora").get<bool>()) {
                task.params.lora.clear();
                task.params.lora[-1] = 0.0f; // non-empty map => construct_lora_list sets ALL adapters to 0.0 (NO_LORA)
            }
            if (body.contains("mm_spans") && body.at("mm_spans").is_array()) {
                const int32_t n_embd_inp = llama_model_n_embd_inp(ctx_server.model_tgt);
                for (const auto & sj : body.at("mm_spans")) {
                    server_task::rl_mm_span_owned sp;
                    sp.pos   = sj.at("pos").get<int32_t>();
                    sp.n_tok = sj.at("n_tok").get<int32_t>();
                    if (sp.n_tok <= 0) continue;
                    if (sj.contains("mm_id")) {
                        server_context_impl::rl_mm_cache_entry ent;
                        const std::string mid = sj.at("mm_id").get<std::string>();
                        const int32_t mm_off = sj.value("mm_off", 0);
                        if (!ctx_server.rl_mm_cache_get(mid, ent) || mm_off < 0 || mm_off + sp.n_tok > ent.n_tok || ent.n_embd != n_embd_inp) {
                            res->error(format_error_response("mm_id not found or shape mismatch in /rl/rollout: " + mid, ERROR_TYPE_INVALID_REQUEST));
                            return res;
                        }
                        sp.hash = ent.hash ^ ((uint64_t) mm_off * 1099511628211ULL);
                        const float * src = ent.embd->data() + (size_t) mm_off * (size_t) n_embd_inp;
                        sp.embd.assign(src, src + (size_t) sp.n_tok * (size_t) n_embd_inp);
                    } else {
                        auto raw = rl_base64_decode(sj.at("embd_f32_b64").get<std::string>());
                        if (raw.size() != (size_t) sp.n_tok * (size_t) n_embd_inp * sizeof(float)) {
                            res->error(format_error_response("mm_spans embd_f32_b64 size mismatch in /rl/rollout", ERROR_TYPE_INVALID_REQUEST));
                            return res;
                        }
                        // FNV-1a 64-bit content hash for exact KV prefix-cache invalidation
                        uint64_t h = 14695981039346656037ULL;
                        for (uint8_t b : raw) { h ^= b; h *= 1099511628211ULL; }
                        sp.hash = h;
                        sp.embd.resize((size_t) sp.n_tok * (size_t) n_embd_inp);
                        std::memcpy(sp.embd.data(), raw.data(), raw.size());
                    }
                    task.rl_mm_spans.push_back(std::move(sp));
                }
                std::sort(task.rl_mm_spans.begin(), task.rl_mm_spans.end(),
                    [](const auto & a, const auto & b) { return a.pos < b.pos; });
            }
            for (int j = 1; j < n_cmpl; ++j) {
                task.add_child(task.id, rd.get_new_id());
            }
            tasks.push_back(std::move(task));
            rd.post_tasks(std::move(tasks));

            auto build_cmpl_json = [](const server_task_result_cmpl_final * fin, int idx) -> json {
                const char * fr_str = (fin->stop == STOP_TYPE_EOS) ? "eos" :
                                      (fin->stop == STOP_TYPE_WORD) ? "word" :
                                      (fin->stop == STOP_TYPE_LIMIT_TOKEN || fin->stop == STOP_TYPE_LIMIT_CONTEXT || fin->stop == STOP_TYPE_LIMIT_TIME) ? "length" : "none";
                return json {
                    {"index",          idx},
                    {"comp_ids",       fin->tokens},
                    {"text",           fin->content.text},
                    {"lp_pol_f32_b64", rl_base64_encode(fin->rl_lp_pol.data(), fin->rl_lp_pol.size() * sizeof(float))},
                    {"lp_smp_f32_b64", rl_base64_encode(fin->rl_lp_smp.data(), fin->rl_lp_smp.size() * sizeof(float))},
                    {"finish_reason",  fr_str},
                    {"has_eos",        fin->stop == STOP_TYPE_EOS},
                    {"kv_reused",      fin->n_prompt_tokens_cache},
                    {"n_prompt",       fin->n_prompt_tokens},
                    {"n_decoded",      fin->n_decoded},
                    {"n_drafted",      fin->stats.n_draft_verif_steps},
                    {"n_accepted",     fin->stats.n_draft_accepted},
                    {"timings",        fin->stats.to_json()},
                };
            };

            if (!stream) {
                std::vector<json> completions((size_t) n_cmpl);
                uint64_t lora_ver = 0;
                int got = 0;
                while (got < n_cmpl) {
                    auto result = rd.next(req.should_stop);
                    if (!result) {
                        GGML_ASSERT(req.should_stop());
                        return res;
                    }
                    if (result->is_error()) {
                        res->error(result->to_json());
                        return res;
                    }
                    auto * fin = dynamic_cast<server_task_result_cmpl_final *>(result.get());
                    if (!fin) continue;
                    lora_ver = fin->rl_lora_version;
                    const int idx = (fin->index < (size_t) n_cmpl) ? (int) fin->index : got;
                    completions[(size_t) idx] = build_cmpl_json(fin, idx);
                    ++got;
                }

                json out = json {
                    {"ok",           true},
                    {"lora_version", lora_ver},
                    {"prompt_ids",   prompt_id_vec},
                    {"completions",  completions},
                };
                res->ok(out);
                return res;
            }

            // Streaming mode (stream=true): wait for first event so upfront validation/context errors
            // return a proper HTTP error status before switching to Content-Type: text/event-stream.
            auto first_result = rd.next(req.should_stop);
            if (!first_result) {
                GGML_ASSERT(req.should_stop());
                return res;
            }
            if (first_result->is_error()) {
                res->error(first_result->to_json());
                return res;
            }

            struct rl_stream_state {
                int n_cmpl = 1;
                int got = 0;
                uint64_t lora_ver = 0;
                bool done_queued = false;
                llama_tokens prompt_ids;
                std::vector<json> completions;
                std::vector<float> first_lp_pol;
                std::vector<float> first_lp_smp;
            };
            auto st = std::make_shared<rl_stream_state>();
            st->n_cmpl = n_cmpl;
            st->prompt_ids = prompt_id_vec;
            st->completions.resize((size_t) n_cmpl);

            auto format_sse = [](const json & ev) -> std::string {
                return "data: " + safe_json_to_str(ev) + "\n\n";
            };

            auto format_done_event = [st, format_sse]() -> std::string {
                const json & c0 = st->completions[0];
                json done_ev = json {
                    {"type",           "done"},
                    {"ok",             true},
                    {"lora_version",   st->lora_ver},
                    {"prompt_ids",     st->prompt_ids},
                    {"completions",    st->completions},
                    {"comp_ids",       c0.at("comp_ids")},
                    {"text",           c0.at("text")},
                    {"lp_pol_f32_b64", c0.at("lp_pol_f32_b64")},
                    {"lp_smp_f32_b64", c0.at("lp_smp_f32_b64")},
                    {"lp_pol",         st->first_lp_pol},
                    {"lp_smp",         st->first_lp_smp},
                    {"finish_reason",  c0.at("finish_reason")},
                    {"has_eos",        c0.at("has_eos")},
                    {"kv_reused",      c0.at("kv_reused")},
                    {"n_prompt",       c0.at("n_prompt")},
                    {"n_decoded",      c0.at("n_decoded")},
                    {"n_drafted",      c0.at("n_drafted")},
                    {"n_accepted",     c0.at("n_accepted")},
                    {"timings",        c0.at("timings")},
                };
                return format_sse(done_ev);
            };

            auto process_stream_result = [st, build_cmpl_json, format_sse, format_done_event](const server_task_result_ptr & r, std::string & out) -> bool {
                if (r->is_error()) {
                    out = format_sse(json {{"type", "error"}, {"error", r->to_json()}});
                    st->done_queued = true;
                    return false;
                }
                if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(r.get())) {
                    if (!part->tokens.empty()) {
                        json ev = json {
                            {"type",      "delta"},
                            {"token_ids", part->tokens},
                            {"n_decoded", part->n_decoded},
                        };
                        if (st->n_cmpl > 1) {
                            ev["index"] = part->index;
                        }
                        out = format_sse(ev);
                    } else {
                        out.clear();
                    }
                    return true;
                }
                if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(r.get())) {
                    st->lora_ver = fin->rl_lora_version;
                    const int idx = (fin->index < (size_t) st->n_cmpl) ? (int) fin->index : st->got;
                    st->completions[(size_t) idx] = build_cmpl_json(fin, idx);
                    if (idx == 0) {
                        st->first_lp_pol = fin->rl_lp_pol;
                        st->first_lp_smp = fin->rl_lp_smp;
                    }
                    ++st->got;
                    if (st->got >= st->n_cmpl) {
                        out = format_done_event();
                        st->done_queued = true;
                        return false;
                    }
                    out.clear();
                    return true;
                }
                out.clear();
                return true;
            };

            res->status = 200;
            res->content_type = "text/event-stream";
            process_stream_result(first_result, res->data);

            const int32_t sse_ping_s = params.sse_ping_interval > 0 ? params.sse_ping_interval : 15;
            res->set_next([res_this = res.get(), st, process_stream_result, format_sse, sse_ping_s](std::string & output) -> bool {
                auto effective_should_stop = [&res_this]() {
                    return res_this->should_stop();
                };
                try {
                    if (effective_should_stop()) {
                        return false;
                    }
                    if (!res_this->data.empty()) {
                        output = std::move(res_this->data);
                        res_this->data.clear();
                        return !st->done_queued;
                    }
                    if (st->done_queued || !res_this->rd.has_next()) {
                        output.clear();
                        return false;
                    }

                    // Loop until we produce a non-empty SSE chunk, a keepalive ping, termination, or disconnect.
                    while (true) {
                        if (effective_should_stop()) {
                            return false;
                        }
                        if (!res_this->rd.has_next()) {
                            output.clear();
                            return false;
                        }
                        bool ping_timeout = false;
                        const int64_t t0 = ggml_time_ms();
                        auto result = res_this->rd.next([&ping_timeout, t0, sse_ping_s, &effective_should_stop]() {
                            if (effective_should_stop()) {
                                return true;
                            }
                            if (sse_ping_s > 0 && ggml_time_ms() - t0 > (int64_t) sse_ping_s * 1000) {
                                ping_timeout = true;
                                return true;
                            }
                            return false;
                        });
                        if (ping_timeout) {
                            output = ":\n\n";
                            return true;
                        }
                        if (!result) {
                            return false;
                        }
                        const bool cont = process_stream_result(result, output);
                        if (!output.empty() || !cont) {
                            return cont;
                        }
                    }
                } catch (const std::exception & e) {
                    output = format_sse(json {{"type", "error"}, {"error", format_error_response(e.what(), ERROR_TYPE_SERVER)}});
                    st->done_queued = true;
                    return false;
                }
            });
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        }
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
