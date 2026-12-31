#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

struct nemochonk_fused_wqkvg {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * w = nullptr;
};

static ggml_tensor * nemochonk_get_fused_wqkvg(
        ggml_tensor * wq, ggml_tensor * wk, ggml_tensor * wv, ggml_tensor * wg) {
    static const bool enabled = []() {
        const char * e = std::getenv("LLAMA_NEMOCHONK_FUSE_WQKVG");
        return !e || e[0] != '0';
    }();
    if (!enabled || !wq || !wk || !wv || !wg) return nullptr;
    if (!wq->data || !wk->data || !wv->data || !wg->data) return nullptr;
    if (!wq->buffer || !wk->buffer || !wv->buffer || !wg->buffer) return nullptr;
    if (wq->type != wk->type || wq->type != wv->type || wq->type != wg->type) return nullptr;
    if (wq->ne[0] != wk->ne[0] || wq->ne[0] != wv->ne[0] || wq->ne[0] != wg->ne[0]) return nullptr;
    if (wq->nb[1] != wk->nb[1] || wq->nb[1] != wv->nb[1] || wq->nb[1] != wg->nb[1]) return nullptr;
    if (!ggml_is_contiguous(wq) || !ggml_is_contiguous(wk) || !ggml_is_contiguous(wv) || !ggml_is_contiguous(wg)) return nullptr;

    static std::mutex mu;
    static std::unordered_map<const void *, nemochonk_fused_wqkvg> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(wq->data);
    if (it != cache.end()) {
        return it->second.w;
    }

    const int64_t K = wq->ne[0];
    const int64_t N_tot = wq->ne[1] + wk->ne[1] + wv->ne[1] + wg->ne[1];
    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * fused = ggml_new_tensor_2d(ctx, wq->type, K, N_tot);
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(wq->buffer);
    const size_t nbytes = ggml_nbytes(fused);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, nbytes);
    if (!buf) {
        ggml_free(ctx);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fused->buffer = buf;
    fused->data = ggml_backend_buffer_get_base(buf);

    std::vector<uint8_t> tmp(nbytes);
    size_t off = 0;
    for (ggml_tensor * t : { wq, wk, wv, wg }) {
        const size_t tb = ggml_nbytes(t);
        ggml_backend_tensor_get(t, tmp.data() + off, 0, tb);
        off += tb;
    }
    ggml_backend_tensor_set(fused, tmp.data(), 0, nbytes);

    cache[wq->data] = nemochonk_fused_wqkvg{ ctx, buf, fused };
    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "nemochonk: fused wqkv_gate [%lld, %lld] (%.1f MiB/layer, 4->1 GDP launch)\n",
                (long long) K, (long long) N_tot, nbytes / (1024.0 * 1024.0));
    }
    return fused;
}

static ggml_tensor * nemochonk_top_k_rows(
        ggml_context * ctx,
        ggml_tensor  * top_k,
        ggml_tensor  * score,
        ggml_tensor  * slice_rows,
        int64_t        n_kv,
        int64_t        n_res,
        int64_t        n_group,
        ggml_type      type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(!slice_rows || (slice_rows->type == GGML_TYPE_I32 && slice_rows->ne[0] == 1 && slice_rows->ne[1] == score->ne[0]));
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    GGML_ASSERT(n_group >= 1 && n_group <= 8);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1) / n_group;
    const int64_t ne1    = (type == GGML_TYPE_I32) ? n_grp1 : n_grp1 * n_group;

    ggml_tensor * args[] = { top_k, score, slice_rows };
    const int n_args = slice_rows ? 3 : 2;
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, n_args,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    std::memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    return res;
}

static ggml_tensor * nemochonk_tp_allreduce(ggml_context * ctx, ggml_tensor * x, uint32_t tp_size) {
    if (tp_size <= 1) {
        return x;
    }
    ggml_tensor * args[] = { x };
    return ggml_custom_4d(ctx, x->type, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1,
            nullptr, 1, const_cast<char *>("ggml_internal_tp_allreduce"));
}

static ggml_tensor * nemochonk_tp_allgather(ggml_context * ctx, ggml_tensor * x, uint32_t tp_size) {
    if (tp_size <= 1) {
        return x;
    }
    ggml_tensor * args[] = { x };
    return ggml_custom_4d(ctx, x->type, x->ne[0] * tp_size, x->ne[1], x->ne[2], x->ne[3], args, 1,
            nullptr, 1, const_cast<char *>("ggml_internal_tp_allgather"));
}

static ggml_tensor * nemochonk_tp_embd(ggml_context * ctx, ggml_tensor * embd, ggml_tensor * tokens) {
    ggml_tensor * args[] = { embd, tokens };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, embd->ne[0], tokens->ne[0], 1, 1, args, 2,
            nullptr, 1, const_cast<char *>("ggml_internal_tp_embd"));
}

static ggml_tensor * nemochonk_lightning_indexer_rows(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k,
        ggml_tensor  * weights,
        ggml_tensor  * mask,
        ggml_tensor  * kv_rows) {
    GGML_ASSERT(q->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && mask->type == GGML_TYPE_F16);
    GGML_ASSERT(kv_rows && kv_rows->type == GGML_TYPE_I32);
    GGML_ASSERT(q->ne[0] == k->ne[0] && k->ne[1] == 1 && k->ne[3] == 1);
    GGML_ASSERT(kv_rows->ne[0] == mask->ne[0] && kv_rows->ne[1] == q->ne[3]);
    GGML_ASSERT(mask->ne[1] == q->ne[2] && mask->ne[2] == 1 && q->ne[3] % mask->ne[3] == 0);
    GGML_ASSERT(q->ne[1] == weights->ne[0] && q->ne[2] == weights->ne[1] && weights->ne[2] == 1 && weights->ne[3] == q->ne[3]);

    ggml_tensor * args[] = { q, k, weights, mask, kv_rows };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, kv_rows->ne[0], q->ne[2], 1, q->ne[3], args, 5,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_lightning_indexer_rows"));
}

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key("nemochonk.tp.size",                 hparams.tp_size, false);
    ml.get_key("nemochonk.tp.rank",                 hparams.tp_rank, false);
    if (hparams.tp_size == 0) { hparams.tp_size = 1; }
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }

    if (hparams.tp_size > 1) {
        fprintf(stderr, "NEMOCHONK TP LOADED: tp_size=%u tp_rank=%u\n", hparams.tp_size, hparams.tp_rank);
        const uint32_t tp = hparams.tp_size;
        hparams.ssm_n_group /= tp;
        hparams.ssm_dt_rank /= tp;
        hparams.ssm_d_inner /= tp;
        for (uint32_t & nh : hparams.n_head_arr) {
            nh /= tp;
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;
    const int64_t tp       = hparams.tp_size > 1 ? hparams.tp_size : 1;
    const int64_t n_vocab_local = n_vocab / tp;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab_local}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab_local}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {(2*n_embd)/tp, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)/tp}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i)/tp, n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i) / tp;

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = nemochonk_tp_allgather(ctx0, build_lora_mm(model.output, x), hparams.tp_size);
    if (draft) {
        ggml_tensor * mm = res->t_logits;
        if (mm->op != GGML_OP_MUL_MAT && mm->src[0] && mm->src[0]->op == GGML_OP_MUL_MAT) {
            mm = mm->src[0];
        }
        if (mm->op == GGML_OP_MUL_MAT) {
            // Hint for draft-only Q4 lm_head acceleration (target trunk verification remains exact BF16).
            mm->op_params[2] = 0x4D545034; // "MTP4"
        }
    }
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    ggml_tensor * x = nullptr;
    if (hparams.tp_size > 1 && ubatch.token) {
        auto inp_tok = std::make_unique<llm_graph_input_embd>(n_embd);
        inp_tok->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_tok->tokens);
        x = nemochonk_tp_allreduce(ctx0, nemochonk_tp_embd(ctx0, model.tok_embd, inp_tok->tokens), hparams.tp_size);
        res->add_input(std::move(inp_tok));
    } else {
        x = build_inp_embd(model.tok_embd);
    }
    if (!cparams.embeddings_layer_inp.empty() && cparams.embeddings_layer_inp[0]) {
        res->t_layer_inp[0] = x;
        cb(res->t_layer_inp[0], "layer_inp", 0);
        ggml_build_forward_expand(gf, res->t_layer_inp[0]);
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    ggml_build_forward_expand(gf, streams);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        auto * out = build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
        ggml_build_forward_expand(gf, out);
        return out;
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_build_forward_expand(gf, update);
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
        ggml_build_forward_expand(gf, streams);
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        if (il == 0) cb(cur, "gdp_out0", il);
        if (il == 3) cb(cur, "attn_out3", il);
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (il == 0) cb(cur, "ffn_norm0", il);
            if (il == 3) cb(cur, "ffn_norm3", il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                cur = nemochonk_tp_allreduce(ctx0, cur, hparams.tp_size);
            }
            if (il == 0) cb(cur, "ffn_out0", il);
            if (il == 3) cb(cur, "ffn_out3", il);
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    auto * out = read(model.hc_head_read, model.output_norm, -1);
    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = out;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
    }
    return out;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? (hparams.tp_size > 1 ? nemochonk_tp_allreduce(ctx0, nemochonk_tp_embd(ctx0, model.tok_embd, input->tokens), hparams.tp_size) : ggml_get_rows(ctx0, model.tok_embd, input->tokens)) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * eh = ggml_concat(ctx0, e, h, 0);
    if (hparams.tp_size > 1) {
        const int64_t chunk = (2 * n_embd) / hparams.tp_size;
        eh = ggml_cont_2d(ctx0, ggml_view_2d(ctx0, eh, chunk, n_tokens, eh->nb[1], (size_t) hparams.tp_rank * chunk * eh->nb[0]), chunk, n_tokens);
    }
    auto * x = nemochonk_tp_allreduce(ctx0, build_lora_mm(l.nextn.eh_proj, eh), hparams.tp_size);
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    static const bool disable_kv_rows = []() {
        const char * e = std::getenv("LLAMA_NEMOCHONK_DISABLE_KV_ROWS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool disable_sliced_idx = []() {
        const char * e = std::getenv("LLAMA_NEMOCHONK_DISABLE_SLICED_IDX");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool rl_exact_k = []() {
        const char * e1 = std::getenv("RL_EXACT_K");
        const char * e2 = std::getenv("VOLTA_RL_EXACT_K");
        return (e1 && (e1[0] == '1' || e1[0] == '2')) || (e2 && e2[0] == '1');
    }();

    const auto & l = model.layers[il];
    const float kq_scale = 1.0f / sqrtf(float(n_embd_head_k));
    auto * attn = inp->get_attn();

    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);

    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k_idx = build_lora_mm(l.indexer_attn_k, x);
    k_idx = build_norm(k_idx, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k_idx = ggml_reshape_3d(ctx0, k_idx, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k_idx, attn->get_k_idxs(), il));

    ggml_tensor * kv_rows_in = attn->self_attn_mask.rows;
    const int64_t n_kv_eff   = kv_rows_in ? kv_rows_in->ne[0] : (int64_t) cache->get_n_kv();

    if (n_kv_eff <= hparams.indexer_top_k) {
        return nemochonk_tp_allreduce(ctx0, build_attn(attn, l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il, nullptr, nullptr), hparams.tp_size);
    }

    auto * keys = cache->get_k(ctx0, il);
    const bool use_sliced_idx = kv_rows_in != nullptr && !disable_sliced_idx && !disable_kv_rows &&
        !rl_exact_k && !cparams.training && cparams.flash_attn && keys->ne[3] == 1 &&
        hparams.indexer_top_k <= 2048;

    const int64_t slices = use_sliced_idx ? kv_rows_in->ne[1] : keys->ne[3];
    const int64_t tokens = n_tokens / slices;
    auto * q_idx = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q_idx = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q_idx), dim, heads, tokens, slices);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f / sqrtf(float(dim * heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, slices);

    auto * mask = attn->self_attn_mask.raw;
    auto * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);

    ggml_tensor * scores = nullptr;
    if (use_sliced_idx) {
        scores = nemochonk_lightning_indexer_rows(ctx0, q_idx, keys, weights, mask_f16, kv_rows_in);
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, scores, il});
    } else {
        scores = ggml_lightning_indexer(ctx0, q_idx, keys, weights, mask_f16);
    }
    cb(scores, "indexer_score", il);
    auto * top_k = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(top_k, "indexer_top_k", il);

    const bool use_kv_rows = use_sliced_idx || (!disable_kv_rows && !rl_exact_k &&
        !cparams.training && cparams.flash_attn && cparams.fused_top_k_mask &&
        keys->ne[3] == 1 && kv_rows_in == nullptr &&
        hparams.indexer_top_k <= 2048);

    if (!use_kv_rows) {
        return nemochonk_tp_allreduce(ctx0, build_attn(attn, l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il, nullptr, top_k), hparams.tp_size);
    }

    const int64_t n_kv    = keys->ne[2];
    const int64_t n_group = (n_tokens <= 64 || (slices > 1 && tokens % 4 != 0)) ? 1 : 4;
    const int64_t n_res   = n_group * GGML_PAD(hparams.indexer_top_k, 256);
    const int64_t n_grp1  = (tokens + n_group - 1) / n_group;
    const int64_t n_groups_total = n_grp1 * slices;

    ggml_tensor * slice_rows = use_sliced_idx
        ? ggml_reshape_4d(ctx0, kv_rows_in, 1, kv_rows_in->ne[0], 1, slices)
        : nullptr;

    ggml_tensor * sel_rows = nemochonk_top_k_rows(ctx0, top_k, scores, slice_rows, n_kv, n_res, n_group, GGML_TYPE_I32);
    cb(sel_rows, "indexer_sel_rows", il);
    ggml_tensor * sel_mask = nemochonk_top_k_rows(ctx0, top_k, scores, slice_rows, n_kv, n_res, n_group, GGML_TYPE_F16);
    cb(sel_mask, "indexer_sel_mask", il);

    const llm_fused_op probe_op = use_sliced_idx ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_TOP_K_MASK;
    res->add_fused_node({probe_op, sel_rows, il});
    res->add_fused_node({probe_op, sel_mask, il});

    if (attn->self_k_rot[il]) {
        q = llama_mul_mat_hadamard(ctx0, q, attn->self_k_rot[il]);
        k = llama_mul_mat_hadamard(ctx0, k, attn->self_k_rot[il]);
    }
    if (attn->self_v_rot[il]) {
        v = llama_mul_mat_hadamard(ctx0, v, attn->self_v_rot[il]);
    }

    const auto * mctx_cur = attn->mctx;
    if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
        k = ggml_div(ctx0, k, scale);
    }
    if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
        v = ggml_div(ctx0, v, scale);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, sel_rows);
    ggml_build_forward_expand(gf, sel_mask);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, attn->get_v_idxs(), il));

    ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);

    sel_rows = ggml_reshape_2d(ctx0, sel_rows, n_res, n_groups_total);
    sel_mask = ggml_reshape_4d(ctx0, sel_mask, n_res, n_group, 1, n_groups_total);
    cb(sel_mask, "kq_mask_dsa", il);

    ggml_tensor * q_pad = ggml_pad(ctx0, q, 0, 0, (int) (n_group * n_groups_total - n_tokens), 0);
    ggml_tensor * cur = build_attn_mha(q_pad, k_cache, v_cache, sel_mask, sel_rows,
            nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    cb(cur, "kqv_out", il);

    if (attn->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, attn->self_v_rot[il]);
    }

    return nemochonk_tp_allreduce(ctx0, build_lora_mm(l.wo, cur), hparams.tp_size);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = nemochonk_tp_allreduce(ctx0, latent, hparams.tp_size);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    shared = nemochonk_tp_allreduce(ctx0, shared, hparams.tp_size);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    ggml_tensor * fused_wqkvg = (!loras || loras->empty()) ? nemochonk_get_fused_wqkvg(l.wq, l.wk, l.wv, l.wg) : nullptr;
    ggml_tensor * qkvg_out = fused_wqkvg ? build_lora_mm(fused_wqkvg, x) : nullptr;
    ggml_tensor * qkv = nullptr;
    if (qkvg_out) {
        qkv = ggml_view_3d(ctx0, qkvg_out, channels, t, s, qkvg_out->nb[1], qkvg_out->nb[1] * t, 0);
    } else {
        qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
        qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    }
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    if (il == 0) cb(mixed, "gdp_mixed0", il);

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    // value is zero-padded from v=64 to d=128 and state starts at zero, so columns [v, d) stay
    // identically zero and are immediately sliced away below; hint active_v_cols in op_params[3].
    if (v < d && out->src[0] != nullptr && out->src[0]->op == GGML_OP_GATED_DELTA_NET) {
        out->src[0]->op_params[3] = (int32_t) v;
    }
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    if (il == 0) cb(out, "gdp_core0", il);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    ggml_tensor * gate_out = qkvg_out
        ? ggml_view_2d(ctx0, qkvg_out, v * h, n_tokens, qkvg_out->nb[1], channels * qkvg_out->nb[0])
        : build_lora_mm(l.wg, x);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, gate_out));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return nemochonk_tp_allreduce(ctx0, build_lora_mm(l.wo, out), hparams.tp_size);
}
