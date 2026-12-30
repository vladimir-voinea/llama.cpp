#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <map>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

namespace {

std::mutex g_ondemand_lora_mu;
std::vector<llama_adapter_lora *> g_ondemand_lora_lru; // front = LRU, back = MRU

int llama_lora_gpu_cache_max() {
    static const int val = []() -> int {
        if (const char * e = std::getenv("LLAMA_LORA_GPU_CACHE_MAX"); e && e[0]) {
            return std::max(0, std::atoi(e));
        }
        return 0;
    }();
    return val;
}

bool llama_lora_ondemand_can_eager_load(int max_gpu, bool is_tiny) {
    if (max_gpu <= 0) {
        return true;
    }
    // Tiny <= 32 MiB adapters (e.g. Uncensored 8.3 MiB) preload eagerly for 0-ms switching without consuming a full-size LRU slot;
    // full-size >= 32 MiB --lora-scaled :0.0 adapters defer until first use (~15s faster boot + only active models materialize).
    return is_tiny;
}

int llama_lora_ondemand_count_full_locked() {
    int cnt = 0;
    for (const auto * ad : g_ondemand_lora_lru) {
        if (ad && !ad->is_tiny_ondemand()) {
            ++cnt;
        }
    }
    return cnt;
}

void llama_lora_ondemand_register_resident(llama_adapter_lora * adapter) {
    if (!adapter) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_ondemand_lora_mu);
    g_ondemand_lora_lru.erase(
        std::remove(g_ondemand_lora_lru.begin(), g_ondemand_lora_lru.end(), adapter),
        g_ondemand_lora_lru.end());
    g_ondemand_lora_lru.push_back(adapter);
}

void llama_lora_ondemand_unregister(llama_adapter_lora * adapter) {
    if (!adapter) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_ondemand_lora_mu);
    g_ondemand_lora_lru.erase(
        std::remove(g_ondemand_lora_lru.begin(), g_ondemand_lora_lru.end(), adapter),
        g_ondemand_lora_lru.end());
}

} // namespace

llama_adapter_lora::~llama_adapter_lora() {
    if (ondemand_gpu_eligible) {
        llama_lora_ondemand_unregister(this);
    }
}

void llama_adapter_lora::evict_gpu_if_idle() {
    if (!ondemand_gpu_eligible || !ondemand_gpu_resident || active_ctx_refs > 0) {
        return;
    }
    for (auto & kv : dev_ctx_pairs) {
        for (ggml_tensor * t = ggml_get_first_tensor(kv.second); t != nullptr; t = ggml_get_next_tensor(kv.second, t)) {
            t->data   = nullptr;
            t->buffer = nullptr;
        }
    }
    bufs.clear();
    ondemand_gpu_resident = false;
    LLAMA_LOG_INFO("%s: evicted idle on-demand GPU LoRA '%s' to free VRAM\n", __func__, gguf_source_path.c_str());
}

bool llama_adapter_lora::ensure_gpu_resident() {
    if (!ondemand_gpu_eligible) {
        return true;
    }
    std::lock_guard<std::mutex> lock(g_ondemand_lora_mu);
    if (ondemand_gpu_resident) {
        g_ondemand_lora_lru.erase(
            std::remove(g_ondemand_lora_lru.begin(), g_ondemand_lora_lru.end(), this),
            g_ondemand_lora_lru.end());
        g_ondemand_lora_lru.push_back(this);
        return true;
    }

    const int max_gpu = llama_lora_gpu_cache_max();
    if (max_gpu > 0 && !is_tiny_ondemand()) {
        while (llama_lora_ondemand_count_full_locked() >= max_gpu) {
            auto it_victim = std::find_if(g_ondemand_lora_lru.begin(), g_ondemand_lora_lru.end(),
                [this](const llama_adapter_lora * cand) {
                    return cand != nullptr && cand != this && !cand->is_tiny_ondemand() && cand->active_ctx_refs <= 0;
                });
            if (it_victim == g_ondemand_lora_lru.end()) {
                break;
            }
            llama_adapter_lora * victim = *it_victim;
            g_ondemand_lora_lru.erase(it_victim);
            victim->evict_gpu_if_idle();
        }
    }

    FILE * fp = ggml_fopen(gguf_source_path.c_str(), "rb");
    if (!fp) {
        LLAMA_LOG_ERROR("%s: failed to open '%s' for on-demand GPU LoRA load\n", __func__, gguf_source_path.c_str());
        return false;
    }

    try {
        llama_file gguf_file(fp);
        for (auto & kv : dev_ctx_pairs) {
            for (ggml_tensor * t = ggml_get_first_tensor(kv.second); t != nullptr; t = ggml_get_next_tensor(kv.second, t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
        }
        bufs.clear();
        bufs.reserve(dev_ctx_pairs.size());
        for (auto & kv : dev_ctx_pairs) {
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(kv.second, kv.first) };
            if (!buf) {
                throw std::runtime_error("failed to allocate GPU buffer for on-demand LoRA");
            }
            bufs.emplace_back(std::move(buf));
        }

        std::vector<uint8_t> read_buf;
        for (const auto & sl : ondemand_slices) {
            read_buf.resize(sl.nbytes);
            gguf_file.seek(sl.file_offset, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), sl.nbytes);
            ggml_backend_tensor_set(sl.tensor, read_buf.data(), 0, sl.nbytes);
        }
        std::fclose(fp);
        ondemand_gpu_resident = true;
        g_ondemand_lora_lru.push_back(this);
        LLAMA_LOG_INFO("%s: materialized on-demand GPU LoRA '%s' (resident_lru=%zu/%d)\n",
                __func__, gguf_source_path.c_str(), g_ondemand_lora_lru.size(), max_gpu);
        return true;
    } catch (const std::exception & err) {
        std::fclose(fp);
        for (auto & kv : dev_ctx_pairs) {
            for (ggml_tensor * t = ggml_get_first_tensor(kv.second); t != nullptr; t = ggml_get_next_tensor(kv.second, t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
        }
        bufs.clear();
        ondemand_gpu_resident = false;
        LLAMA_LOG_ERROR("%s: failed to materialize '%s': %s\n", __func__, gguf_source_path.c_str(), err.what());
        return false;
    }
}

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
            // the expert ids of the base tensor are reused for the lora tensors, see build_lora_mm_id()
            if (model_tensor->ne[2] != w.a->ne[2] || model_tensor->ne[2] != w.b->ne[2]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect expert count (hint: maybe wrong base model?)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    for (auto & it : ctx_map) {
        adapter.dev_ctx_pairs.emplace_back(it.first, it.second);
    }

    bool all_non_host_dev = !ctx_map.empty();
    for (auto & it : ctx_map) {
        if (ggml_backend_buft_is_host(it.first)) {
            all_non_host_dev = false;
            break;
        }
    }

    for (auto & it : adapter.ab_map) {
        auto orig = ab_map[it.first];
        auto dev  = it.second;
        for (int side = 0; side < 2; ++side) {
            ggml_tensor * t_orig = (side == 0) ? orig.a : orig.b;
            ggml_tensor * t_dev  = (side == 0) ? dev.a  : dev.b;
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), t_orig->name));
            const size_t size = ggml_nbytes(t_orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", t_orig->name));
            }
            adapter.ondemand_slices.push_back({ t_dev, offs, size });
            adapter.ondemand_total_bytes += size;
        }
    }

    const int max_gpu_loras = llama_lora_gpu_cache_max();
    adapter.ondemand_gpu_eligible = (max_gpu_loras > 0 && !adapter.gguf_source_path.empty() && all_non_host_dev);
    const bool defer_gpu_alloc = adapter.ondemand_gpu_eligible && !llama_lora_ondemand_can_eager_load(max_gpu_loras, adapter.is_tiny_ondemand());

    if (defer_gpu_alloc) {
        adapter.ondemand_gpu_resident = false;
        LLAMA_LOG_INFO("%s: deferred on-demand GPU LoRA '%s' (%zu tensors, 0.00 MiB VRAM until active; cache_max=%d)\n",
                __func__, adapter.gguf_source_path.c_str(), adapter.ab_map.size() * 2, max_gpu_loras);
    } else {
        // allocate tensors / buffers and zero
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }

        // set tensor data
        std::vector<uint8_t> read_buf;
        for (const auto & sl : adapter.ondemand_slices) {
            read_buf.resize(sl.nbytes);
            gguf_file.seek(sl.file_offset, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), sl.nbytes);
            ggml_backend_tensor_set(sl.tensor, read_buf.data(), 0, sl.nbytes);
        }
        adapter.ondemand_gpu_resident = true;
        if (adapter.ondemand_gpu_eligible) {
            llama_lora_ondemand_register_resident(&adapter);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);
    adapter->gguf_source_path = path_lora ? path_lora : "";
    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        fclose(file);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());
        delete adapter;
        fclose(file);
        return nullptr;
    }
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_evict_all_idle_ondemand(void) {
    std::lock_guard<std::mutex> lock(g_ondemand_lora_mu);
    for (auto it = g_ondemand_lora_lru.begin(); it != g_ondemand_lora_lru.end(); ) {
        llama_adapter_lora * cand = *it;
        if (cand && cand->active_ctx_refs <= 0) {
            it = g_ondemand_lora_lru.erase(it);
            cand->evict_gpu_if_idle();
        } else {
            ++it;
        }
    }
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}


// =========================================================================
// RL Training LoRA APIs (Volta Baton RL M1)
// =========================================================================

llama_adapter_lora * llama_adapter_lora_init_rl(
        llama_model * model,
        int32_t r_att,
        int32_t r_ffn,
        float alpha,
        uint64_t seed,
        enum ggml_type dtype) {
    return llama_adapter_lora_init_rl_ext(model, r_att, r_ffn, 0, alpha, seed, dtype);
}

llama_adapter_lora * llama_adapter_lora_init_rl_ext(
        llama_model * model,
        int32_t r_att,
        int32_t r_ffn,
        int32_t r_exp,
        float alpha,
        uint64_t seed,
        enum ggml_type dtype) {
    if (!model || (r_att <= 0 && r_ffn <= 0 && r_exp <= 0)) {
        LLAMA_LOG_ERROR("%s: invalid args (r_att=%d, r_ffn=%d, r_exp=%d)\n", __func__, r_att, r_ffn, r_exp);
        return nullptr;
    }
    if (dtype != GGML_TYPE_F16 && dtype != GGML_TYPE_F32) {
        dtype = GGML_TYPE_F16;
    }

    auto * adapter = new llama_adapter_lora(model);
    adapter->alpha   = alpha;
    adapter->version = 1;

    static const char * k_att_projs[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
        "ssm_alpha.weight", "ssm_beta.weight"
    };
    static const char * k_ffn_projs[] = {
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "ffn_latent_down.weight", "ffn_latent_up.weight"
    };
    static const char * k_exp_projs[] = {
        "ffn_up_exps.weight", "ffn_down_exps.weight"
    };

    try {
        struct target_spec {
            std::string name;
            const ggml_tensor * base_w;
            int32_t rank;
            bool is_3d;
        };
        std::vector<target_spec> targets;
        const uint32_t n_layer = model->hparams.n_layer();
        targets.reserve((size_t)n_layer * 12);

        for (uint32_t il = 0; il < n_layer; ++il) {
            if (r_att > 0) {
                for (const char * p : k_att_projs) {
                    const std::string tname = format("blk.%u.%s", il, p);
                    const ggml_tensor * w = model->get_tensor(tname.c_str());
                    if (w && w->ne[2] == 1 && w->ne[3] == 1) {
                        targets.push_back({tname, w, r_att, false});
                    }
                }
            }
            if (r_ffn > 0) {
                for (const char * p : k_ffn_projs) {
                    const std::string tname = format("blk.%u.%s", il, p);
                    const ggml_tensor * w = model->get_tensor(tname.c_str());
                    if (w && w->ne[2] == 1 && w->ne[3] == 1) {
                        targets.push_back({tname, w, r_ffn, false});
                    }
                }
            }
            if (r_exp > 0) {
                for (const char * p : k_exp_projs) {
                    const std::string tname = format("blk.%u.%s", il, p);
                    const ggml_tensor * w = model->get_tensor(tname.c_str());
                    if (w && w->ne[2] > 1 && w->ne[3] == 1) {
                        targets.push_back({tname, w, r_exp, true});
                    }
                }
            }
        }

        if (targets.empty()) {
            throw std::runtime_error("no matching dense projection tensors found for RL LoRA");
        }

        std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
        const size_t n_tensors = targets.size() * 2;
        auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it == ctx_map.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ n_tensors * ggml_tensor_overhead() + 4096,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * buft_ctx = ggml_init(params);
                if (!buft_ctx) {
                    throw std::runtime_error("ggml_init failed for RL LoRA");
                }
                ctx_map[buft] = buft_ctx;
                adapter->ctxs.emplace_back(buft_ctx);
                return buft_ctx;
            }
            return it->second;
        };

        for (const auto & tg : targets) {
            auto * buft = ggml_backend_buffer_get_type(tg.base_w->buffer);
            ggml_context * dev_ctx = ctx_for_buft(buft);
            // llama.cpp build_lora_mm / build_lora_mm_id convention:
            //   base_w has shape [in_f, out_f] (or [in_f, out_f, n_exp] for 3D MoE experts)
            //   lora_a has shape [in_f, rank]  (or [in_f, rank, n_exp])
            //   lora_b has shape [rank, out_f] (or [rank, out_f, n_exp])
            ggml_tensor * ta = tg.is_3d
                ? ggml_new_tensor_3d(dev_ctx, dtype, tg.base_w->ne[0], tg.rank, tg.base_w->ne[2])
                : ggml_new_tensor_2d(dev_ctx, dtype, tg.base_w->ne[0], tg.rank);
            ggml_tensor * tb = tg.is_3d
                ? ggml_new_tensor_3d(dev_ctx, dtype, tg.rank, tg.base_w->ne[1], tg.base_w->ne[2])
                : ggml_new_tensor_2d(dev_ctx, dtype, tg.rank, tg.base_w->ne[1]);
            ggml_set_name(ta, (tg.name + ".lora_a").c_str());
            ggml_set_name(tb, (tg.name + ".lora_b").c_str());
            adapter->ab_map[tg.name] = llama_adapter_lora_weight(ta, tb);
        }

        adapter->bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first) };
            if (!buf) {
                throw std::runtime_error("failed to allocate GPU buffer for RL LoRA");
            }
            ggml_backend_buffer_clear(buf.get(), 0);
            LLAMA_LOG_INFO("%s: %10s RL LoRA buffer = %8.2f MiB (%zu pairs, r_att=%d, r_ffn=%d, dtype=%s)\n",
                    __func__, ggml_backend_buffer_name(buf.get()),
                    ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0,
                    targets.size(), r_att, r_ffn, ggml_type_name(dtype));
            adapter->bufs.emplace_back(std::move(buf));
        }

        // Deterministic Kaiming-uniform init for A: U(-1/sqrt(in_f), +1/sqrt(in_f)); B stays 0.0
        std::mt19937_64 rng(seed);
        std::vector<float> tmp_f32;
        std::vector<ggml_fp16_t> tmp_f16;

        for (const auto & tg : targets) {
            auto & w = adapter->ab_map.at(tg.name);
            const int64_t in_f = w.a->ne[0];
            const int64_t ne_a = ggml_nelements(w.a);
            const float bound = 1.0f / std::sqrt((float)in_f);
            std::uniform_real_distribution<float> dist(-bound, bound);

            tmp_f32.resize((size_t)ne_a);
            for (int64_t i = 0; i < ne_a; ++i) {
                tmp_f32[(size_t)i] = dist(rng);
            }
            if (dtype == GGML_TYPE_F16) {
                tmp_f16.resize((size_t)ne_a);
                ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), ne_a);
                ggml_backend_tensor_set(w.a, tmp_f16.data(), 0, (size_t)ne_a * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(w.a, tmp_f32.data(), 0, (size_t)ne_a * sizeof(float));
            }
        }

        model->loras.insert(adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed: %s\n", __func__, err.what());
        delete adapter;
        return nullptr;
    }
}

llama_adapter_lora * llama_adapter_lora_init_rl_mtp(
        llama_model * model,
        int32_t r_att,
        int32_t r_ffn,
        int32_t r_exp,
        float alpha,
        uint64_t seed,
        enum ggml_type dtype) {
    if (!model || (r_att <= 0 && r_ffn <= 0 && r_exp <= 0)) {
        LLAMA_LOG_ERROR("%s: invalid args (r_att=%d, r_ffn=%d, r_exp=%d)\n", __func__, r_att, r_ffn, r_exp);
        return nullptr;
    }
    if (dtype != GGML_TYPE_F16 && dtype != GGML_TYPE_F32) {
        dtype = GGML_TYPE_F16;
    }

    auto * adapter = new llama_adapter_lora(model);
    adapter->alpha   = alpha;
    adapter->version = 1;

    static const char * k_mtp_att_projs[] = {
        "nextn.eh_proj.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"
    };
    static const char * k_mtp_ffn_projs[] = {
        "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "ffn_latent_down.weight", "ffn_latent_up.weight"
    };
    static const char * k_mtp_exp_projs[] = {
        "ffn_up_exps.weight", "ffn_down_exps.weight"
    };

    try {
        struct target_spec {
            std::string name;
            const ggml_tensor * base_w;
            int32_t rank;
            bool is_3d;
        };
        std::vector<target_spec> targets;
        const uint32_t n_layer     = model->hparams.n_layer();
        const uint32_t n_layer_all = model->hparams.n_layer_all;
        for (uint32_t il = n_layer; il < n_layer_all; ++il) {
            if (r_att > 0) {
                for (const char * p : k_mtp_att_projs) {
                    const std::string tname = format("blk.%u.%s", il, p);
                    const ggml_tensor * w = model->get_tensor(tname.c_str());
                    if (w && w->ne[2] == 1 && w->ne[3] == 1) {
                        targets.push_back({tname, w, r_att, false});
                    }
                }
            }
            if (r_ffn > 0) {
                for (const char * p : k_mtp_ffn_projs) {
                    const std::string tname = format("blk.%u.%s", il, p);
                    const ggml_tensor * w = model->get_tensor(tname.c_str());
                    if (w && w->ne[2] == 1 && w->ne[3] == 1) {
                        targets.push_back({tname, w, r_ffn, false});
                    }
                }
            }
            if (r_exp > 0) {
                for (const char * p : k_mtp_exp_projs) {
                    const std::string tname = format("blk.%u.%s", il, p);
                    const ggml_tensor * w = model->get_tensor(tname.c_str());
                    if (w && w->ne[2] > 1 && w->ne[3] == 1) {
                        targets.push_back({tname, w, r_exp, true});
                    }
                }
            }
        }

        if (targets.empty()) {
            throw std::runtime_error("no matching MTP draft layer tensors found for RL MTP LoRA");
        }

        std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
        const size_t n_tensors = targets.size() * 2;
        auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it == ctx_map.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ n_tensors * ggml_tensor_overhead() + 4096,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * buft_ctx = ggml_init(params);
                if (!buft_ctx) {
                    throw std::runtime_error("ggml_init failed for RL MTP LoRA");
                }
                ctx_map[buft] = buft_ctx;
                adapter->ctxs.emplace_back(buft_ctx);
                return buft_ctx;
            }
            return it->second;
        };

        for (const auto & tg : targets) {
            auto * buft = ggml_backend_buffer_get_type(tg.base_w->buffer);
            ggml_context * dev_ctx = ctx_for_buft(buft);
            ggml_tensor * ta = tg.is_3d
                ? ggml_new_tensor_3d(dev_ctx, dtype, tg.base_w->ne[0], tg.rank, tg.base_w->ne[2])
                : ggml_new_tensor_2d(dev_ctx, dtype, tg.base_w->ne[0], tg.rank);
            ggml_tensor * tb = tg.is_3d
                ? ggml_new_tensor_3d(dev_ctx, dtype, tg.rank, tg.base_w->ne[1], tg.base_w->ne[2])
                : ggml_new_tensor_2d(dev_ctx, dtype, tg.rank, tg.base_w->ne[1]);
            ggml_set_name(ta, (tg.name + ".lora_a").c_str());
            ggml_set_name(tb, (tg.name + ".lora_b").c_str());
            adapter->ab_map[tg.name] = llama_adapter_lora_weight(ta, tb);
        }

        adapter->bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first) };
            if (!buf) {
                throw std::runtime_error("failed to allocate GPU buffer for RL MTP LoRA");
            }
            ggml_backend_buffer_clear(buf.get(), 0);
            LLAMA_LOG_INFO("%s: %10s RL MTP Drafter LoRA buffer = %8.2f MiB (%zu pairs, r_att=%d, r_ffn=%d, r_exp=%d)\n",
                    __func__, ggml_backend_buffer_name(buf.get()),
                    ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0,
                    targets.size(), r_att, r_ffn, r_exp);
            adapter->bufs.emplace_back(std::move(buf));
        }

        std::mt19937_64 rng(seed);
        std::vector<float> tmp_f32;
        std::vector<ggml_fp16_t> tmp_f16;
        for (const auto & tg : targets) {
            auto & w = adapter->ab_map.at(tg.name);
            const int64_t in_f = w.a->ne[0];
            const int64_t ne_a = ggml_nelements(w.a);
            const float bound = 1.0f / std::sqrt((float)in_f);
            std::uniform_real_distribution<float> dist(-bound, bound);
            tmp_f32.resize((size_t)ne_a);
            for (int64_t i = 0; i < ne_a; ++i) {
                tmp_f32[(size_t)i] = dist(rng);
            }
            if (dtype == GGML_TYPE_F16) {
                tmp_f16.resize((size_t)ne_a);
                ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), ne_a);
                ggml_backend_tensor_set(w.a, tmp_f16.data(), 0, (size_t)ne_a * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(w.a, tmp_f32.data(), 0, (size_t)ne_a * sizeof(float));
            }
        }

        model->loras.insert(adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed: %s\n", __func__, err.what());
        delete adapter;
        return nullptr;
    }
}

bool llama_adapter_lora_reload_inplace(llama_adapter_lora * adapter, const char * path_lora) {
    if (!adapter || !adapter->model || !path_lora) {
        return false;
    }
    if (!adapter->ensure_gpu_resident()) {
        return false;
    }
    FILE * file = std::fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s'\n", __func__, path_lora);
        return false;
    }

    try {
        ggml_context * ctx_init = nullptr;
        gguf_init_params meta_params = { /*.no_alloc=*/ true, /*.ctx=*/ &ctx_init };
        gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_params) };
        if (!ctx_gguf) {
            std::fclose(file);
            LLAMA_LOG_ERROR("%s: failed to parse GGUF '%s'\n", __func__, path_lora);
            return false;
        }
        ggml_context_ptr ctx { ctx_init };
        llama_file gguf_file(file);

        LLM_KV llm_kv(LLM_ARCH_UNKNOWN);
        int aid = gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_ADAPTER_LORA_ALPHA).c_str());
        const float new_alpha = (aid >= 0) ? gguf_get_val_f32(ctx_gguf.get(), aid) : adapter->alpha;

        auto str_endswith = [](const std::string & str, const std::string & suffix) {
            return str.size() >= suffix.size() && str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
        };

        std::vector<uint8_t> raw_buf;
        std::vector<float> tmp_f32;
        std::vector<ggml_fp16_t> tmp_f16;
        size_t updated = 0;

        for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
            std::string name(cur->name);
            bool is_a = false;
            if (str_endswith(name, ".lora_a")) {
                replace_all(name, ".lora_a", "");
                is_a = true;
            } else if (str_endswith(name, ".lora_b")) {
                replace_all(name, ".lora_b", "");
                is_a = false;
            } else {
                continue;
            }

            auto it = adapter->ab_map.find(name);
            if (it == adapter->ab_map.end()) {
                throw std::runtime_error("tensor '" + name + "' not present in target RL LoRA adapter");
            }
            ggml_tensor * dst = is_a ? it->second.a : it->second.b;
            if (!dst || dst->ne[0] != cur->ne[0] || dst->ne[1] != cur->ne[1] || dst->ne[2] != cur->ne[2]) {
                throw std::runtime_error("shape mismatch reloading '" + std::string(cur->name) + "'");
            }

            const int tidx = gguf_find_tensor(ctx_gguf.get(), cur->name);
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), tidx);
            const size_t src_bytes = ggml_nbytes(cur);
            raw_buf.resize(src_bytes);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(raw_buf.data(), src_bytes);

            if (cur->type == dst->type) {
                ggml_backend_tensor_set(dst, raw_buf.data(), 0, src_bytes);
            } else if (cur->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
                const int64_t ne = ggml_nelements(cur);
                tmp_f16.resize((size_t)ne);
                ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(raw_buf.data()), tmp_f16.data(), ne);
                ggml_backend_tensor_set(dst, tmp_f16.data(), 0, (size_t)ne * sizeof(ggml_fp16_t));
            } else if (cur->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
                const int64_t ne = ggml_nelements(cur);
                tmp_f32.resize((size_t)ne);
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw_buf.data()), tmp_f32.data(), ne);
                ggml_backend_tensor_set(dst, tmp_f32.data(), 0, (size_t)ne * sizeof(float));
            } else {
                throw std::runtime_error("unsupported type conversion reloading '" + std::string(cur->name) + "'");
            }
            ++updated;
        }

        std::fclose(file);
        adapter->alpha = new_alpha;
        adapter->version += 1;
        LLAMA_LOG_INFO("%s: hot-swapped %zu tensors in-place from '%s' (version=%" PRIu64 ", alpha=%.2f)\n",
                __func__, updated, path_lora, adapter->version, adapter->alpha);
        return updated > 0;
    } catch (const std::exception & err) {
        std::fclose(file);
        LLAMA_LOG_ERROR("%s: failed: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_adapter_lora_export_gguf(const llama_adapter_lora * adapter, const char * path_out) {
    if (!adapter || !adapter->model || !path_out || !path_out[0]) {
        return false;
    }
    if (!const_cast<llama_adapter_lora *>(adapter)->ensure_gpu_resident()) {
        return false;
    }

    gguf_context_ptr ctx_gguf { gguf_init_empty() };
    if (!ctx_gguf) {
        return false;
    }

    LLM_KV llm_kv(adapter->model->arch);
    gguf_set_val_str(ctx_gguf.get(), llm_kv(LLM_KV_GENERAL_TYPE).c_str(), "adapter");
    gguf_set_val_str(ctx_gguf.get(), llm_kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llm_arch_name(adapter->model->arch));
    gguf_set_val_str(ctx_gguf.get(), llm_kv(LLM_KV_ADAPTER_TYPE).c_str(), "lora");
    gguf_set_val_f32(ctx_gguf.get(), llm_kv(LLM_KV_ADAPTER_LORA_ALPHA).c_str(), adapter->alpha);
    gguf_set_val_u64(ctx_gguf.get(), "adapter.rl.version", adapter->version);

    std::vector<std::string> names;
    names.reserve(adapter->ab_map.size());
    for (const auto & kv : adapter->ab_map) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());

    std::vector<ggml_tensor *> ordered;
    ordered.reserve(names.size() * 2);
    for (const auto & name : names) {
        const auto & w = adapter->ab_map.at(name);
        if (w.a && w.b) {
            gguf_add_tensor(ctx_gguf.get(), w.a);
            gguf_add_tensor(ctx_gguf.get(), w.b);
            ordered.push_back(w.a);
            ordered.push_back(w.b);
        }
    }

    const std::string tmp_path = std::string(path_out) + ".tmp";
    FILE * fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        LLAMA_LOG_ERROR("%s: failed to open '%s' for writing\n", __func__, tmp_path.c_str());
        return false;
    }

    if (!gguf_write_to_file_ptr(ctx_gguf.get(), fp, /*only_meta=*/ true)) {
        std::fclose(fp);
        std::remove(tmp_path.c_str());
        LLAMA_LOG_ERROR("%s: failed to write GGUF metadata to '%s'\n", __func__, tmp_path.c_str());
        return false;
    }

    const size_t align = gguf_get_alignment(ctx_gguf.get());
    std::vector<uint8_t> staging;
    std::vector<uint8_t> zeros(align, 0);

    for (ggml_tensor * t : ordered) {
        const size_t nb = ggml_nbytes(t);
        staging.resize(nb);
        ggml_backend_tensor_get(t, staging.data(), 0, nb);
        if (std::fwrite(staging.data(), 1, nb, fp) != nb) {
            std::fclose(fp);
            std::remove(tmp_path.c_str());
            return false;
        }
        const size_t rem = nb % align;
        if (rem != 0) {
            const size_t pad = align - rem;
            if (std::fwrite(zeros.data(), 1, pad, fp) != pad) {
                std::fclose(fp);
                std::remove(tmp_path.c_str());
                return false;
            }
        }
    }

    if (std::fflush(fp) != 0 || std::fclose(fp) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path_out) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

uint64_t llama_adapter_lora_get_version(const llama_adapter_lora * adapter) {
    return adapter ? adapter->version : 0;
}

float llama_adapter_lora_get_alpha(const llama_adapter_lora * adapter) {
    return adapter ? adapter->alpha : 0.0f;
}

void llama_adapter_lora_get_stats(
        const llama_adapter_lora * adapter,
        uint64_t * n_tensors,
        uint64_t * n_params,
        uint64_t * n_bytes) {
    uint64_t nt = 0, np = 0, nb = 0;
    if (adapter) {
        for (const auto & kv : adapter->ab_map) {
            if (kv.second.a) { nt++; np += (uint64_t)ggml_nelements(kv.second.a); nb += (uint64_t)ggml_nbytes(kv.second.a); }
            if (kv.second.b) { nt++; np += (uint64_t)ggml_nelements(kv.second.b); nb += (uint64_t)ggml_nbytes(kv.second.b); }
        }
    }
    if (n_tensors) *n_tensors = nt;
    if (n_params)  *n_params  = np;
    if (n_bytes)   *n_bytes   = nb;
}
