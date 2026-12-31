#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

struct llama_tp_step_hdr {
    uint32_t magic;    // 0x54503430 "TP40"
    uint32_t cmd;      // 0=stop, 1=decode_tok, 2=decode_embd, 3=seq_rm, 4=seq_cp, 5=clear
    uint32_t ctx_kind; // 0=trunk, 1=mtp
    int32_t  n_tokens;
    int32_t  n_embd;
    int32_t  seq_src;
    int32_t  seq_dst;
    int32_t  pos0;
    int32_t  pos1;
};

struct llama_tp_c_api {
    int (*size)();
    int (*rank)();
    int (*init)(int);
    int (*bcast)(void *, size_t);
    bool loaded;
};

inline llama_tp_c_api & llama_tp_api() {
    static llama_tp_c_api api = []() {
        llama_tp_c_api a{};
        const char * sz = std::getenv("LLAMA_TP_SIZE");
        if (!sz || std::atoi(sz) <= 1) {
            return a;
        }
        void * h = ::dlopen(nullptr, RTLD_LAZY);
        if (!h) return a;
        a.size  = (int (*)()) ::dlsym(h, "llama_tp_c_size");
        a.rank  = (int (*)()) ::dlsym(h, "llama_tp_c_rank");
        a.init  = (int (*)(int)) ::dlsym(h, "llama_tp_c_init");
        a.bcast = (int (*)(void *, size_t)) ::dlsym(h, "llama_tp_c_bcast");
        if (!a.size) {
            void * g = ::dlopen("libggml-cuda.so", RTLD_LAZY | RTLD_NOLOAD);
            if (g) {
                a.size  = (int (*)()) ::dlsym(g, "llama_tp_c_size");
                a.rank  = (int (*)()) ::dlsym(g, "llama_tp_c_rank");
                a.init  = (int (*)(int)) ::dlsym(g, "llama_tp_c_init");
                a.bcast = (int (*)(void *, size_t)) ::dlsym(g, "llama_tp_c_bcast");
            }
        }
        a.loaded = (a.size && a.rank && a.init && a.bcast);
        return a;
    }();
    return api;
}

inline int llama_tp_world() {
    auto & a = llama_tp_api();
    return a.loaded ? a.size() : 1;
}

inline int llama_tp_rank() {
    auto & a = llama_tp_api();
    return a.loaded ? a.rank() : 0;
}

inline bool llama_tp_bcast(void * buf, size_t nbytes) {
    auto & a = llama_tp_api();
    return !a.loaded || a.bcast(buf, nbytes) != 0;
}

inline bool llama_tp_ensure_init(int dev = 0) {
    auto & a = llama_tp_api();
    return !a.loaded || a.init(dev) != 0;
}
