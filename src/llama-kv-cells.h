#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <vector>

#if defined(__GNUC__)
#    define LLAMA_ATTRIBUTE_NOINLINE __attribute__((noinline))
#else
#    define LLAMA_ATTRIBUTE_NOINLINE
#endif

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanForward64(&i, x);
    return (int) i;
#else
    if (_BitScanForward(&i, (unsigned long) x)) {
        return (int) i;
    }
    _BitScanForward(&i, (unsigned long) (x >> 32));
    return (int) i + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

// number of leading zero bits, x != 0
static inline int clz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanReverse64(&i, x);
    return 63 - (int) i;
#else
    if (_BitScanReverse(&i, (unsigned long) (x >> 32))) {
        return 31 - (int) i;
    }
    _BitScanReverse(&i, (unsigned long) x);
    return 63 - (int) i;
#endif
#else
    return __builtin_clzll(x);
#endif
}

// Zero-allocation O(1) bitset tracking occupied KV cell indices (replaces std::set<uint32_t> heap rb-tree)
struct llama_kv_used_bitset {
    std::vector<uint64_t> words;
    uint32_t              n_set = 0;

    void resize(uint32_t n) {
        words.assign((n + 63) / 64, 0ULL);
        n_set = 0;
    }

    void clear() {
        if (n_set > 0) {
            std::fill(words.begin(), words.end(), 0ULL);
            n_set = 0;
        }
    }

    bool     empty() const { return n_set == 0; }
    uint32_t size()  const { return n_set; }

    void insert(uint32_t i) {
        uint64_t & w = words[i >> 6];
        const uint64_t m = 1ULL << (i & 63);
        if (!(w & m)) {
            w |= m;
            ++n_set;
        }
    }

    void erase(uint32_t i) {
        uint64_t & w = words[i >> 6];
        const uint64_t m = 1ULL << (i & 63);
        if (w & m) {
            w &= ~m;
            --n_set;
        }
    }

    uint32_t min_idx() const {
        if (n_set == 0) {
            return 0;
        }
        for (size_t w = 0; w < words.size(); ++w) {
            if (words[w] != 0ULL) {
                return (uint32_t)(w << 6) + (uint32_t) ctz64(words[w]);
            }
        }
        return 0;
    }

    uint32_t max_p1() const {
        if (n_set == 0) {
            return 0;
        }
        for (size_t w = words.size(); w > 0; --w) {
            const uint64_t v = words[w - 1];
            if (v != 0ULL) {
                return (uint32_t)((w - 1) << 6) + (uint32_t)(64 - clz64(v));
            }
        }
        return 0;
    }

    template <typename Fn>
    void for_each(Fn && fn) const {
        if (n_set == 0) {
            return;
        }
        for (size_t w = 0; w < words.size(); ++w) {
            uint64_t b = words[w];
            while (b != 0ULL) {
                fn((uint32_t)(w << 6) + (uint32_t) ctz64(b));
                b &= b - 1;
            }
        }
    }
};

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;

    // when tok = LLAMA_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    llama_token tok = LLAMA_TOKEN_NULL;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        *this = llama_kv_cell_ext{};
    }
};

// the data of one slice of a ubatch, used to build the cell rows of the kv_rows attention (see ggml_flash_attn_ext_rows)
struct llama_kv_rows_slice {
    std::vector<llama_seq_id> seq_ids; // the sequences whose cells form the list of the slice

    // min position of the cells that are not masked by the SWA (-1 if all cells are kept)
    llama_pos p_min = -1;

    // optional Sink+Local attention window for draft-only MTP contexts (0 = disabled / full exact context)
    int32_t sink_local_window = 0;
    int32_t n_sinks           = 0;
};

struct llama_kv_rows_dense_info {
    bool              is_dense      = false;
    bool              is_sink_local = false;
    bool              is_monotonic  = false;
    llama_seq_id      seq_id        = -1;
    llama_pos         base          = 0;
    int64_t           count         = 0;
    llama_pos         local_base    = 0;
    int64_t           local_count   = 0;
    const llama_pos * pos_head      = nullptr;
    const llama_pos * pos_tail      = nullptr;
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    void reset() {
        if (used.empty() && !has_shift) {
            return;
        }

        used.for_each([&](uint32_t i) {
            pos[i] = -1;
            ext[i].reset();
            seq[i].reset();
        });

        if (has_shift) {
            std::fill(shift.begin(), shift.end(), 0);
            has_shift = false;
        }

        used.clear();

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            std::fill(seq_bits[s].begin(), seq_bits[s].end(), 0);
            seq_cells_flat[s].clear();
            seq_pos_flat[s].clear();
            seq_flat_base[s]  = 0;
            seq_flat_dense[s] = true;
            seq_flat_valid[s] = true;
        }
    }

    void copy_seq_from(const llama_kv_cells & src, llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
        reset();
        seq_flat_valid[seq_id_dst] = false;
        if (src.used.empty() || src.seq_pos[seq_id_src].empty()) {
            return;
        }
        if (seq_bits[seq_id_dst].empty()) {
            seq_bits[seq_id_dst].assign((pos.size() + 63) / 64, 0);
        }
        // Fast path when src stream exclusively holds seq_id_src (always true in non-unified -np N and single-seq streams)
        if (src.seq_pos[seq_id_src].size() == src.used.size()) {
            const uint32_t hi = src.used_max_p1();
            const uint32_t nw = (hi + 63) / 64;
            std::memcpy(pos.data(), src.pos.data(), hi * sizeof(llama_pos));
            std::memcpy(ext.data(), src.ext.data(), hi * sizeof(llama_kv_cell_ext));
            if (src.has_shift) {
                std::memcpy(shift.data(), src.shift.data(), hi * sizeof(llama_pos));
                has_shift = true;
            }
            std::memcpy(used.words.data(), src.used.words.data(), nw * sizeof(uint64_t));
            used.n_set = src.used.n_set;
            std::memcpy(seq_bits[seq_id_dst].data(), src.seq_bits[seq_id_src].data(), nw * sizeof(uint64_t));
            seq_pos[seq_id_dst] = src.seq_pos[seq_id_src];
            seq_set_t dst_mask;
            dst_mask.set(seq_id_dst);
            for (uint32_t w = 0; w < nw; ++w) {
                for (uint64_t b = used.words[w]; b != 0ULL; b &= b - 1) {
                    seq[(w << 6) + (uint32_t) ctz64(b)] = dst_mask;
                }
            }
            return;
        }

        auto & dst_sp   = seq_pos[seq_id_dst];
        auto & dst_bits = seq_bits[seq_id_dst];
        const uint32_t nw = (src.used_max_p1() + 63) / 64;
        const auto & src_bits = src.seq_bits[seq_id_src];
        for (uint32_t w = 0; w < nw && w < src_bits.size(); ++w) {
            for (uint64_t b = src_bits[w]; b != 0ULL; b &= b - 1) {
                const uint32_t i = (w << 6) + (uint32_t) ctz64(b);
                const llama_pos sh = src.shift[i];
                assert(src.pos[i] >= sh);
                pos[i] = src.pos[i];
                ext[i] = src.ext[i];
                seq[i].set(seq_id_dst);
                if (sh != 0) {
                    shift[i]  = sh;
                    has_shift = true;
                }
                used.insert(i);
                dst_sp.insert(dst_sp.end(), { pos[i], i });
                dst_bits[i / 64] |= (1ull << (i % 64));
            }
        }
    }

    void reset_shift() {
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i] = 0;
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.assign(n, -1);
        ext.assign(n, llama_kv_cell_ext{});
        shift.assign(n, 0);
        seq.assign(n, seq_set_t{});

        has_shift = false;
        used.resize(n);

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            seq_bits[s].clear();
            seq_cells_flat[s].clear();
            seq_pos_flat[s].clear();
            seq_flat_base[s]  = 0;
            seq_flat_dense[s] = true;
            seq_flat_valid[s] = true;
        }
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.min_idx();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.max_p1();
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used.erase (isrc);
    //    used.insert(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(i + j);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used.erase(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, i);

        if (seq[i].none()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        return false;
    }

    // remove seq_id from its cells at positions in [p0, p1)
    // return the lowest index of a cell that becomes empty, or size() if none does
    uint32_t seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        uint32_t res = size();

        const auto & sp = seq_pos[seq_id];
        for (auto it = sp.lower_bound({ p0, 0 }); it != sp.end() && it->first < p1; ) {
            const uint32_t i = it->second;
            ++it; // advance first: seq_rm(i, seq_id) erases this entry from sp

            if (seq_rm(i, seq_id)) {
                res = std::min(res, i);
            }
        }

        return res;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, i);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    // the full set of sequences this cell is visible to
    const seq_set_t & seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq[i];
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // the (pos, cell) pairs of sequence seq_id, ordered by position
    const std::set<std::pair<llama_pos, uint32_t>> & seq_pos_get(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id];
    }

    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return LLAMA_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });
        if (it == sp.begin()) {
            return LLAMA_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // number of cells that contain seq_id
    uint32_t seq_n_cells(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id].size();
    }

    // number of cells that contain seq_id at a position >= p_min
    uint32_t seq_n_cells(llama_seq_id seq_id, llama_pos p_min) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];
        if (sp.empty()) {
            return 0;
        }
        ensure_seq_flat(seq_id);
        if (seq_flat_dense[seq_id]) {
            const int64_t cnt = (int64_t) seq_cells_flat[seq_id].size();
            if (p_min <= seq_flat_base[seq_id]) {
                return (uint32_t) cnt;
            }
            const int64_t skip = (int64_t) p_min - (int64_t) seq_flat_base[seq_id];
            return (uint32_t) std::max<int64_t>(0, cnt - skip);
        }

        const auto & pflat = seq_pos_flat[seq_id];
        if (pflat.empty() || p_min <= pflat.front()) {
            return (uint32_t) pflat.size();
        }
        return (uint32_t) (pflat.end() - std::lower_bound(pflat.begin(), pflat.end(), p_min));
    }

    LLAMA_ATTRIBUTE_NOINLINE
    llama_kv_rows_dense_info get_seq_cells_slice(const llama_kv_rows_slice & slice, int32_t * data, int64_t n_per_seq, uint32_t n_words) const {
        const llama_pos pm = slice.p_min;

        int32_t * dst = data;
        int32_t * end = dst + n_per_seq;

        // reusing a freed cell must not change the order of the attention sum
        if (slice.seq_ids.size() == 1) {
            const llama_seq_id seq_id = slice.seq_ids.front();
            const auto & sp = seq_pos[seq_id];

            if (sp.empty()) {
                std::fill(dst, end, -1);
                return {};
            }

            ensure_seq_flat(seq_id);
            if (seq_flat_dense[seq_id]) {
                const llama_pos base     = seq_flat_base[seq_id];
                const int64_t   cnt      = (int64_t) seq_cells_flat[seq_id].size();
                const llama_pos eff_base = (pm > base) ? pm : base;
                const int64_t   skip     = (int64_t) eff_base - (int64_t) base;
                const int64_t   rem_cnt  = std::max<int64_t>(0, cnt - skip);

                if (slice.sink_local_window > 0 && rem_cnt > (int64_t) slice.sink_local_window) {
                    const int64_t w_tot   = std::min<int64_t>(n_per_seq, (int64_t) slice.sink_local_window);
                    const int64_t n_sinks = std::clamp<int64_t>((int64_t) slice.n_sinks, 0, w_tot / 2);
                    const int64_t n_local = w_tot - n_sinks;
                    if (n_sinks > 0) {
                        std::memcpy(dst, seq_cells_flat[seq_id].data() + skip, (size_t) n_sinks * sizeof(int32_t));
                    }
                    if (n_local > 0) {
                        std::memcpy(dst + n_sinks, seq_cells_flat[seq_id].data() + (cnt - n_local), (size_t) n_local * sizeof(int32_t));
                    }
                    if (w_tot < n_per_seq) {
                        std::fill(dst + w_tot, end, -1);
                    }
                    return { false, true, false, seq_id, eff_base, n_sinks, (llama_pos)(base + cnt - n_local), n_local, nullptr, nullptr };
                }

                GGML_ASSERT(rem_cnt <= n_per_seq);
                if (rem_cnt > 0) {
                    std::memcpy(dst, seq_cells_flat[seq_id].data() + skip, (size_t) rem_cnt * sizeof(int32_t));
                }
                if (rem_cnt < n_per_seq) {
                    std::fill(dst + rem_cnt, end, -1);
                }
                return { true, false, false, seq_id, eff_base, rem_cnt, 0, 0, nullptr, nullptr };
            }

            // O(log N) + memcpy flat monotonic path for multimodal / non-dense sessions (zero std::set walks!)
            const auto & cflat = seq_cells_flat[seq_id];
            const auto & pflat = seq_pos_flat[seq_id];
            const int64_t cnt  = (int64_t) cflat.size();
            const int64_t skip = (pflat.empty() || pm <= pflat.front())
                ? 0
                : (int64_t) (std::lower_bound(pflat.begin(), pflat.end(), pm) - pflat.begin());
            const int64_t rem_cnt = std::max<int64_t>(0, cnt - skip);

            if (slice.sink_local_window > 0 && rem_cnt > (int64_t) slice.sink_local_window) {
                const int64_t w_tot   = std::min<int64_t>(n_per_seq, (int64_t) slice.sink_local_window);
                const int64_t n_sinks = std::clamp<int64_t>((int64_t) slice.n_sinks, 0, w_tot / 2);
                const int64_t n_local = w_tot - n_sinks;
                if (n_sinks > 0) {
                    std::memcpy(dst, cflat.data() + skip, (size_t) n_sinks * sizeof(int32_t));
                }
                if (n_local > 0) {
                    std::memcpy(dst + n_sinks, cflat.data() + (cnt - n_local), (size_t) n_local * sizeof(int32_t));
                }
                if (w_tot < n_per_seq) {
                    std::fill(dst + w_tot, end, -1);
                }
                return {
                    false, false, true, seq_id, 0, n_sinks, 0, n_local,
                    (n_sinks > 0) ? (pflat.data() + skip) : nullptr,
                    (n_local > 0) ? (pflat.data() + (cnt - n_local)) : nullptr
                };
            }

            GGML_ASSERT(rem_cnt <= n_per_seq);
            if (rem_cnt > 0) {
                std::memcpy(dst, cflat.data() + skip, (size_t) rem_cnt * sizeof(int32_t));
            }
            if (rem_cnt < n_per_seq) {
                std::fill(dst + rem_cnt, end, -1);
            }
            return {
                false, false, true, seq_id, 0, rem_cnt, 0, 0,
                (rem_cnt > 0) ? (pflat.data() + skip) : nullptr,
                nullptr
            };
        }

        // Multi-sequence union slice (e.g. after clone_slot / copy_prefix_to + mixed unequal-seq ubatch):
        // ALWAYS deduplicate shared cells via bitset union so shared prefix cells are never emitted twice
        // and total cells never overflow n_per_seq = GGML_PAD(min(sum(sn), used_max_p1)) (#1237 / #1239)!
        for (uint32_t w = 0; w < n_words; ++w) {
            uint64_t word = 0;
            for (const llama_seq_id seq_id : slice.seq_ids) {
                const auto & bits = seq_bits[seq_id];
                if (w < bits.size()) {
                    word |= bits[w];
                }
            }

            for (uint64_t b = word; b != 0; b &= b - 1) {
                const int32_t i = 64*w + ctz64(b);
                if (pos[i] >= pm) {
                    GGML_ASSERT(dst < end);
                    *dst++ = i;
                }
            }
        }

        std::fill(dst, end, -1);
        return {};
    }

    // list cells in position order for a single sequence, in cell order for a union of sequences
    // one list of max `n_per_seq` for each slice, padded with -1
    // the cells of slice s at a position below slices[s].p_min are skipped
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<llama_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq) const {
        assert(slices.size() >= 1);

        const int64_t n_slices = (int64_t) slices.size();
        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (int64_t s = 0; s < n_slices; ++s) {
            get_seq_cells_slice(slices[s], data + s*n_per_seq, n_per_seq, n_words);
        }
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].begin()->first;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].rbegin()->first;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;

        used.insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < ext.size());
        ext[i] = p;
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        const llama_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i] += p_old - pos[i];

        seq_pos_add(i);

        has_shift = true;
    }


    uint64_t get_gpu_mirror_uid() const {
        if (gpu_mirror_uid == 0 || gpu_uid_bound_ptr != pos.data()) {
            gpu_rotate_uid();
        }
        return gpu_mirror_uid;
    }
    uint64_t                      get_gpu_mut_gen()      const { return gpu_mut_gen; }
    uint32_t                      get_max_seq_seen()     const { return max_seq_seen; }
    const std::vector<uint32_t> & get_gpu_dirty_words()  const { return gpu_dirty_words; }
    const llama_pos *             pos_data()             const { return pos.data(); }
    const uint64_t *              seq_bits_data(llama_seq_id s) const {
        if (s < 0 || s >= LLAMA_MAX_SEQ || seq_bits[s].empty()) {
            return nullptr;
        }
        return seq_bits[s].data();
    }
    void fill_pos_to_cell(llama_seq_id seq_id, int32_t max_pos_limit, std::vector<int32_t> & out_pos_to_cell) const {
        out_pos_to_cell.assign((size_t) std::max<int32_t>(0, max_pos_limit), -1);
        if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || max_pos_limit <= 0 || seq_pos[seq_id].empty()) {
            return;
        }
        ensure_seq_flat(seq_id);
        if (seq_flat_dense[seq_id] && seq_flat_base[seq_id] == 0) {
            const int32_t n_copy = std::min<int32_t>(max_pos_limit, (int32_t) seq_cells_flat[seq_id].size());
            if (n_copy > 0) {
                std::memcpy(out_pos_to_cell.data(), seq_cells_flat[seq_id].data(), (size_t) n_copy * sizeof(int32_t));
            }
            return;
        }
        const auto & cflat = seq_cells_flat[seq_id];
        const auto & pflat = seq_pos_flat[seq_id];
        for (size_t idx = 0; idx < pflat.size(); ++idx) {
            const llama_pos p = pflat[idx];
            if (p >= (llama_pos) max_pos_limit) {
                break;
            }
            if (p >= 0) {
                out_pos_to_cell[(size_t) p] = cflat[idx];
            }
        }
    }

    void gpu_ack_synced(uint64_t synced_gen) const {
        if (synced_gen == gpu_mut_gen) {
            for (uint32_t w : gpu_dirty_words) {
                if (w < gpu_word_is_dirty.size()) {
                    gpu_word_is_dirty[w] = 0;
                }
            }
            gpu_dirty_words.clear();
        }
    }

private:
    bool has_shift = false;
    uint32_t max_seq_seen = 0;
    mutable uint64_t              gpu_mirror_uid    = 0;
    mutable const llama_pos *     gpu_uid_bound_ptr = nullptr;
    mutable uint64_t              gpu_mut_gen       = 1;
    mutable std::vector<uint32_t> gpu_dirty_words;
    mutable std::vector<uint8_t>  gpu_word_is_dirty;
    void gpu_rotate_uid() const {
        static std::atomic<uint64_t> s_uid{1};
        gpu_mirror_uid    = s_uid.fetch_add(1, std::memory_order_relaxed);
        gpu_uid_bound_ptr = pos.data();
        ++gpu_mut_gen;
        for (uint32_t w : gpu_dirty_words) {
            if (w < gpu_word_is_dirty.size()) {
                gpu_word_is_dirty[w] = 0;
            }
        }
        gpu_dirty_words.clear();
    }


    // set of indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)
    llama_kv_used_bitset used;

    std::vector<llama_pos> pos;

    // stores extra info per cell
    std::vector<llama_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<llama_pos> shift;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell
    std::vector<seq_set_t> seq;

    // the set seq_pos[s] holds one (pos, cell) pair per cell that carries sequence s, ordered by position
    // this way seq_pos[s].begin() and seq_pos[s].rbegin() give us the min/max positions currently in the cache
    // and upper_bound() on a position finds the nearest cell of the sequence in logarithmic time
    //
    // the cell index is part of the key because a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    std::set<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ];

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

    // O(1) incremental flat cell-index + 1D-position cache per sequence (eliminates 865K-cell bitset scans &
    // 225K-node rb-tree pointer-chases on BOTH pure-text AND multimodal M-RoPE/Pixtral sessions!)
    mutable std::vector<int32_t>   seq_cells_flat[LLAMA_MAX_SEQ];
    mutable std::vector<llama_pos> seq_pos_flat[LLAMA_MAX_SEQ];
    mutable llama_pos              seq_flat_base[LLAMA_MAX_SEQ]  = {};
    mutable bool                   seq_flat_dense[LLAMA_MAX_SEQ] = {};
    mutable bool                   seq_flat_valid[LLAMA_MAX_SEQ] = {};

    void ensure_seq_flat(llama_seq_id s) const {
        if (seq_flat_valid[s]) {
            return;
        }
        const auto & sp = seq_pos[s];
        auto & cflat = seq_cells_flat[s];
        auto & pflat = seq_pos_flat[s];
        cflat.clear();
        pflat.clear();
        if (sp.empty()) {
            seq_flat_base[s]  = 0;
            seq_flat_dense[s] = true;
            seq_flat_valid[s] = true;
            return;
        }
        cflat.reserve(sp.size());
        pflat.reserve(sp.size());
        const llama_pos base = sp.begin()->first;
        llama_pos expected   = base;
        bool is_dense        = true;
        for (const auto & kvp : sp) {
            if (is_dense && kvp.first != expected) {
                is_dense = false;
            }
            ++expected;
            pflat.push_back(kvp.first);
            cflat.push_back((int32_t) kvp.second);
        }
        seq_flat_base[s]  = base;
        seq_flat_dense[s] = is_dense;
        seq_flat_valid[s] = true;
    }

    // helper functions for updating `seq_pos` and `seq_bits`, once cell at a time:

    void seq_pos_dec(llama_seq_id s, uint32_t i) {
        const auto n = seq_pos[s].erase({ pos[i], i });
        assert(n == 1);
        GGML_UNUSED(n);

        seq_bits[s][i/64] &= ~(1ull << (i%64));

        if (seq_pos[s].empty()) {
            seq_cells_flat[s].clear();
            seq_pos_flat[s].clear();
            seq_flat_base[s]  = 0;
            seq_flat_dense[s] = true;
            seq_flat_valid[s] = true;
        } else if (seq_flat_valid[s]) {
            if (!seq_cells_flat[s].empty() && seq_cells_flat[s].back() == (int32_t) i) {
                seq_cells_flat[s].pop_back();
                seq_pos_flat[s].pop_back();
            } else {
                seq_flat_valid[s] = false;
            }
        }
    }

    void seq_pos_inc(llama_seq_id s, uint32_t i) {
        seq_pos[s].insert({ pos[i], i });

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);

        if (seq_pos[s].size() == 1) {
            seq_cells_flat[s].assign(1, (int32_t) i);
            seq_pos_flat[s].assign(1, pos[i]);
            seq_flat_base[s]  = pos[i];
            seq_flat_dense[s] = true;
            seq_flat_valid[s] = true;
        } else if (seq_flat_valid[s]) {
            const llama_pos back_p = seq_pos_flat[s].back();
            const int32_t   back_c = seq_cells_flat[s].back();
            if (pos[i] > back_p || (pos[i] == back_p && (int32_t) i > back_c)) {
                if (seq_flat_dense[s] && pos[i] != seq_flat_base[s] + (llama_pos) seq_cells_flat[s].size()) {
                    seq_flat_dense[s] = false;
                }
                seq_cells_flat[s].push_back((int32_t) i);
                seq_pos_flat[s].push_back(pos[i]);
            } else {
                seq_flat_valid[s] = false;
            }
        }
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
