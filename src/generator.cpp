// generator.cpp - see generator.h
#include "generator.h"
#include "dtm_repetition.h"
#include "invalid_pack.h"
#include "lz4.h"
#include "pawn_slicer.h"
#include "solver_bitmap.h"
#include "solver_external.h"
#include "thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <set>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace xq {

// ---------------------------------------------------------------------------
// Profiler & File helpers
// ---------------------------------------------------------------------------
bool prof_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("XQ_PROF");
        if (!v || !*v) return true; // ON by default; set XQ_PROF=0 to silence
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
    }();
    return on;
}

void prof_mark(const char* tag) {
    if (!prof_enabled()) return;
    static thread_local std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    std::fprintf(stderr, "[prof] %-14s %9.1f ms\n", tag, ms);
    std::fflush(stderr);
    last = now;
}

bool file_exists_nonempty(const std::string& path) {
#ifdef _WIN32
    struct _stat64 st;
    return _stat64(path.c_str(), &st) == 0 && st.st_size > 0;
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && st.st_size > 0;
#endif
}

void parallel_for(uint64_t begin, uint64_t end, uint64_t grain,
                  int threads, const std::function<void(uint64_t, uint64_t)>& fn) {
    fast_parallel_for(begin, end, grain, threads, fn);
}

std::string format_info_board_text(const Board& b, int stream) {
    std::string out;
    out.reserve(64);
    for (int r = 9; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 9; ++f) {
            const uint8_t pc = b.sq[r * 9 + (8 - f)];
            if (!pc) { ++empty; continue; }
            if (empty) { out.push_back((char)('0' + empty)); empty = 0; }
            const char t = "?KRNCABP"[piece_type(pc)];
            out.push_back(side_of(pc) ? (char)(t + 32) : t);
        }
        if (empty) out.push_back((char)('0' + empty));
        if (r) out.push_back('/');
    }
    out += (stream == 0) ? " w" : " b";
    return out;
}

void build_capture_targets(const MaterialSignature& sig, DepStore& deps, int threads,
                           CaptureTarget out[16], bool wdlOnly) {
    for (int pc = 0; pc < 16; ++pc) out[pc] = {};
    for (int side = 0; side < 2; ++side) {
        for (uint8_t pt = 1; pt <= 7; ++pt) {
            const uint8_t pc = make_piece(side, pt);
            if (pt == PT_K) { out[pc].isKing = true; continue; }
            const auto& sm = (side == kRed) ? sig.red : sig.black;
            uint8_t cnt = 0;
            switch (pt) {
            case QA: cnt = sm.advisor; break;
            case QB: cnt = sm.bishop; break;
            case QN: cnt = sm.knight; break;
            case QR: cnt = sm.rook; break;
            case QC: cnt = sm.cannon; break;
            case QP: cnt = sm.pawn; break;
            }
            if (cnt == 0) continue;
            const MaterialSignature red = material_after_capture(sig, pc);
            const bool has = red.red.rook || red.red.knight || red.red.cannon || red.red.pawn ||
                             red.black.rook || red.black.knight || red.black.cannon || red.black.pawn;
            if (!has) continue;
            bool flipped = false;
            const MaterialSignature canon = canonical_material(red, &flipped);
            out[pc].dep = deps.ensure_loaded(canon, threads, wdlOnly);
            out[pc].flipped = flipped;
        }
    }
}

namespace {

inline bool bm_get(const uint8_t* bm, uint64_t i) {
    return (bm[i >> 3] >> (i & 7)) & 1u;
}
inline void bm_set(uint8_t* bm, uint64_t i) {
    bm[i >> 3] |= (uint8_t)(1u << (i & 7));
}
inline void bm_clear(uint8_t* bm, uint64_t i) {
    bm[i >> 3] &= (uint8_t)~(1u << (i & 7));
}
inline bool bm_get(const std::vector<uint8_t>& bm, uint64_t i) { return bm_get(bm.data(), i); }
inline void bm_set(std::vector<uint8_t>& bm, uint64_t i) { bm_set(bm.data(), i); }
inline void bm_clear(std::vector<uint8_t>& bm, uint64_t i) { bm_clear(bm.data(), i); }

// Atomic bitmap set-if-unset (returns true if we were the first to set bit i).
inline bool bm_atomic_set(std::atomic<uint8_t>* bm, uint64_t i) {
    const uint8_t mask = (uint8_t)(1u << (i & 7));
    if (bm[i >> 3].load(std::memory_order_relaxed) & mask) return false;
    return (bm[i >> 3].fetch_or(mask, std::memory_order_relaxed) & mask) == 0;
}

inline uint8_t wdl_get2(const uint8_t* wdl, uint64_t i) {
    return (wdl[i >> 2] >> ((i & 3) * 2)) & 3u;
}

} // namespace

// ---------------------------------------------------------------------------
// TableCtx (preserved for backward compatibility with tools/*)
// ---------------------------------------------------------------------------
bool TableCtx::build(const MaterialSignature& s, bool sym, int threads, bool buildValidity) {
    sig = s;
    symmetric = sym;
    auto cfgOpt = build_rank_config(sig);
    if (!cfgOpt) return false;
    cfg = *cfgOpt;
    count = cfg.logicalEntryCount;

    activeGroups.assign(cfg.activeGroups.begin(),
                        cfg.activeGroups.begin() + cfg.activeGroupCount);
    activeCount = cfg.activeGroupCount;
    for (int g = 0; g < 10; ++g) stride[g] = cfg.stride[g];
    rank2sq.resize(10);
    pieceCode.resize(10);
    groupSide.resize(10);

    for (uint8_t idx = 0; idx < activeCount; ++idx) {
        const uint8_t g = activeGroups[idx];
        const GroupDesc* d = cfg.desc[g];
        const uint8_t side = (g >= 5) ? kBlack : kRed;
        groupSide[g] = side;
        const uint64_t radix = (g == cfg.pivotGroup) ? d->canonicalCount : d->validCount;
        rank2sq[g].resize((size_t)radix);
        pieceCode[g].resize((size_t)radix);
        for (const Combo& c : d->combos) {
            if (c.normalRank >= radix) continue;
            rank2sq[g][c.normalRank] = c.squares;
            auto& codes = pieceCode[g][c.normalRank];
            codes.resize(c.squares.size());
            for (size_t i = 0; i < c.squares.size(); ++i) codes[i] = d->pieceType[i];
        }
    }

    const size_t bytes = (size_t)((count + 7) / 8);
    for (int s2 = 0; s2 < 2; ++s2) {
        valid[s2].assign(bytes, 0);
        dtc[s2].assign((size_t)count, 0);
        dtm[s2].assign((size_t)count, 0);
        wdl[s2].assign((size_t)((count + 3) / 4), 0);
    }

    if (!buildValidity) return true;

    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
        Board b;
        for (uint64_t i = lo; i < hi; ++i) {
            if (!build_board(i, b) || b.kings_facing()) continue;
            for (int s2 = 0; s2 < 2; ++s2) {
                const int mySide = s2 == 0 ? kRed : kBlack;
                const int oppSide = mySide ^ 1;
                if (b.kingPos[oppSide] >= 0 && b.attacked(b.kingPos[oppSide], mySide)) continue;
                bm_set(valid[s2], i);
            }
        }
    });
    return true;
}

bool TableCtx::build_board(uint64_t index, Board& b) const {
    b.clear();
    for (uint8_t idx = 0; idx < activeCount; ++idx) {
        const uint8_t g = activeGroups[idx];
        const uint64_t radix = rank2sq[g].size();
        const uint64_t rank = (index / stride[g]) % radix;
        const auto& squares = rank2sq[g][(size_t)rank];
        if (squares.empty()) return false;
        const auto& codes = pieceCode[g][(size_t)rank];
        for (size_t i = 0; i < squares.size(); ++i) {
            if (b.sq[squares[i]] != 0) return false;
            b.put(squares[i], codes[i]);
        }
    }
    return true;
}

bool TableCtx::board_to_index(const Board& b, int /*stream*/, uint64_t& index) const {
    return rank_config_board_to_index(cfg, b, index);
}

uint16_t TableCtx::lookup_code(const uint16_t* values, int stream, const Board& b) const {
    uint64_t idx;
    if (!board_to_index(b, stream, idx)) return 0xFFFF;
    if (!bm_get(valid[stream], idx)) return 0xFFFF;
    return values[stream * count + idx];
}

// ---------------------------------------------------------------------------
// Dependency closure & refcounts
// ---------------------------------------------------------------------------
namespace {

void collect_deps(const MaterialSignature& sig,
                  std::vector<MaterialSignature>& order,
                  std::set<uint64_t>& seen) {
    const uint64_t key = pack_material_key(sig);
    if (seen.count(key)) return;
    seen.insert(key);

    auto try_drop = [&](MaterialSignature red) {
        const bool has = red.red.rook || red.red.knight || red.red.cannon || red.red.pawn ||
                         red.black.rook || red.black.knight || red.black.cannon || red.black.pawn;
        if (!has) return;
        collect_deps(canonical_material(red, nullptr), order, seen);
    };
    if (sig.red.advisor) { auto r = sig; --r.red.advisor; try_drop(r); }
    if (sig.red.bishop)  { auto r = sig; --r.red.bishop;  try_drop(r); }
    if (sig.red.knight)  { auto r = sig; --r.red.knight;  try_drop(r); }
    if (sig.red.rook)    { auto r = sig; --r.red.rook;    try_drop(r); }
    if (sig.red.cannon)  { auto r = sig; --r.red.cannon;  try_drop(r); }
    if (sig.red.pawn)    { auto r = sig; --r.red.pawn;    try_drop(r); }
    if (sig.black.advisor) { auto r = sig; --r.black.advisor; try_drop(r); }
    if (sig.black.bishop)  { auto r = sig; --r.black.bishop;  try_drop(r); }
    if (sig.black.knight)  { auto r = sig; --r.black.knight;  try_drop(r); }
    if (sig.black.rook)    { auto r = sig; --r.black.rook;    try_drop(r); }
    if (sig.black.cannon)  { auto r = sig; --r.black.cannon;  try_drop(r); }
    if (sig.black.pawn)    { auto r = sig; --r.black.pawn;    try_drop(r); }

    order.push_back(sig);
}

std::set<uint64_t> direct_child_keys(const MaterialSignature& sig) {
    std::set<uint64_t> out;
    auto add = [&](MaterialSignature r) {
        const bool has = r.red.rook || r.red.knight || r.red.cannon || r.red.pawn ||
                         r.black.rook || r.black.knight || r.black.cannon || r.black.pawn;
        if (!has) return;
        out.insert(pack_material_key(canonical_material(r, nullptr)));
    };
    if (sig.red.advisor) { auto r = sig; --r.red.advisor; add(r); }
    if (sig.red.bishop)  { auto r = sig; --r.red.bishop;  add(r); }
    if (sig.red.knight)  { auto r = sig; --r.red.knight;  add(r); }
    if (sig.red.rook)    { auto r = sig; --r.red.rook;    add(r); }
    if (sig.red.cannon)  { auto r = sig; --r.red.cannon;  add(r); }
    if (sig.red.pawn)    { auto r = sig; --r.red.pawn;    add(r); }
    if (sig.black.advisor) { auto r = sig; --r.black.advisor; add(r); }
    if (sig.black.bishop)  { auto r = sig; --r.black.bishop;  add(r); }
    if (sig.black.knight)  { auto r = sig; --r.black.knight;  add(r); }
    if (sig.black.rook)    { auto r = sig; --r.black.rook;    add(r); }
    if (sig.black.cannon)  { auto r = sig; --r.black.cannon;  add(r); }
    if (sig.black.pawn)    { auto r = sig; --r.black.pawn;    add(r); }
    return out;
}

} // namespace

std::vector<MaterialSignature> dependency_closure(const std::vector<MaterialSignature>& targets) {
    std::vector<MaterialSignature> order;
    std::set<uint64_t> seen;
    for (const auto& sig : targets) collect_deps(canonical_material(sig, nullptr), order, seen);
    return order;
}

bool needs_reference_rules(const MaterialSignature&) { return false; }

// ---------------------------------------------------------------------------
// Backend A: Compact in-place u16 code + u8 degree counter + dense-layer scan
//            + batch software prefetch + symmetric single-stream support
// ---------------------------------------------------------------------------
namespace {

struct RetroSeed {
    uint16_t quiet = 0, shortest = 0, longest = 0;
    bool blocked = false;

    inline uint16_t code(bool dtm) const {
        if (shortest) return (uint16_t)(kWin | (dtm ? shortest : 2));
        if (blocked) return (uint16_t)kBlocked;
        if (!quiet) return (uint16_t)((dtm ? longest : 0) + 1);
        return (uint16_t)(kPending | (dtm ? longest : 0));
    }
    inline uint8_t deg() const {
        if (shortest || blocked || !quiet) return 0xFFu;
        return (uint8_t)quiet;
    }
};

static inline bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

// Preserve the invalid sentinel when illegal positions have no backing word.
template<bool Indexed>
struct DtmPlaneView {
    uint16_t* words = nullptr;
    const PositionRank* rank = nullptr;

    struct Reference {
        uint16_t* word;
        operator uint16_t() const { return word ? *word : 0xFFFFu; }
        void operator=(uint16_t value) const { if (word) *word = value; }
        void operator=(const Reference& other) const { *this = uint16_t(other); }
    };
    uint16_t* locate(uint64_t i) const {
        if constexpr (!Indexed) return words + i;
        const uint64_t slot = rank->slot(i);
        return slot == UINT64_MAX ? nullptr : words + slot;
    }
    uint16_t operator[](uint64_t i) const {
        if constexpr (!Indexed) return words[i];
        const auto* word = locate(i);
        return word ? *word : 0xFFFFu;
    }
    decltype(auto) operator[](uint64_t i) {
        if constexpr (Indexed) return Reference{locate(i)};
        else return (words[i]);
    }
    void mark(uint64_t i, uint16_t flags) const {
        if constexpr (!Indexed) atomic_u16_or_relaxed(words + i, flags);
        else if (auto* word = locate(i)) atomic_u16_or_relaxed(word, flags);
    }
    template<class Fn>
    inline void for_each_in_range(uint64_t lo, uint64_t hi, Fn&& fn) const {
        if constexpr (!Indexed) {
            for (uint64_t i = lo; i < hi; ++i) fn(i, words[i]);
        } else {
            rank->for_each_in_range(lo, hi, [&](uint64_t i, uint64_t slot) {
                fn(i, words[slot]);
            });
        }
    }
};

template<class Index, bool SingleStream>
class CompactBuckets {
    static constexpr int kStreams = SingleStream ? 1 : 2;
    struct Work {
        std::vector<std::vector<Index>> bucket[kStreams];
        Work() {
            for (int s = 0; s < kStreams; ++s) bucket[s].resize(kDistance + 1);
        }
    };

    const uint64_t count_;
    const int threads_;
    const size_t denseThreshold_;
    const bool embedDeg_;
    std::vector<Work> work_;
    std::atomic<bool> dense_[kStreams][kDistance + 1];
    LargeBuf<uint16_t> code_[kStreams];
    LargeBuf<uint8_t> deg_[kStreams];
    std::atomic<bool> overflow_{false};
    const PositionRank* codeRank_ = nullptr;
    const PositionRank* lossRank_ = nullptr;

    uint64_t code_slot(int side, uint64_t index) const {
        return codeRank_ ? codeRank_[side].slot(index) : index;
    }
    uint64_t loss_slot(int side, uint64_t index) const {
        return lossRank_ ? lossRank_[side].slot(index) : index;
    }

public:
    CompactBuckets(uint64_t n, int t, bool premarkDtcDense, bool embedDegInCode = false,
                   const PositionRank* codeRank = nullptr, const PositionRank* lossRank = nullptr)
        : count_(n), threads_(std::max(1, t)),
          denseThreshold_(std::max<size_t>(
              4096, (size_t)(n / (uint64_t(std::max(1, t)) * (sizeof(Index) == 8 ? 256ull : 32ull))))),
          embedDeg_(embedDegInCode),
          work_(std::max(1, t)), codeRank_(codeRank), lossRank_(lossRank) {
        for (int s = 0; s < kStreams; ++s) {
            if (!code_[s].allocate(size_t(codeRank_ ? codeRank_[s].size() : n), false) ||
                (!embedDeg_ && !deg_[s].allocate(size_t(lossRank_ ? lossRank_[s].size() : n), false)))
                overflow_.store(true, std::memory_order_relaxed);
            for (uint32_t d = 0; d <= kDistance; ++d)
                dense_[s][d].store(false, std::memory_order_relaxed);
            if (premarkDtcDense && n >= 65536) {
                dense_[s][1].store(true, std::memory_order_relaxed);
                dense_[s][2].store(true, std::memory_order_relaxed);
            }
        }
    }

    // Zero-copy adoption constructor for dual-seeded DTM: takes ownership of
    // pre-populated `adoptCode` and `adoptDeg` directly (eliminates 6*N transient spike!).
    CompactBuckets(uint64_t n, int t, bool premarkDtcDense,
                   LargeBuf<uint16_t> (&adoptCode)[2],
                   LargeBuf<uint8_t> (&adoptDeg)[2])
        : count_(n), threads_(std::max(1, t)),
          denseThreshold_(std::max<size_t>(
              4096, (size_t)(n / (uint64_t(std::max(1, t)) * (sizeof(Index) == 8 ? 256ull : 32ull))))),
          embedDeg_(false),
          work_(std::max(1, t)) {
        for (int s = 0; s < kStreams; ++s) {
            code_[s] = std::move(adoptCode[s]);
            deg_[s] = std::move(adoptDeg[s]);
            for (uint32_t d = 0; d <= kDistance; ++d)
                dense_[s][d].store(false, std::memory_order_relaxed);
            if (premarkDtcDense && n >= 65536) {
                dense_[s][1].store(true, std::memory_order_relaxed);
                dense_[s][2].store(true, std::memory_order_relaxed);
            }
        }
    }

    // Populate initial distance buckets via read-only scan over adopted `code_`.
    void build_initial_buckets() {
        std::atomic<uint64_t> next{0};
        parallel_workers(threads_, [&](int tid) {
            constexpr uint64_t batch = 4096;
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count_;) {
                const uint64_t stop = std::min(count_, start + batch);
                for (int s = 0; s < kStreams; ++s) {
                    const uint16_t* cArr = code_[s].data();
                    for (uint64_t i = start; i < stop; ++i) {
                        const uint16_t c = cArr[i];
                        if (c < kPending) {
                            const uint32_t d = c & kDistance;
                            if (!dense_[s][d].load(std::memory_order_relaxed)) {
                                auto& b = work_[tid].bucket[s][d];
                                b.push_back((Index)i);
                                if (b.size() >= denseThreshold_) {
                                    dense_[s][d].store(true, std::memory_order_relaxed);
                                    std::vector<Index>().swap(b);
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    bool allocated() const { return !overflow_.load(std::memory_order_relaxed); }
    bool is_ranked() const { return codeRank_ != nullptr || lossRank_ != nullptr; }

    inline void seed_dense(int worker, int side, Index i, uint16_t c, uint8_t dg) {
        if (embedDeg_) {
            if (c == kPending) c = (uint16_t)(kPending | dg);
            atomic_u16_store_relaxed(&code_[side][i], c);
        } else {
            atomic_u16_store_relaxed(&code_[side][i], c);
            atomic_u8_store_relaxed(&deg_[side][i], dg);
        }
        if (c < kPending) {
            const uint32_t d = c & kDistance;
            if (!dense_[side][d].load(std::memory_order_relaxed)) {
                auto& b = work_[worker].bucket[side][d];
                b.push_back(i);
                if (b.size() >= denseThreshold_) {
                    dense_[side][d].store(true, std::memory_order_relaxed);
                    std::vector<Index>().swap(b);
                }
            }
        }
    }

    inline void seed(int worker, int side, Index i, uint16_t c, uint8_t dg) {
        const uint64_t slot = code_slot(side, i);
        if (slot == UINT64_MAX) return;
        if (embedDeg_) {
            if (c == kPending) c = (uint16_t)(kPending | dg);
            atomic_u16_store_relaxed(&code_[side][slot], c);
        } else {
            atomic_u16_store_relaxed(&code_[side][slot], c);
            const uint64_t degree = loss_slot(side, i);
            if (degree != UINT64_MAX) atomic_u8_store_relaxed(&deg_[side][degree], dg);
        }
        if (c < kPending) {
            const uint32_t d = c & kDistance;
            if (!dense_[side][d].load(std::memory_order_relaxed)) {
                auto& b = work_[worker].bucket[side][d];
                b.push_back(i);
                if (b.size() >= denseThreshold_) {
                    dense_[side][d].store(true, std::memory_order_relaxed);
                    std::vector<Index>().swap(b);
                }
            }
        }
    }

    // Solve strictly in-place: transfers `code_[s]` directly into `outPlanes[s]`
    // with ZERO copy and ZERO transient +2 B/index memory spike!
    bool solve(const RetroLayout& layout, LargeBuf<uint16_t> (&outPlanes)[2], bool dtm,
               LargeBuf<uint8_t> (*unresolvedOut)[2] = nullptr,
               uint32_t* maxDirectOut = nullptr,
               bool keepInvalidSentinel = false) {
        struct Task { const Index* data; size_t size; int side; };
        std::vector<Task> tasks;
        constexpr size_t batch = 512;

        struct Node {
            Index preds[256];
            uint64_t codeSlots[256];
            uint64_t degreeSlots[256];
            int size = 0;
            bool win = false;
        };
        auto prepare_node = [&](Node& node, int s, Index i, uint32_t d) {
            node.size = 0;
            const uint64_t slot = code_slot(s, i);
            if (slot == UINT64_MAX) return;
            const uint16_t c = atomic_u16_load_relaxed(&code_[s][slot]);
            if (c >= kPending || (c & kDistance) != d) return;
            node.win = (c & kWin) != 0;
            const int pred = SingleStream ? 0 : (s ^ 1);
            auto collect = [&](Index pi) {
                if (node.size < 256) {
                    const uint64_t slot = code_slot(pred, pi);
                    if (slot == UINT64_MAX) return;
                    const uint64_t degree = node.win && !embedDeg_ ? loss_slot(pred, pi) : UINT64_MAX;
                    if (node.win && !embedDeg_ && degree == UINT64_MAX) return;
                    node.preds[node.size] = pi;
                    if (codeRank_) node.codeSlots[node.size] = slot;
                    if (lossRank_) node.degreeSlots[node.size] = degree;
                    ++node.size;
                    prefetch_w(&code_[pred][slot]);
                    if (degree != UINT64_MAX) prefetch_w(&deg_[pred][degree]);
                }
            };
            if (SingleStream) layout.predecessors_sym(i, collect);
            else layout.predecessors(i, pred, collect);
        };
        auto process_node = [&](int tid, int s, const Node& node, uint32_t d) {
            if (!node.size) return;
            const bool win = node.win;
            const uint16_t newWin = (uint16_t)(kWin | (d + 1));
            const int pred = SingleStream ? 0 : (s ^ 1);

            auto push_dest = [&](uint32_t nd, Index pi) {
                if (dense_[pred][nd].load(std::memory_order_relaxed)) return;
                auto& b = work_[tid].bucket[pred][nd];
                b.push_back(pi);
                if (b.size() >= denseThreshold_) {
                    dense_[pred][nd].store(true, std::memory_order_relaxed);
                    std::vector<Index>().swap(b);
                }
            };

            uint16_t* pCode = code_[pred].data();
            uint8_t* pDeg = embedDeg_ ? nullptr : deg_[pred].data();
            for (int k = 0; k < node.size; ++k) {
                const Index pi = node.preds[k];
                const uint64_t slot = codeRank_ ? node.codeSlots[k] : pi;
                if (!win) {
                    uint16_t state = atomic_u16_load_relaxed(&pCode[slot]);
                    for (;;) {
                        if (state == kInvalid) break;
                        if (state < kPending && (!(state & kWin) || (state & kDistance) <= d + 1))
                            break;
                        if (d == kDistance) { overflow_.store(true, std::memory_order_relaxed); break; }
                        if (atomic_u16_cas_weak(&pCode[slot], state, newWin)) {
                            push_dest(d + 1, pi);
                            break;
                        }
                    }
                } else if (embedDeg_) {
                    uint16_t state = atomic_u16_load_relaxed(&pCode[slot]);
                    for (;;) {
                        if (state <= kPending || state >= kInvalid) break;
                        const uint16_t rem = (uint16_t)(state - kPending);
                        if (rem == 1) {
                            if (d + 1 > kDistance) { overflow_.store(true, std::memory_order_relaxed); break; }
                            if (atomic_u16_cas_weak(&pCode[slot], state, (uint16_t)(d + 1))) {
                                push_dest(d + 1, pi);
                                break;
                            }
                        } else {
                            if (atomic_u16_cas_weak(&pCode[slot], state, (uint16_t)(state - 1))) break;
                        }
                    }
                } else {
                    uint16_t state = atomic_u16_load_relaxed(&pCode[slot]);
                    if (state < kPending || state >= kInvalid) continue;
                    const uint64_t degree = lossRank_ ? node.degreeSlots[k] : pi;
                    const uint8_t curDeg = atomic_u8_load_relaxed(&pDeg[degree]);
                    if (curDeg == 0 || curDeg == 0xFFu) continue;
                    const uint8_t prev = atomic_u8_fetch_sub_acq_rel(&pDeg[degree], 1);
                    if (prev != 1) continue;
                    state = atomic_u16_load_acquire(&pCode[slot]);
                    for (;;) {
                        if (state < kPending || state >= kInvalid) break;
                        const uint32_t newLoss = std::max(d, uint32_t(state & kDistance)) + 1;
                        if (newLoss > kDistance) { overflow_.store(true, std::memory_order_relaxed); break; }
                        if (atomic_u16_cas_weak(&pCode[slot], state, (uint16_t)newLoss)) {
                            push_dest(newLoss, pi);
                            break;
                        }
                    }
                }
            }
        };

        for (uint32_t d = 1; d <= kDistance; ++d) {
            for (int s = 0; s < kStreams; ++s) {
                if (!dense_[s][d].load(std::memory_order_relaxed)) continue;
                for (auto& w : work_) std::vector<Index>().swap(w.bucket[s][d]);
                std::atomic<uint64_t> next{0};
                parallel_workers(threads_, [&](int tid) {
                    constexpr uint64_t chunk = 4096;
                    const uint16_t* cArr = code_[s].data();
                    for (uint64_t start; (start = next.fetch_add(chunk, std::memory_order_relaxed)) < count_;) {
                        const uint64_t stop = std::min(count_, start + chunk);
                        Node nodes[2];
                        int current = 0;
                        for (uint64_t i = start; i < stop; ++i) {
                            const uint64_t slot = code_slot(s, i);
                            if (slot == UINT64_MAX) continue;
                            const uint16_t c = atomic_u16_load_relaxed(&cArr[slot]);
                            if (c >= kPending || (c & kDistance) != d) continue;
                            prepare_node(nodes[current ^ 1], s, (Index)i, d);
                            process_node(tid, s, nodes[current], d);
                            current ^= 1;
                        }
                        process_node(tid, s, nodes[current], d);
                    }
                });
            }

            tasks.clear();
            for (int s = 0; s < kStreams; ++s) {
                if (dense_[s][d].load(std::memory_order_relaxed)) continue;
                for (auto& w : work_) {
                    const auto& items = w.bucket[s][d];
                    for (size_t i = 0; i < items.size(); i += batch)
                        tasks.push_back({items.data() + i, std::min(batch, items.size() - i), s});
                }
            }
            if (!tasks.empty()) {
                std::atomic<size_t> next{0};
                const int workers = (int)std::min<size_t>((size_t)threads_, tasks.size());
                parallel_workers(workers, [&](int tid) {
                    for (size_t t; (t = next.fetch_add(1, std::memory_order_relaxed)) < tasks.size();) {
                        const auto& tk = tasks[t];
                        Node nodes[2];
                        int current = 0;
                        for (size_t k = 0; k < tk.size; ++k) {
                            prepare_node(nodes[current ^ 1], tk.side, tk.data[k], d);
                            process_node(tid, tk.side, nodes[current], d);
                            current ^= 1;
                        }
                        process_node(tid, tk.side, nodes[current], d);
                    }
                });
                for (auto& w : work_)
                    for (int s = 0; s < kStreams; ++s)
                        std::vector<Index>().swap(w.bucket[s][d]);
            }
        }

        // Degree counters and work queues are no longer needed -> free immediately!
        work_.clear();
        for (int s = 0; s < kStreams; ++s) deg_[s].reset();

        // Zero-copy strictly IN-PLACE conversion of `code_[s]` -> `outPlanes[s]`!
        if (unresolvedOut) {
            const size_t bmBytes = (size_t)((count_ + 7) / 8);
            for (int s = 0; s < kStreams; ++s) (*unresolvedOut)[s].allocate(bmBytes, true);
            std::atomic<uint32_t> maxD{0};
            for (int s = 0; s < kStreams; ++s) {
                uint16_t* arr = code_[s].data();
                uint8_t* unres = (*unresolvedOut)[s].data();
                if (codeRank_) {
                    const auto& rank = codeRank_[s];
                    fast_parallel_for(0, count_, 4096, threads_, [&](uint64_t lo, uint64_t hi) {
                        uint32_t localMax = 0;
                        rank.for_each_in_range(lo, hi, [&](uint64_t i, uint64_t slot) {
                            const uint16_t c = arr[slot];
                            if (c == kInvalid) {
                                arr[slot] = 0xFFFFu;
                            } else if (c < kPending) {
                                const uint32_t d = std::min<uint32_t>(c & kDistance, 0x3FCu);
                                arr[slot] = (uint16_t)d;
                                if (d > localMax) localMax = d;
                            } else {
                                arr[slot] = (c == kBlocked) ? 0x4000u : 0u;
                                bm_set(unres, i);
                            }
                        });
                        uint32_t prev = maxD.load(std::memory_order_relaxed);
                        while (localMax > prev &&
                               !maxD.compare_exchange_weak(prev, localMax, std::memory_order_relaxed)) {}
                    });
                } else {
                    fast_parallel_for(0, count_, 4096, threads_, [&](uint64_t lo, uint64_t hi) {
                        uint32_t localMax = 0;
                        for (uint64_t i = lo; i < hi; ++i) {
                            const uint16_t c = arr[i];
                            if (c == kInvalid) {
                                arr[i] = 0xFFFFu;
                            } else if (c < kPending) {
                                const uint32_t d = std::min<uint32_t>(c & kDistance, 0x3FCu);
                                arr[i] = (uint16_t)d;
                                if (d > localMax) localMax = d;
                            } else {
                                arr[i] = (c == kBlocked) ? 0x4000u : 0u;
                                bm_set(unres, i);
                            }
                        }
                        uint32_t prev = maxD.load(std::memory_order_relaxed);
                        while (localMax > prev &&
                               !maxD.compare_exchange_weak(prev, localMax, std::memory_order_relaxed)) {}
                    });
                }
                outPlanes[s] = std::move(code_[s]);
            }
            if (maxDirectOut) *maxDirectOut = maxD.load(std::memory_order_relaxed);
        } else {
            for (int s = 0; s < kStreams; ++s) {
                uint16_t* arr = code_[s].data();
                fast_parallel_for(0, code_[s].size(), 4096, threads_, [&](uint64_t lo, uint64_t hi) {
                    if (keepInvalidSentinel) {
                        for (uint64_t i = lo; i < hi; ++i) {
                            const uint16_t c = arr[i];
                            if (c == kInvalid) arr[i] = 0xFFFFu;
                            else arr[i] = (c < kPending) ? (uint16_t)(dtm ? c : (c & kDistance)) : 0u;
                        }
                    } else {
                        for (uint64_t i = lo; i < hi; ++i) {
                            const uint16_t c = arr[i];
                            arr[i] = (c < kPending) ? (uint16_t)(dtm ? c : (c & kDistance)) : 0u;
                        }
                    }
                });
                outPlanes[s] = std::move(code_[s]);
            }
        }
        return !overflow_.load(std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// Native 18.2 DTC cycle adjudication (supports both 2-stream & SingleStream)
// ---------------------------------------------------------------------------
static uint16_t encode_dtc_word(int loop, uint32_t step, bool expand127) {
    if (!expand127) {
        const int l = std::min(loop, 0x3f);
        const uint32_t s = std::min<uint32_t>(step, 0x3fc);
        return (uint16_t)((l << 10) + s);
    }
    const int l = std::min(loop, 0x7f);
    const uint32_t s = std::min<uint32_t>(step, 0x1fe);
    uint16_t v = (uint16_t)((l << 10) + s);
    if (l >= 0x40) v = (uint16_t)(v + 0x200);
    return v;
}

template<class Index, bool SingleStream, class Plane>
void adjudicate_dtc_impl(const RetroLayout& layout,
                         Plane (&dtc)[2],
                         LargeBuf<uint8_t> (&unresolved)[2],
                         uint32_t maxDirectDtc, int threads,
                         uint8_t& dtcLoopOut, bool& dtcExpand127Out) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const uint64_t count = layout.count;
    const size_t bmBytes = (size_t)((count + 7) / 8);

    using AdjClock = std::chrono::steady_clock;
    const auto tAdjInitStart = AdjClock::now();

    auto get_child = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t move) -> uint64_t {
        if (SingleStream) return layout.quiet_child_sym(p, move);
        return layout.quiet_child(idx, p, move);
    };
    auto get_child_slot = [&](uint64_t idx, const RetroLayout::Position& p,
                              uint8_t grp, uint8_t slot, int to) -> uint64_t {
        if (SingleStream) return layout.quiet_child_sym_slot(p, grp, slot, to);
        return layout.quiet_child_slot(idx, p, grp, slot, to);
    };
    auto get_child_dual = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t move, uint64_t out[2]) -> int {
        if (SingleStream) return layout.quiet_child_sym_dual(p, move, out);
        return layout.quiet_child_dual(idx, p, move, out);
    };
    auto get_child_dual_slot = [&](uint64_t idx, const RetroLayout::Position& p,
                                   uint8_t grp, uint8_t slot, int to, uint64_t out[2]) -> int {
        if (SingleStream) return layout.quiet_child_sym_dual_slot(p, grp, slot, to, out);
        return layout.quiet_child_dual_slot(idx, p, grp, slot, to, out);
    };
    const bool canOdometer = (layout.activeCount >= 2 && layout.group[layout.activeGroups[0]].stride == 1);

    // Step 1: init_check_chase (odometer decode + active-piece chase/check scan, zero extra RAM!)
    std::atomic<bool> anyMarkedAtom{false};
    for (int side = 0; side < kStreams; ++side) {
        const int opp = SingleStream ? 0 : (side ^ 1);
        std::atomic<uint64_t> next{0};
        parallel_workers(threads, [&](int) {
            constexpr uint64_t batch = 4096;
            const uint8_t* unSide = unresolved[side].data();
            const uint8_t* unOpp = unresolved[opp].data();
            const auto& dtcSide = dtc[side];
            const auto& dtcOpp = dtc[opp];
            bool locMarked = false;
            auto eval_adj_init = [&](uint64_t i, const RetroLayout::Position& p) {
                const auto& b = p.board;
                if (!layout.in_check(p, p.occupied, side, b.kingPos[side])) {
                    if (!layout.canSideChase[side ^ 1] || !layout.sideHasChaseableVictim[side]) return;
                    uint32_t oppChase[64];
                    int nOppChase = 0;
                    layout.for_each_chase_cap_pos(p, side ^ 1, [&](int from, int to) {
                        if (has_chase_capture_on(b, from, to) && nOppChase < 64)
                            oppChase[nOppChase++] = make_move(from, to);
                    });
                    if (nOppChase == 0) return;
                    uint32_t legalQuiet[256];
                    int nQuiet = 0;
                    layout.for_each_legal_quiet(
                        p, side,
                        [&](uint8_t, uint8_t, int from, int to) {
                            if (nQuiet < 256) legalQuiet[nQuiet++] = make_move(from, to);
                        });
                    if (nQuiet == 0) return;
                    uint32_t moves[256];
                    const int nm = gen_chase_escape_candidates_fast(b, oppChase, nOppChase, legalQuiet, nQuiet, moves, 256);
                    bool markedSelf = false;
                    for (int k = 0; k < nm; ++k) {
                        uint64_t ch[2];
                        const int nc = get_child_dual(i, p, moves[k], ch);
                        for (int q = 0; q < nc; ++q) {
                            if (bm_get(unOpp, ch[q])) {
                                dtcOpp.mark(ch[q], 0x1100u);
                                markedSelf = true;
                            }
                        }
                    }
                    if (markedSelf) {
                        dtcSide.mark(i, 0x0600u);
                        locMarked = true;
                    }
                } else {
                    bool markedSelf = false;
                    layout.for_each_legal_quiet(
                        p, side,
                        [&](uint8_t grp, uint8_t slot, int, int to) {
                            uint64_t ch[2];
                            const int nc = get_child_dual_slot(i, p, grp, slot, to, ch);
                            for (int q = 0; q < nc; ++q) {
                                if (bm_get(unOpp, ch[q])) {
                                    dtcOpp.mark(ch[q], 0x2040u);
                                    markedSelf = true;
                                }
                            }
                        });
                    if (markedSelf) {
                        dtcSide.mark(i, 0x0880u);
                        locMarked = true;
                    }
                }
            };
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                const uint64_t stop = std::min(count, start + batch);
                if (canOdometer) {
                    const uint8_t g0 = layout.activeGroups[0];
                    const auto& gr0 = layout.group[g0];
                    const uint64_t r0Radix = gr0.radix;
                    const uint8_t n0 = gr0.pieceCount;
                    uint64_t curIdx = start;
                    while (curIdx < stop) {
                        uint64_t r0Start = 0;
                        const uint64_t outerIdx = gr0.radixDiv.divmod(curIdx, r0Start);
                        const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, stop - curIdx);
                        bool anyUnres = false;
                        for (uint64_t u = 0; u < runLen; ++u) {
                            if (bm_get(unSide, curIdx + u)) { anyUnres = true; break; }
                        }
                        if (!anyUnres) { curIdx += runLen; continue; }
                        RetroLayout::Position p;
                        if (!layout.decode_outer<true>(outerIdx, p)) { curIdx += runLen; continue; }
                        const Squares outerOcc = p.occupied;
                        const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                        const uint8_t outerAtk0 = p.attackCount[0], outerAtk1 = p.attackCount[1];
                        for (uint64_t u = 0; u < runLen; ++u, ++curIdx) {
                            if (!bm_get(unSide, curIdx)) continue;
                            const uint16_t r0 = (uint16_t)(r0Start + u);
                            const uint8_t* sqs0 = gr0.sqs[r0].sq;
                            p.rank[g0] = r0;
                            for (uint8_t k = 0; k < n0; ++k) {
                                const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                p.board.sq[sq] = code;
                                p.occupied.toggle(sq);
                                const uint8_t t = piece_type(code);
                                const int sd = side_of(code);
                                if (t == QK) p.board.kingPos[sd] = (int8_t)sq;
                                else if (t <= QC || t == QP) p.attackers[sd][p.attackCount[sd]++] = sq;
                            }
                            eval_adj_init(curIdx, p);
                            for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                            p.occupied = outerOcc;
                            p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                            p.attackCount[0] = outerAtk0; p.attackCount[1] = outerAtk1;
                        }
                    }
                } else {
                    for (uint64_t i = start; i < stop; ++i) {
                        if (!bm_get(unSide, i)) continue;
                        RetroLayout::Position p;
                        layout.decode<true>(i, p);
                        eval_adj_init(i, p);
                    }
                }
            }
            if (locMarked) anyMarkedAtom.store(true, std::memory_order_relaxed);
        });
    }
    const auto tAdjInitEnd = AdjClock::now();
    const bool anyMarked = anyMarkedAtom.load(std::memory_order_relaxed);

    int loop = 0;
    bool expand127 = false;
    if (!anyMarked) {
        fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
            for (int s = 0; s < kStreams; ++s) {
                const uint8_t* unS = unresolved[s].data();
                dtc[s].for_each_in_range(lo, hi, [&](uint64_t i, uint16_t& w) {
                    if (w == 0xFFFFu || bm_get(unS, i) || (w & 0x3FFu) == 0) w = 0;
                });
            }
        });
        dtcLoopOut = 0;
        dtcExpand127Out = false;
        return;
    }

    auto is_not_known_win = [&](int s, uint64_t idx, uint16_t distMask) -> bool {
        if (bm_get(unresolved[s].data(), idx)) return true;
        const uint16_t w = dtc[s][idx];
        return (w & distMask) == 0 || (w & 1u) != 0;
    };

    auto prune_attacker = [&](int side, uint64_t idx, uint16_t& w, int mode, uint16_t distMask) -> bool {
        const int opp = SingleStream ? 0 : (side ^ 1);
        const int oppColor = side ^ 1;
        if (w & 0x4000u) {
            bool cleared = false;
            if ((w & 0x0040u) && !(w & 0x0080u)) { w &= ~0x0040u; cleared = true; }
            if ((w & 0x0100u) && !(w & 0x0200u)) { w &= ~0x0100u; cleared = true; }
            if (cleared) return true;
        }
        RetroLayout::Position p;
        layout.decode<true>(idx, p);
        const Board& b = p.board;

        const bool bothCheck = (w & 0x00C0u) == 0x00C0u;
        const bool bothChase = (w & 0x0300u) == 0x0300u;

        if (bothCheck) {
            bool hasMutualCheck = false, hasNonEvading = false, hasCheckingOnly = false;
            int evadingCount = 0;
            layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int, int to) {
                const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                if (c >= count) return;
                const uint16_t cw = dtc[opp][c];
                if (cw == 0xFFFFu) return;
                const bool unres = bm_get(unresolved[opp].data(), c);
                if (is_not_known_win(opp, c, distMask)) {
                    if (!unres || !(cw & 0x0080u)) {
                        hasNonEvading = true;
                        if (mode == 2 && !hasCheckingOnly && unres && (cw & 0x0040u))
                            hasCheckingOnly = true;
                    } else {
                        ++evadingCount;
                    }
                }
                if (!hasMutualCheck && unres && (cw & 0x00C0u) == 0x00C0u)
                    hasMutualCheck = true;
            });
            if (hasMutualCheck && (mode < 2 || !hasCheckingOnly)) return false;
            if (hasNonEvading) { w &= ~0x0040u; return true; }
            if (evadingCount > 0) return false;
            if (w & 0x4000u) { w &= ~0x00C0u; return true; }
            return false;
        }

        auto check_chase_moves = [&](const uint32_t* chaseMoves, int chaseCount, bool changed) -> bool {
            if (chaseCount == 0) {
                if (w & 0x4000u) { w &= ~0x0300u; return true; }
                return changed;
            }
            ChaseTargets common = new_chase_targets(b, chaseMoves[0]);
            for (int k = 1; k < chaseCount && common; ++k)
                common.intersect(new_chase_targets(b, chaseMoves[k]));
            if (!common) { w &= ~0x0100u; return true; }
            if (mode == 0 || !layout.in_check(p, p.occupied, side, b.kingPos[side])) return changed;
            const auto& dtcDest = dtc[SingleStream ? 0 : side];
            const uint8_t* unDest = unresolved[SingleStream ? 0 : side].data();
            for (int k = 0; k < chaseCount; ++k) {
                RetroLayout::Position p1;
                uint64_t idx1 = 0;
                bool mir1 = false;
                if (!layout.make_quiet_pos(idx, p, chaseMoves[k], p1, idx1, mir1)) {
                    w &= ~0x0100u; return true;
                }
                bool found = false;
                layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g2, uint8_t sl2, int from2, int to2) -> bool {
                    const uint64_t c2 = layout.quiet_child_slot(idx1, p1, g2, sl2, to2);
                    if (c2 >= count) return true;
                    const uint16_t cw2 = dtcDest[c2];
                    if (cw2 != 0xFFFFu && bm_get(unDest, c2) && (cw2 & 0x0100u)) {
                        const uint32_t rm = make_move(from2, to2);
                        if (!gives_check(p1.board, rm) && escaped_chase_targets(p1.board, rm)) {
                            found = true;
                            return false;
                        }
                    }
                    return true;
                });
                if (!found) { w &= ~0x0100u; return true; }
            }
            return changed;
        };

        if (bothChase) {
            bool checkActive = (w & 0x0040u) != 0;
            bool changed = false, hasMutualChase = false, hasNonEscaping = false, hasChasingNonEvade = false;
            uint32_t chaseMoves[256];
            int chaseCount = 0;
            layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int from, int to) {
                const uint32_t m = make_move(from, to);
                const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                if (c >= count) return;
                const uint16_t cw = dtc[opp][c];
                if (cw == 0xFFFFu) return;
                const bool unres = bm_get(unresolved[opp].data(), c);
                const bool notWin = is_not_known_win(opp, c, distMask);
                if (checkActive && notWin) {
                    if (!unres || !(cw & 0x0080u)) { checkActive = false; changed = true; w &= ~0x0040u; }
                }
                if (notWin) {
                    if (!unres || !(cw & 0x0200u)) {
                        hasNonEscaping = true;
                        if (mode == 2 && !hasChasingNonEvade && unres &&
                            (cw & 0x0100u) && !(cw & 0x0080u) && escaped_chase_targets(b, m)) {
                            hasChasingNonEvade = true;
                        }
                    } else if (chaseCount < 256) {
                        chaseMoves[chaseCount++] = m;
                    }
                }
                if (!hasMutualChase && unres && (cw & 0x0300u) == 0x0300u &&
                    escaped_chase_targets(b, m) && new_chase_targets(b, m)) {
                    hasMutualChase = true;
                }
            });
            if (hasMutualChase && (mode < 2 || !hasChasingNonEvade)) return changed;
            if (hasNonEscaping) { w &= ~0x0100u; return true; }
            return check_chase_moves(chaseMoves, chaseCount, changed);
        }

        bool checkActive = (w & 0x0040u) != 0;
        bool chaseActive = (w & 0x0100u) != 0;
        bool changed = false;
        int evadingCount = 0;
        uint32_t chaseMoves[256];
        int chaseCount = 0;
        layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int from, int to) -> bool {
            const uint64_t c = get_child_slot(idx, p, grp, slot, to);
            if (c >= count) return true;
            const uint16_t cw = dtc[opp][c];
            if (cw == 0xFFFFu) return true;
            const bool unres = bm_get(unresolved[opp].data(), c);
            const bool notWin = is_not_known_win(opp, c, distMask);
            if (checkActive && notWin) {
                if (!unres || !(cw & 0x0080u)) { checkActive = false; changed = true; w &= ~0x0040u; }
                else ++evadingCount;
            }
            if (chaseActive && notWin) {
                if (!unres || !(cw & 0x0200u)) { chaseActive = false; changed = true; w &= ~0x0100u; }
                else if (chaseCount < 256) chaseMoves[chaseCount++] = make_move(from, to);
            }
            return checkActive || chaseActive;
        });
        if (!checkActive && !chaseActive) return changed;
        if (!chaseActive) {
            if (!checkActive || evadingCount > 0) return changed;
            if (w & 0x4000u) { w &= ~0x00C0u; return true; }
            return changed;
        }
        if (!checkActive) return check_chase_moves(chaseMoves, chaseCount, changed);
        return changed;
    };

    auto prune_defender = [&](int side, uint64_t idx, uint16_t& w, int mode, uint16_t distMask) -> bool {
        const int opp = SingleStream ? 0 : (side ^ 1);
        const int oppColor = side ^ 1;
        RetroLayout::Position p;
        layout.decode<false>(idx, p);
        const Board& b = p.board;

        if (w & 0x0080u) {
            bool keep = false;
            layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int, int to) -> bool {
                const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                if (c >= count) return true;
                const uint16_t cw = dtc[opp][c];
                if (cw != 0xFFFFu && bm_get(unresolved[opp].data(), c) && (cw & 0x0040u)) {
                    keep = true;
                    return false;
                }
                return true;
            });
            if (keep) return false;
            w &= ~0x0080u;
            return true;
        }

        const auto& dtcDest = dtc[SingleStream ? 0 : side];
        const uint8_t* unDest = unresolved[SingleStream ? 0 : side].data();
        const int destSide = SingleStream ? 0 : side;

        if ((w & 0x0300u) == 0x0300u) {
            bool hasNonEscOrDraw = (w & 0x4000u) != 0;
            struct Cand { uint32_t move; uint64_t child; ChaseTargets esc; };
            Cand cands[256];
            int nCand = 0;
            bool earlyKeep = false;
            layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int from, int to) -> bool {
                const uint32_t m = make_move(from, to);
                const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                if (c >= count) return true;
                const uint16_t cw = dtc[opp][c];
                if (cw == 0xFFFFu) return true;
                const bool unres = bm_get(unresolved[opp].data(), c);
                if (unres && (cw & 0x0100u)) {
                    const ChaseTargets esc = escaped_chase_targets(b, m);
                    if (esc) {
                        if (mode == 0) { earlyKeep = true; return false; }
                        if (nCand < 256) cands[nCand++] = {m, c, esc};
                    }
                }
                if (!hasNonEscOrDraw && (!unres || !(cw & 0x0200u)) && is_not_known_win(opp, c, distMask))
                    hasNonEscOrDraw = true;
                return true;
            });
            if (earlyKeep) return false;
            if (nCand > 0) {
                const bool checkDC = (!hasNonEscOrDraw || mode > 1);
                for (int ci = 0; ci < nCand; ++ci) {
                    const auto& cd = cands[ci];
                    const bool isCounter = checkDC && bm_get(unresolved[opp].data(), cd.child) &&
                        (dtc[opp][cd.child] & 0x0200u) && (bool)new_chase_targets(b, cd.move);
                    RetroLayout::Position p1;
                    uint64_t idx1 = 0;
                    bool mir1 = false;
                    if (!layout.make_quiet_pos(idx, p, cd.move, p1, idx1, mir1)) continue;
                    const ChaseTargets escOrient = mir1 ? cd.esc.mirrored() : cd.esc;
                    bool hasDCReply = false, allNonLosingEsc = true, hasNonEvadeChasing = false, stopScan = false;
                    uint32_t escReplies[256]; int nEsc = 0;
                    uint32_t dcReplies[256];  int nDC = 0;
                    layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g2, uint8_t sl2, int from2, int to2) -> bool {
                        const uint64_t c2 = layout.quiet_child_slot(idx1, p1, g2, sl2, to2);
                        if (c2 >= count) return true;
                        const uint16_t cw2 = dtcDest[c2];
                        if (cw2 == 0xFFFFu) return true;
                        const uint32_t rm = make_move(from2, to2);
                        const bool unres2 = bm_get(unDest, c2);
                        if (is_not_known_win(destSide, c2, distMask)) {
                            if (!unres2 || !(cw2 & 0x0200u)) {
                                allNonLosingEsc = false;
                                if (!isCounter) { stopScan = true; return false; }
                                if (mode == 2 && !hasNonEvadeChasing && unres2 &&
                                    (cw2 & 0x0100u) && !(cw2 & 0x0080u) && escaped_chase_targets(p1.board, rm)) {
                                    hasNonEvadeChasing = true;
                                }
                            } else if (nEsc < 256) {
                                escReplies[nEsc++] = rm;
                            }
                        }
                        if (isCounter && unres2 && (cw2 & 0x0300u) == 0x0300u && escaped_chase_targets(p1.board, rm)) {
                            hasDCReply = true;
                            if (nDC < 256) dcReplies[nDC++] = rm;
                        }
                        return true;
                    });
                    if (hasDCReply && (!hasNonEvadeChasing || mode < 2)) {
                        for (int d = 0; d < nDC; ++d)
                            if (escOrient.overlaps(new_chase_targets(p1.board, dcReplies[d]))) return false;
                    }
                    if (allNonLosingEsc && nEsc > 0) {
                        ChaseTargets common = escOrient;
                        for (int e = 0; e < nEsc && common; ++e)
                            common.intersect(new_chase_targets(p1.board, escReplies[e]));
                        if (common) return false;
                    }
                }
            }
            w &= ~0x0200u;
            return true;
        }

        bool keepDef = false;
        layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int from, int to) -> bool {
            const uint64_t c = get_child_slot(idx, p, grp, slot, to);
            if (c >= count) return true;
            const uint16_t cw = dtc[opp][c];
            if (cw == 0xFFFFu || !bm_get(unresolved[opp].data(), c) || !(cw & 0x0100u)) return true;
            const uint32_t m = make_move(from, to);
            const ChaseTargets esc = escaped_chase_targets(b, m);
            if (!esc) return true;
            if (mode == 0) { keepDef = true; return false; }
            RetroLayout::Position p1;
            uint64_t idx1 = 0;
            bool mir1 = false;
            if (!layout.make_quiet_pos(idx, p, m, p1, idx1, mir1)) return true;
            bool ok = true;
            int nEsc = 0;
            ChaseTargets common = mir1 ? esc.mirrored() : esc;
            layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g2, uint8_t sl2, int from2, int to2) -> bool {
                const uint64_t c2 = layout.quiet_child_slot(idx1, p1, g2, sl2, to2);
                if (c2 >= count) return true;
                const uint16_t cw2 = dtcDest[c2];
                if (cw2 == 0xFFFFu) return true;
                if (is_not_known_win(destSide, c2, distMask)) {
                    if (!bm_get(unDest, c2) || !(cw2 & 0x0200u)) { ok = false; return false; }
                    common.intersect(new_chase_targets(p1.board, make_move(from2, to2)));
                    ++nEsc;
                }
                return true;
            });
            if (ok && nEsc > 0 && common) { keepDef = true; return false; }
            return true;
        });
        if (keepDef) return false;
        w &= ~0x0200u;
        return true;
    };

    bool done[kStreams] = {};
    std::vector<Index> activeList[kStreams];
    bool activeSparse[kStreams] = {};
    LargeBuf<uint8_t> winKnown;
    winKnown.allocate(bmBytes, true);
    LargeBuf<std::atomic<uint8_t>> seenBm;
    seenBm.allocate(bmBytes, true);

    const uint64_t adjSparseCap = std::min<uint64_t>(
        std::max<uint64_t>(4096, count / 128ull),
        sizeof(Index) == 8 ? (8ull << 20) : (16ull << 20));
    const uint64_t adjFrontCap = std::min<uint64_t>(
        std::max<uint64_t>(4096, count / 256ull),
        sizeof(Index) == 8 ? (16ull << 20) : (32ull << 20));
    const uint64_t adjCandPerThreadCap = std::max<uint64_t>(
        2048, adjFrontCap / (uint64_t)std::max(1, threads));

    auto build_active_sparse = [&](int s, uint64_t expectedCnt) {
        activeList[s].clear();
        activeList[s].reserve((size_t)expectedCnt);
        std::vector<std::vector<Index>> loc(threads);
        std::atomic<uint64_t> next{0};
        const uint8_t* unS = unresolved[s].data();
        const auto& dtcS = dtc[s];
        parallel_workers(threads, [&](int tid) {
            auto& out = loc[tid];
            constexpr uint64_t batch = 8192;
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                const uint64_t stop = std::min(count, start + batch);
                dtcS.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                    if (bm_get(unS, i) && (w & 0x03C0u)) out.push_back((Index)i);
                });
            }
        });
        for (int t = 0; t < threads; ++t)
            activeList[s].insert(activeList[s].end(), loc[t].begin(), loc[t].end());
        std::sort(activeList[s].begin(), activeList[s].end());
        activeSparse[s] = true;
    };

    double adjPruneMs = 0.0, adjPropMs = 0.0;
    loop = 1;
    for (;;) {
        const auto tLoopPruneStart = AdjClock::now();
        const uint16_t distMask = expand127 ? 0x1FFu : 0x3FFu;

        for (int s = 0; s < kStreams; ++s) {
            std::vector<Index>().swap(activeList[s]);
            activeSparse[s] = false;
            std::atomic<uint64_t> activeCnt{0};
            const uint8_t* unS = unresolved[s].data();
            auto& dtcS = dtc[s];
            fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                uint64_t locCnt = 0;
                dtcS.for_each_in_range(lo, hi, [&](uint64_t i, uint16_t& u) {
                    if (!bm_get(unS, i)) return;
                    if ((u & 0x3C00u) == 0) return;
                    uint16_t v = u & 0xFC3Fu;
                    if (u & 0x0800u) v |= 0x0080u;
                    if (u & 0x0400u) v |= 0x0200u;
                    if (u & 0x2000u) v |= 0x0040u;
                    if (u & 0x1000u) v |= 0x0100u;
                    if (v & 0x4000u) {
                        if ((v & 0x00C0u) == 0x0040u) v &= ~0x0040u;
                        if ((v & 0x0300u) == 0x0100u) v &= ~0x0100u;
                    }
                    if (v != u) u = v;
                    if (v & 0x03C0u) ++locCnt;
                });
                if (locCnt) activeCnt.fetch_add(locCnt, std::memory_order_relaxed);
            });
            const uint64_t cnt = activeCnt.load(std::memory_order_relaxed);
            if (cnt <= adjSparseCap) build_active_sparse(s, cnt);
        }

        auto run_prune = [&](int step, int mode) -> bool {
            bool anyChanged = false;
            for (int side = 0; side < kStreams; ++side) {
                if (!activeSparse[side]) {
                    const uint8_t* unS = unresolved[side].data();
                    auto& dtcS = dtc[side];
                    if (mode == 3) {
                        // Mode 3 reads/writes own slot only -> direct in-place parallel scan (0 extra bytes!).
                        std::atomic<bool> chgAtom{false};
                        fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                            bool lc = false;
                            dtcS.for_each_in_range(lo, hi, [&](uint64_t i, uint16_t& w) {
                                if (!bm_get(unS, i)) return;
                                uint16_t nw = w;
                                if ((nw & 0x00C0u) == 0x00C0u) nw &= ~0x00C0u;
                                if ((nw & 0x0300u) == 0x0300u) nw &= ~0x0300u;
                                if (nw != w) { w = nw; lc = true; }
                            });
                            if (lc) chgAtom.store(true, std::memory_order_relaxed);
                        });
                        if (chgAtom.load(std::memory_order_relaxed)) anyChanged = true;
                        continue;
                    }
                    // Dense synchronous Jacobi pass reusing winKnown + seenBm (2 bits/slot, zero Update vectors!).
                    const bool att = (step & 1) != 0;
                    const uint16_t mask = att ? 0x0140u : 0x0280u;
                    const uint16_t bit0 = att ? 0x0040u : 0x0080u;
                    const uint16_t bit1 = att ? 0x0100u : 0x0200u;
                    std::memset(winKnown.data(), 0, bmBytes);
                    // Zero seenBm (already all-zero outside propagation, ensure clean).
                    std::memset(seenBm.data(), 0, bmBytes);
                    uint8_t* clr0 = winKnown.data();
                    uint8_t* clr1 = reinterpret_cast<uint8_t*>(seenBm.data());
                    std::atomic<bool> chgAtom{false};
                    std::atomic<uint64_t> survAtom{0};
                    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                        bool lc = false;
                        uint64_t ls = 0;
                        dtcS.for_each_in_range(lo, hi, [&](uint64_t i, uint16_t w) {
                            if (!bm_get(unS, i)) return;
                            if ((w & 0x03C0u) == 0) return;
                            uint16_t nw = w;
                            if (w & mask) {
                                const bool ch = att
                                    ? prune_attacker(side, (Index)i, nw, mode, distMask)
                                    : prune_defender(side, (Index)i, nw, mode, distMask);
                                if (ch) {
                                    const uint16_t diff = (uint16_t)(w ^ nw);
                                    if (diff & bit0) bm_set(clr0, i);
                                    if (diff & bit1) bm_set(clr1, i);
                                    lc = true;
                                }
                            }
                            if (nw & 0x03C0u) ++ls;
                        });
                        if (lc) chgAtom.store(true, std::memory_order_relaxed);
                        if (ls) survAtom.fetch_add(ls, std::memory_order_relaxed);
                    });
                    if (chgAtom.load(std::memory_order_relaxed)) {
                        anyChanged = true;
                        fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                            for (uint64_t i = lo; i < hi; ++i) {
                                uint16_t clr = 0;
                                if (bm_get(clr0, i)) clr |= bit0;
                                if (bm_get(clr1, i)) clr |= bit1;
                                if (clr) {
                                    if (auto* wp = dtcS.locate(i)) *wp &= (uint16_t)~clr;
                                }
                            }
                        });
                    }
                    std::memset(seenBm.data(), 0, bmBytes);
                    const uint64_t surv = survAtom.load(std::memory_order_relaxed);
                    if (surv <= adjSparseCap) build_active_sparse(side, surv);
                    continue;
                }

                auto& act = activeList[side];
                if (act.empty()) continue;
                struct Update { Index idx; uint16_t word; };
                std::vector<std::vector<Update>> updates(threads);
                std::atomic<size_t> next{0};
                const size_t n = act.size();
                parallel_workers(threads, [&](int tid) {
                    auto& up = updates[tid];
                    constexpr size_t batch = 256;
                    for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                        const size_t stop = std::min(n, start + batch);
                        for (size_t k = start; k < stop; ++k) {
                            const Index i = act[k];
                            if (!bm_get(unresolved[side].data(), i)) continue;
                            uint16_t w = dtc[side][i];
                            if (mode == 3) {
                                uint16_t nw = w;
                                if ((nw & 0x00C0u) == 0x00C0u) nw &= ~0x00C0u;
                                if ((nw & 0x0300u) == 0x0300u) nw &= ~0x0300u;
                                if (nw != w) up.push_back({i, nw});
                            } else {
                                const uint16_t mask = (step & 1) ? 0x0140u : 0x0280u;
                                if ((w & mask) == 0) continue;
                                uint16_t nw = w;
                                const bool ch = (step & 1)
                                    ? prune_attacker(side, i, nw, mode, distMask)
                                    : prune_defender(side, i, nw, mode, distMask);
                                if (ch) up.push_back({i, nw});
                            }
                        }
                    }
                });
                bool sideChanged = false;
                for (int t = 0; t < threads; ++t) {
                    for (const auto& u : updates[t]) {
                        dtc[side][u.idx] = u.word;
                        sideChanged = true;
                    }
                }
                if (sideChanged) {
                    anyChanged = true;
                    if (mode != 3) {
                        act.erase(std::remove_if(act.begin(), act.end(), [&](Index i) {
                            return !bm_get(unresolved[side].data(), i) || (dtc[side][i] & 0x03C0u) == 0;
                        }), act.end());
                    }
                }
            }
            return anyChanged;
        };

        {
            int step = 1; bool ch = false;
            do { do { ch = run_prune(step++, 0); } while (step < 3); } while (ch);
        }
        {
            int step = 1;
            do { while (run_prune(step++, 1)) {} } while (step < 3);
        }
        {
            int step = 1;
            do { while (run_prune(step++, 2)) {} } while (step < 3);
        }
        if (run_prune(0, 3)) {
            int step = 1;
            do { while (run_prune(step++, 1)) {} } while (step < 3);
        }
        const auto tLoopPropStart = AdjClock::now();
        adjPruneMs += std::chrono::duration<double, std::milli>(tLoopPropStart - tLoopPruneStart).count();

        for (int winner = 0; winner < kStreams; ++winner) {
            if (done[winner]) continue;
            const int loser = SingleStream ? 0 : (winner ^ 1);
            std::vector<Index> frontierLoss;
            bool frontierLossDense = false;
            const uint16_t seedLossWord = encode_dtc_word(loop, 1, expand127);

            auto is_pure_viol = [&](uint16_t u) -> bool {
                if (u & 0x4000u) return false;
                if (u & 0x00C0u) return (u & 0x00C0u) == 0x0040u;
                if (u & 0x0300u) return (u & 0x0300u) == 0x0100u;
                return false;
            };

            if (activeSparse[loser]) {
                for (Index i : activeList[loser]) {
                    if (!bm_get(unresolved[loser].data(), i)) continue;
                    if (is_pure_viol(dtc[loser][i])) {
                        dtc[loser][i] = seedLossWord;
                        bm_clear(unresolved[loser].data(), i);
                        if (!frontierLossDense) {
                            frontierLoss.push_back(i);
                            if (frontierLoss.size() > adjFrontCap) {
                                frontierLossDense = true;
                                std::vector<Index>().swap(frontierLoss);
                            }
                        }
                    }
                }
            } else {
                std::atomic<uint64_t> harvCnt{0};
                auto& dl = dtc[loser];
                uint8_t* ul = unresolved[loser].data();
                fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                    uint64_t lc = 0;
                    dl.for_each_in_range(lo, hi, [&](uint64_t i, uint16_t& w) {
                        if (!bm_get(ul, i)) return;
                        if (is_pure_viol(w)) {
                            w = seedLossWord;
                            bm_clear(ul, i);
                            ++lc;
                        }
                    });
                    if (lc) harvCnt.fetch_add(lc, std::memory_order_relaxed);
                });
                const uint64_t hc = harvCnt.load(std::memory_order_relaxed);
                if (hc == 0) { done[winner] = true; continue; }
                if (hc > adjFrontCap) {
                    frontierLossDense = true;
                } else {
                    frontierLoss.reserve((size_t)hc);
                    std::vector<std::vector<Index>> locs(threads);
                    std::atomic<uint64_t> next{0};
                    parallel_workers(threads, [&](int tid) {
                        auto& out = locs[tid];
                        for (uint64_t start; (start = next.fetch_add(8192, std::memory_order_relaxed)) < count;) {
                            const uint64_t stop = std::min(count, start + 8192);
                            dl.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                                if (!bm_get(ul, i) && w == seedLossWord) out.push_back((Index)i);
                            });
                        }
                    });
                    for (int t = 0; t < threads; ++t)
                        frontierLoss.insert(frontierLoss.end(), locs[t].begin(), locs[t].end());
                }
            }
            if (!frontierLossDense && frontierLoss.empty()) { done[winner] = true; continue; }

            std::memset(winKnown.data(), 0, bmBytes);
            fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                const uint8_t* uw = unresolved[winner].data();
                dtc[winner].for_each_in_range(lo, hi, [&](uint64_t i, uint16_t w) {
                    if (bm_get(uw, i)) return;
                    if (w != 0xFFFFu && (w & distMask) != 0 && (w & 1u) == 0)
                        bm_set(winKnown.data(), i);
                });
            });

            uint32_t maxCov = 1;
            std::vector<Index> frontierWin;
            bool frontierWinDense = false;
            uint16_t curLossWord = seedLossWord;
            uint16_t curWinWord = 0;

            for (uint32_t d = 1; ; ++d) {
                if (d & 1u) {
                    if (!frontierLossDense && frontierLoss.empty()) break;
                    std::vector<std::vector<Index>> localCand(threads);
                    std::atomic<bool> candOverflow{false};
                    auto emit_from_loss = [&](int tid, Index idx) {
                        auto emit = [&](Index pred) {
                            if (bm_get(unresolved[winner].data(), pred) &&
                                bm_atomic_set(seenBm.data(), pred)) {
                                if (!candOverflow.load(std::memory_order_relaxed)) {
                                    auto& out = localCand[tid];
                                    out.push_back(pred);
                                    if (out.size() > adjCandPerThreadCap) {
                                        candOverflow.store(true, std::memory_order_relaxed);
                                        std::vector<Index>().swap(out);
                                    }
                                }
                            }
                        };
                        if (SingleStream) layout.predecessors_sym(idx, emit);
                        else layout.predecessors(idx, winner, emit);
                    };

                    if (frontierLossDense) {
                        std::vector<Index>().swap(frontierLoss);
                        const auto& dl = dtc[loser];
                        const uint8_t* ul = unresolved[loser].data();
                        std::atomic<uint64_t> next{0};
                        parallel_workers(threads, [&](int tid) {
                            for (uint64_t start; (start = next.fetch_add(4096, std::memory_order_relaxed)) < count;) {
                                const uint64_t stop = std::min(count, start + 4096);
                                dl.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                                    if (!bm_get(ul, i) && w == curLossWord) emit_from_loss(tid, (Index)i);
                                });
                            }
                        });
                    } else {
                        std::atomic<size_t> next{0};
                        const size_t n = frontierLoss.size();
                        parallel_workers(threads, [&](int tid) {
                            for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < n;) {
                                const size_t stop = std::min(n, start + 256);
                                for (size_t k = start; k < stop; ++k) emit_from_loss(tid, frontierLoss[k]);
                            }
                        });
                        std::vector<Index>().swap(frontierLoss);
                    }

                    const uint16_t winWord = encode_dtc_word(loop, d + 1, expand127);
                    curWinWord = winWord;
                    frontierWin.clear();
                    frontierWinDense = false;

                    if (!candOverflow.load(std::memory_order_relaxed)) {
                        size_t tot = 0;
                        for (int t = 0; t < threads; ++t) tot += localCand[t].size();
                        if (tot == 0) break;
                        frontierWin.reserve(tot);
                        for (int t = 0; t < threads; ++t) {
                            for (Index p : localCand[t]) {
                                seenBm[p >> 3].store(0, std::memory_order_relaxed);
                                dtc[winner][p] = winWord;
                                bm_clear(unresolved[winner].data(), p);
                                bm_set(winKnown.data(), p);
                                frontierWin.push_back(p);
                            }
                        }
                    } else {
                        localCand.clear();
                        frontierWinDense = true;
                        std::atomic<bool> anyW{false};
                        std::atomic<uint8_t>* sb = seenBm.data();
                        auto& dw = dtc[winner];
                        uint8_t* uw = unresolved[winner].data();
                        uint8_t* wk = winKnown.data();
                        fast_parallel_for(0, bmBytes, 512, threads, [&](uint64_t bLo, uint64_t bHi) {
                            bool lw = false;
                            for (uint64_t b = bLo; b < bHi; ++b) {
                                uint8_t m = sb[b].load(std::memory_order_relaxed);
                                if (!m) continue;
                                sb[b].store(0, std::memory_order_relaxed);
                                lw = true;
                                const uint64_t base = b << 3;
                                while (m) {
                                    const unsigned bit = ctz64(m);
                                    m &= (uint8_t)(m - 1);
                                    const uint64_t p = base + bit;
                                    if (p >= count) break;
                                    dw[p] = winWord;
                                    bm_clear(uw, p);
                                    bm_set(wk, p);
                                }
                            }
                            if (lw) anyW.store(true, std::memory_order_relaxed);
                        });
                        if (!anyW.load(std::memory_order_relaxed)) break;
                    }
                    if (d + 1 > maxCov) maxCov = d + 1;
                } else {
                    if (!frontierWinDense && frontierWin.empty()) break;
                    std::vector<std::vector<Index>> localCand(threads);
                    std::atomic<bool> candOverflow{false};
                    auto emit_from_win = [&](int tid, Index idx) {
                        auto emit = [&](Index pred) {
                            if (bm_get(unresolved[loser].data(), pred) &&
                                !(dtc[loser][pred] & 0x4000u) &&
                                bm_atomic_set(seenBm.data(), pred)) {
                                if (!candOverflow.load(std::memory_order_relaxed)) {
                                    auto& out = localCand[tid];
                                    out.push_back(pred);
                                    if (out.size() > adjCandPerThreadCap) {
                                        candOverflow.store(true, std::memory_order_relaxed);
                                        std::vector<Index>().swap(out);
                                    }
                                }
                            }
                        };
                        if (SingleStream) layout.predecessors_sym(idx, emit);
                        else layout.predecessors(idx, loser, emit);
                    };

                    if (frontierWinDense) {
                        std::vector<Index>().swap(frontierWin);
                        const auto& dw = dtc[winner];
                        const uint8_t* uw = unresolved[winner].data();
                        std::atomic<uint64_t> next{0};
                        parallel_workers(threads, [&](int tid) {
                            for (uint64_t start; (start = next.fetch_add(4096, std::memory_order_relaxed)) < count;) {
                                const uint64_t stop = std::min(count, start + 4096);
                                dw.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                                    if (!bm_get(uw, i) && w == curWinWord) emit_from_win(tid, (Index)i);
                                });
                            }
                        });
                    } else {
                        std::atomic<size_t> next{0};
                        const size_t n = frontierWin.size();
                        parallel_workers(threads, [&](int tid) {
                            for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < n;) {
                                const size_t stop = std::min(n, start + 256);
                                for (size_t k = start; k < stop; ++k) emit_from_win(tid, frontierWin[k]);
                            }
                        });
                        std::vector<Index>().swap(frontierWin);
                    }

                    auto check_all_lose = [&](Index idx) -> bool {
                        RetroLayout::Position p;
                        layout.decode<false>(idx, p);
                        bool ok = true;
                        layout.for_each_pseudo_quiet_pos(p, loser, [&](uint8_t grp, uint8_t slot, int, int to) -> bool {
                            const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                            if (c >= count || dtc[winner][c] == 0xFFFFu) return true;
                            if (!bm_get(winKnown.data(), c)) { ok = false; return false; }
                            return true;
                        });
                        return ok;
                    };

                    const uint16_t lossWord = encode_dtc_word(loop, d + 1, expand127);
                    curLossWord = lossWord;
                    frontierLoss.clear();
                    frontierLossDense = false;

                    if (!candOverflow.load(std::memory_order_relaxed)) {
                        size_t tot = 0;
                        for (int t = 0; t < threads; ++t) {
                            tot += localCand[t].size();
                            for (Index p : localCand[t]) seenBm[p >> 3].store(0, std::memory_order_relaxed);
                        }
                        if (tot == 0) break;
                        struct Slice { const Index* ptr; size_t len; };
                        std::vector<Slice> slices;
                        for (int t = 0; t < threads; ++t) {
                            const auto& lc = localCand[t];
                            for (size_t off = 0; off < lc.size(); off += 256)
                                slices.push_back({lc.data() + off, std::min<size_t>(256, lc.size() - off)});
                        }
                        std::vector<std::vector<Index>> localSettled(threads);
                        std::atomic<size_t> nextSlice{0};
                        parallel_workers(threads, [&](int tid) {
                            auto& out = localSettled[tid];
                            for (size_t si; (si = nextSlice.fetch_add(1, std::memory_order_relaxed)) < slices.size();) {
                                const auto& sl = slices[si];
                                for (size_t k = 0; k < sl.len; ++k) {
                                    if (check_all_lose(sl.ptr[k])) out.push_back(sl.ptr[k]);
                                }
                            }
                        });
                        for (int t = 0; t < threads; ++t) {
                            for (Index p : localSettled[t]) {
                                dtc[loser][p] = lossWord;
                                bm_clear(unresolved[loser].data(), p);
                                if (!frontierLossDense) {
                                    frontierLoss.push_back(p);
                                    if (frontierLoss.size() > adjFrontCap) {
                                        frontierLossDense = true;
                                        std::vector<Index>().swap(frontierLoss);
                                    }
                                }
                            }
                        }
                        if (!frontierLossDense && frontierLoss.empty()) break;
                    } else {
                        localCand.clear();
                        frontierLossDense = true;
                        std::atomic<bool> anyL{false};
                        std::atomic<uint8_t>* sb = seenBm.data();
                        auto& dl = dtc[loser];
                        uint8_t* ul = unresolved[loser].data();
                        fast_parallel_for(0, bmBytes, 512, threads, [&](uint64_t bLo, uint64_t bHi) {
                            bool ll = false;
                            for (uint64_t b = bLo; b < bHi; ++b) {
                                uint8_t m = sb[b].load(std::memory_order_relaxed);
                                if (!m) continue;
                                sb[b].store(0, std::memory_order_relaxed);
                                const uint64_t base = b << 3;
                                while (m) {
                                    const unsigned bit = ctz64(m);
                                    m &= (uint8_t)(m - 1);
                                    const uint64_t p = base + bit;
                                    if (p >= count) break;
                                    if (!check_all_lose((Index)p)) continue;
                                    // Safe even for SingleStream: lossWord != 0xFFFF and winKnown is read-only!
                                    dl[p] = lossWord;
                                    bm_clear(ul, p);
                                    ll = true;
                                }
                            }
                            if (ll) anyL.store(true, std::memory_order_relaxed);
                        });
                        if (!anyL.load(std::memory_order_relaxed)) break;
                    }
                    if (d + 1 > maxCov) maxCov = d + 1;
                }
            }
            if (!expand127 && maxCov > maxDirectDtc) maxDirectDtc = maxCov;
        }

        adjPropMs += std::chrono::duration<double, std::milli>(AdjClock::now() - tLoopPropStart).count();
        bool allDone = true;
        for (int s = 0; s < kStreams; ++s) if (!done[s]) allDone = false;
        if (allDone) break;
        ++loop;
        if (loop > 0x3f && !expand127 && maxDirectDtc < 0x1fe) expand127 = true;
    }

    if (prof_enabled()) {
        const double initMs = std::chrono::duration<double, std::milli>(tAdjInitEnd - tAdjInitStart).count();
        std::fprintf(stderr, "[prof] dtc-adj-split init=%.1f prune=%.1f prop=%.1f ms (loops=%d)\n",
                     initMs, adjPruneMs, adjPropMs, loop);
    }

    const uint16_t finalMask = expand127 ? 0x1FFu : 0x3FFu;
    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
        for (int s = 0; s < kStreams; ++s) {
            const uint8_t* unS = unresolved[s].data();
            dtc[s].for_each_in_range(lo, hi, [&](uint64_t i, uint16_t& w) {
                if (w == 0xFFFFu || bm_get(unS, i) || (w & finalMask) == 0) w = 0;
            });
        }
    });
    dtcLoopOut = (uint8_t)loop;
    dtcExpand127Out = expand127;
}

class RepCaptureSummary {
    PositionRank ranks_[2];
    LargeBuf<uint16_t> edges_[2];
    bool enabled_ = false;

public:
    template<class WdlFn>
    void build(uint64_t count, int streams, int threads, uint64_t budget, WdlFn&& wdl,
               bool allowDefault = false) {
        budget = std::min<uint64_t>(budget, 128ull << 20);
        if (const char* disable = std::getenv("XQ_NO_REP_CAPTURE_CACHE"))
            if (std::strcmp(disable, "1") == 0) return;
        const char* force = std::getenv("XQ_REP_CAPTURE_CACHE");
        const bool forced = force && std::strcmp(force, "1") == 0;
        if (!allowDefault && !forced) return;
        if (PositionRank::storage_bytes(count) * streams >= budget) return;
        uint64_t bytes = 0;
        for (int s = 0; s < streams; ++s) {
            if (!ranks_[s].build(count, threads, [&](uint64_t i) { return wdl(s, i) == 2; })) { reset(); return; }
            bytes += ranks_[s].bytes() + sizeof(uint16_t) * ranks_[s].size();
        }
        if (bytes > budget) { reset(); return; }
        for (int s = 0; s < streams; ++s) {
            if (!edges_[s].allocate(size_t(ranks_[s].size()), true)) { reset(); return; }
        }
        enabled_ = true;
    }
    void reset() {
        for (auto& rank : ranks_) rank.reset();
        for (auto& plane : edges_) plane.reset();
        enabled_ = false;
    }
    uint64_t bytes() const { return ranks_[0].bytes() + ranks_[1].bytes() +
        sizeof(uint16_t) * (edges_[0].size() + edges_[1].size()); }
    void record(int s, uint64_t i, uint16_t distance) {
        if (!enabled_ || !distance) return;
        const uint64_t slot = ranks_[s].slot(i);
        if (slot != UINT64_MAX) edges_[s][slot] = distance;
    }
    bool lookup(int s, uint64_t i, unsigned& distance) const {
        if (!enabled_) return false;
        const uint64_t slot = ranks_[s].slot(i);
        if (slot == UINT64_MAX) return false;
        distance = edges_[s][slot];
        return true;
    }
};

// ---------------------------------------------------------------------------
// Native 18.2 DTM seeding from 2-bit WDL (frees DTC before DTM starts!)
// Supports both 2-stream & SingleStream, with parallelized Stage 2/3/4/5.
// ---------------------------------------------------------------------------
template<class Index, bool SingleStream, class Plane, class ValidFn, class WdlFn, class Capture>
bool seed_repetition_dtm_generic(const RetroLayout& layout,
                                 ValidFn&& is_valid,
                                 WdlFn&& wdl_class,
                                 Plane (&dtm)[2],
                                 bool thinkDoubleChase, Capture&& capture, int threads,
                                 uint64_t remDegBudgetBytes = UINT64_MAX,
                                 RepCaptureSummary* captureSummary = nullptr) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const uint64_t count = layout.count;
    const size_t bmWords = (size_t)((count + 63) / 64);
    const size_t bmBytes = bmWords * 8;

    using StageClock = std::chrono::steady_clock;
    const auto tS1Start = StageClock::now();

    auto get_child = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t move) -> uint64_t {
        if (SingleStream) return layout.quiet_child_sym(p, move);
        return layout.quiet_child(idx, p, move);
    };
    auto get_child_slot = [&](uint64_t idx, const RetroLayout::Position& p,
                              uint8_t grp, uint8_t slot, int to) -> uint64_t {
        if (SingleStream) return layout.quiet_child_sym_slot(p, grp, slot, to);
        return layout.quiet_child_slot(idx, p, grp, slot, to);
    };
    auto get_child_dual = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t move, uint64_t out[2]) -> int {
        if (SingleStream) return layout.quiet_child_sym_dual(p, move, out);
        return layout.quiet_child_dual(idx, p, move, out);
    };
    auto get_child_dual_slot = [&](uint64_t idx, const RetroLayout::Position& p,
                                   uint8_t grp, uint8_t slot, int to, uint64_t out[2]) -> int {
        if (SingleStream) return layout.quiet_child_sym_dual_slot(p, grp, slot, to, out);
        return layout.quiet_child_dual_slot(idx, p, grp, slot, to, out);
    };

    const bool canOdometer = (layout.activeCount >= 2 && layout.group[layout.activeGroups[0]].stride == 1);

    LargeBuf<uint8_t> unsettled[kStreams];
    for (int s = 0; s < kStreams; ++s) unsettled[s].allocate(bmBytes, true);

    // Stage 1: init_capture_and_mate (odometer incremental decode + for_each_legal_move!)
    // Compile-time specialization eliminates captureSummary branches/registers on the default path
    // without duplicating Stages 2-5.
    std::atomic<uint32_t> phaseAtom[2];
    phaseAtom[0].store(2, std::memory_order_relaxed);
    phaseAtom[1].store(2, std::memory_order_relaxed);

    auto run_stage1 = [&](auto useSummaryTag) {
        constexpr bool UseCaptureSummary = decltype(useSummaryTag)::value;
        auto eval_stage1_stream = [&](int s, uint64_t i, uint8_t cls, const RetroLayout::Position& p,
                                      uint32_t localPhase[2]) {
            bool anyLegal = false;
            bool hasQuiet = false;
            uint16_t best = (cls == 1) ? 0u : 0x7F8u;
            uint16_t shortestCapture = 0;
            layout.for_each_legal_move(
                p, s,
                [&](uint8_t cap, int from, int to) {
                    anyLegal = true;
                    const uint16_t code = capture(cap, s ^ 1, p, from, to);
                    if (code == 0 || code == 0xFFFFu) return;
                    const uint16_t c = code & 0x0FFFu;
                    if (!c) return;
                    const uint16_t d = c & 0x07FFu;
                    if (cls == 2) {
                        if (!(c & 0x0800u)) {
                            const uint16_t edge = (uint16_t)(d + (d & 1u));
                            if (edge < best) best = edge;
                            if constexpr (UseCaptureSummary) {
                                // Refinement uses the uncapped edge and ignores zero-distance words.
                                if (code < kInvalid && d && (!shortestCapture || edge < shortestCapture))
                                    shortestCapture = edge;
                            }
                        }
                    } else {
                        if (c & 0x0800u) {
                            const uint16_t edge = (uint16_t)(d + ((d & 1u) ^ 1u));
                            if (edge > best) best = edge;
                        }
                    }
                },
                [&](uint8_t, uint8_t, int, int) {
                    anyLegal = true;
                    hasQuiet = true;
                });
            if constexpr (UseCaptureSummary) {
                if (cls == 2) captureSummary->record(s, i, shortestCapture);
            }
            if (cls == 1 && !anyLegal) { dtm[s][i] = 1; return; }
            uint16_t word = 0;
            if (cls == 2) {
                if (best != 0x7F8u) word = best | 0x0800u;
                bm_set(unsettled[s].data(), i);
            } else {
                if (best == 0) bm_set(unsettled[s].data(), i);
                else if (!hasQuiet) word = best;
                else { word = best | 0x0800u; bm_set(unsettled[s].data(), i); }
            }
            dtm[s][i] = word;
            const uint32_t dist = word & 0x07FFu;
            const int wSide = SingleStream ? 0 : ((cls == 2) ? s : (s ^ 1));
            if (dist > localPhase[wSide]) localPhase[wSide] = dist;
        };

        fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
            uint32_t localPhase[2] = {2, 2};
            if (canOdometer) {
                const uint8_t g0 = layout.activeGroups[0];
                const auto& gr0 = layout.group[g0];
                const uint64_t r0Radix = gr0.radix;
                const uint8_t n0 = gr0.pieceCount;
                uint64_t curIdx = lo;
                while (curIdx < hi) {
                    uint64_t r0Start = 0;
                    const uint64_t outerIdx = gr0.radixDiv.divmod(curIdx, r0Start);
                    const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, hi - curIdx);
                    RetroLayout::Position p;
                    if (!layout.decode_outer<true>(outerIdx, p)) {
                        for (uint64_t u = 0; u < runLen; ++u)
                            for (int s = 0; s < kStreams; ++s) dtm[s][curIdx + u] = 0xFFFFu;
                        curIdx += runLen;
                        continue;
                    }
                    const Squares outerOcc = p.occupied;
                    const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                    const uint8_t outerAtk0 = p.attackCount[0], outerAtk1 = p.attackCount[1];
                    for (uint64_t u = 0; u < runLen; ++u, ++curIdx) {
                        uint8_t clsArr[2] = {};
                        unsigned needMask = 0;
                        for (int s = 0; s < kStreams; ++s) {
                            if (!is_valid(s, curIdx)) { dtm[s][curIdx] = 0xFFFFu; continue; }
                            const uint8_t cls = wdl_class(s, curIdx);
                            if (cls == 0) { dtm[s][curIdx] = 0; continue; }
                            clsArr[s] = cls;
                            needMask |= (1u << s);
                        }
                        if (!needMask) continue;
                        const uint16_t r0 = (uint16_t)(r0Start + u);
                        const uint8_t* sqs0 = gr0.sqs[r0].sq;
                        p.rank[g0] = r0;
                        for (uint8_t k = 0; k < n0; ++k) {
                            const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                            p.board.sq[sq] = code;
                            p.occupied.toggle(sq);
                            const uint8_t t = piece_type(code);
                            const int sd = side_of(code);
                            if (t == QK) p.board.kingPos[sd] = (int8_t)sq;
                            else if (t <= QC || t == QP) p.attackers[sd][p.attackCount[sd]++] = sq;
                        }
                        for (int s = 0; s < kStreams; ++s) {
                            if (needMask & (1u << s))
                                eval_stage1_stream(s, curIdx, clsArr[s], p, localPhase);
                        }
                        for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                        p.occupied = outerOcc;
                        p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                        p.attackCount[0] = outerAtk0; p.attackCount[1] = outerAtk1;
                    }
                }
            } else {
                for (uint64_t i = lo; i < hi; ++i) {
                    RetroLayout::Position p;
                    bool decoded = false;
                    for (int s = 0; s < kStreams; ++s) {
                        if (!is_valid(s, i)) { dtm[s][i] = 0xFFFFu; continue; }
                        const uint8_t cls = wdl_class(s, i);
                        if (cls == 0) { dtm[s][i] = 0; continue; }
                        if (!decoded) { layout.decode<true>(i, p); decoded = true; }
                        eval_stage1_stream(s, i, cls, p, localPhase);
                    }
                }
            }
            for (int s = 0; s < kStreams; ++s) {
                uint32_t prev = phaseAtom[s].load(std::memory_order_relaxed);
                while (localPhase[s] > prev &&
                       !phaseAtom[s].compare_exchange_weak(prev, localPhase[s], std::memory_order_relaxed)) {}
            }
        });
    };
    if (captureSummary) run_stage1(std::true_type{});
    else run_stage1(std::false_type{});
    uint32_t phase[2] = {phaseAtom[0].load(), phaseAtom[1].load()};
    const auto tS2Start = StageClock::now();

    // Stage 2: Mode 5 (candidate marking - odometer decode + active-piece chase/check scan!)
    for (int side = 0; side < kStreams; ++side) {
        const int opp = SingleStream ? 0 : (side ^ 1);
        std::atomic<uint64_t> next{0};
        parallel_workers(threads, [&](int) {
            constexpr uint64_t batch = 4096;
            const uint8_t* unSide = unsettled[side].data();
            const uint8_t* unOpp = unsettled[opp].data();
            auto& dtmSide = dtm[side];
            auto& dtmOpp = dtm[opp];
            auto eval_stage2 = [&](uint64_t i, uint8_t cls, const RetroLayout::Position& p) {
                const Board& b = p.board;
                if (!layout.in_check(p, p.occupied, side, b.kingPos[side])) {
                    if (!layout.canSideChase[side ^ 1] || !layout.sideHasChaseableVictim[side]) return;
                    uint32_t oppChase[64];
                    int nOppChase = 0;
                    layout.for_each_chase_cap_pos(p, side ^ 1, [&](int from, int to) {
                        if (has_chase_capture_on(b, from, to) && nOppChase < 64)
                            oppChase[nOppChase++] = make_move(from, to);
                    });
                    if (nOppChase == 0) return;
                    uint32_t legalQuiet[256];
                    int nQuiet = 0;
                    layout.for_each_legal_quiet(
                        p, side,
                        [&](uint8_t, uint8_t, int from, int to) {
                            if (nQuiet < 256) legalQuiet[nQuiet++] = make_move(from, to);
                        });
                    if (nQuiet == 0) return;
                    uint32_t moves[256];
                    const int nm = gen_chase_escape_candidates_fast(b, oppChase, nOppChase, legalQuiet, nQuiet, moves, 256);
                    const uint8_t oppCls = (cls == 2) ? 1u : 2u;
                    bool markedSelf = false;
                    for (int k = 0; k < nm; ++k) {
                        uint64_t ch[2];
                        const int nc = get_child_dual(i, p, moves[k], ch);
                        for (int q = 0; q < nc; ++q) {
                            if (bm_get(unOpp, ch[q]) && wdl_class(opp, ch[q]) == oppCls) {
                                dtmOpp.mark(ch[q], kDtmChasing);
                                markedSelf = true;
                            }
                        }
                    }
                    if (markedSelf) dtmSide.mark(i, kDtmEscaping);
                } else if (cls == 2) {
                    bool markedSelf = false;
                    layout.for_each_legal_quiet(
                        p, side,
                        [&](uint8_t grp, uint8_t slot, int, int to) {
                            uint64_t ch[2];
                            const int nc = get_child_dual_slot(i, p, grp, slot, to, ch);
                            for (int q = 0; q < nc; ++q) {
                                if (bm_get(unOpp, ch[q]) && wdl_class(opp, ch[q]) == 1u) {
                                    dtmOpp.mark(ch[q], kDtmChecking);
                                    markedSelf = true;
                                }
                            }
                        });
                    if (markedSelf) dtmSide.mark(i, kDtmEvadingCheck);
                }
            };
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                const uint64_t stop = std::min(count, start + batch);
                if (canOdometer) {
                    const uint8_t g0 = layout.activeGroups[0];
                    const auto& gr0 = layout.group[g0];
                    const uint64_t r0Radix = gr0.radix;
                    const uint8_t n0 = gr0.pieceCount;
                    uint64_t curIdx = start;
                    while (curIdx < stop) {
                        uint64_t r0Start = 0;
                        const uint64_t outerIdx = gr0.radixDiv.divmod(curIdx, r0Start);
                        const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, stop - curIdx);
                        // Fast pre-scan: skip outer decode completely if no candidate in this run!
                        bool anyCand = false;
                        for (uint64_t u = 0; u < runLen; ++u) {
                            if (bm_get(unSide, curIdx + u)) {
                                const uint8_t c = wdl_class(side, curIdx + u);
                                if ((thinkDoubleChase ? (c == 1 || c == 2) : (c == 2))) { anyCand = true; break; }
                            }
                        }
                        if (!anyCand) { curIdx += runLen; continue; }
                        RetroLayout::Position p;
                        if (!layout.decode_outer<true>(outerIdx, p)) { curIdx += runLen; continue; }
                        const Squares outerOcc = p.occupied;
                        const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                        const uint8_t outerAtk0 = p.attackCount[0], outerAtk1 = p.attackCount[1];
                        for (uint64_t u = 0; u < runLen; ++u, ++curIdx) {
                            if (!bm_get(unSide, curIdx)) continue;
                            const uint8_t cls = wdl_class(side, curIdx);
                            if (!thinkDoubleChase && cls != 2) continue;
                            if (cls != 1 && cls != 2) continue;
                            const uint16_t r0 = (uint16_t)(r0Start + u);
                            const uint8_t* sqs0 = gr0.sqs[r0].sq;
                            p.rank[g0] = r0;
                            for (uint8_t k = 0; k < n0; ++k) {
                                const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                p.board.sq[sq] = code;
                                p.occupied.toggle(sq);
                                const uint8_t t = piece_type(code);
                                const int sd = side_of(code);
                                if (t == QK) p.board.kingPos[sd] = (int8_t)sq;
                                else if (t <= QC || t == QP) p.attackers[sd][p.attackCount[sd]++] = sq;
                            }
                            eval_stage2(curIdx, cls, p);
                            for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                            p.occupied = outerOcc;
                            p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                            p.attackCount[0] = outerAtk0; p.attackCount[1] = outerAtk1;
                        }
                    }
                } else {
                    for (uint64_t i = start; i < stop; ++i) {
                        if (!bm_get(unSide, i)) continue;
                        const uint8_t cls = wdl_class(side, i);
                        if (!thinkDoubleChase && cls != 2) continue;
                        if (cls != 1 && cls != 2) continue;
                        RetroLayout::Position p;
                        layout.decode<true>(i, p);
                        eval_stage2(i, cls, p);
                    }
                }
            }
        });
    }
    const auto tS3Start = StageClock::now();

    // Allocate Stage 3/4/5 bitmaps once and reuse across stages (saves extra 2*bmBytes spikes!).
    LargeBuf<uint8_t> bmLoss, bmWin;
    bmLoss.allocate(bmBytes, true);
    bmWin.allocate(bmBytes, true);

    // Hybrid dense/sparse Stage 3: avoid huge marked5000/markedA000 vectors on giant tables!
    // Dense passes use bmLoss/bmWin (2 bits/slot) for exact synchronous Jacobi bit-clearing;
    // once surviving count <= sparseCap, switch to compact sparse lists for fast tail rounds.
    const uint64_t stage3SparseCap = std::min<uint64_t>(
        std::max<uint64_t>(4096, count / 128ull),
        sizeof(Index) == 8 ? (8ull << 20) : (16ull << 20));
    std::vector<Index> sparseMarked[kStreams][2]; // [s][0=A000, 1=5000]
    bool isSparseMarked[kStreams][2] = {};

    auto eval_prune_one = [&](int s, int opp, int oppColor, bool odd, Index i, uint16_t w) -> uint16_t {
        uint16_t nw = w;
        if (odd) {
            if ((nw & 0x5000u) == 0) return nw;
            if (wdl_class(s, i) == 2u && (nw & kDtmChasing) && !(nw & kDtmEscaping))
                nw &= ~kDtmChasing;
            if (nw & 0x5000u) {
                RetroLayout::Position p;
                layout.decode_board_only(i, p);
                const Board& b = p.board;
                const bool checkFlag = (nw & kDtmChecking) != 0;
                const bool chaseFlag = (nw & kDtmChasing) != 0;
                bool keepCheck = !checkFlag, keepChase = !chaseFlag;
                uint32_t chaseMoves[256];
                int chaseCount = 0;
                layout.for_each_pseudo_quiet_pos(p, s, [&](uint8_t grp, uint8_t slot, int from, int to) -> bool {
                    const uint64_t c = get_child_slot(i, p, grp, slot, to);
                    if (c >= count) return true;
                    const uint16_t cw = dtm[opp][c];
                    if (cw == 0xFFFFu) return true;
                    if (checkFlag && (cw & kDtmEvadingCheck)) {
                        keepCheck = true;
                        if (!chaseFlag) return false;
                    }
                    if (chaseFlag && (cw & kDtmEscaping)) {
                        keepChase = true;
                        if (chaseCount < 256) chaseMoves[chaseCount++] = make_move(from, to);
                    }
                    return true;
                });
                if (!keepCheck) nw &= ~kDtmChecking;
                if (!keepChase) nw &= ~kDtmChasing;
                else if (chaseCount > 0) {
                    layout.fill_board_meta(p);
                    layout.fill_attackers(p, s ^ 1);
                    const bool inCheck = layout.in_check(p, p.occupied, s, b.kingPos[s]);
                    uint32_t realChase[256];
                    int realCount = 0;
                    for (int j = 0; j < chaseCount; ++j) {
                        if (new_chase_targets(b, chaseMoves[j])) {
                            if (!inCheck) { realCount = 1; break; }
                            realChase[realCount++] = chaseMoves[j];
                        }
                    }
                    if (realCount == 0) nw &= ~kDtmChasing;
                    else if (inCheck) {
                        bool supported = false;
                        const auto& dtmDest = dtm[SingleStream ? 0 : s];
                        for (int j = 0; j < realCount && !supported; ++j) {
                            RetroLayout::Position p1;
                            uint64_t idx1 = 0;
                            bool mir1 = false;
                            if (!layout.make_quiet_pos(i, p, realChase[j], p1, idx1, mir1)) continue;
                            layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g2, uint8_t sl2, int from2, int to2) -> bool {
                                const uint64_t c2 = layout.quiet_child_slot(idx1, p1, g2, sl2, to2);
                                if (c2 >= count) return true;
                                const uint16_t cw2 = dtmDest[c2];
                                if (cw2 != 0xFFFFu && (cw2 & kDtmChasing)) {
                                    const uint32_t repMove = make_move(from2, to2);
                                    if (!gives_check(p1.board, repMove) &&
                                        escaped_chase_targets(p1.board, repMove)) {
                                        supported = true;
                                        return false;
                                    }
                                }
                                return true;
                            });
                        }
                        if (!supported) nw &= ~kDtmChasing;
                    }
                }
            }
        } else {
            if ((nw & 0xA000u) == 0) return nw;
            if (wdl_class(s, i) == 1u && (nw & kDtmEscaping) && !(nw & kDtmChasing))
                nw &= ~kDtmEscaping;
            if (nw & 0xA000u) {
                RetroLayout::Position p;
                layout.decode_board_only(i, p);
                const Board& b = p.board;
                if (nw & kDtmEvadingCheck) {
                    bool supported = false;
                    layout.for_each_pseudo_quiet_pos(p, s, [&](uint8_t grp, uint8_t slot, int, int to) -> bool {
                        const uint64_t c = get_child_slot(i, p, grp, slot, to);
                        if (c >= count) return true;
                        const uint16_t cw = dtm[opp][c];
                        if (cw != 0xFFFFu && (cw & kDtmChecking)) { supported = true; return false; }
                        return true;
                    });
                    if (!supported) nw &= ~kDtmEvadingCheck;
                } else {
                    layout.fill_board_meta(p);
                    bool supported = false;
                    const auto& dtmDest = dtm[SingleStream ? 0 : s];
                    layout.for_each_pseudo_quiet_pos(p, s, [&](uint8_t grp, uint8_t slot, int from, int to) -> bool {
                        const uint64_t c = get_child_slot(i, p, grp, slot, to);
                        if (c >= count) return true;
                        const uint16_t cw = dtm[opp][c];
                        if (cw == 0xFFFFu || !(cw & kDtmChasing)) return true;
                        const uint32_t mv = make_move(from, to);
                        const ChaseTargets esc = escaped_chase_targets(b, mv);
                        if (!esc) return true;
                        RetroLayout::Position p1;
                        uint64_t idx1 = 0;
                        bool mir1 = false;
                        if (!layout.make_quiet_pos(i, p, mv, p1, idx1, mir1)) return true;
                        const ChaseTargets escOrient = mir1 ? esc.mirrored() : esc;
                        layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g2, uint8_t sl2, int from2, int to2) -> bool {
                            const uint64_t c2 = layout.quiet_child_slot(idx1, p1, g2, sl2, to2);
                            if (c2 >= count) return true;
                            const uint16_t cw2 = dtmDest[c2];
                            if (cw2 != 0xFFFFu && (cw2 & kDtmEscaping) &&
                                escOrient.overlaps(new_chase_targets(p1.board, make_move(from2, to2)))) {
                                supported = true;
                                return false;
                            }
                            return true;
                        });
                        return !supported;
                    });
                    if (!supported) nw &= ~kDtmEscaping;
                }
            }
        }
        return nw;
    };

    // Stage 3: Mode 6 (candidate pruning)
    // Uses full dense/word-bitmap pass for initial steps, then switches to exact
    // 1-ply + 2-ply dirty worklist propagation (via predecessors) once the changed
    // frontier drops below `stage3DirtyCap` (100% synchronous Jacobi equivalent).
    const uint64_t stage3DirtyCap = std::min<uint64_t>(
        std::max<uint64_t>(8192, count / 64ull),
        sizeof(Index) == 8 ? (2ull << 20) : (4ull << 20));
    const size_t s3ExtractBlocks = std::max<size_t>(1, std::min<size_t>(bmWords, size_t(threads) * 8));
    std::vector<std::vector<Index>> s3BlkOut(s3ExtractBlocks);
    auto extract_and_clear_bm = [&](uint8_t* bm, std::vector<Index>& out) {
        out.clear();
        std::atomic<size_t> nextBlk{0};
        parallel_workers(threads, [&](int) {
            for (size_t blk; (blk = nextBlk.fetch_add(1, std::memory_order_relaxed)) < s3ExtractBlocks;) {
                const size_t wLo = (blk * bmWords) / s3ExtractBlocks;
                const size_t wHi = ((blk + 1) * bmWords) / s3ExtractBlocks;
                auto& dst = s3BlkOut[blk];
                dst.clear();
                for (size_t w = wLo; w < wHi; ++w) {
                    uint64_t bits = 0;
                    std::memcpy(&bits, bm + w * 8, 8);
                    if (!bits) continue;
                    std::memset(bm + w * 8, 0, 8);
                    const uint64_t base = uint64_t(w) << 6;
                    while (bits) {
                        const unsigned b = (unsigned)__builtin_ctzll(bits);
                        bits &= bits - 1u;
                        const uint64_t idx = base + b;
                        if (idx < count) dst.push_back((Index)idx);
                    }
                }
            }
        });
        size_t total = 0;
        for (size_t b = 0; b < s3ExtractBlocks; ++b) total += s3BlkOut[b].size();
        out.reserve(total);
        for (size_t b = 0; b < s3ExtractBlocks; ++b) {
            if (!s3BlkOut[b].empty())
                out.insert(out.end(), s3BlkOut[b].begin(), s3BlkOut[b].end());
        }
    };

    for (int side = 0; side < kStreams; ++side) {
        bool havePrev1 = false, havePrev2 = false, haveCurPrev = false;
        std::vector<Index> prev1Changed;
        std::vector<Index> prev2Lost2Ply, prev2SelfRecheck;
        std::vector<Index> curPrevLost2Ply, curPrevSelfRecheck;
        std::vector<Index> dirtyList, midList;

        for (int step = 1; ; ++step) {
            const bool odd = (step & 1) != 0;
            const int s = SingleStream ? 0 : (odd ? (side ^ 1) : side);
            const int opp = SingleStream ? 0 : (s ^ 1);
            const int oppColor = s ^ 1;
            const int slot = odd ? 1 : 0;
            const uint16_t keepMask = odd ? 0x5000u : 0xA000u;
            const uint16_t bit0 = odd ? kDtmChecking : kDtmEvadingCheck;
            const uint16_t bit1 = odd ? kDtmChasing  : kDtmEscaping;
            const uint16_t oppBit1 = odd ? kDtmEscaping : kDtmChasing;

            bool haveCur = false;
            std::vector<Index> curChanged, curLost2Ply, curSelfRecheck;

            const bool canDirty = !SingleStream && step >= 3 && havePrev1 && havePrev2 &&
                (prev1Changed.size() + prev2Lost2Ply.size() + prev2SelfRecheck.size() <= stage3DirtyCap);

            if (canDirty) {
                // Build exact dirty worklist for stream `s` from:
                // 1. 1-ply predecessors of `prev1Changed` (changed at step - 1 on `opp`)
                // 2. 2-ply predecessors of `prev2Lost2Ply` (lost chase/escape at step - 2 on `s`)
                // 3. `prev2SelfRecheck` (even-step positions that lost EvadingCheck while keeping Escaping)
                dirtyList.clear();
                const size_t n1 = prev1Changed.size();
                const size_t n2 = prev2Lost2Ply.size();
                const auto& arrS = dtm[s];
                const auto& arrOpp = dtm[opp];
                if (n1 + n2 < 256 || threads <= 1) {
                    for (const Index idx : prev2SelfRecheck) {
                        const uint16_t w = arrS[idx];
                        if (w != 0xFFFFu && (w & keepMask)) dirtyList.push_back(idx);
                    }
                    for (const Index c : prev1Changed) {
                        layout.predecessors(c, s, [&](Index pred) {
                            const uint16_t w = arrS[pred];
                            if (w != 0xFFFFu && (w & keepMask)) dirtyList.push_back(pred);
                        });
                    }
                    if (n2) {
                        midList.clear();
                        for (const Index c2 : prev2Lost2Ply) {
                            layout.predecessors(c2, opp, [&](Index p1) {
                                const uint16_t w = arrOpp[p1];
                                if (w != 0xFFFFu && (w & oppBit1)) midList.push_back(p1);
                            });
                        }
                        std::sort(midList.begin(), midList.end());
                        midList.erase(std::unique(midList.begin(), midList.end()), midList.end());
                        for (const Index p1 : midList) {
                            layout.predecessors(p1, s, [&](Index pred) {
                                const uint16_t w = arrS[pred];
                                if (w != 0xFFFFu && (w & bit1)) dirtyList.push_back(pred);
                            });
                        }
                    }
                    std::sort(dirtyList.begin(), dirtyList.end());
                    dirtyList.erase(std::unique(dirtyList.begin(), dirtyList.end()), dirtyList.end());
                } else {
                    std::memset(bmLoss.data(), 0, bmBytes);
                    auto* dirtyAtom = reinterpret_cast<std::atomic<uint8_t>*>(bmLoss.data());
                    for (const Index idx : prev2SelfRecheck) {
                        const uint16_t w = arrS[idx];
                        if (w != 0xFFFFu && (w & keepMask)) bm_set(bmLoss.data(), idx);
                    }
                    if (n1) {
                        std::atomic<size_t> next{0};
                        parallel_workers(threads, [&](int) {
                            constexpr size_t batch = 256;
                            auto emit = [&](Index pred) {
                                if (dirtyAtom[size_t(pred >> 3)].load(std::memory_order_relaxed) & uint8_t(1u << (pred & 7)))
                                    return;
                                const uint16_t w = arrS[pred];
                                if (w != 0xFFFFu && (w & keepMask))
                                    dirtyAtom[size_t(pred >> 3)].fetch_or(uint8_t(1u << (pred & 7)), std::memory_order_relaxed);
                            };
                            for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n1;) {
                                const size_t stop = std::min(n1, start + batch);
                                for (size_t k = start; k < stop; ++k)
                                    layout.predecessors(prev1Changed[k], s, emit);
                            }
                        });
                    }
                    if (n2) {
                        std::memset(bmWin.data(), 0, bmBytes);
                        auto* midAtom = reinterpret_cast<std::atomic<uint8_t>*>(bmWin.data());
                        {
                            std::atomic<size_t> next{0};
                            parallel_workers(threads, [&](int) {
                                constexpr size_t batch = 256;
                                auto emit = [&](Index p1) {
                                    if (midAtom[size_t(p1 >> 3)].load(std::memory_order_relaxed) & uint8_t(1u << (p1 & 7)))
                                        return;
                                    const uint16_t w = arrOpp[p1];
                                    if (w != 0xFFFFu && (w & oppBit1))
                                        midAtom[size_t(p1 >> 3)].fetch_or(uint8_t(1u << (p1 & 7)), std::memory_order_relaxed);
                                };
                                for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n2;) {
                                    const size_t stop = std::min(n2, start + batch);
                                    for (size_t k = start; k < stop; ++k)
                                        layout.predecessors(prev2Lost2Ply[k], opp, emit);
                                }
                            });
                        }
                        extract_and_clear_bm(bmWin.data(), midList);
                        const size_t nm = midList.size();
                        if (nm) {
                            std::atomic<size_t> next{0};
                            parallel_workers(threads, [&](int) {
                                constexpr size_t batch = 256;
                                auto emit = [&](Index pred) {
                                    if (dirtyAtom[size_t(pred >> 3)].load(std::memory_order_relaxed) & uint8_t(1u << (pred & 7)))
                                        return;
                                    const uint16_t w = arrS[pred];
                                    if (w != 0xFFFFu && (w & bit1))
                                        dirtyAtom[size_t(pred >> 3)].fetch_or(uint8_t(1u << (pred & 7)), std::memory_order_relaxed);
                                };
                                for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < nm;) {
                                    const size_t stop = std::min(nm, start + batch);
                                    for (size_t k = start; k < stop; ++k)
                                        layout.predecessors(midList[k], s, emit);
                                }
                            });
                        }
                    }
                    extract_and_clear_bm(bmLoss.data(), dirtyList);
                }

                if (dirtyList.empty()) break;

                // Evaluate dirty candidates synchronously (Jacobi) in parallel.
                struct Update { Index idx; uint16_t oldW; uint16_t word; };
                std::vector<std::vector<Update>> updates(threads);
                const size_t nd = dirtyList.size();
                if (nd >= 512 && threads > 1) {
                    std::atomic<size_t> next{0};
                    parallel_workers(threads, [&](int tid) {
                        auto& up = updates[tid];
                        constexpr size_t batch = 256;
                        for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < nd;) {
                            const size_t stop = std::min(nd, start + batch);
                            for (size_t k = start; k < stop; ++k) {
                                const Index i = dirtyList[k];
                                const uint16_t w = arrS[i];
                                if (w == 0xFFFFu || (w & keepMask) == 0) continue;
                                const uint16_t nw = eval_prune_one(s, opp, oppColor, odd, i, w);
                                if (nw != w) up.push_back({i, w, nw});
                            }
                        }
                    });
                } else {
                    auto& up = updates[0];
                    for (const Index i : dirtyList) {
                        const uint16_t w = arrS[i];
                        if (w == 0xFFFFu || (w & keepMask) == 0) continue;
                        const uint16_t nw = eval_prune_one(s, opp, oppColor, odd, i, w);
                        if (nw != w) up.push_back({i, w, nw});
                    }
                }
                for (int t = 0; t < threads; ++t) {
                    for (const auto& u : updates[t]) {
                        dtm[s][u.idx] = u.word;
                        curChanged.push_back(u.idx);
                        const uint16_t diff = uint16_t(u.oldW ^ u.word);
                        if (diff & bit1) curLost2Ply.push_back(u.idx);
                        if (!odd && (diff & kDtmEvadingCheck) && (u.word & kDtmEscaping))
                            curSelfRecheck.push_back(u.idx);
                    }
                }
                if (curChanged.empty()) break;
                haveCur = true;
            } else if (!isSparseMarked[s][slot]) {
                // Dense synchronous Jacobi pass using bmLoss/bmWin (64-bit word commit + PositionRank word scan).
                std::memset(bmLoss.data(), 0, bmBytes);
                std::memset(bmWin.data(), 0, bmBytes);
                std::atomic<uint64_t> changedCount{0};
                std::atomic<uint64_t> survivingCount{0};
                const auto& arr = dtm[s];
                uint8_t* clr0 = bmLoss.data();
                uint8_t* clr1 = bmWin.data();

                fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                    uint64_t locChg = 0;
                    uint64_t locSurv = 0;
                    arr.for_each_in_range(lo, hi, [&](uint64_t i, uint16_t w) {
                        if (w == 0xFFFFu || (w & keepMask) == 0) return;
                        const uint16_t nw = eval_prune_one(s, opp, oppColor, odd, (Index)i, w);
                        if (nw != w) {
                            const uint16_t diff = (uint16_t)(w ^ nw);
                            if (diff & bit0) bm_set(clr0, i);
                            if (diff & bit1) bm_set(clr1, i);
                            ++locChg;
                        }
                        if (nw & keepMask) ++locSurv;
                    });
                    if (locChg) changedCount.fetch_add(locChg, std::memory_order_relaxed);
                    if (locSurv) survivingCount.fetch_add(locSurv, std::memory_order_relaxed);
                });

                const uint64_t totalChg = changedCount.load(std::memory_order_relaxed);
                const uint64_t surv = survivingCount.load(std::memory_order_relaxed);
                if (totalChg) {
                    auto& dst = dtm[s];
                    const bool extractDirty = !SingleStream && (totalChg <= stage3DirtyCap);
                    std::vector<std::vector<Index>> locChg(threads), loc2Ply(threads), locSelf(threads);
                    std::atomic<size_t> nextW{0};
                    parallel_workers(threads, [&](int tid) {
                        auto& lc = locChg[tid];
                        auto& l2 = loc2Ply[tid];
                        auto& ls = locSelf[tid];
                        constexpr size_t wBatch = 512;
                        for (size_t wLo; (wLo = nextW.fetch_add(wBatch, std::memory_order_relaxed)) < bmWords;) {
                            const size_t wHi = std::min(bmWords, wLo + wBatch);
                            for (size_t w = wLo; w < wHi; ++w) {
                                uint64_t m0 = 0, m1 = 0;
                                std::memcpy(&m0, clr0 + w * 8, 8);
                                std::memcpy(&m1, clr1 + w * 8, 8);
                                uint64_t u = m0 | m1;
                                if (!u) continue;
                                const uint64_t base = uint64_t(w) << 6;
                                while (u) {
                                    const unsigned b = (unsigned)__builtin_ctzll(u);
                                    u &= u - 1u;
                                    const uint64_t idx = base + b;
                                    if (idx >= count) break;
                                    const uint64_t bit = uint64_t(1) << b;
                                    uint16_t clr = 0;
                                    if (m0 & bit) clr |= bit0;
                                    if (m1 & bit) clr |= bit1;
                                    if (auto* word = dst.locate(idx)) {
                                        const uint16_t nw = uint16_t(*word & ~clr);
                                        *word = nw;
                                        if (extractDirty && !odd && (clr & kDtmEvadingCheck) && (nw & kDtmEscaping))
                                            ls.push_back((Index)idx);
                                    }
                                    if (extractDirty) {
                                        lc.push_back((Index)idx);
                                        if (m1 & bit) l2.push_back((Index)idx);
                                    }
                                }
                            }
                        }
                    });
                    if (extractDirty) {
                        curChanged.reserve((size_t)totalChg);
                        for (int t = 0; t < threads; ++t) {
                            if (!locChg[t].empty()) curChanged.insert(curChanged.end(), locChg[t].begin(), locChg[t].end());
                            if (!loc2Ply[t].empty()) curLost2Ply.insert(curLost2Ply.end(), loc2Ply[t].begin(), loc2Ply[t].end());
                            if (!locSelf[t].empty()) curSelfRecheck.insert(curSelfRecheck.end(), locSelf[t].begin(), locSelf[t].end());
                        }
                        haveCur = true;
                    }
                }
                if (SingleStream && surv <= stage3SparseCap) {
                    auto& dstList = sparseMarked[s][slot];
                    dstList.clear();
                    dstList.reserve((size_t)surv);
                    std::vector<std::vector<Index>> locs(threads);
                    std::atomic<uint64_t> next{0};
                    parallel_workers(threads, [&](int tid) {
                        auto& out = locs[tid];
                        constexpr uint64_t batch = 8192;
                        for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                            const uint64_t stop = std::min(count, start + batch);
                            arr.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                                if (w != 0xFFFFu && (w & keepMask)) out.push_back((Index)i);
                            });
                        }
                    });
                    for (int t = 0; t < threads; ++t)
                        dstList.insert(dstList.end(), locs[t].begin(), locs[t].end());
                    isSparseMarked[s][slot] = true;
                }
                if (!totalChg) break;
            } else {
                auto& list = sparseMarked[s][slot];
                if (list.empty()) break;

                struct Update { Index idx; uint16_t word; };
                std::vector<std::vector<Update>> updates(threads);
                std::atomic<size_t> next{0};
                const size_t n = list.size();
                parallel_workers(threads, [&](int tid) {
                    auto& up = updates[tid];
                    constexpr size_t batch = 256;
                    for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                        const size_t stop = std::min(n, start + batch);
                        for (size_t k = start; k < stop; ++k) {
                            const Index i = list[k];
                            const uint16_t w = dtm[s][i];
                            if (w == 0xFFFFu) continue;
                            const uint16_t nw = eval_prune_one(s, opp, oppColor, odd, i, w);
                            if (nw != w) up.push_back({i, nw});
                        }
                    }
                });
                bool anyChanged = false;
                for (int t = 0; t < threads; ++t) {
                    for (const auto& u : updates[t]) { dtm[s][u.idx] = u.word; anyChanged = true; }
                }
                if (!anyChanged) break;
                list.erase(std::remove_if(list.begin(), list.end(), [&](Index i) {
                    return (dtm[s][i] & keepMask) == 0;
                }), list.end());
            }

            // Shift change history for step + 1 (prev1 -> opp's changes at step; prev2 -> s's changes at step - 1).
            havePrev2 = haveCurPrev;
            prev2Lost2Ply.swap(curPrevLost2Ply);
            prev2SelfRecheck.swap(curPrevSelfRecheck);
            haveCurPrev = haveCur;
            curPrevLost2Ply.swap(curLost2Ply);
            curPrevSelfRecheck.swap(curSelfRecheck);
            havePrev1 = haveCur;
            prev1Changed.swap(curChanged);
        }
    }
    for (auto& v : s3BlkOut) std::vector<Index>().swap(v);

    // Free A000 sparse lists immediately (no longer needed in Stage 4).
    for (int s = 0; s < kStreams; ++s) std::vector<Index>().swap(sparseMarked[s][0]);
    const auto tS4Start = StageClock::now();

    // Stage 4: Modes 7, 8, 9 (closed-cycle loss seeding, parallelized)
    for (int loser = 0; loser < kStreams; ++loser) {
        const int winner = SingleStream ? 0 : (loser ^ 1);
        std::memset(bmLoss.data(), 0, bmBytes);
        std::memset(bmWin.data(), 0, bmBytes);
        std::vector<Index> listLoss, listWin;

        // Mode 7 (uses sparse list if built in Stage 3, otherwise dense linear scan!)
        {
            std::vector<std::vector<Index>> locLoss(threads), locWin(threads);
            auto check_mode7 = [&](Index i, std::vector<Index>& ll, std::vector<Index>& lw) {
                if (!bm_get(unsettled[loser].data(), i)) return;
                const uint16_t ww = dtm[loser][i];
                if ((ww & 0x5000u) == 0 || (ww & 0x5000u) == 0x5000u) return;
                if (wdl_class(loser, i) != 1u) return;
                RetroLayout::Position p;
                layout.decode<false>(i, p);
                const Board& b = p.board;
                uint32_t moves[256];
                const int nm = layout.gen_pseudo_pos(p, loser, moves, 256);
                Index children[256];
                int nCh = 0;
                bool ok = true;
                for (int j = 0; j < nm; ++j) {
                    if (b.sq[move_to(moves[j])]) continue;
                    const uint64_t c = get_child(i, p, moves[j]);
                    if (c >= count) continue;
                    const uint16_t cw = dtm[winner][c];
                    if (cw == 0xFFFFu) continue;
                    const bool match = ((ww & kDtmChecking) && (cw & kDtmEvadingCheck)) ||
                                       ((ww & kDtmChasing) && (cw & kDtmEscaping));
                    if (!match || wdl_class(winner, c) != 2u) { ok = false; break; }
                    children[nCh++] = (Index)c;
                }
                if (!ok) return;
                ll.push_back(i);
                for (int j = 0; j < nCh; ++j) lw.push_back(children[j]);
            };

            int usedWorkers = threads;
            if (isSparseMarked[loser][1]) {
                const auto& src = sparseMarked[loser][1];
                std::atomic<size_t> next{0};
                const size_t n = src.size();
                usedWorkers = (n >= 1024) ? threads : 1;
                parallel_workers(usedWorkers, [&](int tid) {
                    auto& ll = locLoss[tid];
                    auto& lw = locWin[tid];
                    constexpr size_t batch = 256;
                    for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                        const size_t stop = std::min(n, start + batch);
                        for (size_t k = start; k < stop; ++k) check_mode7(src[k], ll, lw);
                    }
                });
            } else {
                std::atomic<uint64_t> next{0};
                parallel_workers(usedWorkers, [&](int tid) {
                    auto& ll = locLoss[tid];
                    auto& lw = locWin[tid];
                    constexpr uint64_t batch = 4096;
                    const auto& arr = dtm[loser];
                    const uint8_t* unL = unsettled[loser].data();
                    for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                        const uint64_t stop = std::min(count, start + batch);
                        arr.for_each_in_range(start, stop, [&](uint64_t i, uint16_t ww) {
                            if (!bm_get(unL, i)) return;
                            if ((ww & 0x5000u) == 0 || (ww & 0x5000u) == 0x5000u) return;
                            check_mode7((Index)i, ll, lw);
                        });
                    }
                });
            }
            for (int t = 0; t < usedWorkers; ++t) {
                for (Index i : locLoss[t]) { bm_set(bmLoss.data(), i); listLoss.push_back(i); }
                for (Index c : locWin[t]) {
                    if (!bm_get(bmWin.data(), c)) { bm_set(bmWin.data(), c); listWin.push_back(c); }
                }
            }
            std::vector<Index>().swap(sparseMarked[loser][1]);
        }

        // Mode 8: prune until closed cycle remains (parallel when lists are large)
        for (int step = 2; ; ++step) {
            bool changed = false;
            if ((step & 1) == 0) {
                const size_t n = listWin.size();
                if (n < 1024) {
                    std::vector<Index> nextWin;
                    nextWin.reserve(n);
                    for (Index i : listWin) {
                        RetroLayout::Position p;
                        layout.decode<false>(i, p);
                        const Board& b = p.board;
                        uint32_t moves[256];
                        const int nm = layout.gen_pseudo_pos(p, winner, moves, 256);
                        bool keep = false;
                        for (int j = 0; j < nm; ++j) {
                            if (b.sq[move_to(moves[j])]) continue;
                            const uint64_t c = get_child(i, p, moves[j]);
                            if (c < count && dtm[loser][c] != 0xFFFFu && bm_get(bmLoss.data(), c)) { keep = true; break; }
                        }
                        if (keep) nextWin.push_back(i);
                        else { bm_clear(bmWin.data(), i); changed = true; }
                    }
                    listWin.swap(nextWin);
                } else {
                    std::vector<uint8_t> keepFlags(n, 0);
                    fast_parallel_for(0, n, 256, threads, [&](uint64_t lo, uint64_t hi) {
                        for (uint64_t k = lo; k < hi; ++k) {
                            const Index i = listWin[(size_t)k];
                            RetroLayout::Position p;
                            layout.decode<false>(i, p);
                            const Board& b = p.board;
                            uint32_t moves[256];
                            const int nm = layout.gen_pseudo_pos(p, winner, moves, 256);
                            for (int j = 0; j < nm; ++j) {
                                if (b.sq[move_to(moves[j])]) continue;
                                const uint64_t c = get_child(i, p, moves[j]);
                                if (c < count && dtm[loser][c] != 0xFFFFu && bm_get(bmLoss.data(), c)) {
                                    keepFlags[(size_t)k] = 1; break;
                                }
                            }
                        }
                    });
                    std::vector<Index> nextWin;
                    nextWin.reserve(n);
                    for (size_t k = 0; k < n; ++k) {
                        if (keepFlags[k]) nextWin.push_back(listWin[k]);
                        else { bm_clear(bmWin.data(), listWin[k]); changed = true; }
                    }
                    listWin.swap(nextWin);
                }
            } else {
                const size_t n = listLoss.size();
                if (n < 1024) {
                    std::vector<Index> nextLoss;
                    nextLoss.reserve(n);
                    for (Index i : listLoss) {
                        RetroLayout::Position p;
                        layout.decode<false>(i, p);
                        const Board& b = p.board;
                        uint32_t moves[256];
                        const int nm = layout.gen_pseudo_pos(p, loser, moves, 256);
                        bool keep = true;
                        for (int j = 0; j < nm; ++j) {
                            if (b.sq[move_to(moves[j])]) continue;
                            const uint64_t c = get_child(i, p, moves[j]);
                            if (c < count && dtm[winner][c] != 0xFFFFu && !bm_get(bmWin.data(), c)) { keep = false; break; }
                        }
                        if (keep) nextLoss.push_back(i);
                        else { bm_clear(bmLoss.data(), i); changed = true; }
                    }
                    listLoss.swap(nextLoss);
                } else {
                    std::vector<uint8_t> keepFlags(n, 1);
                    fast_parallel_for(0, n, 256, threads, [&](uint64_t lo, uint64_t hi) {
                        for (uint64_t k = lo; k < hi; ++k) {
                            const Index i = listLoss[(size_t)k];
                            RetroLayout::Position p;
                            layout.decode<false>(i, p);
                            const Board& b = p.board;
                            uint32_t moves[256];
                            const int nm = layout.gen_pseudo_pos(p, loser, moves, 256);
                            for (int j = 0; j < nm; ++j) {
                                if (b.sq[move_to(moves[j])]) continue;
                                const uint64_t c = get_child(i, p, moves[j]);
                                if (c < count && dtm[winner][c] != 0xFFFFu && !bm_get(bmWin.data(), c)) {
                                    keepFlags[(size_t)k] = 0; break;
                                }
                            }
                        }
                    });
                    std::vector<Index> nextLoss;
                    nextLoss.reserve(n);
                    for (size_t k = 0; k < n; ++k) {
                        if (keepFlags[k]) nextLoss.push_back(listLoss[k]);
                        else { bm_clear(bmLoss.data(), listLoss[k]); changed = true; }
                    }
                    listLoss.swap(nextLoss);
                }
            }
            if (!changed) break;
        }

        for (Index i : listLoss) {
            uint16_t w = dtm[loser][i];
            if ((w & 0x0800u) == 0) w = (w & 0xF001u) | 1u;
            else w &= 0xF7FFu;
            dtm[loser][i] = w;
            bm_clear(unsettled[loser].data(), i);
        }
    }
    bmWin.reset();
    const auto tS5Start = StageClock::now();

    // Stage 5: Provisional distance propagation (degree-counted O(1) loser settlement +
    // hybrid dense/sparse buckets + reuse bmLoss as settledWin!).
    // Allocate seenBm (and optional remDeg when remaining budget fits N bytes) AFTER bmWin is freed.
    LargeBuf<std::atomic<uint8_t>> seenBm;
    seenBm.allocate(bmBytes, true);
    LargeBuf<std::atomic<uint8_t>> remDeg;
    const bool preferRanked = env_flag_enabled("XQ_RANKED_DTM");
    const bool denseRemDeg = !preferRanked && remDegBudgetBytes >= count && remDeg.allocate(size_t(count), true);
    int degreeMode = denseRemDeg ? 1 : 0;
    LargeBuf<uint8_t>& settledWin = bmLoss;
    const uint64_t stage5BucketCap = std::min<uint64_t>(
        std::max<uint64_t>(4096, count / 64ull),
        sizeof(Index) == 8 ? (16ull << 20) : (32ull << 20));
    const uint64_t stage5CandPerThreadCap = std::max<uint64_t>(
        2048, stage5BucketCap / (uint64_t)std::max(1, threads));

    for (int winner = 0; winner < kStreams; ++winner) {
        const int loser = SingleStream ? 0 : (winner ^ 1);
        std::memset(settledWin.data(), 0, bmBytes);
        PositionRank degreeRank;
        bool rankedRemDeg = false;
        const uint64_t rankBytes = ((count + 447) / 448) * 64;
        if (!denseRemDeg && remDegBudgetBytes > rankBytes) {
            if (degreeRank.build(count, threads, [&](uint64_t i) {
                    return bm_get(unsettled[loser].data(), i) && wdl_class(loser, i) == 1 &&
                           (dtm[loser][i] & 0x0801u) != 0x0800u;
                }) && degreeRank.size() && degreeRank.size() <= remDegBudgetBytes - rankBytes) {
                rankedRemDeg = remDeg.allocate(size_t(degreeRank.size()), true, threads);
            }
            if (!rankedRemDeg) degreeRank.reset();
            else degreeMode = 2;
        }
        const bool useRemDeg = denseRemDeg || rankedRemDeg;
        auto degree_ptr = [&](uint64_t index) -> std::atomic<uint8_t>* {
            const uint64_t slot = rankedRemDeg ? degreeRank.slot(index) : index;
            return slot == UINT64_MAX ? nullptr : remDeg.data() + slot;
        };
        if (useRemDeg) {
            if (denseRemDeg && winner > 0) remDeg.zero_all(threads);
            // Odometer pass: initialize remaining non-paired legal quiet degree for every
            // unsettled losing position (1..254 = exact O(1) countdown, 255 = slow-path sentinel).
            const auto& dl = dtm[loser];
            const auto& dw = dtm[winner];
            const uint8_t* ul = unsettled[loser].data();
            auto init_deg_one = [&](uint64_t idx, const RetroLayout::Position& p) {
                const uint16_t w = dl[idx];
                const bool wCheck = (w & kDtmChecking) != 0;
                const bool wChase = (w & kDtmChasing) != 0;
                uint32_t deg = 0;
                layout.for_each_pseudo_quiet_pos(p, loser, [&](uint8_t grp, uint8_t slot, int, int to) {
                    const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                    if (c >= count) return;
                    const uint16_t cw = dw[c];
                    if (cw == 0xFFFFu) return;
                    if ((wCheck && (cw & kDtmEvadingCheck)) || (wChase && (cw & kDtmEscaping)))
                        return;
                    ++deg;
                });
                degree_ptr(idx)->store((deg == 0 || deg >= 255u) ? uint8_t(255) : (uint8_t)deg,
                                  std::memory_order_relaxed);
            };
            fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                if (canOdometer) {
                    const uint8_t g0 = layout.activeGroups[0];
                    const auto& gr0 = layout.group[g0];
                    const uint64_t r0Radix = gr0.radix;
                    const uint8_t n0 = gr0.pieceCount;
                    uint64_t curIdx = lo;
                    while (curIdx < hi) {
                        uint64_t r0Start = 0;
                        const uint64_t outerIdx = gr0.radixDiv.divmod(curIdx, r0Start);
                        const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, hi - curIdx);
                        bool anyLoser = false;
                        for (uint64_t u = 0; u < runLen; ++u) {
                            const uint64_t idx = curIdx + u;
                            if (bm_get(ul, idx) && wdl_class(loser, idx) == 1u &&
                                (dl[idx] & 0x0801u) != 0x0800u) {
                                anyLoser = true; break;
                            }
                        }
                        if (!anyLoser) { curIdx += runLen; continue; }
                        RetroLayout::Position p;
                        if (!layout.decode_outer<false>(outerIdx, p)) { curIdx += runLen; continue; }
                        const Squares outerOcc = p.occupied;
                        const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                        for (uint64_t u = 0; u < runLen; ++u, ++curIdx) {
                            if (!bm_get(ul, curIdx) || wdl_class(loser, curIdx) != 1u) continue;
                            if ((dl[curIdx] & 0x0801u) == 0x0800u) continue;
                            const uint16_t r0 = (uint16_t)(r0Start + u);
                            const uint8_t* sqs0 = gr0.sqs[r0].sq;
                            p.rank[g0] = r0;
                            for (uint8_t k = 0; k < n0; ++k) {
                                const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                p.board.sq[sq] = code;
                                p.occupied.toggle(sq);
                                if (piece_type(code) == QK) p.board.kingPos[side_of(code)] = (int8_t)sq;
                            }
                            init_deg_one(curIdx, p);
                            for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                            p.occupied = outerOcc;
                            p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                        }
                    }
                } else {
                    for (uint64_t idx = lo; idx < hi; ++idx) {
                        if (!bm_get(ul, idx) || wdl_class(loser, idx) != 1u) continue;
                        if ((dl[idx] & 0x0801u) == 0x0800u) continue;
                        RetroLayout::Position p;
                        layout.decode<false>(idx, p);
                        init_deg_one(idx, p);
                    }
                }
            });
        }
        std::vector<std::vector<Index>> winBucket(kDistance + 1), lossBucket(kDistance + 1);
        std::vector<bool> winDense(kDistance + 1, false), lossDense(kDistance + 1, false);

        // Pass 1: count initial seeds per distance (32 KiB) so dense layers never allocate giant vectors!
        {
            struct Counts { uint64_t win[kDistance + 1]{}; uint64_t loss[kDistance + 1]{}; };
            std::vector<Counts> pcs(threads);
            std::atomic<uint64_t> next{0};
            parallel_workers(threads, [&](int tid) {
                auto& C = pcs[tid];
                constexpr uint64_t batch = 8192;
                const auto& dw = dtm[winner];
                const auto& dl = dtm[loser];
                const uint8_t* uw = unsettled[winner].data();
                const uint8_t* ul = unsettled[loser].data();
                for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                    const uint64_t stop = std::min(count, start + batch);
                    dw.for_each_in_range(start, stop, [&](uint64_t i, uint16_t wWin) {
                        if (bm_get(uw, i) && (wWin & 0x0800u) && !(wWin & 1u)) {
                            const uint32_t d = wWin & 0x07FFu;
                            if (d <= kDistance) ++C.win[d];
                        }
                    });
                    dl.for_each_in_range(start, stop, [&](uint64_t i, uint16_t wLoss) {
                        if (!bm_get(ul, i) && wLoss != 0xFFFFu && (wLoss & 1u)) {
                            const uint32_t d = wLoss & 0x07FFu;
                            if (d <= kDistance) ++C.loss[d];
                        }
                    });
                }
            });
            bool anySparseWin = false, anySparseLoss = false;
            std::vector<uint64_t> totW(kDistance + 1, 0), totL(kDistance + 1, 0);
            for (int t = 0; t < threads; ++t) {
                for (uint32_t d = 0; d <= kDistance; ++d) {
                    totW[d] += pcs[t].win[d];
                    totL[d] += pcs[t].loss[d];
                }
            }
            for (uint32_t d = 0; d <= kDistance; ++d) {
                if (totW[d] > stage5BucketCap) winDense[d] = true;
                else if (totW[d] > 0) { winBucket[d].reserve((size_t)totW[d]); anySparseWin = true; }
                if (totL[d] > stage5BucketCap) lossDense[d] = true;
                else if (totL[d] > 0) { lossBucket[d].reserve((size_t)totL[d]); anySparseLoss = true; }
            }
            if (anySparseWin || anySparseLoss) {
                struct LocalBuckets {
                    std::vector<std::vector<Index>> winB, lossB;
                    LocalBuckets() : winB(kDistance + 1), lossB(kDistance + 1) {}
                };
                std::vector<LocalBuckets> lbs(threads);
                next.store(0, std::memory_order_relaxed);
                parallel_workers(threads, [&](int tid) {
                    auto& wb = lbs[tid].winB;
                    auto& lb = lbs[tid].lossB;
                    constexpr uint64_t batch = 8192;
                    const auto& dw = dtm[winner];
                    const auto& dl = dtm[loser];
                    const uint8_t* uw = unsettled[winner].data();
                    const uint8_t* ul = unsettled[loser].data();
                    for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                        const uint64_t stop = std::min(count, start + batch);
                        if (anySparseWin) {
                            dw.for_each_in_range(start, stop, [&](uint64_t i, uint16_t wWin) {
                                if (bm_get(uw, i) && (wWin & 0x0800u) && !(wWin & 1u)) {
                                    const uint32_t d = wWin & 0x07FFu;
                                    if (d <= kDistance && !winDense[d]) wb[d].push_back((Index)i);
                                }
                            });
                        }
                        if (anySparseLoss) {
                            dl.for_each_in_range(start, stop, [&](uint64_t i, uint16_t wLoss) {
                                if (!bm_get(ul, i) && wLoss != 0xFFFFu && (wLoss & 1u)) {
                                    const uint32_t d = wLoss & 0x07FFu;
                                    if (d <= kDistance && !lossDense[d]) lb[d].push_back((Index)i);
                                }
                            });
                        }
                    }
                });
                for (uint32_t d = 0; d <= kDistance; ++d) {
                    for (int t = 0; t < threads; ++t) {
                        if (!lbs[t].winB[d].empty())
                            winBucket[d].insert(winBucket[d].end(), lbs[t].winB[d].begin(), lbs[t].winB[d].end());
                        if (!lbs[t].lossB[d].empty())
                            lossBucket[d].insert(lossBucket[d].end(), lbs[t].lossB[d].begin(), lbs[t].lossB[d].end());
                    }
                }
            }
        }

        auto push_win_bucket = [&](uint32_t d, Index p) {
            if (winDense[d]) return;
            winBucket[d].push_back(p);
            if (winBucket[d].size() > stage5BucketCap) {
                winDense[d] = true;
                std::vector<Index>().swap(winBucket[d]);
            }
        };
        auto push_loss_bucket = [&](uint32_t d, Index p) {
            if (lossDense[d]) return;
            lossBucket[d].push_back(p);
            if (lossBucket[d].size() > stage5BucketCap) {
                lossDense[d] = true;
                std::vector<Index>().swap(lossBucket[d]);
            }
        };

        uint32_t curPhase = phase[winner];
        for (uint32_t st = 2; ; ++st) {
            if (st > kDistance) return false;
            const uint32_t prev = st - 1;
            bool anySettled = false;

            if (prev & 1u) {
                const bool isDense = lossDense[prev];
                auto& src = lossBucket[prev];
                if (isDense || !src.empty()) {
                    std::vector<std::vector<Index>> localCand(threads);
                    std::atomic<bool> candOverflow{false};
                    auto emit_from_loss = [&](int tid, Index idx) {
                        const uint16_t w = dtm[loser][idx];
                        if (w == 0xFFFFu || (w & 0x07FFu) != prev || bm_get(unsettled[loser].data(), idx))
                            return;
                        auto emit = [&](Index pred) {
                            if (bm_get(unsettled[winner].data(), pred) &&
                                bm_atomic_set(seenBm.data(), pred)) {
                                if (!candOverflow.load(std::memory_order_relaxed)) {
                                    auto& out = localCand[tid];
                                    out.push_back(pred);
                                    if (out.size() > stage5CandPerThreadCap) {
                                        candOverflow.store(true, std::memory_order_relaxed);
                                        std::vector<Index>().swap(out);
                                    }
                                }
                            }
                        };
                        if (SingleStream) layout.predecessors_sym(idx, emit);
                        else layout.predecessors(idx, winner, emit);
                    };

                    if (isDense) {
                        std::vector<Index>().swap(src);
                        std::atomic<uint64_t> next{0};
                        parallel_workers(threads, [&](int tid) {
                            constexpr uint64_t batch = 4096;
                            const auto& dl = dtm[loser];
                            const uint8_t* ul = unsettled[loser].data();
                            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                                const uint64_t stop = std::min(count, start + batch);
                                dl.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                                    if (w != 0xFFFFu && (w & 0x07FFu) == prev && !bm_get(ul, i))
                                        emit_from_loss(tid, (Index)i);
                                });
                            }
                        });
                    } else {
                        std::atomic<size_t> next{0};
                        const size_t n = src.size();
                        parallel_workers(threads, [&](int tid) {
                            constexpr size_t batch = 256;
                            for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                                const size_t stop = std::min(n, start + batch);
                                for (size_t k = start; k < stop; ++k) emit_from_loss(tid, src[k]);
                            }
                        });
                        std::vector<Index>().swap(src);
                    }

                    if (!candOverflow.load(std::memory_order_relaxed)) {
                        for (int t = 0; t < threads; ++t) {
                            for (Index p : localCand[t]) {
                                seenBm[p >> 3].store(0, std::memory_order_relaxed);
                                anySettled = true;
                                const uint16_t oldW = dtm[winner][p];
                                const bool alreadyInBucket = ((oldW & 0x0801u) == 0x0800u) && ((oldW & 0x07FFu) == st);
                                dtm[winner][p] = (oldW & 0xF000u) | (uint16_t)st;
                                bm_clear(unsettled[winner].data(), p);
                                bm_set(settledWin.data(), p);
                                if (!alreadyInBucket) push_win_bucket(st, p);
                            }
                        }
                    } else {
                        localCand.clear();
                        winDense[st] = true;
                        std::vector<Index>().swap(winBucket[st]);
                        std::atomic<bool> settledAtom{false};
                        std::atomic<uint8_t>* sb = seenBm.data();
                        auto& dw = dtm[winner];
                        uint8_t* uw = unsettled[winner].data();
                        uint8_t* sw = settledWin.data();
                        fast_parallel_for(0, bmBytes, 512, threads, [&](uint64_t bLo, uint64_t bHi) {
                            bool locSet = false;
                            for (uint64_t b = bLo; b < bHi; ++b) {
                                uint8_t m = sb[b].load(std::memory_order_relaxed);
                                if (!m) continue;
                                sb[b].store(0, std::memory_order_relaxed);
                                locSet = true;
                                const uint64_t base = b << 3;
                                while (m) {
                                    const unsigned bit = ctz64(m);
                                    m &= (uint8_t)(m - 1);
                                    const uint64_t p = base + bit;
                                    if (p >= count) break;
                                    dw[p] = (dw[p] & 0xF000u) | (uint16_t)st;
                                    bm_clear(uw, p);
                                    bm_set(sw, p);
                                }
                            }
                            if (locSet) settledAtom.store(true, std::memory_order_relaxed);
                        });
                        if (settledAtom.load(std::memory_order_relaxed)) anySettled = true;
                    }
                }
            } else {
                const bool isDense = winDense[prev];
                auto& src = winBucket[prev];
                if (isDense || !src.empty()) {
                    if (isDense) {
                        std::vector<Index>().swap(src);
                        auto& dw = dtm[winner];
                        uint8_t* sw = settledWin.data();
                        uint8_t* uw = unsettled[winner].data();
                        fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                            dw.for_each_in_range(lo, hi, [&](uint64_t idx, uint16_t& w) {
                                if (w != 0xFFFFu && (w & 0x07FFu) == prev && (w & 0x0801u) == 0x0800u) {
                                    w = w & 0xF7FFu;
                                    bm_set(sw, idx);
                                    bm_clear(uw, idx);
                                }
                            });
                        });
                    } else {
                        for (Index idx : src) {
                            uint16_t w = dtm[winner][idx];
                            if (w != 0xFFFFu && (w & 0x07FFu) == prev && (w & 0x0801u) == 0x0800u) {
                                dtm[winner][idx] = w & 0xF7FFu;
                                bm_set(settledWin.data(), idx);
                                bm_clear(unsettled[winner].data(), idx);
                            }
                        }
                    }

                    std::vector<std::vector<Index>> localCand(threads);
                    std::vector<std::vector<Index>> localDirect(threads);
                    std::atomic<bool> candOverflow{false};
                    auto emit_from_win = [&](int tid, Index idx) {
                        const uint16_t w = dtm[winner][idx];
                        if (w == 0xFFFFu || (w & 0x07FFu) != prev || bm_get(unsettled[winner].data(), idx))
                            return;
                        if (useRemDeg) {
                            const bool cEvade = (w & kDtmEvadingCheck) != 0;
                            const bool cEscape = (w & kDtmEscaping) != 0;
                            const auto& dl = dtm[loser];
                            auto emit = [&](Index pred) {
                                auto* degree = degree_ptr(pred);
                                if (!degree) return;
                                const uint8_t curD = degree->load(std::memory_order_relaxed);
                                if (curD == 0) return;
                                if (curD == 255) {
                                    if (bm_get(unsettled[loser].data(), pred) &&
                                        bm_atomic_set(seenBm.data(), pred)) {
                                        if (!candOverflow.load(std::memory_order_relaxed)) {
                                            auto& out = localCand[tid];
                                            out.push_back(pred);
                                            if (out.size() > stage5CandPerThreadCap) {
                                                candOverflow.store(true, std::memory_order_relaxed);
                                                std::vector<Index>().swap(out);
                                            }
                                        }
                                    }
                                    return;
                                }
                                if (cEvade || cEscape) {
                                    const uint16_t pw = dl[pred];
                                    if ((cEvade && (pw & kDtmChecking)) ||
                                        (cEscape && (pw & kDtmChasing))) {
                                        return;
                                    }
                                }
                                if (degree->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                    if (!candOverflow.load(std::memory_order_relaxed)) {
                                        auto& out = localDirect[tid];
                                        out.push_back(pred);
                                        if (out.size() > stage5CandPerThreadCap) {
                                            candOverflow.store(true, std::memory_order_relaxed);
                                            for (Index x : out) bm_atomic_set(seenBm.data(), x);
                                            std::vector<Index>().swap(out);
                                        }
                                    } else {
                                        bm_atomic_set(seenBm.data(), pred);
                                    }
                                }
                            };
                            if (SingleStream) layout.predecessors_sym(idx, emit);
                            else layout.predecessors(idx, loser, emit);
                        } else {
                            auto emit = [&](Index pred) {
                                if (bm_get(unsettled[loser].data(), pred) &&
                                    bm_atomic_set(seenBm.data(), pred)) {
                                    if (!candOverflow.load(std::memory_order_relaxed)) {
                                        auto& out = localCand[tid];
                                        out.push_back(pred);
                                        if (out.size() > stage5CandPerThreadCap) {
                                            candOverflow.store(true, std::memory_order_relaxed);
                                            std::vector<Index>().swap(out);
                                        }
                                    }
                                }
                            };
                            if (SingleStream) layout.predecessors_sym(idx, emit);
                            else layout.predecessors(idx, loser, emit);
                        }
                    };

                    if (isDense) {
                        std::atomic<uint64_t> next{0};
                        parallel_workers(threads, [&](int tid) {
                            constexpr uint64_t batch = 4096;
                            const auto& dw = dtm[winner];
                            const uint8_t* uw = unsettled[winner].data();
                            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                                const uint64_t stop = std::min(count, start + batch);
                                dw.for_each_in_range(start, stop, [&](uint64_t i, uint16_t w) {
                                    if (w != 0xFFFFu && (w & 0x07FFu) == prev && !bm_get(uw, i))
                                        emit_from_win(tid, (Index)i);
                                });
                            }
                        });
                    } else {
                        std::atomic<size_t> next{0};
                        const size_t n = src.size();
                        parallel_workers(threads, [&](int tid) {
                            constexpr size_t batch = 256;
                            for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                                const size_t stop = std::min(n, start + batch);
                                for (size_t k = start; k < stop; ++k) emit_from_win(tid, src[k]);
                            }
                        });
                        std::vector<Index>().swap(src);
                    }

                    auto check_all_proved = [&](Index idx) -> bool {
                        if (wdl_class(loser, idx) != 1u) return false;
                        const uint16_t w = dtm[loser][idx];
                        if (bm_get(unsettled[loser].data(), idx) && (w & 0x0801u) == 0x0800u) return false;
                        RetroLayout::Position p;
                        layout.decode<false>(idx, p);
                        bool ok = true;
                        layout.for_each_pseudo_quiet_pos(p, loser, [&](uint8_t grp, uint8_t slot, int, int to) -> bool {
                            const uint64_t c = get_child_slot(idx, p, grp, slot, to);
                            if (c >= count) return true;
                            const uint16_t cw = dtm[winner][c];
                            if (cw == 0xFFFFu) return true;
                            const bool pairedFlag =
                                ((w & kDtmChecking) && (cw & kDtmEvadingCheck)) ||
                                ((w & kDtmChasing) && (cw & kDtmEscaping));
                            if (!pairedFlag && !bm_get(settledWin.data(), c)) { ok = false; return false; }
                            return true;
                        });
                        return ok;
                    };

                    if (!candOverflow.load(std::memory_order_relaxed)) {
                        // Direct O(1) degree-zero settlements (zero decode / zero move gen!).
                        for (int t = 0; t < threads; ++t) {
                            for (Index p : localDirect[t]) {
                                anySettled = true;
                                const uint16_t w = dtm[loser][p];
                                uint32_t finalSt = st;
                                if ((w & 0x0801u) == 0x0801u && (w & 0x07FFu) > finalSt)
                                    finalSt = w & 0x07FFu;
                                dtm[loser][p] = (w & 0xF000u) | (uint16_t)finalSt;
                                bm_clear(unsettled[loser].data(), p);
                                push_loss_bucket(finalSt, p);
                                if (finalSt > curPhase) curPhase = finalSt;
                            }
                        }
                        size_t totalCand = 0;
                        for (int t = 0; t < threads; ++t) {
                            totalCand += localCand[t].size();
                            for (Index p : localCand[t]) seenBm[p >> 3].store(0, std::memory_order_relaxed);
                        }
                        if (totalCand > 0) {
                            std::vector<std::vector<Index>> localSettled(threads);
                            // Work-steal slices across localCand[0..threads-1] without merging into a duplicate vector!
                            struct Slice { const Index* ptr; size_t len; };
                            std::vector<Slice> slices;
                            constexpr size_t batch = 256;
                            for (int t = 0; t < threads; ++t) {
                                const auto& lc = localCand[t];
                                for (size_t off = 0; off < lc.size(); off += batch)
                                    slices.push_back({lc.data() + off, std::min(batch, lc.size() - off)});
                            }
                            std::atomic<size_t> nextSlice{0};
                            parallel_workers(threads, [&](int tid) {
                                auto& out = localSettled[tid];
                                for (size_t si; (si = nextSlice.fetch_add(1, std::memory_order_relaxed)) < slices.size();) {
                                    const auto& sl = slices[si];
                                    for (size_t k = 0; k < sl.len; ++k) {
                                        if (check_all_proved(sl.ptr[k])) out.push_back(sl.ptr[k]);
                                    }
                                }
                            });
                            for (int t = 0; t < threads; ++t) {
                                for (Index p : localSettled[t]) {
                                    anySettled = true;
                                    const uint16_t w = dtm[loser][p];
                                    uint32_t finalSt = st;
                                    if ((w & 0x0801u) == 0x0801u && (w & 0x07FFu) > finalSt)
                                        finalSt = w & 0x07FFu;
                                    dtm[loser][p] = (w & 0xF000u) | (uint16_t)finalSt;
                                    bm_clear(unsettled[loser].data(), p);
                                    if (useRemDeg) {
                                        if (auto* degree = degree_ptr(p)) degree->store(0, std::memory_order_relaxed);
                                    }
                                    push_loss_bucket(finalSt, p);
                                    if (finalSt > curPhase) curPhase = finalSt;
                                }
                            }
                        }
                    } else {
                        for (int t = 0; t < threads; ++t) {
                            for (Index x : localDirect[t]) bm_atomic_set(seenBm.data(), x);
                            std::vector<Index>().swap(localDirect[t]);
                        }
                        localCand.clear();
                        std::atomic<bool> settledAtom{false};
                        std::atomic<uint32_t> maxStAtom{curPhase};
                        std::atomic<uint8_t> newDenseFlags[kDistance + 1];
                        for (uint32_t d = 0; d <= kDistance; ++d) newDenseFlags[d].store(0, std::memory_order_relaxed);
                        std::atomic<uint8_t>* sb = seenBm.data();
                        auto& dl = dtm[loser];
                        uint8_t* ul = unsettled[loser].data();
                        fast_parallel_for(0, bmBytes, 512, threads, [&](uint64_t bLo, uint64_t bHi) {
                            bool locSet = false;
                            uint32_t locMax = curPhase;
                            for (uint64_t b = bLo; b < bHi; ++b) {
                                uint8_t m = sb[b].load(std::memory_order_relaxed);
                                if (!m) continue;
                                sb[b].store(0, std::memory_order_relaxed);
                                const uint64_t base = b << 3;
                                while (m) {
                                    const unsigned bit = ctz64(m);
                                    m &= (uint8_t)(m - 1);
                                    const uint64_t p = base + bit;
                                    if (p >= count) break;
                                    if (useRemDeg) {
                                        auto* degree = degree_ptr(p);
                                        const uint8_t dRem = degree ? degree->load(std::memory_order_relaxed) : 0;
                                        if (dRem == 0) {
                                            if (!bm_get(ul, p)) continue;
                                        } else if (dRem == 255) {
                                            if (!check_all_proved((Index)p)) continue;
                                            degree->store(0, std::memory_order_relaxed);
                                        } else {
                                            continue;
                                        }
                                    } else {
                                        if (!check_all_proved((Index)p)) continue;
                                    }
                                    locSet = true;
                                    const uint16_t w = dl[p];
                                    uint32_t finalSt = st;
                                    if ((w & 0x0801u) == 0x0801u && (w & 0x07FFu) > finalSt)
                                        finalSt = w & 0x07FFu;
                                    // Preserves 0xF000 flags (safe even in SingleStream!).
                                    dl[p] = (w & 0xF000u) | (uint16_t)finalSt;
                                    bm_clear(ul, p);
                                    newDenseFlags[finalSt].store(1, std::memory_order_relaxed);
                                    if (finalSt > locMax) locMax = finalSt;
                                }
                            }
                            if (locSet) settledAtom.store(true, std::memory_order_relaxed);
                            uint32_t prevMax = maxStAtom.load(std::memory_order_relaxed);
                            while (locMax > prevMax &&
                                   !maxStAtom.compare_exchange_weak(prevMax, locMax, std::memory_order_relaxed)) {}
                        });
                        if (settledAtom.load(std::memory_order_relaxed)) {
                            anySettled = true;
                            curPhase = maxStAtom.load(std::memory_order_relaxed);
                            for (uint32_t d = st; d <= kDistance; ++d) {
                                if (newDenseFlags[d].load(std::memory_order_relaxed)) {
                                    lossDense[d] = true;
                                    std::vector<Index>().swap(lossBucket[d]);
                                }
                            }
                        }
                    }
                }
            }
            if (!anySettled && st > curPhase) break;
        }
        if (rankedRemDeg) remDeg.reset();
    }
    remDeg.reset();
    bmLoss.reset();
    seenBm.reset();
    for (int s = 0; s < kStreams; ++s) unsettled[s].reset();
    const auto tS5End = StageClock::now();
    if (prof_enabled()) {
        auto ms = [](StageClock::time_point a, StageClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "[prof] dtm-seed-split s1=%.1f s2=%.1f s3=%.1f s4=%.1f s5=%.1f ms (remDeg=%d)\n",
                     ms(tS1Start, tS2Start), ms(tS2Start, tS3Start), ms(tS3Start, tS4Start),
                     ms(tS4Start, tS5Start), ms(tS5Start, tS5End), degreeMode);
    }

    // Mode 10: install WDL bit (0x800) from parity of provisional distance
    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
        for (int s = 0; s < kStreams; ++s) {
            for (uint64_t i = lo; i < hi; ++i) {
                uint16_t w = dtm[s][i];
                if (w != 0xFFFFu && (w & 0x07FFu) != 0) {
                    w = (w & 1u) ? (w & ~kDtmWin) : (w | kDtmWin);
                    dtm[s][i] = w;
                }
            }
        }
    });

    // Mode 15: verify provisional DTM matches DTC WDL on every legal slot
    std::atomic<bool> mismatch{false};
    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
        for (int s = 0; s < kStreams; ++s) {
            for (uint64_t i = lo; i < hi; ++i) {
                if (!is_valid(s, i)) continue;
                const uint16_t w = dtm[s][i];
                const uint8_t cls = wdl_class(s, i);
                const uint16_t d = w & 0x07FFu;
                if (cls == 0 && d != 0) mismatch.store(true, std::memory_order_relaxed);
                else if (cls == 2 && (d == 0 || !(w & kDtmWin))) mismatch.store(true, std::memory_order_relaxed);
                else if (cls == 1 && (d == 0 || (w & kDtmWin))) mismatch.store(true, std::memory_order_relaxed);
            }
        }
    });
    return !mismatch.load();
}

// ---------------------------------------------------------------------------
// uint64-capable, parallelized refine_repetition_dtm
// ---------------------------------------------------------------------------
template<class Plane>
static inline void prefetch_dtm_plane(const Plane& plane, uint64_t idx) {
    if constexpr (std::is_pointer_v<std::decay_t<Plane>>) {
        __builtin_prefetch(plane + idx, 0, 0);
    } else if constexpr (std::is_same_v<std::decay_t<Plane>, DtmPlaneView<false>>) {
        __builtin_prefetch(plane.words + idx, 0, 0);
    } else if constexpr (std::is_same_v<std::decay_t<Plane>, DtmPlaneView<true>>) {
        plane.rank->prefetch(idx);
    }
}

template<class Plane, class Fn>
static inline void for_each_plane_in_range(const Plane& plane, uint64_t lo, uint64_t hi, Fn&& fn) {
    if constexpr (std::is_pointer_v<std::decay_t<Plane>>) {
        for (uint64_t i = lo; i < hi; ++i) fn(i, plane[i]);
    } else {
        plane.for_each_in_range(lo, hi, std::forward<Fn>(fn));
    }
}

template<class Index, bool SingleStream, class Plane, class Capture>
bool refine_repetition_dtm_impl(const RetroLayout& layout,
                                Plane (&dtmPlanes)[2],
                                bool thinkDoubleChase,
                                Capture&& capture,
                                int threads, const RepCaptureSummary* captureSummary = nullptr,
                                uint64_t capMemoBudgetBytes = 256ull << 20) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const uint64_t count = layout.count;
    const auto relevant = [](uint16_t code, bool win) {
        return code < kInvalid && (code & kDtmPly) && bool(code & kDtmWin) == win;
    };

    const uint64_t capMemoLimit = (capMemoBudgetBytes > (128ull << 20))
        ? (capMemoBudgetBytes - (64ull << 20))
        : (capMemoBudgetBytes / 2);
    const bool noCapMemo = env_flag_enabled("XQ_NO_REFINE_CAP_MEMO");
    const bool forceCapMemo = env_flag_enabled("XQ_REFINE_CAP_MEMO");
    // In ranked (memory-saving) mode, keep capMemo off by default unless explicitly forced,
    // so peak working set stays minimal; in dense mode, gate on budget + runtime ROI.
    constexpr bool kIndexedPlaneMode = std::is_same_v<std::decay_t<Plane>, DtmPlaneView<true>>;
    const bool allowCapMemo = !captureSummary && count <= capMemoLimit && !noCapMemo &&
        (!kIndexedPlaneMode || forceCapMemo);
    // Lazy per-winner capture shortest-edge memo (1 byte/slot, demand-paged zero memory):
    // 0 = uncached, 1 = no winning capture, 2..254 = even cap edge (v-1)*2, 255 = overflow (>=508).
    LargeBuf<uint8_t> capMemo;
    struct CapMemoStat {
        uint64_t earlyHits = 0;
        uint64_t capSaved = 0;
        uint64_t capScans = 0;
        uint64_t writes = 0;
    };
    std::vector<CapMemoStat> capStats(threads);

    // Helper: check if a loser at `layer` is already stale against current dtmPlanes[winSide].
    auto loser_fresh_at_layer = [&](Index lIdx, int lSide, unsigned layer, uint16_t& freshWordOut) -> bool {
        const int wSide = SingleStream ? 0 : (lSide ^ 1);
        const uint16_t parent = dtmPlanes[lSide][lIdx];
        if (!relevant(parent, false) || unsigned(parent & kDtmPly) != layer) return false;
        const bool hasFlags = bool(parent & (kDtmChecking | kDtmChasing));
        RetroLayout::Position lp;
        if (hasFlags) layout.decode<false>(lIdx, lp);
        else layout.decode_board_only(lIdx, lp);
        DtmReply reps[256];
        unsigned rcnt = 0, longestQ = 0;
        layout.for_each_pseudo_quiet_pos(lp, lSide, [&](uint8_t g, uint8_t sl, int from, int to) {
            const uint64_t ch = SingleStream ? layout.quiet_child_sym_slot(lp, g, sl, to)
                                             : layout.quiet_child_slot(lIdx, lp, g, sl, to);
            if (ch >= count) return;
            const uint16_t code = dtmPlanes[wSide][ch];
            if (!relevant(code, true)) return;
            const unsigned d = unsigned(code & kDtmPly);
            if (d > longestQ) longestQ = d;
            if (hasFlags && rcnt < 256) reps[rcnt++] = {make_move(from, to), code};
        });
        if (!longestQ || longestQ + 1 <= layer) return false;
        const unsigned cand = hasFlags ? dtm_loss_candidate(lp.board, parent, reps, rcnt) : (longestQ + 1);
        if (cand <= layer) return false;
        freshWordOut = (cand > kDtmPly) ? 0xFFFFu : uint16_t((parent & ~kDtmPly) | uint16_t(cand));
        return true;
    };

    struct DcLayerP2 {
        Index p2Idx;
        ChaseTargets p2Esc;
    };
    struct DcLayerEsc {
        Index p1Idx;
        uint16_t p1Dist;
        std::vector<DcLayerP2> p2s; // OR: escape continues iff >=1 p2 holds
    };
    struct DcLayerCand {
        Index idx;
        uint16_t word;
        uint16_t baseWord;
        std::vector<DcLayerEsc> escapes; // AND: parent stays bumped iff all escapes continue
    };

    // Cold out-of-line helper for flagged losers: receives already-collected tied-longest
    // moves/words directly (zero extra dtmPlanes lookups, zero redundant max scan).
    auto eval_loss_flagged = [&](uint16_t parent, unsigned longest, RetroLayout::Position& p,
                                 const uint32_t* tieMoves, const uint64_t* tieWords, unsigned tieCount)
#if defined(__clang__) || defined(__GNUC__)
        __attribute__((noinline))
#endif
        -> unsigned {
        layout.fill_board_meta(p);
        return dtm_loss_candidate_ties(p.board, parent, longest, tieMoves, tieWords, tieCount);
    };

    // Cold out-of-line helper for flagged winners (keeps ~6 KiB replies + dc_continues
    // stack frame completely out of the hot eval_one / eval_fused_pull fast path).
    // Returns candidate distance, or kDtmPly + 2 if deferred into dcLayerVec.
    auto eval_win_flagged = [&](Index index, int side, int opp, unsigned layer,
                                uint16_t parent, unsigned distance, unsigned bestQuiet, unsigned cap,
                                RetroLayout::Position& p, bool hasMeta,
                                const uint64_t* qChild, const uint32_t* qMove, unsigned qcnt,
                                std::vector<Index>* dcMissedVec,
                                std::vector<DcLayerCand>* dcLayerVec)
#if defined(__clang__) || defined(__GNUC__)
        __attribute__((noinline))
#endif
        -> unsigned {
        if (!hasMeta) layout.fill_board_meta(p);
        DtmReply replies[256];
        unsigned rcount = 0;
        for (unsigned qi = 0; qi < qcnt; ++qi) {
            const uint16_t code = dtmPlanes[opp][qChild[qi]];
            if (relevant(code, false)) replies[rcount++] = {qMove[qi], code};
        }
        if (!rcount) return 0u;
        bool dcMissed = false;
        std::vector<DcLayerEsc> layEscs;
        auto dc_continues = [&](uint32_t escape, ChaseTargets chased) -> bool {
            RetroLayout::Position p1;
            uint64_t idx1 = 0;
            bool mir1 = false;
            if (!layout.make_quiet_pos(index, p, escape, p1, idx1, mir1)) return false;
            const ChaseTargets chased1 = mir1 ? chased.mirrored() : chased;
            const int oppColor = side ^ 1;
            DtmReply counters[256];
            unsigned longest = 0, ccnt = 0;
            bool sawWaveKBoth = false;
            constexpr uint16_t kBoth = kDtmChasing | kDtmEscaping;
            layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g1, uint8_t sl1, int from1, int to1) {
                const uint64_t c1 = layout.quiet_child_slot(idx1, p1, g1, sl1, to1);
                if (c1 >= count) return;
                const uint16_t word = dtmPlanes[side][c1];
                if (word >= kInvalid || !(word & kDtmPly) || !(word & kDtmWin)) return;
                const unsigned d = unsigned(word & kDtmPly);
                if ((word & kBoth) == kBoth && (d == layer || d == layer + 1)) sawWaveKBoth = true;
                if (d > longest) { longest = d; ccnt = 0; }
                if (d == longest && (word & kBoth) == kBoth && ccnt < 256)
                    counters[ccnt++] = {make_move(from1, to1), word};
            });
            std::vector<DcLayerP2> curLayP2s;
            for (unsigned ci = 0; ci < ccnt; ++ci) {
                const uint32_t reply = counters[ci].move;
                const ChaseTargets escaped = escaped_chase_targets(p1.board, reply);
                if (!chased1.overlaps(escaped)) continue;
                RetroLayout::Position p2;
                uint64_t idx2 = 0;
                bool mir2 = false;
                if (!layout.make_quiet_pos(idx1, p1, reply, p2, idx2, mir2)) continue;
                const ChaseTargets escaped2 = mir2 ? escaped.mirrored() : escaped;
                unsigned shortest = kDtmPly + 1, ties = 0;
                uint32_t tieMoves[256];
                uint16_t tieWords[256];
                layout.for_each_pseudo_quiet_pos(p2, side, [&](uint8_t g2, uint8_t sl2, int from2, int to2) {
                    const uint64_t c2 = SingleStream
                        ? layout.quiet_child_sym_slot(p2, g2, sl2, to2)
                        : layout.quiet_child_slot(idx2, p2, g2, sl2, to2);
                    if (c2 >= count) return;
                    const uint16_t word = dtmPlanes[opp][c2];
                    if (word >= kInvalid || !(word & kDtmPly) || (word & kDtmWin)) return;
                    const unsigned d = unsigned(word & kDtmPly);
                    if (d > shortest) return;
                    if (d < shortest) { shortest = d; ties = 0; }
                    if (ties < 256) {
                        tieMoves[ties] = make_move(from2, to2);
                        tieWords[ties] = word;
                    }
                    ++ties;
                });
                if (shortest > longest || !ties) continue;
                bool allMatch = true;
                const unsigned lim = std::min(ties, 256u);
                for (unsigned ti = 0; ti < lim; ++ti) {
                    if ((tieWords[ti] & kBoth) != kBoth ||
                        !escaped2.overlaps(new_chase_targets(p2.board, tieMoves[ti]))) {
                        allMatch = false;
                        break;
                    }
                }
                if (allMatch) {
                    if (dcLayerVec && bestQuiet > layer && shortest == layer) {
                        curLayP2s.push_back({(Index)idx2, escaped2});
                        continue;
                    }
                    return true;
                }
            }
            if (!curLayP2s.empty()) {
                layEscs.push_back({(Index)idx1, (uint16_t)longest, std::move(curLayP2s)});
                return true;
            }
            if (sawWaveKBoth) dcMissed = true;
            return false;
        };
        unsigned candidate = dtm_win_candidate_fast(p.board, parent, replies, rcount, thinkDoubleChase, cap != 0, dc_continues);
        if (cap) candidate = std::min(candidate, cap);
        if (!layEscs.empty() && dcLayerVec && candidate == bestQuiet + 1) {
            DcLayerCand cand;
            cand.idx = index;
            cand.word = (candidate > kDtmPly) ? 0xFFFFu : uint16_t((parent & ~kDtmPly) | uint16_t(candidate));
            cand.baseWord = (bestQuiet > distance) ? uint16_t((parent & ~kDtmPly) | uint16_t(bestQuiet)) : 0u;
            cand.escapes = std::move(layEscs);
            dcLayerVec->push_back(std::move(cand));
            return kDtmPly + 2;
        }
        if (dcMissed && dcMissedVec) dcMissedVec->push_back(index);
        return candidate;
    };

    auto eval_one = [&](auto winTag, auto useBmTag, Index index, int side, unsigned layer,
                        const uint8_t* changedBm, uint16_t& newWordOut,
                        std::vector<Index>* dcMissedVec = nullptr,
                        std::vector<DcLayerCand>* dcLayerVec = nullptr,
                        CapMemoStat* cmStat = nullptr) -> bool {
        constexpr bool win = decltype(winTag)::value;
        constexpr bool useBm = decltype(useBmTag)::value;
        const int opp = SingleStream ? 0 : (side ^ 1);
        const uint16_t parent = dtmPlanes[side][index];
        const unsigned distance = unsigned(parent & kDtmPly);
        if (!relevant(parent, win)) return false;
        if constexpr (!win) {
            if (distance != layer) return false;
        } else {
            if (distance != layer && distance != layer + 1) return false;
        }
        uint8_t* const capMemoData = win ? capMemo.data() : nullptr;
        uint8_t memoV = 0u;
        if constexpr (win) {
            if (capMemoData) {
                memoV = capMemoData[index];
                if (memoV >= 2u && memoV <= 254u && unsigned(memoV - 1u) * 2u <= distance) {
                    if (cmStat) ++cmStat->earlyHits;
                    return false;
                }
            }
        }
        const bool hasWinFlags = win && bool(parent & (kDtmEvadingCheck | kDtmEscaping));
        const bool hasLossFlags = !win && bool(parent & (kDtmChecking | kDtmChasing));
        const bool needMoves = win ? hasWinFlags : hasLossFlags;
        RetroLayout::Position p;
        layout.decode_board_only(index, p);

        uint64_t qChild[256];
        uint32_t qMove[256];
        unsigned qcnt = 0;
        layout.for_each_pseudo_quiet_pos(p, side, [&](uint8_t grp, uint8_t slot, int from, int to) {
            const uint64_t child = SingleStream ? layout.quiet_child_sym_slot(p, grp, slot, to)
                                                : layout.quiet_child_slot(index, p, grp, slot, to);
            if (child >= count) return;
            if constexpr (useBm) __builtin_prefetch(changedBm + size_t(child >> 3), 0, 1);
            if (qcnt < 256) {
                qChild[qcnt] = child;
                if (needMoves) qMove[qcnt] = make_move(from, to);
                ++qcnt;
            }
        });
        if (!qcnt) return false;
        if constexpr (useBm) {
            bool touchesChanged = false;
            for (unsigned qi = 0; qi < qcnt; ++qi) {
                const uint64_t ch = qChild[qi];
                if (changedBm[size_t(ch >> 3)] & uint8_t(1u << (ch & 7))) {
                    touchesChanged = true;
                    break;
                }
            }
            if (!touchesChanged) return false;
        }

        // Sliding-window prefetch (8 ahead) keeps MLP saturated while avoiding
        // wasted DRAM bandwidth when win early-exits on the first child with d < distance.
        // For PositionRank-indexed planes, use two-step prefetch: rank blocks first, then words[slot].
        constexpr bool kIndexedPlane = std::is_same_v<std::decay_t<Plane>, DtmPlaneView<true>>;
        constexpr unsigned kPrefAhead = 8;
        uint64_t qSlotBuf[kIndexedPlane ? 256 : 1];
        if constexpr (kIndexedPlane) {
            const auto* oppRank = dtmPlanes[opp].rank;
            const uint16_t* oppWords = dtmPlanes[opp].words;
            for (unsigned pi = 0; pi < qcnt; ++pi) oppRank->prefetch(qChild[pi]);
            for (unsigned pi = 0; pi < qcnt; ++pi) qSlotBuf[pi] = oppRank->slot(qChild[pi]);
            const unsigned initPref = std::min(qcnt, kPrefAhead);
            for (unsigned pi = 0; pi < initPref; ++pi)
                if (qSlotBuf[pi] != UINT64_MAX) __builtin_prefetch(oppWords + qSlotBuf[pi], 0, 0);
        } else {
            const unsigned initPref = std::min(qcnt, kPrefAhead);
            for (unsigned pi = 0; pi < initPref; ++pi)
                prefetch_dtm_plane(dtmPlanes[opp], qChild[pi]);
        }
        auto read_opp = [&](unsigned qi) -> uint16_t {
            if constexpr (kIndexedPlane) {
                if (qi + kPrefAhead < qcnt) {
                    const uint64_t ps = qSlotBuf[qi + kPrefAhead];
                    if (ps != UINT64_MAX) __builtin_prefetch(dtmPlanes[opp].words + ps, 0, 0);
                }
                const uint64_t s = qSlotBuf[qi];
                return s == UINT64_MAX ? 0xFFFFu : dtmPlanes[opp].words[s];
            } else {
                if (qi + kPrefAhead < qcnt) prefetch_dtm_plane(dtmPlanes[opp], qChild[qi + kPrefAhead]);
                return dtmPlanes[opp][qChild[qi]];
            }
        };

        unsigned candidate = 0;
        if constexpr (!win) {
            unsigned longestQuiet = 0;
            if (!hasLossFlags) {
                for (unsigned qi = 0; qi < qcnt; ++qi) {
                    const uint16_t code = read_opp(qi);
                    if (!relevant(code, true)) continue;
                    const unsigned d = unsigned(code & kDtmPly);
                    if (d > longestQuiet) longestQuiet = d;
                }
                if (!longestQuiet || longestQuiet + 1 <= distance) return false;
                candidate = longestQuiet + 1;
            } else {
                // Compact tied-longest replies in-place into qMove/qChild (tieCount <= qi always;
                // prefetch reads qi + kPrefAhead > qi, so slots <= qi are dead once loaded).
                unsigned tieCount = 0;
                for (unsigned qi = 0; qi < qcnt; ++qi) {
                    const uint16_t code = read_opp(qi);
                    if (!relevant(code, true)) continue;
                    const unsigned d = unsigned(code & kDtmPly);
                    if (d < longestQuiet) continue;
                    if (d > longestQuiet) { longestQuiet = d; tieCount = 0; }
                    qMove[tieCount] = qMove[qi];
                    qChild[tieCount] = code;
                    ++tieCount;
                }
                if (!longestQuiet || longestQuiet + 1 <= distance) return false;
                candidate = eval_loss_flagged(parent, longestQuiet, p, qMove, qChild, tieCount);
            }
        } else {
            unsigned rcount = 0, bestQuiet = kDtmPly + 1;
            for (unsigned qi = 0; qi < qcnt; ++qi) {
                const uint16_t code = read_opp(qi);
                if (!relevant(code, false)) continue;
                const unsigned d = unsigned(code & kDtmPly);
                if (d < distance) {
                    // A quiet loser child with d < layer is permanently frozen forever,
                    // bounding this winner to <= d + 1 <= layer <= distance in all future waves.
                    if (d < layer && capMemoData) {
                        if (capMemoData[index] != 2u) {
                            capMemoData[index] = 2u;
                            if (cmStat) ++cmStat->writes;
                        }
                    }
                    return false;
                }
                ++rcount;
                if (d < bestQuiet) bestQuiet = d;
            }
            if (!rcount || bestQuiet + 1 <= distance) return false;
            unsigned cap = 0;
            bool hasMeta = false;
            if (memoV == 1u) {
                cap = 0;
                if (cmStat) ++cmStat->capSaved;
            } else if (memoV >= 2u && memoV <= 254u) {
                cap = unsigned(memoV - 1u) * 2u;
                if (cmStat) ++cmStat->capSaved;
            } else if (!captureSummary || !captureSummary->lookup(side, index, cap)) {
                if (cmStat) ++cmStat->capScans;
                layout.fill_board_meta(p);
                hasMeta = true;
                layout.fill_attackers(p, side ^ 1);
                const auto& b = p.board;
                layout.for_each_pseudo_cap_pos(p, side, [&](int from, int to, uint8_t victim, uint8_t pt) -> bool {
                    Squares occupied = p.occupied;
                    occupied.toggle(from);
                    const int king = (pt == QK) ? to : b.kingPos[side];
                    if (layout.in_check(p, occupied, side, king, to)) return true;
                    const uint16_t code = capture(victim, side ^ 1, p, from, to);
                    if (relevant(code, false)) {
                        const unsigned d = unsigned(code & kDtmPly);
                        const unsigned edge = d + (d & 1u);
                        if (!cap || edge < cap) cap = edge;
                        if (cap <= distance) return false;
                    }
                    return true;
                });
                if (capMemoData) {
                    uint8_t mv = 1u;
                    if (cap) mv = (cap <= 506u) ? uint8_t(1u + (cap >> 1)) : 255u;
                    capMemoData[index] = mv;
                    if (cmStat) ++cmStat->writes;
                }
            }
            if (cap && cap <= distance) return false;
            if (!hasWinFlags) {
                candidate = bestQuiet + 1;
                if (cap) candidate = std::min(candidate, cap);
            } else {
                candidate = eval_win_flagged(index, side, opp, layer, parent, distance, bestQuiet, cap,
                                             p, hasMeta, qChild, qMove, qcnt, dcMissedVec, dcLayerVec);
                if (candidate == kDtmPly + 2) return false;
            }
        }
        if (candidate <= distance) return false;
        if (candidate > kDtmPly) { newWordOut = 0xFFFFu; return true; }
        newWordOut = (uint16_t)((parent & ~kDtmPly) | uint16_t(candidate));
        return true;
    };

    using RefClock = std::chrono::steady_clock;
    const auto tRefStart = RefClock::now();
    auto tLastLog = tRefStart;
    const bool doProf = prof_enabled();
    const bool logProgress = doProf || count >= 5000000ull;
    const char* noPullEnv = std::getenv("XQ_NO_FUSED_PULL");
    const bool allowFusedPull = !(noPullEnv && std::strcmp(noPullEnv, "1") == 0);
    uint64_t pullMult = 8ull;
    if (const char* pmEnv = std::getenv("XQ_PULL_MULT")) {
        const long long v = std::atoll(pmEnv);
        if (v >= 0 && v <= 1024) pullMult = (uint64_t)v;
    }
    double profScanMs = 0.0, profPropGenMs = 0.0, profPropExtMs = 0.0;
    double profEvalLMs = 0.0, profEvalWMs = 0.0, profPullLMs = 0.0, profPullWMs = 0.0;
    double profFinDcMs = 0.0;
    uint64_t profFullScans = 0, profDenseLayers = 0, profPullWaves = 0, profPushWaves = 0, profZeroSkips = 0;
    uint64_t profDcRetryCnt = 0, profDcLayerCnt = 0;
    uint64_t profCapMemoPages = 0, profCapMemoHits = 0, profCapMemoSaved = 0, profCapMemoScans = 0, profCapMemoWrites = 0;
    uint64_t profCapMemoAllocs = 0, profCapMemoEvicts = 0;
    auto count_cap_memo_pages = [&]() {
        if (!doProf || !capMemo.data()) return;
        const uint8_t* ptr = capMemo.data();
        const uint64_t nPages = (count + 4095ull) / 4096ull;
        uint64_t touched = 0;
        for (uint64_t pg = 0; pg < nPages; ++pg) {
            const uint64_t off = pg * 4096ull;
            const uint64_t len = std::min<uint64_t>(4096ull, count - off);
            uint64_t acc = 0;
            uint64_t j = 0;
            for (; j + 8 <= len; j += 8) {
                uint64_t w = 0;
                std::memcpy(&w, ptr + off + j, 8);
                acc |= w;
                if (acc) break;
            }
            if (!acc) {
                for (; j < len; ++j) {
                    if (ptr[off + j]) { acc = 1; break; }
                }
            }
            if (acc) ++touched;
        }
        profCapMemoPages += touched;
    };

    // Chunked seen bitmap (4096 bits = 512 bytes = 64 uint64_t words per chunk) +
    // L1-sized dirtyChunk byte map for parallel sorted bitmap extraction (zero std::sort!).
    const size_t numChunks = (size_t)((count + 4095) / 4096);
    const size_t bmBytes = numChunks * 512;
    LargeBuf<std::atomic<uint8_t>> seenBm;
    seenBm.allocate(bmBytes, true);
    LargeBuf<std::atomic<uint8_t>> dirtyChunk;
    dirtyChunk.allocate(numChunks, true);
    const size_t propNumBlocks = std::max<size_t>(1, std::min<size_t>(numChunks, size_t(threads) * 8));
    std::vector<std::vector<Index>> propBlkOut(propNumBlocks);

    auto propagate = [&](const std::vector<Index>& changed, int side, bool win, unsigned layer,
                         std::vector<Index>& pending) {
        pending.clear();
        const size_t n = changed.size();
        const uint16_t winLo = (uint16_t)(kDtmWin | layer);
        auto matches = [&](uint16_t code) -> bool {
            if (!win) return (code & (kDtmWin | kDtmPly)) == layer;
            return code < kInvalid && uint16_t((code & (kDtmWin | kDtmPly)) - winLo) <= 1u;
        };
        const auto tGen0 = doProf ? RefClock::now() : RefClock::time_point{};
        if (n < 512 || threads <= 1) {
            for (const auto index : changed) {
                auto emit = [&](Index pred) {
                    if (matches(dtmPlanes[side][pred])) pending.push_back(pred);
                };
                if (SingleStream) layout.predecessors_sym(index, emit);
                else layout.predecessors(index, side, emit);
            }
            std::sort(pending.begin(), pending.end());
            pending.erase(std::unique(pending.begin(), pending.end()), pending.end());
            if (doProf) profPropGenMs += std::chrono::duration<double, std::milli>(RefClock::now() - tGen0).count();
            return;
        }

        auto* const seenPtr = seenBm.data();
        auto* const dirtyPtr = dirtyChunk.data();
        std::vector<size_t> addedPerThread(threads, 0);
        std::atomic<size_t> next{0};
        parallel_workers(threads, [&](int tid) {
            constexpr size_t batch = 256;
            constexpr size_t kBuf = 32;
            Index cand[kBuf];
            Index hits[kBuf];
            size_t nc = 0;
            size_t localAdded = 0;
            auto flush_cands = [&]() {
                size_t nh = 0;
                for (size_t i = 0; i < nc; ++i) {
                    const Index pred = cand[i];
                    if (matches(dtmPlanes[side][pred])) hits[nh++] = pred;
                }
                nc = 0;
                for (size_t i = 0; i < nh; ++i) {
                    const Index pred = hits[i];
                    const size_t bi = size_t(pred >> 3);
                    const uint8_t bit = uint8_t(1u << (pred & 7));
                    if (seenPtr[bi].load(std::memory_order_relaxed) & bit) continue;
                    if ((seenPtr[bi].fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                        const size_t ci = size_t(pred >> 12);
                        if (!dirtyPtr[ci].load(std::memory_order_relaxed))
                            dirtyPtr[ci].store(1, std::memory_order_relaxed);
                        ++localAdded;
                    }
                }
            };
            auto emit = [&](Index pred) {
                if (seenPtr[size_t(pred >> 3)].load(std::memory_order_relaxed) & uint8_t(1u << (pred & 7)))
                    return;
                prefetch_dtm_plane(dtmPlanes[side], pred);
                cand[nc++] = pred;
                if (nc == kBuf) flush_cands();
            };
            for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                const size_t stop = std::min(n, start + batch);
                for (size_t k = start; k < stop; ++k) {
                    if (SingleStream) layout.predecessors_sym(changed[k], emit);
                    else layout.predecessors(changed[k], side, emit);
                }
            }
            if (nc) flush_cands();
            addedPerThread[tid] = localAdded;
        });

        const auto tExt0 = doProf ? RefClock::now() : RefClock::time_point{};
        if (doProf) profPropGenMs += std::chrono::duration<double, std::milli>(tExt0 - tGen0).count();

        size_t totalAdded = 0;
        for (int t = 0; t < threads; ++t) totalAdded += addedPerThread[t];
        if (!totalAdded) return;

        // Parallel sorted extraction from seenBm (clears seenBm & dirtyChunk sequentially in-place).
        uint8_t* const rawSeen = reinterpret_cast<uint8_t*>(seenPtr);
        uint8_t* const rawDirty = reinterpret_cast<uint8_t*>(dirtyPtr);
        std::atomic<size_t> nextBlk{0};
        parallel_workers(threads, [&](int) {
            for (size_t blk; (blk = nextBlk.fetch_add(1, std::memory_order_relaxed)) < propNumBlocks;) {
                const size_t cLo = (blk * numChunks) / propNumBlocks;
                const size_t cHi = ((blk + 1) * numChunks) / propNumBlocks;
                auto& out = propBlkOut[blk];
                out.clear();
                for (size_t c = cLo; c < cHi; ++c) {
                    if (!rawDirty[c]) continue;
                    rawDirty[c] = 0;
                    uint8_t* const chunkBase = rawSeen + c * 512;
                    const uint64_t bitBase = uint64_t(c) << 12;
                    for (size_t wi = 0; wi < 64; ++wi) {
                        uint64_t w = 0;
                        std::memcpy(&w, chunkBase + wi * 8, 8);
                        if (!w) continue;
                        std::memset(chunkBase + wi * 8, 0, 8);
                        const uint64_t wordBase = bitBase + (uint64_t(wi) << 6);
                        while (w) {
                            const unsigned b = (unsigned)__builtin_ctzll(w);
                            out.push_back((Index)(wordBase + b));
                            w &= w - 1;
                        }
                    }
                }
            }
        });
        std::vector<size_t> blkOff(propNumBlocks + 1, 0);
        for (size_t b = 0; b < propNumBlocks; ++b) blkOff[b + 1] = blkOff[b] + propBlkOut[b].size();
        pending.resize(blkOff[propNumBlocks]);
        if (blkOff[propNumBlocks] >= 4096) {
            std::atomic<size_t> nextCopy{0};
            parallel_workers(threads, [&](int) {
                for (size_t blk; (blk = nextCopy.fetch_add(1, std::memory_order_relaxed)) < propNumBlocks;) {
                    const size_t sz = propBlkOut[blk].size();
                    if (sz) std::memcpy(pending.data() + blkOff[blk], propBlkOut[blk].data(), sz * sizeof(Index));
                }
            });
        } else {
            for (size_t blk = 0; blk < propNumBlocks; ++blk) {
                const size_t sz = propBlkOut[blk].size();
                if (sz) std::memcpy(pending.data() + blkOff[blk], propBlkOut[blk].data(), sz * sizeof(Index));
            }
        }
        if (doProf) profPropExtMs += std::chrono::duration<double, std::milli>(RefClock::now() - tExt0).count();
    };

    const uint64_t refineDenseCut = std::min<uint64_t>(
        std::max<uint64_t>(8192, count / 64ull),
        sizeof(Index) == 8 ? (4ull << 20) : (8ull << 20));
    const uint64_t refineWindowCap = std::min<uint64_t>(
        std::max<uint64_t>(65536, count / 16ull),
        sizeof(Index) == 8 ? (8ull << 20) : (16ull << 20));

    struct RefUp { Index idx; uint16_t word; };
    std::vector<std::vector<RefUp>> evalUps(threads);

    for (int winner = 0; winner < kStreams; ++winner) {
        const int loser = SingleStream ? 0 : (winner ^ 1);
        std::vector<uint64_t> liveLossCount(kDtmPly + 1, 0);
        std::vector<uint64_t> liveWinCount(kDtmPly + 1, 0);
        unsigned maxDistance = 0;

        // Pass 1: count exact live losses & wins per distance (32 KiB) for O(1)
        // zero-target short-circuits and adaptive Push vs Fused-Pull switching.
        {
            const auto t0 = doProf ? RefClock::now() : RefClock::time_point{};
            struct LocCnt {
                uint64_t lossCnt[kDtmPly + 1]{};
                uint64_t winCnt[kDtmPly + 1]{};
                unsigned maxD = 0;
            };
            std::vector<LocCnt> locs(threads);
            if (SingleStream) {
                std::atomic<uint64_t> next{0};
                parallel_workers(threads, [&](int tid) {
                    auto& L = locs[tid];
                    constexpr uint64_t batch = 8192;
                    const auto& arr = dtmPlanes[0];
                    for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                        const uint64_t stop = std::min(count, start + batch);
                        for_each_plane_in_range(arr, start, stop, [&](uint64_t, uint16_t code) {
                            if (code >= kInvalid) return;
                            const unsigned d = unsigned(code & kDtmPly);
                            if (!d) return;
                            if (code & kDtmWin) {
                                ++L.winCnt[d];
                            } else {
                                ++L.lossCnt[d];
                                if (d > L.maxD) L.maxD = d;
                            }
                        });
                    }
                });
            } else {
                std::atomic<uint64_t> next{0};
                parallel_workers(threads, [&](int tid) {
                    auto& L = locs[tid];
                    constexpr uint64_t batch = 8192;
                    const auto& arrL = dtmPlanes[loser];
                    const auto& arrW = dtmPlanes[winner];
                    for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                        const uint64_t stop = std::min(count, start + batch);
                        for_each_plane_in_range(arrL, start, stop, [&](uint64_t, uint16_t cL) {
                            if (relevant(cL, false)) {
                                const unsigned d = unsigned(cL & kDtmPly);
                                ++L.lossCnt[d];
                                if (d > L.maxD) L.maxD = d;
                            }
                        });
                        for_each_plane_in_range(arrW, start, stop, [&](uint64_t, uint16_t cW) {
                            if (relevant(cW, true)) ++L.winCnt[unsigned(cW & kDtmPly)];
                        });
                    }
                });
            }
            for (int t = 0; t < threads; ++t) {
                if (locs[t].maxD > maxDistance) maxDistance = locs[t].maxD;
                for (unsigned d = 1; d <= kDtmPly; ++d) {
                    liveLossCount[d] += locs[t].lossCnt[d];
                    liveWinCount[d] += locs[t].winCnt[d];
                }
            }
            if (doProf) {
                profScanMs += std::chrono::duration<double, std::milli>(RefClock::now() - t0).count();
                ++profFullScans;
            }
        }

        // Bounded sparse window cache (<= refineWindowCap entries total).
        // Any layer with 0 initial entries (including all future layers > maxDistance)
        // is already complete as an empty bucket, so newly pushed refined losses are
        // auto-cached without triggering full-table rescans!
        std::vector<std::vector<Index>> sparseBuckets(kDtmPly + 1);
        std::vector<bool> cached(kDtmPly + 1, false);
        uint64_t cachedTotal = 0;
        for (unsigned d = 3; d <= kDtmPly; ++d)
            if (liveLossCount[d] == 0) cached[d] = true;
        std::vector<std::vector<Index>> evalDcBuf(threads);
        std::vector<std::vector<DcLayerCand>> evalDcLayerBuf(threads);
        std::vector<std::vector<Index>> recheckAtLayer(kDtmPly + 1);
        std::vector<Index> changed, pending;

        // Per-winner adaptive capMemo ROI gating:
        // Delay allocating the 1-byte/slot memo until sustained winner capture scans or
        // dense pull waves show it can amortize its page-fault working set; after warmup
        // writes, release capMemo early if hit+saved ROI is too low (e.g. KBRKNN).
        bool winnerCapMemoEnabled = allowCapMemo;
        bool winnerCapMemoCheckedRoi = false;
        uint64_t winnerCapScans = 0, winnerEarlyHits = 0, winnerCapSaved = 0, winnerWrites = 0;
        uint64_t winnerWaves = 0, winnerPullWaves = 0;
        uint64_t liveWinTotal = 0;
        for (unsigned d = 1; d <= kDtmPly; ++d) liveWinTotal += liveWinCount[d];
        const uint64_t capMemoScanThresh = std::max<uint64_t>(4096ull, count / 4096ull);
        const uint64_t capMemoRoiCheckWrites = std::max<uint64_t>(262144ull, count / 16ull);
        auto maybe_alloc_cap_memo = [&](bool isPull, size_t nWork) {
            if (!winnerCapMemoEnabled || capMemo.data()) return;
            if (forceCapMemo) {
                if (isPull || nWork >= 64) {
                    if (capMemo.allocate((size_t)count, true)) ++profCapMemoAllocs;
                    else winnerCapMemoEnabled = false;
                }
                return;
            }
            const bool heavyPull = isPull && winnerPullWaves >= 8 && liveWinTotal >= count / 16ull;
            if (winnerCapScans >= capMemoScanThresh || heavyPull) {
                if (capMemo.allocate((size_t)count, true)) ++profCapMemoAllocs;
                else winnerCapMemoEnabled = false;
            }
        };
        auto fold_cap_stats = [&](bool isPull) {
            ++winnerWaves;
            if (isPull) ++winnerPullWaves;
            for (int t = 0; t < threads; ++t) {
                winnerEarlyHits += capStats[t].earlyHits;
                winnerCapSaved += capStats[t].capSaved;
                winnerCapScans += capStats[t].capScans;
                winnerWrites += capStats[t].writes;
                profCapMemoHits += capStats[t].earlyHits;
                profCapMemoSaved += capStats[t].capSaved;
                profCapMemoScans += capStats[t].capScans;
                profCapMemoWrites += capStats[t].writes;
                capStats[t] = {};
            }
            if (!forceCapMemo && capMemo.data() && !winnerCapMemoCheckedRoi &&
                winnerWaves >= 32 && winnerWrites >= capMemoRoiCheckWrites) {
                winnerCapMemoCheckedRoi = true;
                const uint64_t weightedBenefit = winnerEarlyHits + winnerCapSaved * 2ull;
                if (weightedBenefit * 2ull < winnerWrites) {
                    count_cap_memo_pages();
                    capMemo.reset();
                    winnerCapMemoEnabled = false;
                    ++profCapMemoEvicts;
                }
            }
        };

        auto record_refined_loss = [&](unsigned nd, Index idx) {
            ++liveLossCount[nd];
            if (!cached[nd]) return;
            sparseBuckets[nd].push_back(idx);
            ++cachedTotal;
            if (sparseBuckets[nd].size() >= refineDenseCut) {
                cachedTotal -= sparseBuckets[nd].size();
                cached[nd] = false;
                std::vector<Index>().swap(sparseBuckets[nd]);
                return;
            }
            if (cachedTotal > refineWindowCap) {
                for (unsigned ev = kDtmPly; ev > nd; --ev) {
                    if (cached[ev] && !sparseBuckets[ev].empty()) {
                        cachedTotal -= sparseBuckets[ev].size();
                        cached[ev] = false;
                        std::vector<Index>().swap(sparseBuckets[ev]);
                        if (cachedTotal <= refineWindowCap) return;
                    }
                }
                if (cachedTotal > refineWindowCap) {
                    cachedTotal -= sparseBuckets[nd].size();
                    cached[nd] = false;
                    std::vector<Index>().swap(sparseBuckets[nd]);
                }
            }
        };

        auto commit_update = [&](Index idx, uint16_t word, int side, bool win) -> bool {
            if (word == 0xFFFFu) { maxDistance = kDtmPly + 1; return false; }
            const unsigned oldD = unsigned(dtmPlanes[side][idx] & kDtmPly);
            dtmPlanes[side][idx] = word;
            const unsigned nd = unsigned(word & kDtmPly);
            if (nd > maxDistance) maxDistance = nd;
            changed.push_back(idx);
            if (!win) {
                if (liveLossCount[oldD] > 0) --liveLossCount[oldD];
                record_refined_loss(nd, idx);
            } else {
                if (liveWinCount[oldD] > 0) --liveWinCount[oldD];
                ++liveWinCount[nd];
            }
            return true;
        };

        for (unsigned layer = 3; layer <= maxDistance; ++layer) {
            if (layer > kDtmPly) { capMemo.reset(); return false; }
            if (liveLossCount[layer] == 0 && recheckAtLayer[layer].empty()) {
                if (cached[layer]) {
                    cachedTotal -= sparseBuckets[layer].size();
                    std::vector<Index>().swap(sparseBuckets[layer]);
                    cached[layer] = false;
                }
                continue;
            }
            if (cached[layer] && sparseBuckets[layer].empty() && recheckAtLayer[layer].empty()) {
                cached[layer] = false;
                continue;
            }

            if (logProgress) {
                const auto now = RefClock::now();
                if (std::chrono::duration<double>(now - tLastLog).count() >= 5.0) {
                    const double elapsed = std::chrono::duration<double>(now - tRefStart).count();
                    std::fprintf(stderr, "[prof] dtm-ref side=%d layer=%u/%u (%.1fs)\n",
                                 winner, layer, maxDistance, elapsed);
                    std::fflush(stderr);
                    tLastLog = now;
                }
            }

            // Post-commit double-chase finalizer:
            // 1. Re-evaluate winners where dc_continues missed during the parallel snapshot wave
            //    (eliminates Jacobi order-dependent misses).
            // 2. For winners whose dc_continues jumped past `layer` (`bestQuiet > layer`) relying on
            //    a `c2` child at `layer`, verify only whether that `c2` became stale after this wave's
            //    winner commits and exposed a non-chasing tie at `freshShortest > layer` (eliminating
            //    stale-c2 +1 mirages without disturbing same-wave snapshot semantics on non-stale c2).
            auto finalize_dc = [&](int side) {
                if (!thinkDoubleChase || maxDistance > kDtmPly) return;
                const auto tDc0 = doProf ? RefClock::now() : RefClock::time_point{};
                const int opp = SingleStream ? 0 : (side ^ 1);
                constexpr uint16_t kBoth = kDtmChasing | kDtmEscaping;
                std::vector<Index> dcRetry;
                std::vector<DcLayerCand> dcLayer;
                for (int t = 0; t < threads; ++t) {
                    if (!evalDcBuf[t].empty())
                        dcRetry.insert(dcRetry.end(), evalDcBuf[t].begin(), evalDcBuf[t].end());
                    if (!evalDcLayerBuf[t].empty())
                        dcLayer.insert(dcLayer.end(),
                                       std::make_move_iterator(evalDcLayerBuf[t].begin()),
                                       std::make_move_iterator(evalDcLayerBuf[t].end()));
                }
                if (dcRetry.empty() && dcLayer.empty()) return;
                if (doProf) {
                    profDcRetryCnt += dcRetry.size();
                    profDcLayerCnt += dcLayer.size();
                }
                std::vector<Index> nextRetry;
                auto run_retry = [&]() {
                    while (!dcRetry.empty() && maxDistance <= kDtmPly) {
                        bool anyNewKBoth = false;
                        nextRetry.clear();
                        const size_t nr = dcRetry.size();
                        if (nr >= 256 && threads > 1) {
                            std::atomic<size_t> next{0};
                            parallel_workers(threads, [&](int tid) {
                                auto& u = evalUps[tid];
                                auto& dcb = evalDcBuf[tid];
                                auto& ldb = evalDcLayerBuf[tid];
                                u.clear(); dcb.clear(); ldb.clear();
                                constexpr size_t batch = 64;
                                for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < nr;) {
                                    const size_t stop = std::min(nr, start + batch);
                                    for (size_t k = start; k < stop; ++k) {
                                        uint16_t nw = 0;
                                        if (eval_one(std::true_type{}, std::false_type{}, dcRetry[k], side, layer, nullptr, nw, &dcb, &ldb))
                                            u.push_back({dcRetry[k], nw});
                                    }
                                }
                            });
                            for (int t = 0; t < threads; ++t) {
                                for (const auto& u : evalUps[t]) {
                                    if (!commit_update(u.idx, u.word, side, true)) return;
                                    if ((u.word & kBoth) == kBoth) anyNewKBoth = true;
                                }
                                if (maxDistance > kDtmPly) return;
                                if (!evalDcBuf[t].empty())
                                    nextRetry.insert(nextRetry.end(), evalDcBuf[t].begin(), evalDcBuf[t].end());
                                if (!evalDcLayerBuf[t].empty())
                                    dcLayer.insert(dcLayer.end(),
                                                   std::make_move_iterator(evalDcLayerBuf[t].begin()),
                                                   std::make_move_iterator(evalDcLayerBuf[t].end()));
                            }
                        } else {
                            for (const Index idx : dcRetry) {
                                uint16_t nw = 0;
                                if (eval_one(std::true_type{}, std::false_type{}, idx, side, layer, nullptr, nw, &nextRetry, &dcLayer)) {
                                    if (!commit_update(idx, nw, side, true)) return;
                                    if ((nw & kBoth) == kBoth) anyNewKBoth = true;
                                }
                            }
                        }
                        if (!anyNewKBoth) break;
                        dcRetry.swap(nextRetry);
                    }
                };
                if (!changed.empty() && !dcRetry.empty()) {
                    bool anyKBoth = false;
                    for (const Index ci : changed) {
                        if ((dtmPlanes[side][ci] & kBoth) == kBoth) { anyKBoth = true; break; }
                    }
                    if (anyKBoth) run_retry();
                }
                if (!dcLayer.empty() && maxDistance <= kDtmPly) {
                    std::sort(dcLayer.begin(), dcLayer.end(),
                              [](const DcLayerCand& a, const DcLayerCand& b) { return a.idx < b.idx; });
                    // Pre-commit guaranteed baseWord (>= layer+1) for all dcLayer entries first
                    // so loser_fresh_at_layer sees every same-wave winner bump deterministically
                    // regardless of thread or index order.
                    bool anyLayerKBoth = false;
                    for (const auto& cand : dcLayer) {
                        if (cand.baseWord) {
                            const unsigned curD = unsigned(dtmPlanes[side][cand.idx] & kDtmPly);
                            const unsigned baseD = unsigned(cand.baseWord & kDtmPly);
                            if (baseD > curD) {
                                if (!commit_update(cand.idx, cand.baseWord, side, true)) return;
                                if ((cand.baseWord & kBoth) == kBoth) anyLayerKBoth = true;
                            }
                        }
                    }
                    for (const auto& cand : dcLayer) {
                        bool staleMirage = false;
                        unsigned recheckL = 0;
                        const int oppColor = side ^ 1;
                        for (const auto& esc : cand.escapes) {
                            if (staleMirage) break;
                            // Check if a non-counter (non-kBoth) reply of p1 already bumped above
                            // p1Dist during this wave, superseding the counter-chase p2s.
                            {
                                RetroLayout::Position p1;
                                layout.decode_board_only(esc.p1Idx, p1);
                                layout.for_each_pseudo_quiet_pos(p1, oppColor, [&](uint8_t g1, uint8_t sl1, int, int to1) {
                                    if (staleMirage) return;
                                    const uint64_t c1 = SingleStream
                                        ? layout.quiet_child_sym_slot(p1, g1, sl1, to1)
                                        : layout.quiet_child_slot(esc.p1Idx, p1, g1, sl1, to1);
                                    if (c1 >= count) return;
                                    const uint16_t w = dtmPlanes[side][c1];
                                    if (w >= kInvalid || !(w & kDtmPly) || !(w & kDtmWin)) return;
                                    const unsigned d = unsigned(w & kDtmPly);
                                    if (d > esc.p1Dist && (w & kBoth) != kBoth) {
                                        staleMirage = true;
                                        if (d > layer && d <= kDtmPly) recheckL = d;
                                    }
                                });
                                if (staleMirage) break;
                            }
                            // Escape continues iff AT LEAST ONE counter-chase p2 still holds.
                            bool anyP2Holds = false;
                            unsigned escRecheckL = 0;
                            for (const auto& p2Rec : esc.p2s) {
                                RetroLayout::Position p2;
                                layout.decode<false>(p2Rec.p2Idx, p2);
                                bool anyStale = false;
                                unsigned freshShortest = kDtmPly + 1, freshTies = 0;
                                uint32_t freshMoves[256];
                                uint16_t freshWords[256];
                                layout.for_each_pseudo_quiet_pos(p2, side, [&](uint8_t g2, uint8_t sl2, int from2, int to2) {
                                    const uint64_t c2 = SingleStream
                                        ? layout.quiet_child_sym_slot(p2, g2, sl2, to2)
                                        : layout.quiet_child_slot(p2Rec.p2Idx, p2, g2, sl2, to2);
                                    if (c2 >= count) return;
                                    uint16_t w = dtmPlanes[opp][c2];
                                    if (w >= kInvalid || !(w & kDtmPly) || (w & kDtmWin)) return;
                                    unsigned d = unsigned(w & kDtmPly);
                                    if (d == layer) {
                                        uint16_t fw = 0;
                                        if (loser_fresh_at_layer((Index)c2, opp, layer, fw)) {
                                            anyStale = true;
                                            if (fw == 0xFFFFu) return;
                                            w = fw;
                                            d = unsigned(w & kDtmPly);
                                        }
                                    }
                                    if (d > freshShortest) return;
                                    if (d < freshShortest) { freshShortest = d; freshTies = 0; }
                                    if (freshTies < 256) {
                                        freshMoves[freshTies] = make_move(from2, to2);
                                        freshWords[freshTies] = w;
                                    }
                                    ++freshTies;
                                });
                                bool p2Holds = true;
                                if (anyStale) {
                                    bool freshAllMatch = freshTies > 0;
                                    const unsigned lim = std::min(freshTies, 256u);
                                    for (unsigned ti = 0; ti < lim && freshAllMatch; ++ti) {
                                        if ((freshWords[ti] & kBoth) != kBoth ||
                                            !p2Rec.p2Esc.overlaps(new_chase_targets(p2.board, freshMoves[ti])))
                                            freshAllMatch = false;
                                    }
                                    if (!freshAllMatch) {
                                        p2Holds = false;
                                        if (freshShortest > layer && freshShortest <= kDtmPly &&
                                            (!escRecheckL || freshShortest < escRecheckL))
                                            escRecheckL = freshShortest;
                                    }
                                }
                                if (p2Holds) {
                                    anyP2Holds = true;
                                    break;
                                }
                            }
                            if (!anyP2Holds) {
                                staleMirage = true;
                                if (escRecheckL) recheckL = escRecheckL;
                            }
                        }
                        if (!staleMirage) {
                            const unsigned curD = unsigned(dtmPlanes[side][cand.idx] & kDtmPly);
                            const unsigned newD = (cand.word == 0xFFFFu) ? (kDtmPly + 1) : unsigned(cand.word & kDtmPly);
                            if (newD > curD) {
                                if (!commit_update(cand.idx, cand.word, side, true)) return;
                                if ((cand.word & kBoth) == kBoth) anyLayerKBoth = true;
                            }
                        } else if (recheckL > layer && recheckL <= kDtmPly) {
                            recheckAtLayer[recheckL].push_back(cand.idx);
                            if (recheckL > maxDistance) maxDistance = recheckL;
                        }
                    }
                    if (anyLayerKBoth && !dcRetry.empty()) run_retry();
                }
                if (doProf) profFinDcMs += std::chrono::duration<double, std::milli>(RefClock::now() - tDc0).count();
            };

            auto eval = [&](const std::vector<Index>& work, int side, bool win) {
                const auto t0 = doProf ? RefClock::now() : RefClock::time_point{};
                changed.clear();
                const size_t n = work.size();
                if (win) maybe_alloc_cap_memo(false, n);
                uint8_t* const capMemoData = win ? capMemo.data() : nullptr;
                const bool trackDc = win && thinkDoubleChase;
                const bool trackCm = win && (doProf || winnerCapMemoEnabled);
                const size_t parThresh = win ? 256u : 1024u;
                if (n >= parThresh && threads > 1) {
                    std::atomic<size_t> next{0};
                    const size_t batch = win ? 64u : 256u;
                    parallel_workers(threads, [&](int tid) {
                        auto& u = evalUps[tid];
                        auto* const dcbPtr = trackDc ? &evalDcBuf[tid] : nullptr;
                        auto* const ldbPtr = trackDc ? &evalDcLayerBuf[tid] : nullptr;
                        auto* const cmPtr = trackCm ? &capStats[tid] : nullptr;
                        u.clear();
                        if (trackDc) { dcbPtr->clear(); ldbPtr->clear(); }
                        for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                            const size_t stop = std::min(n, start + batch);
                            for (size_t k = start; k < stop; ++k) {
                                if (k + 4 < stop) {
                                    const Index nxt = work[k + 4];
                                    prefetch_dtm_plane(dtmPlanes[side], nxt);
                                    if (capMemoData) __builtin_prefetch(capMemoData + nxt, 0, 0);
                                }
                                uint16_t nw = 0;
                                const bool ok = win
                                    ? eval_one(std::true_type{}, std::false_type{}, work[k], side, layer, nullptr, nw, dcbPtr, ldbPtr, cmPtr)
                                    : eval_one(std::false_type{}, std::false_type{}, work[k], side, layer, nullptr, nw);
                                if (ok) u.push_back({work[k], nw});
                            }
                        }
                    });
                    for (int t = 0; t < threads; ++t) {
                        for (const auto& u : evalUps[t]) {
                            if (!commit_update(u.idx, u.word, side, win)) break;
                        }
                        if (maxDistance > kDtmPly) break;
                    }
                    if (trackDc) finalize_dc(side);
                } else {
                    auto* const dcbPtr = trackDc ? &evalDcBuf[0] : nullptr;
                    auto* const ldbPtr = trackDc ? &evalDcLayerBuf[0] : nullptr;
                    auto* const cmPtr = trackCm ? &capStats[0] : nullptr;
                    if (trackDc) {
                        for (int t = 0; t < threads; ++t) {
                            evalDcBuf[t].clear();
                            evalDcLayerBuf[t].clear();
                        }
                    }
                    for (const auto i : work) {
                        uint16_t nw = 0;
                        const bool ok = win
                            ? eval_one(std::true_type{}, std::false_type{}, i, side, layer, nullptr, nw, dcbPtr, ldbPtr, cmPtr)
                            : eval_one(std::false_type{}, std::false_type{}, i, side, layer, nullptr, nw);
                        if (ok && !commit_update(i, nw, side, win)) break;
                    }
                    if (trackDc) finalize_dc(side);
                }
                if (trackCm) fold_cap_stats(false);
                if (doProf) {
                    const double ms = std::chrono::duration<double, std::milli>(RefClock::now() - t0).count();
                    if (win) profEvalWMs += ms;
                    else profEvalLMs += ms;
                }
            };

            // Direction-optimizing Fused Pull: when `changed` is large relative to the
            // remaining targets at `layer`, mark `changed` into L3-resident `seenBm` and
            // stream `dtmPlanes[side]` linearly, evaluating only positions with a quiet
            // child in `seenBm` (100% identical to propagate+eval, zero reverse DRAM scatter!).
            auto eval_fused_pull = [&](int side, bool win) {
                const auto t0 = doProf ? RefClock::now() : RefClock::time_point{};
                const size_t nSrc = changed.size();
                if (win) maybe_alloc_cap_memo(true, nSrc);
                const bool trackDc = win && thinkDoubleChase;
                const bool trackCm = win && (doProf || winnerCapMemoEnabled);
                auto* const seenPtr = seenBm.data();
                auto* const dirtyPtr = dirtyChunk.data();
                {
                    std::atomic<size_t> next{0};
                    parallel_workers(threads, [&](int) {
                        constexpr size_t batch = 2048;
                        for (size_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < nSrc;) {
                            const size_t stop = std::min(nSrc, start + batch);
                            for (size_t k = start; k < stop; ++k) {
                                const Index idx = changed[k];
                                const size_t bi = size_t(idx >> 3);
                                const uint8_t bit = uint8_t(1u << (idx & 7));
                                seenPtr[bi].fetch_or(bit, std::memory_order_relaxed);
                                const size_t ci = size_t(idx >> 12);
                                if (!dirtyPtr[ci].load(std::memory_order_relaxed))
                                    dirtyPtr[ci].store(1, std::memory_order_relaxed);
                            }
                        }
                    });
                }
                changed.clear();
                const uint8_t* const rawSeen = reinterpret_cast<const uint8_t*>(seenPtr);
                const uint8_t* const capMemoRO = win ? capMemo.data() : nullptr;
                const uint16_t winLo = (uint16_t)(kDtmWin | layer);
                const auto& arr = dtmPlanes[side];
                {
                    std::atomic<uint64_t> next{0};
                    parallel_workers(threads, [&](int tid) {
                        auto& u = evalUps[tid];
                        auto* const dcbPtr = trackDc ? &evalDcBuf[tid] : nullptr;
                        auto* const ldbPtr = trackDc ? &evalDcLayerBuf[tid] : nullptr;
                        auto* const cmPtr = trackCm ? &capStats[tid] : nullptr;
                        u.clear();
                        if (trackDc) { dcbPtr->clear(); ldbPtr->clear(); }
                        constexpr uint64_t batch = 4096;
                        for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                            const uint64_t stop = std::min(count, start + batch);
                            if (!win) {
                                for_each_plane_in_range(arr, start, stop, [&](uint64_t i, uint16_t code) {
                                    if ((code & (kDtmWin | kDtmPly)) != layer) return;
                                    uint16_t nw = 0;
                                    if (eval_one(std::false_type{}, std::true_type{}, (Index)i, side, layer, rawSeen, nw))
                                        u.push_back({(Index)i, nw});
                                });
                            } else {
                                for_each_plane_in_range(arr, start, stop, [&](uint64_t i, uint16_t code) {
                                    if (code >= kInvalid || uint16_t((code & (kDtmWin | kDtmPly)) - winLo) > 1u)
                                        return;
                                    if (capMemoRO) {
                                        const uint8_t mv = capMemoRO[i];
                                        if (mv >= 2u && mv <= 254u && unsigned(mv - 1u) * 2u <= unsigned(code & kDtmPly)) {
                                            if (cmPtr) ++cmPtr->earlyHits;
                                            return;
                                        }
                                    }
                                    uint16_t nw = 0;
                                    if (eval_one(std::true_type{}, std::true_type{}, (Index)i, side, layer, rawSeen, nw, dcbPtr, ldbPtr, cmPtr))
                                        u.push_back({(Index)i, nw});
                                });
                            }
                        }
                    });
                }
                // Clear seenBm & dirtyChunk in parallel (only dirty chunks!).
                {
                    uint8_t* const rawSeenMut = reinterpret_cast<uint8_t*>(seenPtr);
                    uint8_t* const rawDirtyMut = reinterpret_cast<uint8_t*>(dirtyPtr);
                    std::atomic<size_t> nextBlk{0};
                    parallel_workers(threads, [&](int) {
                        for (size_t blk; (blk = nextBlk.fetch_add(1, std::memory_order_relaxed)) < propNumBlocks;) {
                            const size_t cLo = (blk * numChunks) / propNumBlocks;
                            const size_t cHi = ((blk + 1) * numChunks) / propNumBlocks;
                            for (size_t c = cLo; c < cHi; ++c) {
                                if (!rawDirtyMut[c]) continue;
                                rawDirtyMut[c] = 0;
                                std::memset(rawSeenMut + c * 512, 0, 512);
                            }
                        }
                    });
                }
                for (int t = 0; t < threads; ++t) {
                    for (const auto& u : evalUps[t]) {
                        if (!commit_update(u.idx, u.word, side, win)) break;
                    }
                    if (maxDistance > kDtmPly) break;
                }
                if (trackDc) finalize_dc(side);
                if (trackCm) fold_cap_stats(true);
                if (doProf) {
                    const double ms = std::chrono::duration<double, std::milli>(RefClock::now() - t0).count();
                    if (win) profPullWMs += ms;
                    else profPullLMs += ms;
                    ++profPullWaves;
                }
            };

            if (liveLossCount[layer] == 0) {
                if (cached[layer]) {
                    cachedTotal -= sparseBuckets[layer].size();
                    std::vector<Index>().swap(sparseBuckets[layer]);
                    cached[layer] = false;
                }
                changed.clear();
            } else if (!cached[layer] && liveLossCount[layer] >= refineDenseCut) {
                // Dense layer: parallel linear scan of dtmPlanes[loser] (zero bucket memory!).
                const auto t0 = doProf ? RefClock::now() : RefClock::time_point{};
                changed.clear();
                std::atomic<uint64_t> next{0};
                const auto& arr = dtmPlanes[loser];
                parallel_workers(threads, [&](int tid) {
                    auto& u = evalUps[tid];
                    u.clear();
                    constexpr uint64_t batch = 4096;
                    for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                        const uint64_t stop = std::min(count, start + batch);
                        for_each_plane_in_range(arr, start, stop, [&](uint64_t i, uint16_t code) {
                            if ((code & (kDtmWin | kDtmPly)) != layer) return;
                            uint16_t nw = 0;
                            if (eval_one(std::false_type{}, std::false_type{}, (Index)i, loser, layer, nullptr, nw))
                                u.push_back({(Index)i, nw});
                        });
                    }
                });
                for (int t = 0; t < threads; ++t) {
                    for (const auto& u : evalUps[t]) {
                        if (!commit_update(u.idx, u.word, loser, false)) break;
                    }
                    if (maxDistance > kDtmPly) break;
                }
                if (doProf) {
                    profEvalLMs += std::chrono::duration<double, std::milli>(RefClock::now() - t0).count();
                    ++profDenseLayers;
                    ++profFullScans;
                }
            } else {
                if (!cached[layer]) {
                    // Single parallel scan to populate a bounded window of upcoming sparse layers!
                    const auto t0 = doProf ? RefClock::now() : RefClock::time_point{};
                    std::vector<uint8_t> wantFill(kDtmPly + 1, 0);
                    uint64_t acc = cachedTotal;
                    for (unsigned d = layer; d <= maxDistance && d <= kDtmPly; ++d) {
                        if (cached[d] || liveLossCount[d] == 0 || liveLossCount[d] >= refineDenseCut) continue;
                        if (d > layer && acc + liveLossCount[d] > refineWindowCap) break;
                        wantFill[d] = 1;
                        acc += liveLossCount[d];
                        sparseBuckets[d].reserve((size_t)liveLossCount[d]);
                    }
                    struct LocFill {
                        std::vector<std::vector<Index>> b;
                        LocFill() : b(kDtmPly + 1) {}
                    };
                    std::vector<LocFill> fills(threads);
                    std::atomic<uint64_t> next{0};
                    const auto& arr = dtmPlanes[loser];
                    parallel_workers(threads, [&](int tid) {
                        auto& fb = fills[tid].b;
                        constexpr uint64_t batch = 8192;
                        for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                            const uint64_t stop = std::min(count, start + batch);
                            for_each_plane_in_range(arr, start, stop, [&](uint64_t i, uint16_t code) {
                                if (!relevant(code, false)) return;
                                const unsigned d = unsigned(code & kDtmPly);
                                if (d <= kDtmPly && wantFill[d]) fb[d].push_back((Index)i);
                            });
                        }
                    });
                    for (unsigned d = layer; d <= kDtmPly; ++d) {
                        if (!wantFill[d]) continue;
                        for (int t = 0; t < threads; ++t) {
                            if (!fills[t].b[d].empty())
                                sparseBuckets[d].insert(sparseBuckets[d].end(),
                                                        fills[t].b[d].begin(), fills[t].b[d].end());
                        }
                        cachedTotal += sparseBuckets[d].size();
                        cached[d] = true;
                    }
                    if (doProf) {
                        profScanMs += std::chrono::duration<double, std::milli>(RefClock::now() - t0).count();
                        ++profFullScans;
                    }
                }
                auto& bucket = sparseBuckets[layer];
                cachedTotal -= bucket.size();
                cached[layer] = false;
                std::sort(bucket.begin(), bucket.end());
                bucket.erase(std::unique(bucket.begin(), bucket.end()), bucket.end());
                eval(bucket, loser, false);
                std::vector<Index>().swap(bucket);
            }

            const uint64_t pullMinChanged = std::max<uint64_t>(8192ull, count / 2048ull);
            auto run_loser_wave = [&]() {
                const uint64_t lossTargets = liveLossCount[layer];
                if (!lossTargets) {
                    if (doProf) ++profZeroSkips;
                    changed.clear();
                    return;
                }
                if (allowFusedPull && pullMult > 0 && threads > 1 &&
                    changed.size() >= pullMinChanged &&
                    uint64_t(changed.size()) * pullMult >= lossTargets) {
                    eval_fused_pull(loser, false);
                } else {
                    if (doProf) ++profPushWaves;
                    propagate(changed, loser, false, layer, pending);
                    eval(pending, loser, false);
                }
            };

            for (;;) {
                while (!changed.empty() && maxDistance <= kDtmPly) {
                    const uint64_t winTargets = liveWinCount[layer] + (layer < kDtmPly ? liveWinCount[layer + 1] : 0);
                    if (!winTargets) {
                        if (doProf) ++profZeroSkips;
                        break;
                    }
                    if (allowFusedPull && pullMult > 0 && threads > 1 &&
                        changed.size() >= pullMinChanged &&
                        uint64_t(changed.size()) * pullMult >= winTargets) {
                        eval_fused_pull(winner, true);
                    } else {
                        if (doProf) ++profPushWaves;
                        propagate(changed, winner, true, layer, pending);
                        eval(pending, winner, true);
                    }
                    if (changed.empty() || maxDistance > kDtmPly) break;
                    run_loser_wave();
                }
                if (recheckAtLayer[layer].empty() || maxDistance > kDtmPly) break;
                std::vector<Index> recheckWork;
                recheckWork.swap(recheckAtLayer[layer]);
                std::sort(recheckWork.begin(), recheckWork.end());
                recheckWork.erase(std::unique(recheckWork.begin(), recheckWork.end()), recheckWork.end());
                eval(recheckWork, winner, true);
                if (changed.empty() || maxDistance > kDtmPly) break;
                run_loser_wave();
            }
            if (maxDistance > kDtmPly) { capMemo.reset(); return false; }
        }
        count_cap_memo_pages();
        capMemo.reset();
        for (auto& v : propBlkOut) std::vector<Index>().swap(v);
        for (auto& v : evalUps) std::vector<RefUp>().swap(v);
        for (auto& v : evalDcBuf) std::vector<Index>().swap(v);
        for (auto& v : evalDcLayerBuf) std::vector<DcLayerCand>().swap(v);
    }
    if (doProf) {
        std::fprintf(stderr,
                     "[prof] dtm-ref-split scan=%.1fms propGen=%.1fms propExt=%.1fms evalL=%.1fms evalW=%.1fms pullL=%.1fms pullW=%.1fms finDc=%.1fms(r=%llu,l=%llu) pull=%llu push=%llu zskip=%llu fullScans=%llu dense=%llu capMemo=%d(a=%llu,e=%llu,pg=%llu,hit=%llu,sav=%llu,scan=%llu,wr=%llu)\n",
                     profScanMs, profPropGenMs, profPropExtMs, profEvalLMs, profEvalWMs,
                     profPullLMs, profPullWMs, profFinDcMs,
                     (unsigned long long)profDcRetryCnt, (unsigned long long)profDcLayerCnt,
                     (unsigned long long)profPullWaves, (unsigned long long)profPushWaves,
                     (unsigned long long)profZeroSkips,
                     (unsigned long long)profFullScans, (unsigned long long)profDenseLayers,
                     allowCapMemo ? 1 : 0,
                     (unsigned long long)profCapMemoAllocs, (unsigned long long)profCapMemoEvicts,
                     (unsigned long long)profCapMemoPages, (unsigned long long)profCapMemoHits,
                     (unsigned long long)profCapMemoSaved, (unsigned long long)profCapMemoScans,
                     (unsigned long long)profCapMemoWrites);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Parallel DTC & DTM statistics + 2-bit WDL derivation
// Handles symmetric single-stream by deriving stream 1 stats via flip_index().
// ---------------------------------------------------------------------------
template<class Plane, class ValidFn>
void compute_dtc_stats_and_wdl(const RetroLayout& layout,
                               ValidFn&& isValid,
                               const Plane (&dtc)[2],
                               LargeBuf<uint8_t> (&wdl)[2],
                               bool repRules, uint8_t dtcLoop, bool dtcExpand127,
                               int threads, StatBlock& st) {
    constexpr bool kIndexed = std::is_same_v<std::decay_t<Plane>, DtmPlaneView<true>>;
    const uint64_t count = layout.count;
    const bool sym = layout.symmetric;
    const uint16_t distMask = dtcExpand127 ? 0x1FFu : (repRules ? 0x3FFu : 0x7FFu);
    const size_t wdlBytes = (size_t)((count + 3) / 4);
    const unsigned wdlStreams = sym ? 1u : 2u;
    for (unsigned s = 0; s < wdlStreams; ++s) wdl[s].allocate(wdlBytes, true);

    st = {};
    for (int s = 0; s < 2; ++s) {
        struct Partial {
            uint64_t lw = 0, norm = 0, zero = 0, inv = 0;
            uint16_t maxD = 0;
            uint64_t maxIdx = 0;
        };
        std::vector<Partial> parts(threads);
        // 4096-aligned chunks guarantee non-overlapping packed WDL bytes across workers.
        const uint64_t nChunks = (count + 4095) / 4096;
        std::atomic<uint64_t> next{0};
        const bool deriveFromFlip = sym && s == 1;
        const int srcStream = deriveFromFlip ? 0 : s;
        parallel_workers(threads, [&](int tid) {
            auto& P = parts[tid];
            const auto& dPlane = dtc[srcStream];
            uint8_t* wArr = deriveFromFlip ? nullptr : wdl[s].data();
            auto accum_valid = [&](uint64_t i, uint16_t rawWord) {
                uint8_t w = 0;
                const uint16_t d = (uint16_t)(rawWord & distMask);
                if (d && !(d & 1u)) {
                    w = 2;
                    ++P.lw;
                    if (d > P.maxD || (d == P.maxD && i < P.maxIdx)) { P.maxD = d; P.maxIdx = i; }
                } else if (d) {
                    w = 1;
                    ++P.norm;
                } else {
                    ++P.zero;
                }
                if (wArr && w) wArr[i >> 2] |= (uint8_t)(w << ((i & 3) * 2));
            };
            for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                const uint64_t lo = c * 4096;
                const uint64_t hi = std::min(count, lo + 4096);
                if constexpr (kIndexed) {
                    if (!deriveFromFlip) {
                        uint64_t validCnt = 0;
                        dPlane.for_each_in_range(lo, hi, [&](uint64_t i, uint16_t rawWord) {
                            ++validCnt;
                            accum_valid(i, rawWord);
                        });
                        P.inv += (hi - lo) - validCnt;
                        continue;
                    }
                }
                for (uint64_t i = lo; i < hi; ++i) {
                    const uint64_t srcIdx = deriveFromFlip ? layout.flip_index(i) : i;
                    if (!isValid(srcStream, srcIdx)) {
                        ++P.inv;
                    } else {
                        accum_valid(i, dPlane[srcIdx]);
                    }
                }
            }
        });
        uint16_t maxD = 0;
        uint64_t maxIdx = 0;
        for (const auto& P : parts) {
            st.longwinCount[s] += P.lw;
            st.normalCount[s] += P.norm;
            st.zeroCount[s] += P.zero;
            st.invalidCount[s] += P.inv;
            if (P.maxD > maxD || (P.maxD == maxD && P.maxD > 0 && P.maxIdx < maxIdx)) {
                maxD = P.maxD; maxIdx = P.maxIdx;
            }
        }
        st.maxDistance[s] = (uint16_t)(maxD && !(sym && s == 1) ? maxD - 1 : maxD);
        st.maxIdx[s] = maxIdx;
        if (maxD && !(sym && s == 1)) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx, p);
            st.text[s] = format_info_board_text(p.board, s);
        }
    }
    st.sideFlag[0] = st.sideFlag[1] = dtcLoop;
}

template<class ReadWord>
void compute_dtc_stats_from_sentinel(const RetroLayout& layout,
                                     ReadWord&& readWord,
                                     int threads, StatBlock& st) {
    const uint64_t count = layout.count;
    const bool sym = layout.symmetric;
    st = {};
    for (int s = 0; s < 2; ++s) {
        struct Partial {
            uint64_t lw = 0, norm = 0, zero = 0, inv = 0;
            uint16_t maxD = 0;
            uint64_t maxIdx = 0;
        };
        std::vector<Partial> parts(threads);
        const uint64_t nChunks = (count + 4095) / 4096;
        std::atomic<uint64_t> next{0};
        const bool deriveFromFlip = sym && s == 1;
        const int srcStream = deriveFromFlip ? 0 : s;
        parallel_workers(threads, [&](int tid) {
            auto& P = parts[tid];
            for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                const uint64_t lo = c * 4096;
                const uint64_t hi = std::min(count, lo + 4096);
                for (uint64_t i = lo; i < hi; ++i) {
                    const uint64_t srcIdx = deriveFromFlip ? layout.flip_index(i) : i;
                    const uint16_t raw = readWord(srcStream, srcIdx);
                    if (raw == 0xFFFFu) {
                        ++P.inv;
                    } else if (raw == 0u) {
                        ++P.zero;
                    } else if (!(raw & 1u)) {
                        ++P.lw;
                        if (raw > P.maxD || (raw == P.maxD && i < P.maxIdx)) { P.maxD = raw; P.maxIdx = i; }
                    } else {
                        ++P.norm;
                    }
                }
            }
        });
        uint16_t maxD = 0;
        uint64_t maxIdx = 0;
        for (const auto& P : parts) {
            st.longwinCount[s] += P.lw;
            st.normalCount[s] += P.norm;
            st.zeroCount[s] += P.zero;
            st.invalidCount[s] += P.inv;
            if (P.maxD > maxD || (P.maxD == maxD && P.maxD > 0 && P.maxIdx < maxIdx)) {
                maxD = P.maxD; maxIdx = P.maxIdx;
            }
        }
        st.maxDistance[s] = (uint16_t)(maxD && !(sym && s == 1) ? maxD - 1 : maxD);
        st.maxIdx[s] = maxIdx;
        if (maxD && !(sym && s == 1)) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx, p);
            st.text[s] = format_info_board_text(p.board, s);
        }
    }
    st.sideFlag[0] = st.sideFlag[1] = 0;
}

void compute_dtm_stats(const RetroLayout& layout,
                       const LargeBuf<uint8_t> (&valid)[2],
                       const LargeBuf<uint16_t> (&dtm)[2],
                       int threads, StatBlock& st, bool* canNarrowOut = nullptr) {
    const uint64_t count = layout.count;
    const bool sym = layout.symmetric;
    st = {};
    bool canNarrowAll = true;
    for (int s = 0; s < 2; ++s) {
        struct Partial {
            uint64_t lw = 0, norm = 0, zero = 0, inv = 0;
            uint16_t maxD = 0;
            uint64_t maxIdx = 0;
            bool canNarrow = true;
        };
        std::vector<Partial> parts(threads);
        const uint64_t nChunks = (count + 4095) / 4096;
        std::atomic<uint64_t> next{0};
        const bool deriveFromFlip = sym && s == 1;
        parallel_workers(threads, [&](int tid) {
            auto& P = parts[tid];
            const uint8_t* vArr = valid[deriveFromFlip ? 0 : s].data();
            const uint16_t* dArr = dtm[deriveFromFlip ? 0 : s].data();
            for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                const uint64_t lo = c * 4096;
                const uint64_t hi = std::min(count, lo + 4096);
                for (uint64_t i = lo; i < hi; ++i) {
                    const uint64_t srcIdx = deriveFromFlip ? layout.flip_index(i) : i;
                    if (!bm_get(vArr, srcIdx)) { ++P.inv; continue; }
                    const uint16_t cval = dArr[srcIdx];
                    if (cval == 0) { ++P.zero; continue; }
                    if ((cval & ~0x087Fu) || cval == 0x0800u) P.canNarrow = false;
                    const uint16_t d = (uint16_t)(cval & 0x7FFu);
                    if (cval & 0x800u) {
                        ++P.lw;
                        if (d > P.maxD || (d == P.maxD && i < P.maxIdx)) { P.maxD = d; P.maxIdx = i; }
                    } else {
                        ++P.norm;
                    }
                }
            }
        });
        uint16_t maxD = 0;
        uint64_t maxIdx = 0;
        for (const auto& P : parts) {
            st.longwinCount[s] += P.lw;
            st.normalCount[s] += P.norm;
            st.zeroCount[s] += P.zero;
            st.invalidCount[s] += P.inv;
            if (!P.canNarrow) canNarrowAll = false;
            if (P.maxD > maxD || (P.maxD == maxD && P.maxD > 0 && P.maxIdx < maxIdx)) {
                maxD = P.maxD; maxIdx = P.maxIdx;
            }
        }
        st.maxDistance[s] = maxD;
        st.maxIdx[s] = maxIdx;
        if (maxD) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx, p);
            st.text[s] = format_info_board_text(p.board, s);
        }
    }
    if (canNarrowOut) *canNarrowOut = canNarrowAll;
}

// ---------------------------------------------------------------------------
// Backend A driver: Compact in-memory solver + streaming container writer
// ---------------------------------------------------------------------------
template<class Index, bool SingleStream>
bool run_backend_a(const MaterialSignature& sig, const RankConfig& cfg,
                   const GenConfig& genCfg, DepStore& deps, int parentRefs,
                   uint64_t solveBudgetBytes,
                   bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                   std::string& errOut) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const uint64_t count = cfg.logicalEntryCount;
    const bool sym = SingleStream;
    const unsigned streamCount = sym ? 1u : 2u;
    const std::string name = material_name(sig);
    const int threads = (int)std::min<uint64_t>(std::max(1, genCfg.threads), (count + 1023) / 1024);
    const bool repRules = has_repetition_rules_sig(sig);
    const bool needDtm = genCfg.want_dtm() || (parentRefs > 0);
    const uint64_t totalHashBytes = genCfg.hashMB * (1024ull * 1024ull);

    RetroLayout layout(cfg, sym);
    CaptureTarget capTargets[16];
    build_capture_targets(sig, deps, threads, capTargets, /*wdlOnly=*/!needDtm);

    auto fast_capture = [&](uint8_t piece, int childStream,
                            const RetroLayout::Position& pos, int from, int to) -> uint16_t {
        const auto& ct = capTargets[piece];
        if (ct.isKing) return 1;
        if (!ct.dep) return 0xFFFFu;
        return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
    };

    const size_t bmBytes = (size_t)((count + 7) / 8);
    LargeBuf<uint8_t> valid[2];
    // Allocate valid[0..1] lazily after rankedDtc is decided (skipped when rankedDtc && !packInvalidDist).

    constexpr uint64_t kSeedMacro = 65536;
    const bool diskCapture = has_disk_capture_target(capTargets);
    const char* capturePrefetch = std::getenv("XQ_CAPTURE_PREFETCH");
    const bool prefetchCaptures = count >= (1ull << 20) && capturePrefetch &&
        std::strcmp(capturePrefetch, "1") == 0 &&
        std::any_of(capTargets, capTargets + 16, [](const CaptureTarget& target) {
            return target.dep && target.dep->inRam && target.dep->ram_bytes() >= (4ull << 20);
        });
    const bool forceSeedCache = std::getenv("XQ_CAPTURE_SEED_CACHE") != nullptr;
    const bool useBatchCap = diskCapture || (forceSeedCache && needDtm && !repRules);
    const std::string seedCachePath = genCfg.tmpDir + "/cap_seed_" + name + ".tmp";
    struct SeedCache {
        const std::string& path;
        FILE* file = nullptr;
        void close() {
            if (!file) return;
            std::fclose(file);
            file = nullptr;
            std::remove(path.c_str());
        }
        ~SeedCache() { close(); }
    } seedCache{seedCachePath};
    if (needDtm && !repRules && useBatchCap && (forceSeedCache || count >= (1ull << 20)) &&
        count <= get_dir_free_bytes(genCfg.tmpDir) / (4 * kStreams) &&
        (!genCfg.tmpLimitMB || count / (1ull << 20) < genCfg.tmpLimitMB / (4 * kStreams))) {
        seedCache.file = std::fopen(seedCachePath.c_str(), "w+b");
    }
    // Dual-seeding keeps dtmInit (2*s*N) + quietInit (1*s*N) alongside DTC code_ (2*s*N)
    // = 5*s*N (+ ~0.5*s*N bucket headroom -> 5.5*s*N). Only enable when DTM is actually
    // needed AND the per-table solve budget (after DepStore reserve) comfortably covers it!
    const uint64_t dualSeedNeed = (count <= UINT64_MAX / (uint64_t(kStreams) * 11ull))
        ? ((count * uint64_t(kStreams) * 11ull + 1ull) / 2ull)
        : UINT64_MAX;
    const uint64_t effSolveBudget = solveBudgetBytes ? solveBudgetBytes : totalHashBytes;
    const bool forceRankedDtm = env_flag_enabled("XQ_RANKED_DTM");
    bool dualSeed = needDtm && !repRules && !useBatchCap && !forceRankedDtm && (dualSeedNeed <= effSolveBudget);
    bool rankedDtm = false;
    bool rankedRepDtm = false;
    LargeBuf<uint8_t> dtmWdl[2];
    PositionRank dtmRank[2], lossRank[2];
    auto dtm_class = [&](int s, uint64_t i) { return wdl_get2(dtmWdl[s].data(), i); };

    LargeBuf<uint16_t> dtmInit[2];
    LargeBuf<uint8_t> quietInit[2];
    if (dualSeed) {
        bool allocOk = true;
        for (int s = 0; s < kStreams; ++s) {
            if (!dtmInit[s].allocate((size_t)count, false) ||
                !quietInit[s].allocate((size_t)count, false)) {
                allocOk = false;
                break;
            }
        }
        if (!allocOk) {
            dualSeed = false;
            dtmInit[0].reset(); dtmInit[1].reset();
            quietInit[0].reset(); quietInit[1].reset();
        }
    }

    auto seed_pass = [&](CompactBuckets<Index, SingleStream>& buckets, bool forDtm, bool saveDtmInit, bool buildValid) -> bool {
        const auto& g = retro_geo();
        std::atomic<bool> overflow{false};
        const bool canOdometer = (layout.activeCount >= 2 && layout.group[layout.activeGroups[0]].stride == 1);

        if (useBatchCap && !saveDtmInit) {
            // Batched sorted capture probing for disk-backed LZ4 dependencies:
            // collects capture queries in 65536-position macro-batches, resolves
            // them in sorted block order via DepStore::probe_batch() (~100% cache hit!).
            constexpr uint64_t kMacro = kSeedMacro;
            std::vector<uint8_t> seedRaw, seedCompressed;
            std::vector<BatchCaptureResolver::SlotSummary> slots(size_t(kMacro) * kStreams);
            std::vector<BatchCaptureResolver> resolvers(threads);

            for (uint64_t macroLo = 0; macroLo < count; macroLo += kMacro) {
                const bool cacheSeeds = seedCache.file && !forDtm;
                const bool probeDistances = forDtm || cacheSeeds;
                const uint64_t macroHi = std::min(count, macroLo + kMacro);
                const uint64_t macroLen = macroHi - macroLo;
                std::atomic<uint64_t> next{0};
                parallel_workers(threads, [&](int tid) {
                    auto& res = resolvers[tid];
                    res.clear();
                    auto eval_batch_pos = [&](uint64_t rel, uint64_t i, const RetroLayout::Position& p) {
                        const auto& b = p.board;
                        const bool face =
                            (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                            !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                        for (int s = 0; s < kStreams; ++s) {
                            const uint32_t slotId = (uint32_t)(rel * kStreams + s);
                            auto& ss = slots[slotId];
                            ss = {};
                            if ((rankedDtm && !(dtm_class(s, i) == 1 || dtm_class(s, i) == 2)) ||
                                face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                                ss.invalid = 1;
                                continue;
                            }
                            if (buildValid) bm_set(valid[s].data(), i);
                            layout.for_each_legal_move(
                                p, s,
                                [&](uint8_t cap, int from, int to) {
                                    const auto& ct = capTargets[cap];
                                    if (ct.isKing) {
                                        const uint16_t d = 2u;
                                        if (!ss.shortest || d < ss.shortest) ss.shortest = d;
                                    } else if (!ct.dep) {
                                        ss.blocked = 1;
                                    } else if (ct.dep->inRam) {
                                        const uint16_t code = deps.probe_capture(*ct.dep, s ^ 1, ct.flipped, layout, p, from, to);
                                        if (code == 0 || code == kBlocked) ss.blocked = 1;
                                        else if (code & kWin) {
                                            if (probeDistances) ss.longest = std::max(ss.longest, uint16_t(code & kDistance));
                                        } else {
                                            const uint16_t d = probeDistances ? (uint16_t)((code & kDistance) + 1) : 2u;
                                            if (!ss.shortest || d < ss.shortest) ss.shortest = d;
                                        }
                                    } else {
                                        const bool finalFlip = ct.flipped ^ (ct.dep->symmetric && (((s ^ 1) ^ (ct.flipped ? 1 : 0)) == 1));
                                        const int finalStream = ct.dep->symmetric ? 0 : ((s ^ 1) ^ (ct.flipped ? 1 : 0));
                                        uint64_t cidx = 0;
                                        if (layout.capture_child_index(p, from, to, ct.dep->cfg, finalFlip, cidx)) {
                                            res.queues[cap][finalStream].push_back({slotId, cidx});
                                        } else ss.blocked = 1;
                                    }
                                },
                                [&](uint8_t grp, uint8_t slot, int, int to) {
                                    const auto& gr = layout.group[grp];
                                    if (gr.moves[(size_t(p.rank[grp]) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                        ss.blocked = 1;
                                    else ++ss.quiet;
                                });
                        }
                    };
                    auto mark_batch_invalid = [&](uint64_t rel) {
                        for (int s = 0; s < kStreams; ++s) {
                            auto& ss = slots[(size_t)(rel * kStreams + s)];
                            ss = {};
                            ss.invalid = 1;
                        }
                    };

                    constexpr uint64_t chunk = 1024;
                    for (uint64_t relLo; (relLo = next.fetch_add(chunk, std::memory_order_relaxed)) < macroLen;) {
                        const uint64_t relHi = std::min(macroLen, relLo + chunk);
                        if (canOdometer) {
                            const uint8_t g0 = layout.activeGroups[0];
                            const auto& gr0 = layout.group[g0];
                            const uint64_t r0Radix = gr0.radix;
                            const uint8_t n0 = gr0.pieceCount;
                            uint64_t rel = relLo;
                            while (rel < relHi) {
                                uint64_t r0Start = 0;
                                const uint64_t outerIdx = gr0.radixDiv.divmod(macroLo + rel, r0Start);
                                const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, relHi - rel);
                                RetroLayout::Position p;
                                if (!layout.decode_outer<true>(outerIdx, p)) {
                                    for (uint64_t u = 0; u < runLen; ++u) mark_batch_invalid(rel + u);
                                    rel += runLen;
                                    continue;
                                }
                                const Squares outerOcc = p.occupied;
                                const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                                const uint8_t outerAtk0 = p.attackCount[0], outerAtk1 = p.attackCount[1];
                                for (uint64_t u = 0; u < runLen; ++u, ++rel) {
                                    const uint16_t r0 = (uint16_t)(r0Start + u);
                                    const uint8_t* sqs0 = gr0.sqs[r0].sq;
                                    bool collide = false;
                                    for (uint8_t k = 0; k < n0; ++k) {
                                        if (p.board.sq[sqs0[k]]) { collide = true; break; }
                                    }
                                    if (collide) { mark_batch_invalid(rel); continue; }
                                    p.rank[g0] = r0;
                                    for (uint8_t k = 0; k < n0; ++k) {
                                        const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                        p.board.sq[sq] = code;
                                        p.occupied.toggle(sq);
                                        const uint8_t t = piece_type(code);
                                        const int side = side_of(code);
                                        if (t == QK) p.board.kingPos[side] = (int8_t)sq;
                                        else if (t <= QC || t == QP) p.attackers[side][p.attackCount[side]++] = sq;
                                    }
                                    eval_batch_pos(rel, macroLo + rel, p);
                                    for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                                    p.occupied = outerOcc;
                                    p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                                    p.attackCount[0] = outerAtk0; p.attackCount[1] = outerAtk1;
                                }
                            }
                        } else {
                            for (uint64_t rel = relLo; rel < relHi; ++rel) {
                                const uint64_t i = macroLo + rel;
                                RetroLayout::Position p;
                                if (!layout.decode<true>(i, p)) { mark_batch_invalid(rel); continue; }
                                eval_batch_pos(rel, i, p);
                            }
                        }
                    }
                });
                // Resolve per-thread capture queues in parallel across (depTable, stream) tasks!
                BatchCaptureResolver::resolve_parallel(resolvers, capTargets, deps, probeDistances, slots.data(), threads);
                if (cacheSeeds) {
                    const size_t entries = size_t(macroLen * kStreams);
                    seedRaw.resize(3 * entries);
                    seedCompressed.resize(lz4_fast_compress_bound(seedRaw.size()));
                    for (size_t i = 0; i < entries; ++i) {
                        const auto& ss = slots[i];
                        const RetroSeed rs{ss.quiet, ss.shortest, ss.longest, ss.blocked != 0};
                        const bool overflowed = rs.shortest > kDistance || (!rs.quiet && rs.longest == kDistance);
                        if (!ss.invalid && overflowed) overflow.store(true, std::memory_order_relaxed);
                        const uint16_t word = ss.invalid ? uint16_t(kInvalid) : rs.code(true);
                        seedRaw[3 * i] = uint8_t(word);
                        seedRaw[3 * i + 1] = uint8_t(word >> 8);
                        seedRaw[3 * i + 2] = ss.invalid ? 0xFFu : rs.deg();
                    }
                    const size_t encoded = lz4_fast_compress(seedRaw.data(), seedRaw.size(),
                                                           seedCompressed.data(), seedCompressed.size());
                    const bool useCompressed = encoded && encoded < seedRaw.size();
                    const uint32_t len = uint32_t(useCompressed ? encoded : seedRaw.size());
                    const auto* bytes = useCompressed ? seedCompressed.data() : seedRaw.data();
                    if (std::fwrite(&len, sizeof(len), 1, seedCache.file) != 1 ||
                        std::fwrite(bytes, 1, len, seedCache.file) != len) seedCache.close();
                }

                // Emit resolved seeds into CompactBuckets
                std::atomic<uint64_t> nextEmit{0};
                parallel_workers(threads, [&](int tid) {
                    constexpr uint64_t chunk = 4096;
                    for (uint64_t relLo; (relLo = nextEmit.fetch_add(chunk, std::memory_order_relaxed)) < macroLen;) {
                        const uint64_t relHi = std::min(macroLen, relLo + chunk);
                        for (uint64_t rel = relLo; rel < relHi; ++rel) {
                            const Index i = (Index)(macroLo + rel);
                            for (int s = 0; s < kStreams; ++s) {
                                const auto& ss = slots[(size_t)(rel * kStreams + s)];
                                if (ss.invalid) { buckets.seed(tid, s, i, (uint16_t)kInvalid, 0xFFu); continue; }
                                RetroSeed rs;
                                rs.quiet = ss.quiet; rs.shortest = ss.shortest;
                                rs.longest = ss.longest; rs.blocked = ss.blocked != 0;
                                if (!repRules && (rs.shortest > kDistance || (!rs.quiet && rs.longest == kDistance))) {
                                    overflow.store(true, std::memory_order_relaxed);
                                    rs.blocked = true; rs.shortest = 0;
                                }
                                buckets.seed(tid, s, i, rs.code(forDtm), rs.deg());
                            }
                        }
                    }
                });
            }
            return !overflow.load(std::memory_order_relaxed);
        }

        if (!prefetchCaptures && !rankedDtm && !buckets.is_ranked()) {
            // Fast default seeding path: zero PendingSeed/prefetch bookkeeping, zero ranked
            // slot indirection, and minimal register pressure inside `for_each_legal_move`.
            const bool needDist = forDtm || saveDtmInit;
            std::atomic<uint64_t> next{0};
            parallel_workers(threads, [&](int tid) {
                auto mark_invalid = [&](Index i) {
                    for (int s = 0; s < kStreams; ++s) {
                        buckets.seed_dense(tid, s, i, (uint16_t)kInvalid, 0xFFu);
                        if (saveDtmInit) { dtmInit[s][i] = (uint16_t)kInvalid; quietInit[s][i] = 0xFFu; }
                    }
                };
                auto eval_pos = [&](Index i, const RetroLayout::Position& p) {
                    const auto& b = p.board;
                    const bool face =
                        (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                        !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                    for (int s = 0; s < kStreams; ++s) {
                        if (face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                            buckets.seed_dense(tid, s, i, (uint16_t)kInvalid, 0xFFu);
                            if (saveDtmInit) { dtmInit[s][i] = (uint16_t)kInvalid; quietInit[s][i] = 0xFFu; }
                            continue;
                        }
                        if (buildValid) bm_set(valid[s].data(), i);
                        RetroSeed seed;
                        if (!needDist) {
                            layout.for_each_legal_move(
                                p, s,
                                [&](uint8_t cap, int from, int to) -> bool {
                                    const uint16_t code = fast_capture(cap, s ^ 1, p, from, to);
                                    if (code == 0 || code == kBlocked) seed.blocked = true;
                                    else if (!(code & kWin)) {
                                        seed.shortest = 2u;
                                        return false; // First winning capture fixes DTC seed to (kWin|2, deg=0xFF)
                                    }
                                    return true;
                                },
                                [&](uint8_t grp, uint8_t slot, int, int to) {
                                    const auto& gr = layout.group[grp];
                                    if (gr.moves[(size_t(p.rank[grp]) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                        seed.blocked = true;
                                    else ++seed.quiet;
                                });
                        } else {
                            layout.for_each_legal_move(
                                p, s,
                                [&](uint8_t cap, int from, int to) {
                                    const uint16_t code = fast_capture(cap, s ^ 1, p, from, to);
                                    if (code == 0 || code == kBlocked) seed.blocked = true;
                                    else if (code & kWin) {
                                        seed.longest = std::max(seed.longest, uint16_t(code & kDistance));
                                    } else {
                                        const uint16_t distance = uint16_t((code & kDistance) + 1);
                                        if (!seed.shortest || distance < seed.shortest) seed.shortest = distance;
                                    }
                                },
                                [&](uint8_t grp, uint8_t slot, int, int to) {
                                    const auto& gr = layout.group[grp];
                                    if (gr.moves[(size_t(p.rank[grp]) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                        seed.blocked = true;
                                    else ++seed.quiet;
                                });
                        }
                        if (!repRules && (seed.shortest > kDistance || (!seed.quiet && seed.longest == kDistance))) {
                            overflow.store(true, std::memory_order_relaxed);
                            seed.blocked = true;
                            seed.shortest = 0;
                        }
                        buckets.seed_dense(tid, s, i, seed.code(forDtm), seed.deg());
                        if (saveDtmInit) {
                            dtmInit[s][i] = seed.code(true);
                            quietInit[s][i] = seed.deg();
                        }
                    }
                };

                constexpr uint64_t batch = 1024;
                for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                    const uint64_t stop = std::min(count, start + batch);
                    if (canOdometer) {
                        const uint8_t g0 = layout.activeGroups[0];
                        const auto& gr0 = layout.group[g0];
                        const uint64_t r0Radix = gr0.radix;
                        const uint8_t n0 = gr0.pieceCount;
                        uint64_t curIdx = start;
                        while (curIdx < stop) {
                            uint64_t r0Start = 0;
                            const uint64_t outerIdx = gr0.radixDiv.divmod(curIdx, r0Start);
                            const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, stop - curIdx);
                            RetroLayout::Position p;
                            if (!layout.decode_outer<true>(outerIdx, p)) {
                                for (uint64_t u = 0; u < runLen; ++u) mark_invalid((Index)(curIdx + u));
                                curIdx += runLen;
                                continue;
                            }
                            const Squares outerOcc = p.occupied;
                            const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                            const uint8_t outerAtk0 = p.attackCount[0], outerAtk1 = p.attackCount[1];
                            for (uint64_t u = 0; u < runLen; ++u, ++curIdx) {
                                const uint16_t r0 = (uint16_t)(r0Start + u);
                                const uint8_t* sqs0 = gr0.sqs[r0].sq;
                                bool collide = false;
                                for (uint8_t k = 0; k < n0; ++k) {
                                    if (p.board.sq[sqs0[k]]) { collide = true; break; }
                                }
                                if (collide) { mark_invalid((Index)curIdx); continue; }
                                p.rank[g0] = r0;
                                for (uint8_t k = 0; k < n0; ++k) {
                                    const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                    p.board.sq[sq] = code;
                                    p.occupied.toggle(sq);
                                    const uint8_t t = piece_type(code);
                                    const int side = side_of(code);
                                    if (t == QK) p.board.kingPos[side] = (int8_t)sq;
                                    else if (t <= QC || t == QP) p.attackers[side][p.attackCount[side]++] = sq;
                                }
                                eval_pos((Index)curIdx, p);
                                for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                                p.occupied = outerOcc;
                                p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                                p.attackCount[0] = outerAtk0; p.attackCount[1] = outerAtk1;
                            }
                        }
                    } else {
                        for (uint64_t curIdx = start; curIdx < stop; ++curIdx) {
                            RetroLayout::Position p;
                            if (!layout.decode<true>((Index)curIdx, p)) { mark_invalid((Index)curIdx); continue; }
                            eval_pos((Index)curIdx, p);
                        }
                    }
                }
            });
            return !overflow.load(std::memory_order_relaxed);
        }

        std::atomic<uint64_t> next{0};
        parallel_workers(threads, [&](int tid) {
            struct PendingSeed { Index index; int side; RetroSeed seed; };
            struct CaptureRead { const DepTable* dep; uint64_t index; int stream; size_t seed; };
            std::vector<PendingSeed> pending;
            std::vector<CaptureRead> reads;
            auto update_capture = [&](RetroSeed& seed, uint16_t code) {
                if (code == 0 || code == kBlocked) seed.blocked = true;
                else if (code & kWin) seed.longest = std::max(seed.longest, uint16_t(code & kDistance));
                else {
                    const uint16_t distance = uint16_t((code & kDistance) + 1);
                    if (!seed.shortest || distance < seed.shortest) seed.shortest = distance;
                }
            };
            auto emit_seed = [&](PendingSeed& entry) {
                const auto i = entry.index;
                const int s = entry.side;
                auto& seed = entry.seed;
                if (!repRules && (seed.shortest > kDistance || (!seed.quiet && seed.longest == kDistance))) {
                    overflow.store(true, std::memory_order_relaxed);
                    seed.blocked = true;
                    seed.shortest = 0;
                }
                buckets.seed(tid, s, i, seed.code(forDtm), seed.deg());
                if (saveDtmInit) {
                    dtmInit[s][i] = seed.code(true);
                    quietInit[s][i] = seed.deg();
                }
            };
            auto flush_seeds = [&] {
                for (const auto& r : reads)
                    update_capture(pending[r.seed].seed, r.dep->ram_entry(r.stream, r.index));
                for (auto& entry : pending) emit_seed(entry);
                reads.clear();
                pending.clear();
            };
            auto mark_invalid = [&](Index i) {
                for (int s = 0; s < kStreams; ++s) {
                    buckets.seed(tid, s, i, (uint16_t)kInvalid, 0xFFu);
                    if (saveDtmInit) { dtmInit[s][i] = (uint16_t)kInvalid; quietInit[s][i] = 0xFFu; }
                }
            };
            auto eval_pos = [&](Index i, const RetroLayout::Position& p) {
                const auto& b = p.board;
                const bool face =
                    (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                    !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                for (int s = 0; s < kStreams; ++s) {
                    if (rankedDtm && !(dtm_class(s, i) == 1 || dtm_class(s, i) == 2)) continue;
                    if (face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                        buckets.seed(tid, s, i, (uint16_t)kInvalid, 0xFFu);
                        if (saveDtmInit) { dtmInit[s][i] = (uint16_t)kInvalid; quietInit[s][i] = 0xFFu; }
                        continue;
                    }
                    if (buildValid) bm_set(valid[s].data(), i);
                    PendingSeed entry{i, s, {}};
                    auto& seed = entry.seed;
                    const size_t seedIndex = pending.size();
                    const bool prefetch = prefetchCaptures;
                    layout.for_each_legal_move(
                        p, s,
                        [&](uint8_t cap, int from, int to) {
                            const auto& ct = capTargets[cap];
                            if (!prefetch || !ct.dep || !ct.dep->inRam) {
                                update_capture(seed, fast_capture(cap, s ^ 1, p, from, to));
                                return;
                            }
                            const int child = (s ^ 1) ^ int(ct.flipped);
                            const bool flipped = ct.flipped ^ (ct.dep->symmetric && child == 1);
                            const int stream = ct.dep->symmetric ? 0 : child;
                            uint64_t index = 0;
                            if (!layout.capture_child_index(p, from, to, ct.dep->cfg, flipped, index)) {
                                update_capture(seed, 0xFFFFu);
                                return;
                            }
                            ct.dep->prefetch_entry(stream, index);
                            reads.push_back({ct.dep, index, stream, seedIndex});
                        },
                        [&](uint8_t grp, uint8_t slot, int, int to) {
                            const auto& gr = layout.group[grp];
                            if (gr.moves[(size_t(p.rank[grp]) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                seed.blocked = true;
                            else ++seed.quiet;
                        });
                    if (!prefetch) emit_seed(entry);
                    else {
                        pending.push_back(entry);
                        if (pending.size() >= 32 * kStreams) flush_seeds();
                    }
                }
            };

            constexpr uint64_t batch = 1024; // aligned to 8 for valid bitmap ownership
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                const uint64_t stop = std::min(count, start + batch);
                if (canOdometer) {
                    const uint8_t g0 = layout.activeGroups[0];
                    const auto& gr0 = layout.group[g0];
                    const uint64_t r0Radix = gr0.radix;
                    const uint8_t n0 = gr0.pieceCount;
                    uint64_t curIdx = start;
                    while (curIdx < stop) {
                        uint64_t r0Start = 0;
                        const uint64_t outerIdx = gr0.radixDiv.divmod(curIdx, r0Start);
                        const uint64_t runLen = std::min<uint64_t>(r0Radix - r0Start, stop - curIdx);
                        RetroLayout::Position p;
                        if (!layout.decode_outer<true>(outerIdx, p)) {
                            for (uint64_t u = 0; u < runLen; ++u) mark_invalid((Index)(curIdx + u));
                            curIdx += runLen;
                            continue;
                        }
                        const Squares outerOcc = p.occupied;
                        const int8_t outerK0 = p.board.kingPos[0], outerK1 = p.board.kingPos[1];
                        const uint8_t outerAtk0 = p.attackCount[0], outerAtk1 = p.attackCount[1];
                        for (uint64_t u = 0; u < runLen; ++u, ++curIdx) {
                            const uint16_t r0 = (uint16_t)(r0Start + u);
                            const uint8_t* sqs0 = gr0.sqs[r0].sq;
                            bool collide = false;
                            for (uint8_t k = 0; k < n0; ++k) {
                                if (p.board.sq[sqs0[k]]) { collide = true; break; }
                            }
                            if (collide) { mark_invalid((Index)curIdx); continue; }
                            p.rank[g0] = r0;
                            for (uint8_t k = 0; k < n0; ++k) {
                                const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                p.board.sq[sq] = code;
                                p.occupied.toggle(sq);
                                const uint8_t t = piece_type(code);
                                const int side = side_of(code);
                                if (t == QK) p.board.kingPos[side] = (int8_t)sq;
                                else if (t <= QC || t == QP) p.attackers[side][p.attackCount[side]++] = sq;
                            }
                            eval_pos((Index)curIdx, p);
                            for (uint8_t k = 0; k < n0; ++k) p.board.sq[sqs0[k]] = 0;
                            p.occupied = outerOcc;
                            p.board.kingPos[0] = outerK0; p.board.kingPos[1] = outerK1;
                            p.attackCount[0] = outerAtk0; p.attackCount[1] = outerAtk1;
                        }
                    }
                } else {
                    for (uint64_t curIdx = start; curIdx < stop; ++curIdx) {
                        RetroLayout::Position p;
                        if (!layout.decode<true>((Index)curIdx, p)) { mark_invalid((Index)curIdx); continue; }
                        eval_pos((Index)curIdx, p);
                    }
                }
            }
            flush_seeds();
        });
        return !overflow.load(std::memory_order_relaxed);
    };

    // ---- Phase A1: DTC ----
    LargeBuf<uint16_t> dtc[2];
    PositionRank dtcRank[2];
    bool rankedDtc = forceRankedDtm ||
        (!dualSeed && count >= (1ull << 20) && effSolveBudget / kStreams / 4 < count);
    if (rankedDtc) {
        const auto& geometry = retro_geo();
        uint64_t bytes = 0;
        for (int s = 0; s < kStreams && rankedDtc; ++s) {
            rankedDtc = dtcRank[s].build(count, threads, [&](uint64_t i) {
                RetroLayout::Position p;
                if (!layout.decode<true>(i, p)) return false;
                const int k0 = p.board.kingPos[0], k1 = p.board.kingPos[1];
                const auto& ray = geometry.routes[k0][k1];
                if ((ray.flags & RetroGeometry::File) && !p.occupied.intersects(ray.between)) return false;
                return !layout.in_check(p, p.occupied, s ^ 1, p.board.kingPos[s ^ 1]);
            });
            bytes += dtcRank[s].bytes() + 2 * dtcRank[s].size();
        }
        rankedDtc = rankedDtc && (forceRankedDtm || bytes < 2ull * count * kStreams);
        if (!rankedDtc) for (auto& rank : dtcRank) rank.reset();
        else if (prof_enabled())
            std::fprintf(stderr, "[prof] ranked-dtc %llu bytes (vs %llu dense)\n",
                         (unsigned long long)bytes, (unsigned long long)(2ull * count * kStreams));
    }
    auto dtc_word = [&](int s, uint64_t i) -> uint16_t {
        if (!rankedDtc) return dtc[s][i];
        const uint64_t slot = dtcRank[s].slot(i);
        return slot == UINT64_MAX ? 0xFFFFu : dtc[s][slot];
    };
    const bool buildValidBm = repRules && (!rankedDtc || genCfg.packInvalidDist);
    if (buildValidBm) {
        for (int s = 0; s < kStreams; ++s) {
            if (!valid[s].allocate(bmBytes, true)) { errOut = "OOM valid"; return false; }
        }
    }
    auto is_dtc_valid = [&](int s, uint64_t i) -> bool {
        return rankedDtc ? dtcRank[s].contains(i) : bm_get(valid[s].data(), i);
    };
    uint8_t dtcLoop = 0;
    bool dtcExpand127 = false;
    {
        CompactBuckets<Index, SingleStream> dtcBuckets(count, threads, true, /*embedDegInCode=*/true,
                                                        rankedDtc ? dtcRank : nullptr);
        if (!dtcBuckets.allocated()) { errOut = "OOM compact DTC"; return false; }
        if (!seed_pass(dtcBuckets, false, dualSeed, /*buildValid=*/buildValidBm)) {
            errOut = "retrograde distance overflow (2047-ply table limit)";
            return false;
        }
        if (seedCache.file) {
            if (std::fflush(seedCache.file) != 0 || std::fseek(seedCache.file, 0, SEEK_SET) != 0) {
                seedCache.close();
            } else {
                // Captures are no longer queried for this table. Shared dependencies
                // stay loaded for later parents.
                deps.release_children(sig, /*exclusiveOnly=*/true);
            }
        }
        prof_mark("retro:seed");

        if (!repRules) {
            if (!dtcBuckets.solve(layout, dtc, false, nullptr, nullptr, /*keepInvalidSentinel=*/true)) {
                errOut = "retrograde distance overflow (2047-ply table limit)";
                return false;
            }
            prof_mark(rankedDtc ? "retro:dtc-rank" : "retro:dtc");
        } else {
            LargeBuf<uint8_t> unresolved[2];
            uint32_t maxDirectDtc = 0;
            if (!dtcBuckets.solve(layout, dtc, false, &unresolved, &maxDirectDtc)) {
                errOut = "retrograde distance overflow (2047-ply table limit)";
                return false;
            }
            prof_mark(rankedDtc ? "retro:dtc-dir-rank" : "retro:dtc-dir");
            if (rankedDtc) {
                DtmPlaneView<true> dtcViews[2] = {{dtc[0].data(), &dtcRank[0]}, {dtc[1].data(), &dtcRank[1]}};
                adjudicate_dtc_impl<Index, SingleStream>(layout, dtcViews, unresolved, maxDirectDtc,
                                                         threads, dtcLoop, dtcExpand127);
            } else {
                DtmPlaneView<false> dtcViews[2] = {{dtc[0].data()}, {dtc[1].data()}};
                adjudicate_dtc_impl<Index, SingleStream>(layout, dtcViews, unresolved, maxDirectDtc,
                                                         threads, dtcLoop, dtcExpand127);
            }
            prof_mark(rankedDtc ? "retro:dtc-adj-rank" : "retro:dtc-adj");
        }
    } // dtcBuckets fully freed here!

    // ---- Phase A2: DTC stats, WDL, write .lzw & .lzdtc, then FREE dtc! ----
    StatBlock dtcStat;
    LargeBuf<uint8_t> wdl[2];
    if (repRules) {
        if (rankedDtc) {
            DtmPlaneView<true> dtcViews[2] = {{dtc[0].data(), &dtcRank[0]}, {dtc[1].data(), &dtcRank[1]}};
            compute_dtc_stats_and_wdl(layout, is_dtc_valid, dtcViews, wdl, repRules, dtcLoop, dtcExpand127, threads, dtcStat);
        } else {
            DtmPlaneView<false> dtcViews[2] = {{dtc[0].data()}, {dtc[1].data()}};
            compute_dtc_stats_and_wdl(layout, is_dtc_valid, dtcViews, wdl, repRules, dtcLoop, dtcExpand127, threads, dtcStat);
        }
    } else {
        // Non-rep path: derive DTC stats directly from 0xFFFF sentinel (ZERO valid[] / wdl[] RAM!).
        compute_dtc_stats_from_sentinel(layout, dtc_word, threads, dtcStat);
    }
    prof_mark("dtc:stats");

    const uint32_t auxKey = material_aux(sig);
    const std::vector<size_t> wdlStrides = compute_wdl_byte_strides(cfg);
    const std::vector<size_t> u16Strides = genCfg.packInvalidDist ? compute_u16_strides(cfg) : std::vector<size_t>{};
    auto make_valid_producer = [&]() -> ValidBitsProducer {
        if (!genCfg.packInvalidDist) return nullptr;
        return [&](unsigned s, uint32_t b, uint8_t* validDst, size_t nEntries) {
            constexpr uint64_t kWordsPerBlk = 0x100000 / sizeof(uint16_t); // 524,288 (exact 65,536 bytes!)
            const uint64_t vByteOff = (uint64_t(b) * kWordsPerBlk) >> 3;
            const size_t vBytes = (nEntries + 7) / 8;
            std::memcpy(validDst, valid[s].data() + vByteOff, vBytes);
        };
    };
    auto make_sentinel_valid_producer = [&](const LargeBuf<uint16_t> (&plane)[2]) -> ValidBitsProducer {
        if (!genCfg.packInvalidDist) return nullptr;
        return [&plane](unsigned s, uint32_t b, uint8_t* validDst, size_t nEntries) {
            constexpr uint64_t kWordsPerBlk = 0x100000 / sizeof(uint16_t);
            const uint16_t* src = plane[s].data() + uint64_t(b) * kWordsPerBlk;
            const size_t vBytes = (nEntries + 7) / 8;
            std::memset(validDst, 0, vBytes);
            for (size_t k = 0; k < nEntries; ++k) {
                if (src[k] != 0xFFFFu) validDst[k >> 3] |= (uint8_t)(1u << (k & 7u));
            }
        };
    };

    {
        bool wdlEmpty[2] = {true, true};
        int8_t wdlConst[2] = {0, 0};
        for (unsigned s = 0; s < streamCount; ++s) {
            wdlConst[s] = wdl_constant_from_stats(dtcStat, s);
            wdlEmpty[s] = (wdlConst[s] >= 0);
        }
        constexpr size_t kLzwBlock = 0x10000;
        BlockProducer lzwProd;
        if (repRules) {
            lzwProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                std::memcpy(dst, wdl[s].data() + uint64_t(b) * kLzwBlock, len);
                const uint64_t basePos = uint64_t(b) * kLzwBlock * 4ull;
                if (rankedDtc && valid[s].empty()) {
                    const auto& rk = dtcRank[s];
                    for (size_t j = 0; j < len; ++j) {
                        const uint64_t p0 = basePos + uint64_t(j) * 4ull;
                        uint8_t nib = 0;
                        for (unsigned lane = 0; lane < 4; ++lane) {
                            const uint64_t idx = p0 + lane;
                            if (idx < count && rk.contains(idx)) nib |= (uint8_t)(1u << lane);
                        }
                        dst[j] |= wdl_invalid_or_mask(nib);
                    }
                } else {
                    mark_wdl_block_dontcare(dst, len, valid[s].data(), basePos, count);
                }
            };
        } else {
            // Stream-pack 2-bit WDL (0b11 = don't-care on 0xFFFF / tail) directly from dtc[s]!
            lzwProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                const uint64_t basePos = uint64_t(b) * kLzwBlock * 4ull;
                for (size_t j = 0; j < len; ++j) {
                    const uint64_t p0 = basePos + uint64_t(j) * 4ull;
                    uint8_t byte = 0;
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        const uint64_t idx = p0 + lane;
                        uint8_t w = 3u;
                        if (idx < count) {
                            const uint16_t v = dtc_word(s, idx);
                            if (v == 0xFFFFu) w = 3u;
                            else if (v == 0u) w = 0u;
                            else w = (v & 1u) ? 1u : 2u;
                        }
                        byte |= (uint8_t)(w << (lane * 2u));
                    }
                    dst[j] = byte;
                }
            };
        }
        if (!write_lzw_stream(
                "sjk/" + name + ".lzw", count, streamCount, wdlEmpty,
                lzwProd, auxKey, genCfg.threads, wdlConst, &wdlStrides, genCfg.lzwFast)) {
            errOut = "write .lzw failed";
            return false;
        }
        prof_mark("lzw:write");
        if (keepWdl) {
            if (repRules) {
                for (unsigned s = 0; s < streamCount; ++s)
                    wdlOut[s].assign(wdl[s].data(), wdl[s].data() + wdl[s].size());
            } else {
                const size_t wdlBytes = (size_t)((count + 3) / 4);
                for (unsigned s = 0; s < streamCount; ++s) {
                    wdlOut[s].assign(wdlBytes, 0);
                    uint8_t* wArr = wdlOut[s].data();
                    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                        for (uint64_t i = lo; i < hi; ++i) {
                            const uint16_t v = dtc_word(s, i);
                            if (v && v != 0xFFFFu) {
                                const uint8_t w = (v & 1u) ? 1u : 2u;
                                wArr[i >> 2] |= (uint8_t)(w << ((i & 3) * 2));
                            }
                        }
                    });
                }
            }
            if (sym) wdlOut[1].clear();
        }
        if (!repRules) {
            wdl[0].reset();
            wdl[1].reset();
        }
    }

    if (genCfg.saveDtc) {
        bool dtcEmpty[2] = {true, true};
        for (unsigned s = 0; s < streamCount; ++s) {
            dtcEmpty[s] = (dtcStat.longwinCount[s] == 0 && dtcStat.normalCount[s] == 0);
        }
        uint64_t dtcBytes = 0;
        for (int s = 0; s < kStreams; ++s) dtcBytes += dtc[s].size() * sizeof(uint16_t) + dtcRank[s].bytes();
        const uint64_t liveBytes = deps.ram_used_bytes()
            + dtcBytes
            + (dualSeed ? count * 3ull * kStreams : 0ull)
            + (repRules ? (count + 3) / 4 * kStreams : 0ull)
            + (valid[0].empty() ? 0ull : bmBytes * kStreams);
        const uint64_t compBudget = calc_compress_mem_budget(totalHashBytes, liveBytes);
        constexpr size_t kLzdtBlock = 0x100000;
        BlockProducer dtcProd;
        if (repRules && !rankedDtc) {
            dtcProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                const uint8_t* base = reinterpret_cast<const uint8_t*>(dtc[s].data());
                std::memcpy(dst, base + uint64_t(b) * kLzdtBlock, len);
            };
        } else if (rankedDtc) {
            dtcProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                constexpr uint64_t kWordsPerBlk = kLzdtBlock / sizeof(uint16_t);
                const uint64_t base = uint64_t(b) * kWordsPerBlk;
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                const size_t nWords = len / sizeof(uint16_t);
                std::memset(dst, 0, len);
                const uint16_t* src = dtc[s].data();
                dtcRank[s].for_each_in_range(base, base + nWords, [&](uint64_t idx, uint64_t slot) {
                    const uint16_t v = src[slot];
                    out[idx - base] = (v == 0xFFFFu) ? 0u : v;
                });
            };
        } else {
            dtcProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                constexpr uint64_t kWordsPerBlk = kLzdtBlock / sizeof(uint16_t);
                const uint64_t base = uint64_t(b) * kWordsPerBlk;
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                const size_t nWords = len / sizeof(uint16_t);
                for (size_t k = 0; k < nWords; ++k) {
                    const uint16_t v = dtc_word(s, base + k);
                    out[k] = (v == 0xFFFFu) ? 0u : v;
                }
            };
        }
        ValidBitsProducer dtcValid = repRules ? make_valid_producer() : make_sentinel_valid_producer(dtc);
        if (rankedDtc && genCfg.packInvalidDist) {
            dtcValid = [&](unsigned s, uint32_t b, uint8_t* dst, size_t entries) {
                const uint64_t base = uint64_t(b) * kLzdtBlock / sizeof(uint16_t);
                std::memset(dst, 0, (entries + 7) / 8);
                for (size_t i = 0; i < entries; ++i)
                    if (dtcRank[s].slot(base + i) != UINT64_MAX) bm_set(dst, i);
            };
        }
        if (!write_lzdt_stream(
                "cjk/" + name + ".lzdtc", 0xB19122DEu, count, streamCount, dtcEmpty,
                dtcProd, auxKey, genCfg.threads, dtcExpand127 ? 1 : 0,
                dtcValid,
                genCfg.packInvalidDist ? &u16Strides : nullptr,
                compBudget)) {
            errOut = "write .lzdtc failed";
            return false;
        }
        if (!write_file_simple("cjk/" + name + ".info", build_stat_block(dtcStat))) {
            errOut = "write cjk .info failed: " + name;
            return false;
        }
    }
    prof_mark("dtc:write");
    // Retain the exact WDL when a second, memory-constrained seed pass is needed.
    rankedDtm = needDtm && !repRules && !dualSeed && (forceRankedDtm || count >= (1ull << 20));
    if (rankedDtm) {
        const size_t bytes = size_t((count + 3) / 4);
        for (int s = 0; s < kStreams && rankedDtm; ++s)
            rankedDtm = dtmWdl[s].allocate(bytes, false);
        if (rankedDtm) {
            fast_parallel_for(0, bytes, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                for (int s = 0; s < kStreams; ++s) {
                    for (uint64_t byte = lo; byte < hi; ++byte) {
                        uint8_t out = 0;
                        for (unsigned lane = 0; lane < 4; ++lane) {
                            const uint64_t i = 4 * byte + lane;
                            const uint16_t v = i < count ? dtc_word(s, i) : 0xFFFFu;
                            const unsigned cls = v == 0xFFFFu ? 3 : (!v ? 0 : ((v & 1) ? 1 : 2));
                            out |= uint8_t(cls << (2 * lane));
                        }
                        dtmWdl[s][byte] = out;
                    }
                }
            });
        }
    }

    if (const char* dp = std::getenv("XQ_DUMP_DTC")) {
        if (!repRules && !rankedDtc) {
            fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                for (int s2 = 0; s2 < kStreams; ++s2)
                    for (uint64_t i = lo; i < hi; ++i)
                        if (dtc[s2][i] == 0xFFFFu) dtc[s2][i] = 0u;
            });
        }
        for (int s2 = 0; s2 < kStreams; ++s2) {
            const std::string p = std::string(dp) + name + ".d" + (char)('0' + s2);
            FILE* f = std::fopen(p.c_str(), "wb");
            if (!f) continue;
            if (!rankedDtc) std::fwrite(dtc[s2].data(), 2, size_t(count), f);
            else {
                std::vector<uint16_t> block(16384);
                for (uint64_t base = 0; base < count; base += block.size()) {
                    const size_t entries = size_t(std::min<uint64_t>(count - base, block.size()));
                    for (size_t i = 0; i < entries; ++i) {
                        const uint16_t v = dtc_word(s2, base + i);
                        block[i] = v == 0xFFFFu ? 0u : v;
                    }
                    std::fwrite(block.data(), sizeof(uint16_t), entries, f);
                }
            }
            std::fclose(f);
        }
    }
    // FREE DTC BEFORE DTM STARTS!
    // Keep dtcRank alive only when repRules+rankedDtc+needDtm so DTM can fold validity
    // and adopt dtcRank directly as dtmRank without rebuilding PositionRank!
    dtc[0].reset();
    dtc[1].reset();
    if (!repRules || !rankedDtc || !needDtm) {
        for (auto& rank : dtcRank) rank.reset();
    }

    if (!needDtm) {
        wdl[0].reset(); wdl[1].reset();
        valid[0].reset(); valid[1].reset();
        dtmInit[0].reset(); dtmInit[1].reset();
        quietInit[0].reset(); quietInit[1].reset();
        return true;
    }

    // All-draw shortcut: when DTC has zero wins and zero losses for both sides, DTM is
    // strictly identical (all valid positions are draw=0). Skip DTM allocation/solving,
    // emit the 72-byte empty .lzdtm + .info directly, and register a 0-byte allZero dep.
    const bool allDraw =
        dtcStat.longwinCount[0] == 0 && dtcStat.normalCount[0] == 0 &&
        dtcStat.longwinCount[1] == 0 && dtcStat.normalCount[1] == 0;
    if (allDraw) {
        for (auto& rank : dtcRank) rank.reset();
        wdl[0].reset(); wdl[1].reset();
        valid[0].reset(); valid[1].reset();
        dtmInit[0].reset(); dtmInit[1].reset();
        quietInit[0].reset(); quietInit[1].reset();
        dtmWdl[0].reset(); dtmWdl[1].reset();
        seedCache.close();
        const std::string dtmPath = "dtm/" + name + ".lzdtm";
        const bool dtmEmpty[2] = {true, true};
        BlockProducer emptyProd = [](unsigned, uint32_t, uint8_t* dst, size_t len) { std::memset(dst, 0, len); };
        if (!write_lzdt_stream(dtmPath, 0xC7B382A6u, count, streamCount, dtmEmpty,
                               emptyProd, auxKey, 1, 0, nullptr, nullptr, 0)) {
            errOut = "write .lzdtm failed";
            return false;
        }
        if (!write_file_simple("dtm/" + name + ".info", build_stat_block(dtcStat))) {
            errOut = "write dtm .info failed: " + name;
            return false;
        }
        deps.register_disk_path(pack_material_key(sig), dtmPath);
        if (const char* dumpDtm = std::getenv("XQ_DUMP_DTM")) {
            std::vector<uint16_t> zeros(16384, 0);
            for (int s2 = 0; s2 < kStreams; ++s2) {
                const std::string p = std::string(dumpDtm) + name + ".s" + (char)('0' + s2);
                FILE* f = std::fopen(p.c_str(), "wb");
                if (!f) continue;
                for (uint64_t rem = count; rem > 0;) {
                    const size_t n = (size_t)std::min<uint64_t>(rem, zeros.size());
                    std::fwrite(zeros.data(), sizeof(uint16_t), n, f);
                    rem -= n;
                }
                std::fclose(f);
            }
        }
        deps.store_all_zero(sig, sym, cfg, parentRefs);
        prof_mark("retro:dtm-alldraw");
        return true;
    }

    // ---- Phase A3: DTM ----
    LargeBuf<uint16_t> dtm[2];
    if (!repRules) {
        if (dualSeed) {
            // Zero-copy adoption of dtmInit + quietInit into dtmBuckets (no transient +6*N spike!).
            CompactBuckets<Index, SingleStream> dtmBuckets(count, threads, false, dtmInit, quietInit);
            dtmBuckets.build_initial_buckets();
            if (!dtmBuckets.solve(layout, dtm, true, nullptr, nullptr, /*keepInvalidSentinel=*/true)) {
                errOut = "retrograde distance overflow (2047-ply table limit)";
                return false;
            }
        } else {
            if (rankedDtm) {
                uint64_t bytes = 0;
                for (int s = 0; s < kStreams && rankedDtm; ++s) {
                    rankedDtm = dtmRank[s].build(count, threads, [&](uint64_t i) {
                        const auto cls = dtm_class(s, i); return cls == 1 || cls == 2;
                    }) && lossRank[s].build(count, threads, [&](uint64_t i) { return dtm_class(s, i) == 1; });
                    bytes += dtmWdl[s].size() + dtmRank[s].bytes() + lossRank[s].bytes()
                           + 2 * dtmRank[s].size() + lossRank[s].size();
                }
                rankedDtm = rankedDtm && (forceRankedDtm || bytes < 3ull * count * kStreams);
            }
            if (!rankedDtm) {
                for (int s = 0; s < kStreams; ++s) {
                    dtmRank[s].reset(); lossRank[s].reset(); dtmWdl[s].reset();
                }
            }
            CompactBuckets<Index, SingleStream> dtmBuckets(count, threads, false, false,
                rankedDtm ? dtmRank : nullptr, rankedDtm ? lossRank : nullptr);
            if (!dtmBuckets.allocated()) { errOut = "OOM compact DTM"; return false; }
            if (seedCache.file) {
                std::vector<uint8_t> raw, encoded;
                for (uint64_t base = 0; base < count; base += kSeedMacro) {
                    const uint64_t entries = std::min<uint64_t>(kSeedMacro, count - base);
                    raw.resize(size_t(3 * entries * kStreams));
                    uint32_t size = 0;
                    if (std::fread(&size, sizeof(size), 1, seedCache.file) != 1 || !size || size > raw.size()) {
                        errOut = "read capture seed cache header failed"; return false;
                    }
                    encoded.resize(size == raw.size() ? 0 : size);
                    auto* data = encoded.empty() ? raw.data() : encoded.data();
                    if (std::fread(data, 1, size, seedCache.file) != size ||
                        (!encoded.empty() && !lz4_fast_decompress(data, size, raw.data(), raw.size()))) {
                        errOut = "read capture seed cache block failed"; return false;
                    }
                    std::atomic<uint64_t> next{0};
                    parallel_workers(threads, [&](int tid) {
                        for (uint64_t lo; (lo = next.fetch_add(4096, std::memory_order_relaxed)) < entries;) {
                            const uint64_t hi = std::min<uint64_t>(entries, lo + 4096);
                            for (uint64_t i = lo; i < hi; ++i) {
                                for (int s = 0; s < kStreams; ++s) {
                                    const uint8_t* record = raw.data() + 3 * (i * kStreams + s);
                                    dtmBuckets.seed(tid, s, Index(base + i),
                                                    uint16_t(record[0] | (uint16_t(record[1]) << 8)), record[2]);
                                }
                            }
                        }
                    });
                }
                seedCache.close();
                prof_mark("retro:seed-cache");
            } else if (!seed_pass(dtmBuckets, true, false, false)) {
                errOut = "retrograde distance overflow (2047-ply table limit)";
                return false;
            }
            prof_mark("retro:seed-dtm");
            if (!dtmBuckets.solve(layout, dtm, true, nullptr, nullptr, /*keepInvalidSentinel=*/true)) {
                errOut = "retrograde distance overflow (2047-ply table limit)";
                return false;
            }
        }
        for (int s = 0; s < kStreams; ++s) lossRank[s].reset();
        prof_mark(rankedDtm ? "retro:dtm-rank" : "retro:dtm");
    } else {
        // Fold invalid positions into wdl[s] (code 3) and free valid[0..1] BEFORE allocating dtm[0..1]
        // when packInvalidDist is off (saves 0.25*N = ~11.8 GiB on KABCCKBPP!).
        const bool foldedValid = !genCfg.packInvalidDist;
        if (foldedValid) {
            for (int s = 0; s < kStreams; ++s) {
                uint8_t* wArr = wdl[s].data();
                if (rankedDtc && valid[s].empty()) {
                    const auto& rk = dtcRank[s];
                    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                        for (uint64_t i = lo; i < hi; ++i) {
                            if (!rk.contains(i)) wArr[i >> 2] |= (uint8_t)(3u << ((i & 3) * 2));
                        }
                    });
                } else {
                    const uint8_t* vArr = valid[s].data();
                    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                        for (uint64_t i = lo; i < hi; ++i) {
                            if (!bm_get(vArr, i)) wArr[i >> 2] |= (uint8_t)(3u << ((i & 3) * 2));
                        }
                    });
                }
            }
            valid[0].reset();
            valid[1].reset();
        }
        auto isValid = [&](int s, uint64_t i) {
            return foldedValid ? wdl_get2(wdl[s].data(), i) != 3u : bm_get(valid[s].data(), i);
        };
        rankedRepDtm = forceRankedDtm || genCfg.repDtmPackedBytes || (count >= (1ull << 20) &&
            effSolveBudget / count < uint64_t(3 * kStreams));
        if (rankedRepDtm) {
            uint64_t rankedBytes = 0;
            if (rankedDtc) {
                // Zero-cost adoption: dtcRank already holds the exact validity PositionRank!
                for (int s = 0; s < kStreams; ++s) {
                    dtmRank[s] = std::move(dtcRank[s]);
                    rankedBytes += dtmRank[s].bytes() + sizeof(uint16_t) * dtmRank[s].size();
                }
            } else {
                for (int s = 0; s < kStreams && rankedRepDtm; ++s) {
                    rankedRepDtm = dtmRank[s].build(count, threads, [&](uint64_t i) { return isValid(s, i); });
                    rankedBytes += dtmRank[s].bytes() + sizeof(uint16_t) * dtmRank[s].size();
                }
            }
            rankedRepDtm = rankedRepDtm && (forceRankedDtm || genCfg.repDtmPackedBytes ||
                rankedBytes < count * sizeof(uint16_t) * kStreams);
            if (!rankedRepDtm) for (auto& rank : dtmRank) rank.reset();
        } else {
            for (auto& rank : dtcRank) rank.reset();
        }
        DtmPlaneView<true> indexedViews[2];
        DtmPlaneView<false> denseViews[2];
        uint64_t distanceBytes = 0;
        for (int s = 0; s < kStreams; ++s) {
            const uint64_t entries = rankedRepDtm ? dtmRank[s].size() : count;
            if (!dtm[s].allocate(size_t(entries), true)) { errOut = "OOM dtm"; return false; }
            indexedViews[s] = {dtm[s].data(), &dtmRank[s]};
            denseViews[s] = {dtm[s].data()};
            distanceBytes += dtm[s].size() * sizeof(uint16_t) + dtmRank[s].bytes();
        }
        const uint64_t stage5TableBytes =
            distanceBytes +
            ((count + 3) / 4) * kStreams +
            (foldedValid ? 0ull : bmBytes * kStreams) +
            bmBytes * (uint64_t)(kStreams + 2);
        if (genCfg.repDtmPackedBytes && (!rankedRepDtm || stage5TableBytes > effSolveBudget)) {
            errOut = "measured compact repetition DTM exceeds solve budget";
            return false;
        }
        const uint64_t remDegBudget = calc_rep_dtm_remdeg_budget(
            solveBudgetBytes, totalHashBytes, deps.ram_used_bytes(), stage5TableBytes);
        auto wdlClass = [&](int s, uint64_t i) { return wdl_get2(wdl[s].data(), i); };
        RepCaptureSummary captureSummary;
        captureSummary.build(count, kStreams, threads, remDegBudget, wdlClass, diskCapture);
        if (captureSummary.bytes() && prof_enabled())
            std::fprintf(stderr, "[prof] rep-capture-cache %llu bytes\n",
                         (unsigned long long)captureSummary.bytes());
        auto seedDtm = [&](auto& views) {
            return seed_repetition_dtm_generic<Index, SingleStream>(
                layout, isValid, wdlClass, views, genCfg.thinkDoubleChase, fast_capture,
                threads, remDegBudget - captureSummary.bytes(),
                captureSummary.bytes() ? &captureSummary : nullptr);
        };
        const bool seedOk = rankedRepDtm ? seedDtm(indexedViews) : seedDtm(denseViews);
        if (!seedOk) {
            errOut = "retrograde distance overflow (repetition DTM seed)";
            return false;
        }
        wdl[0].reset(); wdl[1].reset();
        prof_mark(rankedRepDtm ? "retro:rep-rank" : "retro:dtm-seed");

        auto refineDtm = [&](auto& views) {
            return refine_repetition_dtm_impl<Index, SingleStream>(
                layout, views, genCfg.thinkDoubleChase, fast_capture, threads,
                captureSummary.bytes() ? &captureSummary : nullptr,
                remDegBudget - captureSummary.bytes());
        };
        if (!(rankedRepDtm ? refineDtm(indexedViews) : refineDtm(denseViews))) {
            errOut = "retrograde distance overflow (repetition DTM refine)";
            return false;
        }
        prof_mark("retro:dtm-ref");

        if (!foldedValid && !rankedRepDtm) {
            fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                for (int s = 0; s < kStreams; ++s)
                    for (uint64_t i = lo; i < hi; ++i)
                        dtm[s][i] = bm_get(valid[s].data(), i) ? (dtm[s][i] & (kDtmWin | kDtmPly)) : 0u;
            });
        }
    }

    // ---- Phase A4: DTM stats + write .lzdtm ----
    auto dtm_word = [&](int s, uint64_t i) -> uint16_t {
        if (!rankedDtm && !rankedRepDtm) return dtm[s][i];
        const uint64_t slot = dtmRank[s].slot(i);
        if (slot != UINT64_MAX) return dtm[s][slot];
        return rankedRepDtm || dtm_class(s, i) == 3 ? 0xFFFFu : 0u;
    };
    StatBlock dtmStat;
    bool dtmCanNarrow = true;
    const bool dtmHasSentinel = !repRules || !genCfg.packInvalidDist || rankedRepDtm;
    if (dtmHasSentinel) {
        // Compute DTM stats directly from 0xFFFF illegal markers (zero valid[] needed!).
        dtmStat = {};
        for (int s = 0; s < 2; ++s) {
            struct Partial { uint64_t lw = 0, norm = 0, zero = 0, inv = 0; uint16_t maxD = 0; uint64_t maxIdx = 0; bool canNarrow = true; };
            std::vector<Partial> parts(threads);
            const uint64_t nChunks = (count + 4095) / 4096;
            std::atomic<uint64_t> next{0};
            const bool deriveFromFlip = SingleStream && s == 1;
            const int srcStream = deriveFromFlip ? 0 : s;
            parallel_workers(threads, [&](int tid) {
                auto& P = parts[tid];
                for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                    const uint64_t lo = c * 4096;
                    const uint64_t hi = std::min(count, lo + 4096);
                    for (uint64_t i = lo; i < hi; ++i) {
                        const uint64_t srcIdx = deriveFromFlip ? layout.flip_index(i) : i;
                        const uint16_t raw = dtm_word(srcStream, srcIdx);
                        if (raw == 0xFFFFu) { ++P.inv; continue; }
                        const uint16_t cval = raw & (kDtmWin | kDtmPly);
                        if (cval == 0) { ++P.zero; continue; }
                        if ((cval & ~0x087Fu) || cval == 0x0800u) P.canNarrow = false;
                        const uint16_t d = (uint16_t)(cval & 0x7FFu);
                        if (cval & 0x800u) {
                            ++P.lw;
                            if (d > P.maxD || (d == P.maxD && i < P.maxIdx)) { P.maxD = d; P.maxIdx = i; }
                        } else {
                            ++P.norm;
                        }
                    }
                }
            });
            uint16_t maxD = 0; uint64_t maxIdx = 0;
            for (const auto& P : parts) {
                dtmStat.longwinCount[s] += P.lw; dtmStat.normalCount[s] += P.norm;
                dtmStat.zeroCount[s] += P.zero; dtmStat.invalidCount[s] += P.inv;
                if (!P.canNarrow) dtmCanNarrow = false;
                if (P.maxD > maxD || (P.maxD == maxD && P.maxD > 0 && P.maxIdx < maxIdx)) {
                    maxD = P.maxD; maxIdx = P.maxIdx;
                }
            }
            dtmStat.maxDistance[s] = maxD;
            dtmStat.maxIdx[s] = maxIdx;
            if (maxD) {
                RetroLayout::Position p;
                layout.decode<false>(maxIdx, p);
                dtmStat.text[s] = format_info_board_text(p.board, s);
            }
        }
        if (repRules) {
            // Rep-rules path needs high flags (0xF000) masked off and 0xFFFF cleared before output.
            for (int s = 0; s < kStreams; ++s) {
                fast_parallel_for(0, dtm[s].size(), 4096, threads, [&](uint64_t lo, uint64_t hi) {
                    for (uint64_t i = lo; i < hi; ++i)
                        dtm[s][i] = (dtm[s][i] == 0xFFFFu) ? 0u : (dtm[s][i] & (kDtmWin | kDtmPly));
                });
            }
        }
    } else {
        compute_dtm_stats(layout, valid, dtm, threads, dtmStat, &dtmCanNarrow);
        if (!genCfg.packInvalidDist) { valid[0].reset(); valid[1].reset(); }
    }

    const bool keepDtmSentinelForWrite = !repRules || rankedRepDtm;
    {
        bool dtmEmpty[2] = {true, true};
        for (unsigned s = 0; s < streamCount; ++s) {
            dtmEmpty[s] = (dtmStat.longwinCount[s] == 0 && dtmStat.normalCount[s] == 0);
        }
        uint64_t liveBytes = deps.ram_used_bytes() + (valid[0].empty() ? 0ull : bmBytes * kStreams);
        for (int s = 0; s < kStreams; ++s)
            liveBytes += dtm[s].size() * sizeof(uint16_t) + dtmRank[s].bytes() + dtmWdl[s].size();
        const uint64_t compBudget = calc_compress_mem_budget(totalHashBytes, liveBytes);
        constexpr size_t kLzdtBlock = 0x100000;
        const std::string dtmPath = "dtm/" + name + ".lzdtm";
        BlockProducer dtmProd;
        if (keepDtmSentinelForWrite) {
            dtmProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                constexpr uint64_t kWordsPerBlk = kLzdtBlock / sizeof(uint16_t);
                const uint64_t base = uint64_t(b) * kWordsPerBlk;
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                const size_t nWords = len / sizeof(uint16_t);
                for (size_t k = 0; k < nWords; ++k) {
                    const uint16_t v = dtm_word(s, base + k);
                    out[k] = (v == 0xFFFFu) ? 0u : v;
                }
            };
        } else {
            dtmProd = [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                const uint8_t* base = reinterpret_cast<const uint8_t*>(dtm[s].data());
                std::memcpy(dst, base + uint64_t(b) * kLzdtBlock, len);
            };
        }
        ValidBitsProducer dtmValid = repRules ? make_valid_producer() : make_sentinel_valid_producer(dtm);
        if (rankedDtm && genCfg.packInvalidDist) {
            dtmValid = [&](unsigned s, uint32_t b, uint8_t* dst, size_t entries) {
                const uint64_t base = uint64_t(b) * kLzdtBlock / sizeof(uint16_t);
                std::memset(dst, 0, (entries + 7) / 8);
                for (size_t i = 0; i < entries; ++i)
                    if (dtm_class(s, base + i) != 3) bm_set(dst, i);
            };
        }
        if (!write_lzdt_stream(
                dtmPath, 0xC7B382A6u, count, streamCount, dtmEmpty,
                dtmProd, auxKey, genCfg.threads, 0,
                dtmValid,
                genCfg.packInvalidDist ? &u16Strides : nullptr,
                compBudget)) {
            errOut = "write .lzdtm failed";
            return false;
        }
        valid[0].reset(); valid[1].reset();
        if (!write_file_simple("dtm/" + name + ".info", build_stat_block(dtmStat))) {
            errOut = "write dtm .info failed: " + name;
            return false;
        }
        deps.register_disk_path(pack_material_key(sig), dtmPath);
    }

    const char* dumpDtm = std::getenv("XQ_DUMP_DTM");
    if (!rankedDtm && !rankedRepDtm && keepDtmSentinelForWrite && (parentRefs > 0 || dumpDtm)) {
        fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
            for (int s = 0; s < kStreams; ++s)
                for (uint64_t i = lo; i < hi; ++i)
                    if (dtm[s][i] == 0xFFFFu) dtm[s][i] = 0u;
        });
    }
    if (dumpDtm) {
        for (int s2 = 0; s2 < kStreams; ++s2) {
            const std::string p = std::string(dumpDtm) + name + ".s" + (char)('0' + s2);
            FILE* f = std::fopen(p.c_str(), "wb");
            if (!f) continue;
            if (!rankedDtm && !rankedRepDtm) std::fwrite(dtm[s2].data(), 2, size_t(count), f);
            else {
                std::vector<uint16_t> block(16384);
                for (uint64_t base = 0; base < count; base += block.size()) {
                    const size_t entries = size_t(std::min<uint64_t>(count - base, block.size()));
                    for (size_t i = 0; i < entries; ++i) {
                        const uint16_t v = dtm_word(s2, base + i);
                        block[i] = v == 0xFFFFu ? 0u : v;
                    }
                    std::fwrite(block.data(), sizeof(uint16_t), entries, f);
                }
            }
            std::fclose(f);
        }
    }

    // Hand off finished DTM planes to DepStore (evicted immediately if parentRefs == 0).
    if (!rankedDtm && !rankedRepDtm) {
        DepStore::RamHint hint;
        hint.known = true;
        hint.canNarrow = dtmCanNarrow;
        hint.nonZero[0] = dtmStat.longwinCount[0] + dtmStat.normalCount[0];
        hint.nonZero[1] = dtmStat.longwinCount[1] + dtmStat.normalCount[1];
        hint.allZero = (hint.nonZero[0] == 0 && (sym || hint.nonZero[1] == 0));
        deps.store_from_ram(sig, sym, cfg, dtm, parentRefs, genCfg.threads, hint);
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public repetition-rule DTM entrypoints (shared with Backend B & tools)
// ---------------------------------------------------------------------------
bool seed_repetition_dtm_from_wdl_fn(
    const RetroLayout& layout,
    const std::function<bool(int, uint64_t)>& isValid,
    const std::function<uint8_t(int, uint64_t)>& wdlClass,
    LargeBuf<uint16_t> (&dtm)[2], bool singleStream,
    bool thinkDoubleChase,
    const std::function<uint16_t(uint8_t, int, const RetroLayout::Position&, int, int)>& fastCapture,
    int threads,
    uint64_t remDegBudgetBytes) {
    if (!layout.count) return false;
    DtmPlaneView<false> planes[2] = {{dtm[0].data()}, {dtm[1].data()}};
    if (layout.count <= UINT32_MAX) {
        return singleStream
            ? seed_repetition_dtm_generic<uint32_t, true>(layout, isValid, wdlClass, planes, thinkDoubleChase, fastCapture, threads, remDegBudgetBytes)
            : seed_repetition_dtm_generic<uint32_t, false>(layout, isValid, wdlClass, planes, thinkDoubleChase, fastCapture, threads, remDegBudgetBytes);
    }
    return singleStream
        ? seed_repetition_dtm_generic<uint64_t, true>(layout, isValid, wdlClass, planes, thinkDoubleChase, fastCapture, threads, remDegBudgetBytes)
        : seed_repetition_dtm_generic<uint64_t, false>(layout, isValid, wdlClass, planes, thinkDoubleChase, fastCapture, threads, remDegBudgetBytes);
}

bool refine_repetition_dtm_fast(const RetroLayout& layout,
                                uint16_t* dtmPlanes[2], bool singleStream,
                                bool thinkDoubleChase,
                                const std::function<uint16_t(uint8_t, int, const RetroLayout::Position&, int, int)>& capture,
                                int threads) {
    if (!layout.count) return false;
    DtmPlaneView<false> planes[2] = {{dtmPlanes[0]}, {dtmPlanes[1]}};
    if (layout.count <= UINT32_MAX) {
        return singleStream
            ? refine_repetition_dtm_impl<uint32_t, true>(layout, planes, thinkDoubleChase, capture, threads)
            : refine_repetition_dtm_impl<uint32_t, false>(layout, planes, thinkDoubleChase, capture, threads);
    }
    return singleStream
        ? refine_repetition_dtm_impl<uint64_t, true>(layout, planes, thinkDoubleChase, capture, threads)
        : refine_repetition_dtm_impl<uint64_t, false>(layout, planes, thinkDoubleChase, capture, threads);
}

bool finish_repetition_dtm(const RetroLayout& layout, const MaterialSignature& sig,
                           const GenConfig& cfg, DepStore& deps, int parentRefs,
                           uint64_t solveBudget, int threads,
                           const std::function<bool(int, uint64_t)>& isValid,
                           const std::function<uint8_t(int, uint64_t)>& wdl,
                           const std::function<uint16_t(uint8_t, int, const RetroLayout::Position&, int, int)>& capture,
                           const std::function<void()>& releaseWdl,
                           std::string& error) {
    const uint64_t n = layout.count;
    const bool sym = layout.symmetric;
    const int streams = sym ? 1 : 2;
    const uint64_t bitmapBytes = ((n + 7) / 8) * (4 * streams + 2);
    const uint64_t hashBytes = cfg.hashMB * (1ull << 20);
    PositionRank ranks[2];
    LargeBuf<uint16_t> distances[2];
    const bool forceRank = env_flag_enabled("XQ_RANKED_DTM");
    const bool requireRank = cfg.repDtmPackedBytes != 0;
    const uint64_t denseBytes = n * streams * sizeof(uint16_t);
    bool indexed = forceRank || requireRank || (n >= (1ull << 20) && denseBytes + bitmapBytes + n > solveBudget);
    uint64_t distanceBytes = denseBytes;
    if (indexed) {
        uint64_t bytes = 0;
        for (int s = 0; s < streams && indexed; ++s) {
            indexed = ranks[s].build(n, threads, [&](uint64_t i) { return isValid(s, i); });
            bytes += ranks[s].bytes() + sizeof(uint16_t) * ranks[s].size();
        }
        indexed = indexed && (forceRank || requireRank || bytes < denseBytes);
        if (indexed) distanceBytes = bytes;
        else for (auto& rank : ranks) rank.reset();
    }
    if (requireRank && (!indexed || distanceBytes + bitmapBytes > solveBudget)) {
        error = "measured repetition DTM exceeds solve budget";
        return false;
    }
    for (int s = 0; s < streams; ++s) {
        if (!distances[s].allocate(size_t(indexed ? ranks[s].size() : n), true, threads)) {
            error = "OOM repetition DTM distance planes";
            return false;
        }
    }
    if (indexed && prof_enabled())
        std::fprintf(stderr, "[prof] packed rep DTM %llu bytes\n", (unsigned long long)distanceBytes);
    const uint64_t extra = calc_rep_dtm_remdeg_budget(solveBudget, hashBytes, deps.ram_used_bytes(),
                                                      distanceBytes + bitmapBytes);
    bool hasDiskDep = false;
    for (uint64_t ck : direct_child_keys(sig)) {
        const auto* dt = deps.find(ck);
        if (dt && dt->onDisk) { hasDiskDep = true; break; }
    }
    RepCaptureSummary summary;
    summary.build(n, streams, threads, extra, wdl, hasDiskDep);
    if (summary.bytes() && prof_enabled())
        std::fprintf(stderr, "[prof] rep-capture-cache %llu bytes\n", (unsigned long long)summary.bytes());
    auto solve = [&](auto& planes, auto index, auto single) {
        using Index = decltype(index);
        constexpr bool Single = decltype(single)::value;
        if (!seed_repetition_dtm_generic<Index, Single>(layout, isValid, wdl, planes, cfg.thinkDoubleChase,
                capture, threads, extra - summary.bytes(), summary.bytes() ? &summary : nullptr)) {
            error = "repetition DTM seed failed";
            return false;
        }
        releaseWdl();
        prof_mark("rep:dtm-seed");
        if (!refine_repetition_dtm_impl<Index, Single>(layout, planes, cfg.thinkDoubleChase, capture, threads,
                summary.bytes() ? &summary : nullptr, extra - summary.bytes())) {
            error = "repetition DTM refinement failed";
            return false;
        }
        prof_mark("rep:dtm-ref");
        return true;
    };
    auto dispatch = [&](auto& planes, auto index) {
        return sym ? solve(planes, index, std::true_type{}) : solve(planes, index, std::false_type{});
    };
    auto run = [&](auto& planes) {
        return n <= UINT32_MAX ? dispatch(planes, uint32_t{}) : dispatch(planes, uint64_t{});
    };
    if (indexed) {
        DtmPlaneView<true> planes[2] = {{distances[0].data(), &ranks[0]}, {distances[1].data(), &ranks[1]}};
        if (!run(planes)) return false;
    } else {
        DtmPlaneView<false> planes[2] = {{distances[0].data()}, {distances[1].data()}};
        if (!run(planes)) return false;
    }
    summary.reset();
    auto word_at = [&](int stream, uint64_t i) -> uint16_t {
        if (!indexed) return distances[stream][i];
        const uint64_t slot = ranks[stream].slot(i);
        return slot == UINT64_MAX ? 0xFFFFu : distances[stream][slot];
    };
    StatBlock stat{};
    bool canNarrowAll = true;
    for (int s = 0; s < 2; ++s) {
        struct Partial { uint64_t win = 0, loss = 0, draw = 0, invalid = 0, index = 0; uint16_t max = 0; bool canNarrow = true; };
        std::vector<Partial> partial(threads);
        std::atomic<uint64_t> next{0};
        const int stream = sym ? 0 : s;
        parallel_workers(threads, [&](int tid) {
            auto& p = partial[tid];
            auto accum = [&](uint64_t i, uint16_t word) {
                if (word == 0xFFFFu) { ++p.invalid; return; }
                const auto value = uint16_t(word & (kDtmWin | kDtmPly));
                if (!value) { ++p.draw; return; }
                if ((value & ~0x087Fu) || value == 0x0800u) p.canNarrow = false;
                if (!(value & kDtmWin)) { ++p.loss; return; }
                ++p.win;
                const auto d = uint16_t(value & kDtmPly);
                if (d > p.max || (d == p.max && i < p.index)) { p.max = d; p.index = i; }
            };
            for (uint64_t lo; (lo = next.fetch_add(4096, std::memory_order_relaxed)) < n;) {
                const uint64_t hi = std::min<uint64_t>(n, lo + 4096);
                if (indexed && !(sym && s == 1)) {
                    uint64_t validCnt = 0;
                    ranks[stream].for_each_in_range(lo, hi, [&](uint64_t i, uint64_t slot) {
                        ++validCnt;
                        accum(i, distances[stream][slot]);
                    });
                    p.invalid += (hi - lo) - validCnt;
                } else {
                    for (uint64_t i = lo; i < hi; ++i)
                        accum(i, word_at(stream, sym && s == 1 ? layout.flip_index(i) : i));
                }
            }
        });
        for (const auto& p : partial) {
            stat.longwinCount[s] += p.win; stat.normalCount[s] += p.loss;
            stat.zeroCount[s] += p.draw; stat.invalidCount[s] += p.invalid;
            if (!p.canNarrow) canNarrowAll = false;
            if (p.max > stat.maxDistance[s] || (p.max == stat.maxDistance[s] && p.index < stat.maxIdx[s])) {
                stat.maxDistance[s] = p.max; stat.maxIdx[s] = p.index;
            }
        }
        if (stat.maxDistance[s]) {
            RetroLayout::Position p;
            layout.decode<false>(stat.maxIdx[s], p);
            stat.text[s] = format_info_board_text(p.board, s);
        }
    }
    bool empty[2] = {true, true};
    for (int s = 0; s < streams; ++s) empty[s] = !stat.longwinCount[s] && !stat.normalCount[s];
    constexpr uint64_t wordsPerBlock = (1ull << 20) / sizeof(uint16_t);
    const auto strides = cfg.packInvalidDist ? compute_u16_strides(layout.cfg) : std::vector<size_t>{};
    ValidBitsProducer validProducer;
    if (cfg.packInvalidDist) {
        validProducer = [&](unsigned s, uint32_t block, uint8_t* dst, size_t entries) {
            std::memset(dst, 0, (entries + 7) / 8);
            const uint64_t base = uint64_t(block) * wordsPerBlock;
            for (size_t i = 0; i < entries; ++i) if (word_at(s, base + i) != 0xFFFFu) bm_set(dst, i);
        };
    }
    const std::string base = "dtm/" + material_name(sig);
    const auto path = base + ".lzdtm";
    if (!write_lzdt_stream(path, 0xC7B382A6u, n, streams, empty,
            [&](unsigned s, uint32_t block, uint8_t* dst, size_t len) {
                const uint64_t baseIndex = uint64_t(block) * wordsPerBlock;
                auto* out = reinterpret_cast<uint16_t*>(dst);
                for (size_t i = 0; i < len / sizeof(uint16_t); ++i) {
                    const auto word = word_at(s, baseIndex + i);
                    out[i] = word == 0xFFFFu ? 0u : uint16_t(word & (kDtmWin | kDtmPly));
                }
            }, material_aux(sig), cfg.threads, 0, validProducer, cfg.packInvalidDist ? &strides : nullptr,
            calc_compress_mem_budget(hashBytes, distanceBytes + deps.ram_used_bytes())) ||
        !write_file_simple(base + ".info", build_stat_block(stat))) {
        error = "write repetition DTM failed";
        return false;
    }
    deps.register_disk_path(pack_material_key(sig), path);
    if (!indexed && parentRefs > 0) {
        for (int s = 0; s < streams; ++s) {
            fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t i = lo; i < hi; ++i) {
                    auto& word = distances[s][i];
                    word = word == 0xFFFFu ? 0u : uint16_t(word & (kDtmWin | kDtmPly));
                }
            });
        }
        DepStore::RamHint hint;
        hint.known = true;
        hint.canNarrow = canNarrowAll;
        hint.nonZero[0] = stat.longwinCount[0] + stat.normalCount[0];
        hint.nonZero[1] = stat.longwinCount[1] + stat.normalCount[1];
        hint.allZero = (hint.nonZero[0] == 0 && (sym || hint.nonZero[1] == 0));
        return deps.store_from_ram(sig, sym, layout.cfg, distances, parentRefs, threads, hint);
    }
    return true;
}

bool refine_repetition_dtm(TableCtx& tc, bool thinkDoubleChase, const DtmCaptureLookup& capture) {
    if (!tc.count || tc.dtm[0].size() != tc.count || tc.dtm[1].size() != tc.count) return false;
    RetroLayout layout(tc.cfg, false);
    uint16_t* ptrs[2] = {tc.dtm[0].data(), tc.dtm[1].data()};
    return refine_repetition_dtm_fast(layout, ptrs, false, thinkDoubleChase,
        [&](uint8_t victim, int stream, const RetroLayout::Position& p, int from, int to) {
            Board child = p.board;
            child.make(make_move(from, to));
            return capture(victim, stream, child);
        }, 1);
}

// ---------------------------------------------------------------------------
// Calibrated resource estimation, disk check, and auto-router
// ---------------------------------------------------------------------------
namespace {

uint64_t mul_sat(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > UINT64_MAX / b) return UINT64_MAX;
    return a * b;
}

uint64_t mul_div_ceil_sat(uint64_t a, uint64_t num, uint64_t den) {
    if (a == 0 || num == 0) return 0;
    const uint64_t q = a / den;
    const uint64_t r = a % den;
    const uint64_t hi = mul_sat(q, num);
    const uint64_t lo = (mul_sat(r, num) + den - 1ull) / den;
    return (hi > UINT64_MAX - lo) ? UINT64_MAX : (hi + lo);
}

const char* solver_mode_label(SolverMode m) {
    switch (m) {
    case SolverMode::Auto: return "auto";
    case SolverMode::Compact: return "compact";
    case SolverMode::PawnSlice: return "slice";
    case SolverMode::Bitmap: return "bitmap";
    case SolverMode::External: return "external";
    }
    return "unknown";
}

std::vector<MaterialSignature> direct_child_sigs(const MaterialSignature& sig) {
    std::vector<MaterialSignature> out;
    std::set<uint64_t> seen;
    auto add = [&](MaterialSignature r) {
        const bool has = r.red.rook || r.red.knight || r.red.cannon || r.red.pawn ||
                         r.black.rook || r.black.knight || r.black.cannon || r.black.pawn;
        if (!has) return;
        const auto canon = canonical_material(r, nullptr);
        const uint64_t k = pack_material_key(canon);
        if (seen.insert(k).second) out.push_back(canon);
    };
    if (sig.red.advisor) { auto r = sig; --r.red.advisor; add(r); }
    if (sig.red.bishop)  { auto r = sig; --r.red.bishop;  add(r); }
    if (sig.red.knight)  { auto r = sig; --r.red.knight;  add(r); }
    if (sig.red.rook)    { auto r = sig; --r.red.rook;    add(r); }
    if (sig.red.cannon)  { auto r = sig; --r.red.cannon;  add(r); }
    if (sig.red.pawn)    { auto r = sig; --r.red.pawn;    add(r); }
    if (sig.black.advisor) { auto r = sig; --r.black.advisor; add(r); }
    if (sig.black.bishop)  { auto r = sig; --r.black.bishop;  add(r); }
    if (sig.black.knight)  { auto r = sig; --r.black.knight;  add(r); }
    if (sig.black.rook)    { auto r = sig; --r.black.rook;    add(r); }
    if (sig.black.cannon)  { auto r = sig; --r.black.cannon;  add(r); }
    if (sig.black.pawn)    { auto r = sig; --r.black.pawn;    add(r); }
    return out;
}

uint16_t rd_le16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

uint64_t rd_le64(const uint8_t* p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= uint64_t(p[i]) << (8 * i);
    return x;
}

std::string strip_trailing_slash(std::string s) {
    while (!s.empty() && (s.back() == '/' || s.back() == '\\')) s.pop_back();
    return s;
}

std::string find_file_in_roots(const std::vector<std::string>& searchPaths,
                               const std::string& subdir,
                               const std::string& filename) {
    const std::string local = subdir + "/" + filename;
    if (file_exists_nonempty(local)) return local;
    for (const auto& rawDir : searchPaths) {
        const std::string dir = strip_trailing_slash(rawDir);
        if (dir.empty()) continue;
        const std::string p1 = dir + "/" + subdir + "/" + filename;
        if (file_exists_nonempty(p1)) return p1;
        const std::string p2 = dir + "/" + filename;
        if (file_exists_nonempty(p2)) return p2;
    }
    return {};
}

} // namespace

uint64_t calc_compact_ram_bytes(uint64_t count, bool symmetric, bool repRules, bool needDtm) {
    if (repRules) {
        // DTC embeds 8-bit degree inside code_ (zero deg_ array -> 2.125N / 4.25N);
        // Phase A3 repetition DTM peaks at 2.625N (sym) / 5.0N (asym) with valid folded into wdl.
        if (needDtm) return calc_rep_dtm_ram_bytes(count, symmetric);
        return mul_div_ceil_sat(count, symmetric ? 18ull : 36ull, 8ull); // 2.25N / 4.5N
    }
    return mul_sat(count, symmetric ? 4ull : 7ull);
}

uint64_t calc_rep_dtm_ram_bytes(uint64_t count, bool symmetric) {
    // Calibrated peak for repetition DTM (valid folded into 2-bit wdl, bmLoss reused as settledWin,
    // seenBm allocated after bmWin freed, hybrid dense/sparse Stage 3/5/refine with bounded buckets):
    //   2*s*N (u16 dtm) + 0.25*s*N (wdl+valid) + 0.125*s*N (unsettled) + 0.25*N (2 shared bitmaps)
    //   = 2.625 * N (sym, s=1) or 5.0 * N (asym, s=2) -> strictly lower than 18.2's 5.25N!
    return mul_div_ceil_sat(count, symmetric ? 21ull : 40ull, 8ull);
}

uint64_t calc_rep_dtm_route_bytes(uint64_t count, bool symmetric, uint64_t packedDistanceBytes) {
    if (!packedDistanceBytes) return calc_rep_dtm_ram_bytes(count, symmetric);
    const uint64_t bitmapBytes = mul_sat((count / 8 + (count % 8 != 0)), symmetric ? 6 : 10);
    return packedDistanceBytes > UINT64_MAX - bitmapBytes ? UINT64_MAX : packedDistanceBytes + bitmapBytes;
}

uint64_t calc_bitmap_ram_bytes(uint64_t count, bool symmetric, bool repRules, bool needDtm) {
    if (!repRules) {
        return mul_div_ceil_sat(count, symmetric ? 7ull : 14ull, 10ull);
    }
    if (needDtm) {
        return calc_rep_dtm_ram_bytes(count, symmetric);
    }
    // Repetition DTC adjudication without DTM:
    //   s*N (u8 flags) + (4*s + 1) * ceil(N/8) bitmaps (valid/win/loss/blocked + seenBm)
    //   = 1.625 * N (sym, s=1) or 3.125 * N (asym, s=2).
    return mul_div_ceil_sat(count, symmetric ? 13ull : 25ull, 8ull);
}

uint64_t calc_external_tmp_bytes(uint64_t count, bool symmetric, bool repRules) {
    // Shard bitmaps (0.5*s*N) + ExtDeltaLayer (~1.5-2.0*s*N) + cross-shard seed/msg queues
    // + sparse adj/checkpoints (~1.0-1.5*s*N) => ~3.5*s*N (non-rep) / ~4.0*s*N (rep).
    const uint64_t s = symmetric ? 1ull : 2ull;
    return mul_div_ceil_sat(count, s * (repRules ? 40ull : 35ull), 10ull);
}

uint64_t calc_direct_deps_ram_bytes(const MaterialSignature& sig) {
    uint64_t total = 0;
    for (const auto& child : direct_child_sigs(sig)) {
        auto cfgOpt = build_rank_config(child);
        if (!cfgOpt) continue;
        const uint64_t streams = (child.red == child.black) ? 1ull : 2ull;
        const uint64_t bytes = mul_sat(cfgOpt->logicalEntryCount, streams * sizeof(uint16_t));
        total = (total > UINT64_MAX - bytes) ? UINT64_MAX : (total + bytes);
    }
    return total;
}

uint64_t calc_table_solve_budget(const GenConfig& cfg, uint64_t directDepsBytes) {
    const uint64_t totalBytes = mul_sat(cfg.hashMB, 1024ull * 1024ull);
    const uint64_t floor65 = (totalBytes / 100ull) * 65ull + ((totalBytes % 100ull) * 65ull) / 100ull;
    if (cfg.depRamMB > 0 || cfg.depLruMB > 0) {
        const uint64_t explicitDep = mul_sat(cfg.depRamMB + cfg.depLruMB, 1024ull * 1024ull);
        const uint64_t avail = (totalBytes > explicitDep) ? (totalBytes - explicitDep) : (totalBytes / 2ull);
        const uint64_t cap85 = (totalBytes / 100ull) * 85ull;
        const uint64_t raw = (avail / 100ull) * 90ull;
        return std::min(cap85, std::max(totalBytes / 2ull, raw));
    }
    // Dynamic budget split (no 4 GiB / 1 GiB cap):
    // Reserve what direct children actually need (up to 25% of Hash), plus LRU if spilling,
    // while keeping >= 15% of Hash headroom for encoders/buckets/allocator overhead.
    const uint64_t cap85 = (totalBytes / 100ull) * 85ull;
    const uint64_t depCap25 = totalBytes / 4ull;
    const uint64_t depWithPad = (directDepsBytes > UINT64_MAX - (64ull << 20))
                                    ? UINT64_MAX
                                    : (directDepsBytes + (64ull << 20));
    const uint64_t depReserve = std::min(depWithPad, depCap25);
    const uint64_t lruReserve = (directDepsBytes > depReserve)
                                    ? std::min(totalBytes / 10ull,
                                               std::max<uint64_t>(64ull << 20, (directDepsBytes - depReserve) / 2ull))
                                    : std::min<uint64_t>(64ull << 20, totalBytes / 16ull);
    const uint64_t raw = (totalBytes > depReserve + lruReserve)
                             ? (totalBytes - depReserve - lruReserve)
                             : floor65;
    return std::max(floor65, std::min(cap85, raw));
}

uint64_t calc_min_hash_mb_for_solve(uint64_t requiredSolveBytes) {
    // Exact minimum Hash (MiB) where per-table tight dep-cache fallback covers requiredSolveBytes:
    // tightSolveBudget = min(0.85 * H, 0.90 * (H - min(48 GiB, H * 3/32))).
    const uint64_t hCap85 = mul_div_ceil_sat(requiredSolveBytes, 100ull, 85ull);
    const uint64_t hFixed = mul_div_ceil_sat(requiredSolveBytes, 100ull, 90ull);
    const uint64_t hFixedPad = (hFixed > UINT64_MAX - (48ull << 30)) ? UINT64_MAX : (hFixed + (48ull << 30));
    const uint64_t hProp = mul_div_ceil_sat(requiredSolveBytes, 320ull, 261ull); // 0.90 * 29/32
    const uint64_t minBytes = std::max(hCap85, std::min(hFixedPad, hProp));
    return mul_div_ceil_sat(minBytes, 1ull, 1024ull * 1024ull);
}

uint64_t get_dir_free_bytes(const std::string& dir) {
    const std::string target = dir.empty() ? "." : dir;
#ifdef _WIN32
    ULARGE_INTEGER avail{}, total{}, freeBytes{};
    if (GetDiskFreeSpaceExA(target.c_str(), &avail, &total, &freeBytes)) {
        return (uint64_t)avail.QuadPart;
    }
    if (GetDiskFreeSpaceExA(".", &avail, &total, &freeBytes)) {
        return (uint64_t)avail.QuadPart;
    }
    return 0;
#else
    struct statvfs st{};
    if (statvfs(target.c_str(), &st) == 0) {
        return mul_sat((uint64_t)st.f_bavail, (uint64_t)st.f_frsize);
    }
    if (statvfs(".", &st) == 0) {
        return mul_sat((uint64_t)st.f_bavail, (uint64_t)st.f_frsize);
    }
    return 0;
#endif
}

namespace {

struct CacheTier {
    bool tight = false;
    uint64_t solveBudget = 0;
    uint64_t fixedDepRam = 0;  // non-zero when user-explicit or tight fallback
    uint64_t fixedDepLru = 0;
};

const char* block_reason_label(BlockReason r) {
    switch (r) {
        case BlockReason::Memory:        return "MEM";
        case BlockReason::TempDisk:      return "DISK";
        case BlockReason::DependencyDtm: return "DEP-DTM";
        default:                         return "OK";
    }
}

} // namespace

RouteDecision decide_table_route(const MaterialSignature& sigCanonical,
                                 const RankConfig& rank,
                                 const GenConfig& cfg,
                                 bool needDtm,
                                 int parentRefs) {
    RouteDecision d;
    const uint64_t count = rank.logicalEntryCount;
    const bool sym = (sigCanonical.red == sigCanonical.black);
    const bool repRules = has_repetition_rules_sig(sigCanonical);
    const bool hasPawns = can_pawn_slice(sigCanonical);
    const std::string name = material_name(sigCanonical);
    const uint64_t s = sym ? 1ull : 2ull;
    const uint64_t totalBytes = mul_sat(cfg.hashMB, 1024ull * 1024ull);

    d.directDepsBytes = calc_direct_deps_ram_bytes(sigCanonical);
    d.effectiveNeedDtm = needDtm;

    const uint64_t compactNoDtm = calc_compact_ram_bytes(count, sym, repRules, false);
    const uint64_t repDtmNeed = calc_rep_dtm_route_bytes(count, sym, cfg.repDtmPackedBytes);
    const uint64_t bitmapNoDtm = calc_bitmap_ram_bytes(count, sym, repRules, false);
    const uint64_t compactFull = repRules && cfg.repDtmPackedBytes ? std::max(compactNoDtm, repDtmNeed)
        : calc_compact_ram_bytes(count, sym, repRules, true);
    const uint64_t bitmapFull = repRules && cfg.repDtmPackedBytes ? std::max(bitmapNoDtm, repDtmNeed)
        : calc_bitmap_ram_bytes(count, sym, repRules, true);

    // Build per-table cache tiers:
    // - Tier 0 (fast): default dynamic DepStore budget (65%-85% solveBudget).
    // - Tier 1 (tight fallback): shrink DepStore to <= 32 GiB RAM + 16 GiB LRU (scaled down on small RAM)
    //   ONLY for tables where Tier 0 cannot fit, unlocking up to 85% solveBudget per table without
    //   slowing down smaller tables in the batch.
    std::vector<CacheTier> tiers;
    const uint64_t fastSolve = calc_table_solve_budget(cfg, d.directDepsBytes);
    if (cfg.depRamMB > 0 || cfg.depLruMB > 0) {
        const uint64_t expRam = cfg.depRamMB > 0
            ? mul_sat(cfg.depRamMB, 1024ull * 1024ull)
            : std::max<uint64_t>(64ull << 20, totalBytes / 4ull);
        const uint64_t expLru = cfg.depLruMB > 0
            ? mul_sat(cfg.depLruMB, 1024ull * 1024ull)
            : std::max<uint64_t>(64ull << 20, totalBytes / 10ull);
        tiers.push_back({false, fastSolve, expRam, expLru});
    } else {
        tiers.push_back({false, fastSolve, 0ull, 0ull});
        const uint64_t tightRamCap = std::min<uint64_t>(32ull << 30, std::max<uint64_t>(4ull << 20, totalBytes / 16ull));
        const uint64_t tightLruCap = std::min<uint64_t>(16ull << 30, std::max<uint64_t>(4ull << 20, totalBytes / 32ull));
        const uint64_t tightDepRam = (d.directDepsBytes > 0)
            ? std::min<uint64_t>(d.directDepsBytes + std::min<uint64_t>(64ull << 20, totalBytes / 32ull), tightRamCap)
            : std::min<uint64_t>(4ull << 20, tightRamCap);
        const uint64_t tightDepLru = (d.directDepsBytes > tightDepRam)
            ? tightLruCap
            : std::min<uint64_t>(4ull << 20, tightLruCap);
        const uint64_t explicitDep = tightDepRam + tightDepLru;
        const uint64_t avail = (totalBytes > explicitDep) ? (totalBytes - explicitDep) : (totalBytes / 2ull);
        const uint64_t cap85 = (totalBytes / 100ull) * 85ull;
        const uint64_t raw = (avail / 100ull) * 90ull;
        const uint64_t tightSolve = std::min(cap85, std::max(fastSolve, raw));
        if (tightSolve > fastSolve) {
            tiers.push_back({true, tightSolve, tightDepRam, tightDepLru});
        }
    }

    const bool checkDisk = (!cfg.ignoreDiskCheck && count >= (1ull << 20));
    const uint64_t availTmp = checkDisk
        ? ((cfg.tmpLimitMB > 0) ? mul_sat(cfg.tmpLimitMB, 1024ull * 1024ull) : get_dir_free_bytes(cfg.tmpDir))
        : 0ull;

    // Partition DepStore RAM/LRU budgets for a candidate (backend, tier, estSolveRam).
    auto compute_dep_budgets = [&](const CacheTier& tier, uint64_t estSolveRam,
                                   uint64_t& depRamOut, uint64_t& depLruOut) {
        if (tier.fixedDepRam > 0 || tier.fixedDepLru > 0) {
            depRamOut = tier.fixedDepRam;
            depLruOut = tier.fixedDepLru;
            return;
        }
        const uint64_t usable90 = (totalBytes / 100ull) * 90ull;
        const uint64_t rem = (usable90 > estSolveRam)
            ? (usable90 - estSolveRam)
            : std::max<uint64_t>(128ull << 20, totalBytes / 8ull);
        if (d.directDepsBytes > 0 && rem >= d.directDepsBytes + (128ull << 20)) {
            depRamOut = std::max<uint64_t>(64ull << 20, rem - (128ull << 20));
            depLruOut = std::min<uint64_t>(256ull << 20, std::max<uint64_t>(64ull << 20, rem / 8ull));
        } else {
            depRamOut = std::max<uint64_t>(64ull << 20, (rem * 45ull) / 100ull);
            depLruOut = std::max<uint64_t>(64ull << 20, (rem * 45ull) / 100ull);
        }
    };

    struct EvalResult {
        bool memOk = false;
        bool diskOk = false;
        uint64_t estSolveRam = 0;
        uint64_t estTmpDisk = 0;
        uint64_t hardTmpFloor = 0;
        uint64_t minReqRam = 0;
        uint64_t depRam = 0;
        uint64_t depLru = 0;
        PawnSlicePlan slicePlan;
    };

    auto eval_candidate = [&](SolverMode be, const CacheTier& tier, bool wantDtm) -> EvalResult {
        EvalResult r;
        uint64_t baseTmp = 0;
        uint64_t floorPct = 80ull;

        if (be == SolverMode::Compact) {
            const uint64_t need = wantDtm ? compactFull : compactNoDtm;
            r.estSolveRam = need;
            r.minReqRam = need;
            r.memOk = (need <= tier.solveBudget);
            baseTmp = 0ull; // Backend A writes zero backend scratch; only spilled deps use tmpDir.
            floorPct = 80ull;
        } else if (be == SolverMode::PawnSlice) {
            if (!hasPawns) return r;
            r.slicePlan = plan_pawn_slicer(sigCanonical, rank, tier.solveBudget, totalBytes,
                                           wantDtm, cfg.sliceBitmap, cfg.packInvalidDist, cfg.repDtmPackedBytes);
            r.estSolveRam = r.slicePlan.estPeakRamBytes;
            r.minReqRam = r.slicePlan.minRequiredRamBytes;
            r.memOk = r.slicePlan.valid && r.slicePlan.feasible;
            baseTmp = r.slicePlan.estTmpDiskBytes;
            floorPct = 80ull;
        } else if (be == SolverMode::Bitmap) {
            const uint64_t need = wantDtm ? bitmapFull : bitmapNoDtm;
            r.estSolveRam = need;
            r.minReqRam = need;
            r.memOk = (need <= tier.solveBudget);
            baseTmp = mul_sat(count, s * 2ull);
            floorPct = 80ull;
        } else {
            // External sharded backend
            const uint64_t shardRam = (cfg.shardMB > 0)
                ? mul_sat(cfg.shardMB, 1024ull * 1024ull)
                : std::min<uint64_t>(tier.solveBudget / 2ull,
                                     std::max<uint64_t>(256ull << 20, mul_sat(count, s) / 4ull));
            const uint64_t repReq = (repRules && wantDtm) ? repDtmNeed : 0ull;
            r.estSolveRam = std::max(shardRam, repReq);
            r.minReqRam = std::max<uint64_t>(repReq, (cfg.shardMB > 0) ? shardRam : (256ull << 20));
            r.memOk = (!repRules || !wantDtm || repDtmNeed <= tier.solveBudget) && (r.estSolveRam <= tier.solveBudget);
            baseTmp = calc_external_tmp_bytes(count, sym, repRules);
            floorPct = 70ull;
        }

        compute_dep_budgets(tier, r.estSolveRam, r.depRam, r.depLru);
        uint64_t spilledEst = 0;
        if (d.directDepsBytes > r.depRam) {
            spilledEst = (d.directDepsBytes - r.depRam) / 2ull;
        }
        r.estTmpDisk = (baseTmp > UINT64_MAX - spilledEst) ? UINT64_MAX : (baseTmp + spilledEst);
        r.hardTmpFloor = mul_div_ceil_sat(r.estTmpDisk, floorPct, 100ull);
        r.diskOk = (!checkDisk || availTmp == 0 || r.estTmpDisk == 0 || availTmp >= r.hardTmpFloor);
        return r;
    };

    auto apply_decision = [&](SolverMode be, const CacheTier& tier, const EvalResult& er, bool wantDtm) {
        d.backend = be;
        d.effectiveNeedDtm = wantDtm;
        d.usedTightDepCache = tier.tight;
        d.solveBudgetBytes = tier.solveBudget;
        d.repDtmPackedBytes = wantDtm ? cfg.repDtmPackedBytes : 0;
        d.estSolveRamBytes = er.estSolveRam;
        d.estTmpDiskBytes = er.estTmpDisk;
        d.depRamBytes = er.depRam;
        d.depLruBytes = er.depLru;
        if (be == SolverMode::PawnSlice) {
            d.sliceAutoBitmap = (er.slicePlan.bitmapLayers > 0);
            d.sliceBitmapLayers = er.slicePlan.bitmapLayers;
            d.sliceBucketLayers = er.slicePlan.bucketLayers;
            d.sliceDiskChildLayers = er.slicePlan.diskChildLayers;
        } else {
            d.sliceAutoBitmap = false;
            d.sliceBitmapLayers = 0;
            d.sliceBucketLayers = 0;
            d.sliceDiskChildLayers = 0;
        }
    };

    // Try selecting the best feasible backend for a fixed completeness target `wantDtm`.
    // Returns true if a feasible (RAM + temp disk) candidate was found.
    struct FailureTrack {
        bool anyMemOk = false;
        SolverMode diskBlockedBe = SolverMode::External;
        uint64_t minDiskNeed = UINT64_MAX;
        uint64_t minDiskFloor = UINT64_MAX;
        SolverMode memBlockedBe = SolverMode::Compact;
        uint64_t minRamNeed = UINT64_MAX;
        uint64_t maxSolveBudget = 0;
        std::string extraMemReason;
    };

    auto try_route = [&](bool wantDtm, FailureTrack& fail) -> bool {
        // Build ordered backend preference list (fastest first).
        std::vector<SolverMode> order;
        if (cfg.mode == SolverMode::Compact) {
            order = {SolverMode::Compact};
        } else if (cfg.mode == SolverMode::PawnSlice) {
            if (hasPawns) order = {SolverMode::PawnSlice};
            else order = {SolverMode::Compact, SolverMode::Bitmap, SolverMode::External};
        } else if (cfg.mode == SolverMode::Bitmap) {
            order = {SolverMode::Bitmap};
        } else if (cfg.mode == SolverMode::External) {
            order = {SolverMode::External};
        } else {
            // Auto ladder: fast in-memory -> per-layer slice -> bitmap -> external.
            // Within each backend, try fast dep cache first, then per-table tight dep cache fallback.
            order.push_back(SolverMode::Compact);
            if (hasPawns) order.push_back(SolverMode::PawnSlice);
            order.push_back(SolverMode::Bitmap);
            order.push_back(SolverMode::External);
        }

        for (SolverMode be : order) {
            for (const CacheTier& tier : tiers) {
                fail.maxSolveBudget = std::max(fail.maxSolveBudget, tier.solveBudget);
                const EvalResult er = eval_candidate(be, tier, wantDtm);

                // Explicit `--mode compact` honors user override (still adopts tight dep cache if needed).
                if (cfg.mode == SolverMode::Compact) {
                    if (er.memOk || &tier == &tiers.back()) {
                        apply_decision(be, tier, er, wantDtm);
                        d.feasible = true;
                        d.blockReason = BlockReason::None;
                        return true;
                    }
                    continue;
                }

                if (er.memOk && er.diskOk) {
                    apply_decision(be, tier, er, wantDtm);
                    d.feasible = true;
                    d.blockReason = BlockReason::None;
                    return true;
                }
                if (er.memOk && !er.diskOk) {
                    fail.anyMemOk = true;
                    if (er.estTmpDisk < fail.minDiskNeed) {
                        fail.minDiskNeed = er.estTmpDisk;
                        fail.minDiskFloor = er.hardTmpFloor;
                        fail.diskBlockedBe = be;
                        apply_decision(be, tier, er, wantDtm);
                    }
                } else if (!er.memOk) {
                    if (er.minReqRam > 0 && er.minReqRam < fail.minRamNeed) {
                        fail.minRamNeed = er.minReqRam;
                        fail.memBlockedBe = be;
                        if (be == SolverMode::PawnSlice && !er.slicePlan.reason.empty()) {
                            fail.extraMemReason = er.slicePlan.reason;
                        } else {
                            fail.extraMemReason.clear();
                        }
                        if (!fail.anyMemOk) apply_decision(be, tier, er, wantDtm);
                    }
                }
            }
        }
        return false;
    };

    FailureTrack fail;
    if (try_route(needDtm, fail)) {
        return d;
    }

    // Explicit SaveDTM=auto fallback for leaf repetition-rule tables ONLY (never silent for SaveDTM=1 or deps).
    if (repRules && needDtm && cfg.saveDtm == SaveDtmMode::Auto && parentRefs == 0 && cfg.mode == SolverMode::Auto) {
        FailureTrack failNoDtm;
        if (try_route(false, failNoDtm)) {
            d.fellBackNoDtm = true;
            return d;
        }
        // If even WDL+DTC failed (e.g., disk full), report that concrete blocker.
        fail = failNoDtm;
    }

    d.feasible = false;
    if (fail.anyMemOk) {
        d.blockReason = BlockReason::TempDisk;
        d.error = std::string(solver_mode_label(fail.diskBlockedBe)) +
                  " backend: insufficient temp disk space in '" + cfg.tmpDir + "' for " + name +
                  " (need ~" + std::to_string(fail.minDiskNeed >> 20) + " MiB, hard floor " +
                  std::to_string(fail.minDiskFloor >> 20) + " MiB, available " +
                  std::to_string(availTmp >> 20) + " MiB; expand --tmp / Tmp_Path or pass --ignore-disk-check)";
    } else {
        const uint64_t reqBytes = (repRules && needDtm) ? repDtmNeed : fail.minRamNeed;
        const uint64_t needMiB = (reqBytes + (1ull << 20) - 1ull) >> 20;
        const uint64_t minHashMB = calc_min_hash_mb_for_solve(reqBytes);
        const bool depForcedDtm = (repRules && needDtm && parentRefs > 0);
        d.blockReason = depForcedDtm ? BlockReason::DependencyDtm : BlockReason::Memory;
        if (repRules && needDtm) {
            d.error = std::string(solver_mode_label(d.backend)) + " backend: repetition-rule DTM for " + name +
                      " requires ~" + std::to_string(needMiB) + " MiB RAM (exceeds max solve budget " +
                      std::to_string(fail.maxSolveBudget >> 20) + " MiB even with tight dep cache; set -m / Hash >= " +
                      std::to_string(minHashMB) +
                      (parentRefs == 0 ? ", or set SaveDTM=0/auto (--no-dtm / --auto-dtm) for WDL+DTC only)"
                                       : "; table is required as a DTM dependency for higher tables)");
        } else {
            d.error = std::string(solver_mode_label(fail.memBlockedBe)) + " backend: " + name + " requires ~" +
                      std::to_string(needMiB) + " MiB RAM (exceeds max solve budget " +
                      std::to_string(fail.maxSolveBudget >> 20) + " MiB; set -m / Hash >= " +
                      std::to_string(minHashMB) + ")";
        }
    }
    return d;
}

// ---------------------------------------------------------------------------
// Generator driver (pruned incremental closure, verification, locality scheduling)
// ---------------------------------------------------------------------------
namespace {
RouteDecision choose_generation_route(const MaterialSignature& sig, const RankConfig& rank,
                                      const GenConfig& cfg, bool needDtm, int parentRefs) {
    const auto before = decide_table_route(sig, rank, cfg, needDtm, parentRefs);
    if (!needDtm || !has_repetition_rules_sig(sig)) return before;
    const bool denseFits = before.feasible && !before.fellBackNoDtm &&
        before.estSolveRamBytes <= before.solveBudgetBytes;
    if (denseFits && (cfg.mode != SolverMode::Auto || before.backend == SolverMode::Compact)) return before;
    const bool sym = sig.red == sig.black;
    const int streams = sym ? 1 : 2;
    GenConfig packed = cfg;
    const uint64_t rankBytes = PositionRank::storage_bytes(rank.logicalEntryCount) * streams;
    packed.repDtmPackedBytes = rankBytes;
    const auto floor = decide_table_route(sig, rank, packed, true, parentRefs);
    if (!floor.feasible || floor.fellBackNoDtm || floor.estSolveRamBytes > floor.solveBudgetBytes ||
        (denseFits && floor.backend == before.backend)) return before;

    // Count the legal slots for exactly the streams the solver will store.
    // This scan builds no move tables, ranks, or per-position arrays.
    RetroLayout layout(rank, false, /*buildMoves=*/false);
    std::atomic<uint64_t> legal{0};
    fast_parallel_for(0, layout.count, 4096, cfg.threads, [&](uint64_t lo, uint64_t hi) {
        uint64_t local = 0;
        const auto& geometry = retro_geo();
        for (uint64_t i = lo; i < hi; ++i) {
            RetroLayout::Position p;
            if (!layout.decode<true>(i, p)) continue;
            const auto& ray = geometry.routes[p.board.kingPos[0]][p.board.kingPos[1]];
            if ((ray.flags & RetroGeometry::File) && !p.occupied.intersects(ray.between)) continue;
            for (int s = 0; s < streams; ++s)
                local += !layout.in_check(p, p.occupied, s ^ 1, p.board.kingPos[s ^ 1]);
        }
        legal.fetch_add(local, std::memory_order_relaxed);
    });
    packed.repDtmPackedBytes = rankBytes + mul_sat(legal.load(), sizeof(uint16_t));
    if (packed.repDtmPackedBytes >= mul_sat(rank.logicalEntryCount, streams * sizeof(uint16_t))) return before;
    const auto after = decide_table_route(sig, rank, packed, true, parentRefs);
    if (!after.feasible || after.fellBackNoDtm || after.estSolveRamBytes > after.solveBudgetBytes) return before;
    if (denseFits && after.backend == before.backend) return before;
    return after;
}
} // namespace

Generator::Generator(const GenConfig& cfg) : cfg_(cfg) {
#ifdef _WIN32
    if (cfg.hashMB <= (SIZE_MAX >> 20))
        LargePageArena::instance().set_budget_bytes(size_t(cfg.hashMB) << 20);
    if (const char* arena = std::getenv("XQ_WIN_ARENA")) {
        if (std::strcmp(arena, "1") == 0 && cfg.hashMB <= (SIZE_MAX >> 20))
            LargeBufArena::instance().reserve(size_t(cfg.hashMB) << 20);
    }
#endif
    const uint64_t totalBytes = mul_sat(cfg_.hashMB, 1024ull * 1024ull);
    const uint64_t depRam = cfg_.depRamMB > 0
        ? mul_sat(cfg_.depRamMB, 1024ull * 1024ull)
        : std::max<uint64_t>(64ull << 20, totalBytes / 4ull);
    const uint64_t lruRam = cfg_.depLruMB > 0
        ? mul_sat(cfg_.depLruMB, 1024ull * 1024ull)
        : std::max<uint64_t>(64ull << 20, totalBytes / 10ull);
    deps_.configure(depRam, lruRam, cfg_.tmpDir);
}

bool Generator::verify_dtm_semantic(const MaterialSignature& sigCanonical, const RankConfig& rank,
                                    const std::string& lzdtmPath, const std::string& infoPath,
                                    std::string& reasonOut) const {
    LzdtFileMeta meta;
    if (!read_lzdt_meta(lzdtmPath, meta)) {
        reasonOut = "failed to read .lzdtm metadata";
        return false;
    }
    const bool sym = (sigCanonical.red == sigCanonical.black);
    const bool repRules = has_repetition_rules_sig(sigCanonical);
    const uint64_t count = rank.logicalEntryCount;
    RetroLayout layout(rank, sym);

    // 1. Optional .info cross-check: verify maxIdx decodes to a legal slot matching 0x800 | maxDistance.
    if (!infoPath.empty() && verify_info_file(infoPath)) {
        FILE* f = std::fopen(infoPath.c_str(), "rb");
        if (f) {
            uint8_t buf[0x148];
            const bool rdOk = (std::fread(buf, 1, sizeof(buf), f) == sizeof(buf));
            std::fclose(f);
            if (rdOk) {
                for (unsigned s = 0; s < meta.mirrorCount; ++s) {
                    const uint16_t maxDist = rd_le16(buf + 0x40 + 2 * s);
                    const uint64_t maxIdx = rd_le64(buf + 0x138 + 8 * s);
                    if (maxDist == 0) continue;
                    if (maxIdx >= count || !meta.stream[s].active) {
                        reasonOut = "dtm .info maxIdx out of range or absent stream";
                        return false;
                    }
                    const uint64_t byteOff = maxIdx * sizeof(uint16_t);
                    const uint32_t blk = (uint32_t)(byteOff / meta.stream[s].blockBytes);
                    const size_t inBlk = (size_t)(byteOff % meta.stream[s].blockBytes);
                    std::vector<uint8_t> raw;
                    if (!read_lzdt_block(lzdtmPath, meta, s, blk, raw) || inBlk + 2 > raw.size()) {
                        reasonOut = "failed to decode .info maxIdx block";
                        return false;
                    }
                    const uint16_t word = rd_le16(raw.data() + inBlk);
                    if (word != (uint16_t)(kWin | maxDist)) {
                        reasonOut = "dtm .info maxDistance/maxIdx disagrees with .lzdtm payload";
                        return false;
                    }
                }
            }
        }
    }

    // 2. Sample up to 8 evenly spaced blocks per active stream and validate legal DTM invariants.
    for (unsigned s = 0; s < meta.mirrorCount; ++s) {
        const auto& sm = meta.stream[s];
        if (!sm.active || sm.numBlocks == 0) continue;
        const uint32_t maxBlocks = std::min<uint32_t>(sm.numBlocks, 8u);
        for (uint32_t k = 0; k < maxBlocks; ++k) {
            const uint32_t blk = (maxBlocks == 1) ? 0u
                : (uint32_t)((uint64_t(k) * (sm.numBlocks - 1)) / (maxBlocks - 1));
            std::vector<uint8_t> raw;
            if (!read_lzdt_block(lzdtmPath, meta, s, blk, raw)) {
                reasonOut = "LZMA block decode failed during semantic probe";
                return false;
            }
            const uint64_t baseIdx = (uint64_t(blk) * sm.blockBytes) / sizeof(uint16_t);
            const size_t nEnt = raw.size() / sizeof(uint16_t);
            if (nEnt == 0) continue;
            const size_t step = std::max<size_t>(1, nEnt / 512);
            for (size_t j = 0; j < nEnt; j += step) {
                const uint64_t idx = baseIdx + j;
                if (idx >= count) break;
                RetroLayout::Position pos;
                if (!layout.decode<true>(idx, pos) || pos.board.in_check((int)s ^ 1)) continue;
                const uint16_t code = rd_le16(raw.data() + j * 2);
                // Legal DTM slot must only use low 12 bits (bit11 = win, bits 0..10 = ply distance).
                if ((code & ~0xFFFu) != 0) {
                    reasonOut = "illegal high bits in legal DTM slot (incompatible encoding)";
                    return false;
                }
                if (code == 0x800u || code == 0x801u) {
                    reasonOut = "impossible DTM win distance 0 or 1 (incompatible encoding)";
                    return false;
                }
                if (pos.board.no_legal_moves((int)s)) {
                    if (code != 1u) {
                        reasonOut = "checkmate/no-move position has DTM=" + std::to_string(code) +
                                    " (expected 1; incompatible DTM offset/encoding)";
                        return false;
                    }
                    continue;
                }
                if (!repRules && code != 0) {
                    const uint16_t dist = code & 0x7FFu;
                    const bool isWin = (code & kWin) != 0;
                    if (isWin && ((dist & 1u) != 0 || dist < 2)) {
                        reasonOut = "non-repetition DTM win has odd/invalid ply distance";
                        return false;
                    }
                    if (!isWin && ((dist & 1u) != 1)) {
                        reasonOut = "non-repetition DTM loss has even ply distance";
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

std::string Generator::find_verified_dep_lzdtm(const MaterialSignature& sigCanonical,
                                               const RankConfig& rank,
                                               bool /*isExternalHint*/) const {
    const std::string name = material_name(sigCanonical);
    const unsigned mc = (sigCanonical.red == sigCanonical.black) ? 1u : 2u;
    const uint32_t aux = material_aux(sigCanonical);
    const bool checkHash = (cfg_.verifyExisting == VerifyLevel::Checksum ||
                            cfg_.verifyExisting == VerifyLevel::Semantic);
    const bool checkSem = (cfg_.verifyExisting == VerifyLevel::Semantic);

    struct Cand { std::string lzdtm; std::string info; };
    std::vector<Cand> cands;
    cands.push_back({"dtm/" + name + ".lzdtm", "dtm/" + name + ".info"});
    for (const auto& rawDir : cfg_.searchPaths) {
        const std::string dir = strip_trailing_slash(rawDir);
        if (dir.empty()) continue;
        cands.push_back({dir + "/dtm/" + name + ".lzdtm", dir + "/dtm/" + name + ".info"});
        cands.push_back({dir + "/" + name + ".lzdtm", dir + "/" + name + ".info"});
    }

    for (const auto& c : cands) {
        if (!file_exists_nonempty(c.lzdtm)) continue;
        if (cfg_.verifyExisting == VerifyLevel::Off) return c.lzdtm;

        std::string reason;
        if (!verify_lzdt_file(c.lzdtm, 0xC7B382A6u, rank.logicalEntryCount, mc, aux, checkHash, &reason)) {
            std::fprintf(stderr, "[verify] REJECT dep %s (%s): %s\n", name.c_str(), c.lzdtm.c_str(), reason.c_str());
            std::fflush(stderr);
            continue;
        }
        if (checkSem && !verify_dtm_semantic(sigCanonical, rank, c.lzdtm, c.info, reason)) {
            std::fprintf(stderr, "[verify] REJECT dep %s (%s): %s\n", name.c_str(), c.lzdtm.c_str(), reason.c_str());
            std::fflush(stderr);
            continue;
        }
        return c.lzdtm;
    }
    return {};
}

bool Generator::target_complete_on_disk(const MaterialSignature& sigCanonical, const RankConfig& rank,
                                        bool needDtm, std::string* lzdtmOut) const {
    const std::string name = material_name(sigCanonical);
    const unsigned mc = (sigCanonical.red == sigCanonical.black) ? 1u : 2u;
    const uint32_t aux = material_aux(sigCanonical);
    const bool checkHash = (cfg_.verifyExisting == VerifyLevel::Checksum ||
                            cfg_.verifyExisting == VerifyLevel::Semantic);

    // 1. WDL (.lzw) in cwd or TB_Path
    const std::string lzwPath = find_file_in_roots(cfg_.searchPaths, "sjk", name + ".lzw");
    if (lzwPath.empty()) return false;
    if (cfg_.verifyExisting != VerifyLevel::Off) {
        std::string reason;
        if (!verify_lzw_file(lzwPath, rank.logicalEntryCount, mc, aux, checkHash, &reason)) {
            std::fprintf(stderr, "[verify] REJECT target %s (%s): %s\n", name.c_str(), lzwPath.c_str(), reason.c_str());
            std::fflush(stderr);
            return false;
        }
    }

    // 2. DTC (.lzdtc + .info) if requested
    if (cfg_.saveDtc) {
        const std::string dtcPath = find_file_in_roots(cfg_.searchPaths, "cjk", name + ".lzdtc");
        const std::string dtcInfo = find_file_in_roots(cfg_.searchPaths, "cjk", name + ".info");
        if (dtcPath.empty() || dtcInfo.empty()) return false;
        if (cfg_.verifyExisting != VerifyLevel::Off) {
            std::string reason;
            if (!verify_info_file(dtcInfo, &reason) ||
                !verify_lzdt_file(dtcPath, 0xB19122DEu, rank.logicalEntryCount, mc, aux, checkHash, &reason)) {
                std::fprintf(stderr, "[verify] REJECT target %s (%s): %s\n", name.c_str(), dtcPath.c_str(), reason.c_str());
                std::fflush(stderr);
                return false;
            }
        }
    }

    // 3. DTM (.lzdtm + .info) if requested (or needed as dependency)
    if (needDtm) {
        const std::string dtmPath = find_verified_dep_lzdtm(sigCanonical, rank);
        const std::string dtmInfo = find_file_in_roots(cfg_.searchPaths, "dtm", name + ".info");
        if (dtmPath.empty() || dtmInfo.empty()) return false;
        if (cfg_.verifyExisting != VerifyLevel::Off) {
            std::string reason;
            if (!verify_info_file(dtmInfo, &reason)) {
                std::fprintf(stderr, "[verify] REJECT target %s (%s): %s\n", name.c_str(), dtmInfo.c_str(), reason.c_str());
                std::fflush(stderr);
                return false;
            }
        }
        if (lzdtmOut) *lzdtmOut = dtmPath;
    }
    return true;
}

int Generator::generate(const std::string& mainName) {
    return generate_batch({mainName});
}

int Generator::generate_batch(const std::vector<std::string>& names) {
    std::vector<MaterialSignature> targets;
    std::set<uint64_t> targetKeys;
    for (const auto& name : names) {
        auto sigOpt = parse_material_name(name);
        if (!sigOpt) { error("bad material name: " + name); return 0; }
        const MaterialSignature sig = canonical_material(*sigOpt, nullptr);
        if (needs_reference_rules(sig)) {
            error(material_name(sig) + " needs 18.2 backend");
            return 0;
        }
        const uint64_t k = pack_material_key(sig);
        if (targetKeys.insert(k).second) targets.push_back(sig);
    }
    if (targets.empty()) return 0;
    mainKey_ = pack_material_key(targets.back());

    // -----------------------------------------------------------------------
    // Phase 1: Top-down pruned incremental closure
    //   - Explicit targets require full target deliverables (target_complete_on_disk).
    //   - Pure dependencies ONLY require a verified `.lzdtm` (in cwd or TB_Path);
    //     when found, recursion stops immediately (pruning the entire subtree!).
    // -----------------------------------------------------------------------
    std::map<uint64_t, MaterialSignature> keyToSig;
    std::map<uint64_t, RankConfig> keyToRank;
    auto ensure_rank = [&](const MaterialSignature& sig) -> const RankConfig* {
        const uint64_t k = pack_material_key(sig);
        auto it = keyToRank.find(k);
        if (it != keyToRank.end()) return &it->second;
        auto r = build_rank_config(sig);
        if (!r) return nullptr;
        keyToSig[k] = sig;
        auto ins = keyToRank.emplace(k, std::move(*r));
        return &ins.first->second;
    };

    std::set<uint64_t> willGenerate;
    std::set<uint64_t> skippedTargets;
    std::map<uint64_t, std::string> reusedDepPaths;
    std::map<uint64_t, int> refCounts;
    std::map<uint64_t, std::vector<uint64_t>> genChildren;
    std::queue<uint64_t> expandQ;

    for (const auto& t : targets) {
        const uint64_t tk = pack_material_key(t);
        const RankConfig* rk = ensure_rank(t);
        if (!rk) { error("enum build failed: " + material_name(t)); return 0; }
        const bool wantDump = keepMainWdl_ && (tk == mainKey_);
        bool targetNeedDtm = cfg_.want_dtm();
        if (cfg_.saveDtm == SaveDtmMode::Auto) {
            const RouteDecision rd = decide_table_route(t, *rk, cfg_, true, 0);
            targetNeedDtm = rd.effectiveNeedDtm;
        }
        std::string existingDtm;
        bool reusable = cfg_.skipExisting && !wantDump &&
            target_complete_on_disk(t, *rk, targetNeedDtm, &existingDtm);
        if (reusable && cfg_.saveDtm == SaveDtmMode::Auto && !targetNeedDtm && existingDtm.empty() &&
            choose_generation_route(t, *rk, cfg_, true, 0).effectiveNeedDtm) {
            reusable = target_complete_on_disk(t, *rk, true, &existingDtm);
        }
        if (reusable) {
            skippedTargets.insert(tk);
            if (!existingDtm.empty()) reusedDepPaths[tk] = existingDtm;
        } else {
            if (willGenerate.insert(tk).second) expandQ.push(tk);
        }
    }

    while (!expandQ.empty()) {
        const uint64_t uk = expandQ.front();
        expandQ.pop();
        const MaterialSignature& usig = keyToSig[uk];
        const auto children = direct_child_sigs(usig);
        auto& childKeys = genChildren[uk];
        for (const auto& csig : children) {
            const uint64_t ck = pack_material_key(csig);
            const RankConfig* crk = ensure_rank(csig);
            if (!crk) { error("enum build failed: " + material_name(csig)); return 0; }
            childKeys.push_back(ck);
            ++refCounts[ck];

            if (willGenerate.count(ck)) continue;
            if (reusedDepPaths.count(ck)) continue;

            // If this child was already a skipped target (e.g., passed in batch with --no-dtm),
            // verify it also has a valid .lzdtm before reusing it as a dependency!
            if (cfg_.skipExisting) {
                const std::string depPath = find_verified_dep_lzdtm(csig, *crk);
                if (!depPath.empty()) {
                    reusedDepPaths[ck] = depPath;
                    // Prune: do NOT recurse into csig's children!
                    continue;
                }
            }
            // Missing, missing-DTM, or rejected by verification -> must generate (with DTM)!
            skippedTargets.erase(ck);
            if (willGenerate.insert(ck).second) expandQ.push(ck);
        }
    }

    // Register verified reused dependency paths + exact planned refCounts in DepStore.
    for (const auto& kv : reusedDepPaths) {
        if (refCounts[kv.first] > 0) {
            deps_.register_disk_path(kv.first, kv.second);
            deps_.set_refcount(kv.first, refCounts[kv.first]);
        }
    }

    // -----------------------------------------------------------------------
    // Phase 2: Locality-aware topological scheduling of `willGenerate`
    //   Keep shared dependencies hot and minimize peak live dependency footprint:
    //   prefer ready nodes that finish consuming the largest active dependency
    //   (remaining refCount == 1), then nodes with most hot deps, then smaller N.
    // -----------------------------------------------------------------------
    std::map<uint64_t, int> inDeg;
    std::map<uint64_t, std::vector<uint64_t>> genParents;
    for (uint64_t uk : willGenerate) inDeg[uk] = 0;
    for (uint64_t uk : willGenerate) {
        for (uint64_t ck : genChildren[uk]) {
            if (willGenerate.count(ck)) {
                ++inDeg[uk];
                genParents[ck].push_back(uk);
            }
        }
    }

    std::vector<uint64_t> ready;
    for (const auto& kv : inDeg) {
        if (kv.second == 0) ready.push_back(kv.first);
    }

    std::vector<uint64_t> scheduled;
    scheduled.reserve(willGenerate.size());
    std::map<uint64_t, int> simRefs = refCounts;
    std::set<uint64_t> simHot; // deps already produced or loaded in current wave

    auto dep_bytes_of = [&](uint64_t k) -> uint64_t {
        const auto& s = keyToSig[k];
        const auto& r = keyToRank[k];
        return mul_sat(r.logicalEntryCount, (s.red == s.black ? 2ull : 4ull));
    };

    while (!ready.empty()) {
        size_t bestIdx = 0;
        uint64_t bestFreed = 0;
        uint64_t bestHotBytes = 0;
        size_t bestFanout = 0;
        uint64_t bestN = UINT64_MAX;
        bool hasBest = false;

        for (size_t i = 0; i < ready.size(); ++i) {
            const uint64_t uk = ready[i];
            uint64_t freed = 0;
            uint64_t hotB = 0;
            for (uint64_t ck : genChildren[uk]) {
                const uint64_t cb = dep_bytes_of(ck);
                if (simHot.count(ck)) hotB += cb;
                if (simRefs[ck] == 1) freed += cb;
            }
            const size_t fanout = genParents[uk].size();
            const uint64_t n = keyToRank[uk].logicalEntryCount;
            bool better = !hasBest;
            if (!better) {
                if (freed != bestFreed) better = (freed > bestFreed);
                else if (hotB != bestHotBytes) better = (hotB > bestHotBytes);
                else if (fanout != bestFanout) better = (fanout > bestFanout);
                else better = (n < bestN);
            }
            if (better) {
                hasBest = true;
                bestIdx = i;
                bestFreed = freed;
                bestHotBytes = hotB;
                bestFanout = fanout;
                bestN = n;
            }
        }

        const uint64_t pick = ready[bestIdx];
        ready.erase(ready.begin() + (ptrdiff_t)bestIdx);
        scheduled.push_back(pick);

        for (uint64_t ck : genChildren[pick]) {
            simHot.insert(ck);
            if (--simRefs[ck] <= 0) simHot.erase(ck);
        }
        if (refCounts[pick] > 0) simHot.insert(pick);
        for (uint64_t pk : genParents[pick]) {
            if (--inDeg[pk] == 0) ready.push_back(pk);
        }
    }

    const size_t reusedDepCount = reusedDepPaths.size();
    const size_t skippedTargetCount = skippedTargets.size();
    std::printf("[plan] targets=%zu (skipped=%zu), pruned_deps_reused=%zu, to_generate=%zu\n",
                targets.size(), skippedTargetCount, reusedDepCount, scheduled.size());
    std::fflush(stdout);

    if (cfg_.planOnly) {
        if (!reusedDepPaths.empty()) {
            std::printf("[plan] reused verified dependencies (subtree pruned):\n");
            for (const auto& kv : reusedDepPaths) {
                if (refCounts[kv.first] <= 0) continue;
                std::printf("  [reuse] %-14s refs=%-2d path=%s\n",
                            material_name(keyToSig[kv.first]).c_str(),
                            refCounts[kv.first], kv.second.c_str());
            }
        }
        bool allFeasible = true;
        std::printf("[plan] generation schedule (%zu tables):\n", scheduled.size());
        for (size_t idx = 0; idx < scheduled.size(); ++idx) {
            const uint64_t key = scheduled[idx];
            const auto& s = keyToSig[key];
            const auto& rk = keyToRank[key];
            const int pRefs = refCounts[key];
            const bool needDtm = cfg_.want_dtm() || (pRefs > 0);
            const RouteDecision rd = choose_generation_route(s, rk, cfg_, needDtm, pRefs);
            if (!rd.feasible) allFeasible = false;
            std::string status;
            if (!rd.feasible) {
                status = std::string("BLOCKED[") + block_reason_label(rd.blockReason) + "]: " + rd.error;
            } else {
                if (rd.usedTightDepCache) status += "[TIGHT-CACHE]";
                if (rd.repDtmPackedBytes) status += "[PACKED-DTM]";
                if (rd.backend == SolverMode::PawnSlice && rd.sliceBitmapLayers > 0) {
                    status += "[SLICE-BM:" + std::to_string(rd.sliceBitmapLayers) + "/" +
                              std::to_string(rd.sliceBitmapLayers + rd.sliceBucketLayers) + "]";
                }
                if (rd.fellBackNoDtm) status += "[AUTO-NO-DTM]";
                if (status.empty()) status = "OK";
            }
            std::printf("  [%zu/%zu] %-14s N=%-14llu refs=%-2d dtm=%d backend=%-8s solve=%lluMiB/%lluMiB depRam=%lluMiB lru=%lluMiB tmp~%lluMiB %s\n",
                        idx + 1, scheduled.size(), material_name(s).c_str(),
                        (unsigned long long)rk.logicalEntryCount,
                        pRefs, (int)rd.effectiveNeedDtm,
                        solver_mode_label(rd.backend),
                        (unsigned long long)(rd.estSolveRamBytes >> 20),
                        (unsigned long long)(rd.solveBudgetBytes >> 20),
                        (unsigned long long)(rd.depRamBytes >> 20),
                        (unsigned long long)(rd.depLruBytes >> 20),
                        (unsigned long long)(rd.estTmpDiskBytes >> 20),
                        status.c_str());
        }
        std::fflush(stdout);
        return allFeasible ? (int)(skippedTargetCount + scheduled.size()) : 0;
    }

    bool explicitSmallJobs = false;
    int tableJobs = 1;
    uint64_t smallTableLimit = 100000ull; // default: batch <= 100K tiny tables (1 thread/table; ThreadPool is singleton)
    if (const char* value = std::getenv("XQ_SMALL_TABLE_JOBS")) {
        const long requested = std::strtol(value, nullptr, 10);
        tableJobs = int(std::clamp(requested, 1L, long(std::max(1, std::min(cfg_.threads, 8)))));
        smallTableLimit = 10000000ull; // explicit override retains up to 10M limit
        explicitSmallJobs = true;
    } else if (cfg_.threads >= 4 && cfg_.hashMB >= 1024 &&
               (cfg_.mode == SolverMode::Auto || cfg_.mode == SolverMode::Compact)) {
        tableJobs = std::min(4, cfg_.threads / 2);
    }
    if (keepMainWdl_ || cfg_.depRamMB || cfg_.depLruMB || cfg_.tmpLimitMB ||
        std::getenv("XQ_DUMP_DTC") || std::getenv("XQ_DUMP_DTM")) tableJobs = 1;
    tableJobs = int(std::min<uint64_t>(tableJobs, std::max<uint64_t>(1, cfg_.hashMB / 256)));
    const size_t minBatchSize = explicitSmallJobs ? 2 : std::min<size_t>(size_t(std::max(2, tableJobs)), 3);

    int written = (int)skippedTargetCount;
    size_t idx = 0;
    while (idx < scheduled.size()) {
        struct SmallTask {
            uint64_t key;
            std::vector<std::pair<uint64_t, std::string>> deps;
        };
        std::vector<SmallTask> batch;
        for (size_t i = idx; tableJobs > 1 && i < scheduled.size() && batch.size() < size_t(tableJobs); ++i) {
            const uint64_t key = scheduled[i];
            const auto& rank = keyToRank.at(key);
            if (rank.logicalEntryCount > smallTableLimit || (cfg_.mode != SolverMode::Auto &&
                cfg_.mode != SolverMode::Compact)) break;
            SmallTask task{key, {}};
            bool allReady = true;
            for (uint64_t child : direct_child_keys(keyToSig.at(key))) {
                const auto* path = deps_.disk_path(child);
                if (!path || !file_exists_nonempty(*path)) { allReady = false; break; }
                task.deps.emplace_back(child, *path);
            }
            if (!allReady) break;
            batch.push_back(std::move(task));
        }
        const uint64_t residentMiB = (deps_.ram_used_bytes() + deps_.lru_budget_bytes() + (1ull << 20) - 1) >> 20;
        const uint64_t batchBudget = cfg_.hashMB > residentMiB ? cfg_.hashMB - residentMiB : 0;
        if (batch.size() < minBatchSize || batchBudget / batch.size() < 256) {
            const uint64_t key = scheduled[idx];
            const auto& sig = keyToSig.at(key);
            if (!generate_one(sig, sig.red == sig.black, refCounts.at(key), idx + 1, scheduled.size())) return 0;
            deps_.release_children(sig);
            ++idx;
            ++written;
            continue;
        }
        if (prof_enabled()) std::fprintf(stderr, "[prof] small-batch %zu tables\n", batch.size());
        // Ensure parent tmpDir exists before creating per-job subdirectories.
#ifdef _WIN32
        CreateDirectoryA(cfg_.tmpDir.c_str(), nullptr);
#else
        mkdir(cfg_.tmpDir.c_str(), 0700);
#endif
        GenConfig workerCfg = cfg_;
        workerCfg.mode = SolverMode::Compact;
        workerCfg.threads = 1;
        workerCfg.hashMB = batchBudget / batch.size();
        std::vector<std::vector<std::string>> batchErrors(batch.size());
        std::vector<std::thread> jobThreads;
        jobThreads.reserve(batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
            jobThreads.emplace_back([&, i]() {
                const auto& task = batch[i];
                const auto& sig = keyToSig.at(task.key);
                const std::string name = material_name(sig);
                GenConfig localCfg = workerCfg;
                localCfg.tmpDir += "/job_" + name;
#ifdef _WIN32
                const bool created = (CreateDirectoryA(localCfg.tmpDir.c_str(), nullptr) != 0) ||
                                     (GetLastError() == ERROR_ALREADY_EXISTS);
#else
                const bool created = (mkdir(localCfg.tmpDir.c_str(), 0700) == 0) || (errno == EEXIST);
#endif
                if (!created) { batchErrors[i].push_back("cannot create job directory for " + name); return; }
                {
                    Generator worker(localCfg);
                    for (const auto& child : task.deps) worker.deps_.register_disk_path(child.first, child.second);
                    if (!worker.generate_one(sig, sig.red == sig.black, refCounts.at(task.key),
                                             idx + i + 1, scheduled.size())) {
                        batchErrors[i] = worker.errors();
                        if (batchErrors[i].empty()) batchErrors[i].push_back("generation failed for " + name);
                    }
                }
#ifdef _WIN32
                RemoveDirectoryA(localCfg.tmpDir.c_str());
#else
                rmdir(localCfg.tmpDir.c_str());
#endif
            });
        }
        for (auto& th : jobThreads) th.join();
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto key = batch[i].key;
            const auto& sig = keyToSig.at(key);
            if (!batchErrors[i].empty()) {
                // The serial scheduler retains the full budget and can reuse earlier outputs.
                if (!generate_one(sig, sig.red == sig.black, refCounts.at(key), idx + i + 1, scheduled.size()))
                    return 0;
            } else if (refCounts.at(key) > 0) {
                deps_.register_disk_path(key, "dtm/" + material_name(sig) + ".lzdtm");
            }
            deps_.release_children(sig);
            ++written;
        }
        idx += batch.size();
    }
    return written;
}

bool Generator::generate_one(const MaterialSignature& sigCanonical, bool symmetric, int parentRefs,
                             size_t tableIdx, size_t totalTables) {
    const auto start = std::chrono::steady_clock::now();
    const std::string name = material_name(sigCanonical);
    const auto rank = build_rank_config(sigCanonical);
    if (!rank) { error("enum build failed: " + name); return false; }

    const uint64_t key = pack_material_key(sigCanonical);
    const bool keepWdl = keepMainWdl_ && (key == mainKey_);
    std::string err;

    const bool reqNeedDtm = cfg_.want_dtm() || (parentRefs > 0);
    const RouteDecision rd = choose_generation_route(sigCanonical, *rank, cfg_, reqNeedDtm, parentRefs);
    if (!rd.feasible) {
        error(rd.error);
        return false;
    }
    if (rd.fellBackNoDtm) {
        std::printf("[route] %s: rep-DTM exceeds solve budget; SaveDTM=auto falling back to WDL+DTC\n",
                    name.c_str());
        std::fflush(stdout);
    }

    // Dynamically adjust DepStore RAM / LZ4-LRU budgets for this table (no 4 GiB / 1 GiB cap).
    deps_.reconfigure_budgets(rd.depRamBytes, rd.depLruBytes, cfg_.threads);

    GenConfig tableCfg = cfg_;
    tableCfg.saveDtm = rd.effectiveNeedDtm ? SaveDtmMode::On : SaveDtmMode::Off;
    tableCfg.repDtmPackedBytes = rd.repDtmPackedBytes;
    tableCfg.selectedSolveBudget = rd.solveBudgetBytes;
    if (rd.usedTightDepCache && tableCfg.depRamMB == 0 && tableCfg.depLruMB == 0) {
        // Propagate the per-table tight dep-cache budget so PawnSlice/Bitmap/External
        // recompute the exact same solveBudget that decide_table_route approved.
        tableCfg.depRamMB = std::max<uint64_t>(1ull, rd.depRamBytes >> 20);
        tableCfg.depLruMB = std::max<uint64_t>(1ull, rd.depLruBytes >> 20);
    }

    const char* backend = solver_mode_label(rd.backend);
    if (prof_enabled()) {
        std::fprintf(stderr,
                     "[prof] [%zu/%zu] %s (%llu entries/side%s, backend=%s%s, solveBudget=%lluMiB, depRam=%lluMiB, depLru=%lluMiB)\n",
                     tableIdx, totalTables, name.c_str(),
                     (unsigned long long)rank->logicalEntryCount,
                     symmetric ? ", sym-1stream" : "", backend,
                     rd.usedTightDepCache ? "+tight-cache" : "",
                     (unsigned long long)(rd.solveBudgetBytes >> 20),
                     (unsigned long long)(rd.depRamBytes >> 20),
                     (unsigned long long)(rd.depLruBytes >> 20));
        std::fflush(stderr);
    }
    if (rd.repDtmPackedBytes && prof_enabled())
        std::fprintf(stderr, "[prof] measured packed DTM %llu bytes for %s\n",
                     (unsigned long long)rd.repDtmPackedBytes, name.c_str());
    prof_mark("table:setup");

    bool ok = false;
    if (rd.backend == SolverMode::PawnSlice) {
        ok = run_pawn_slicer(sigCanonical, *rank, tableCfg, deps_, parentRefs, keepWdl, mainWdl_, err);
    } else if (rd.backend == SolverMode::Bitmap) {
        ok = run_backend_bitmap(sigCanonical, *rank, tableCfg, deps_, parentRefs, keepWdl, mainWdl_, err);
    } else if (rd.backend == SolverMode::External) {
        ok = run_backend_external(sigCanonical, *rank, tableCfg, deps_, parentRefs, keepWdl, mainWdl_, err);
    } else if (rank->logicalEntryCount <= UINT32_MAX) {
        ok = symmetric
            ? run_backend_a<uint32_t, true>(sigCanonical, *rank, tableCfg, deps_, parentRefs, rd.solveBudgetBytes, keepWdl, mainWdl_, err)
            : run_backend_a<uint32_t, false>(sigCanonical, *rank, tableCfg, deps_, parentRefs, rd.solveBudgetBytes, keepWdl, mainWdl_, err);
    } else {
        ok = symmetric
            ? run_backend_a<uint64_t, true>(sigCanonical, *rank, tableCfg, deps_, parentRefs, rd.solveBudgetBytes, keepWdl, mainWdl_, err)
            : run_backend_a<uint64_t, false>(sigCanonical, *rank, tableCfg, deps_, parentRefs, rd.solveBudgetBytes, keepWdl, mainWdl_, err);
    }
    if (!ok) {
        error(err.empty() ? ("solve failed: " + name) : err);
        return false;
    }

    prof_mark("table:write");
    if (prof_enabled()) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "[prof] table-total %s %.3f s\n", name.c_str(), sec);
        std::fflush(stderr);
    }
    return true;
}

void Generator::dump_wdl_planes(const char* prefix) const {
    for (int s = 0; s < 2; ++s) {
        if (mainWdl_[s].empty()) continue;
        char path[512];
        std::snprintf(path, sizeof path, "%s.s%d", prefix, s);
        FILE* f = std::fopen(path, "wb");
        if (!f) continue;
        std::fwrite(mainWdl_[s].data(), 1, mainWdl_[s].size(), f);
        std::fclose(f);
    }
}

} // namespace xq
