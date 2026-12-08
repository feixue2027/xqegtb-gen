// dep_store.h - Tiered dependency table store with reference-counted eviction,
// existing `.lzdtm` disk reload, and LZ4-chunked (32 KiB) disk spillover with
// sharded LRU block cache for large multi-piece endgame closures.
#pragma once
#include "container.h"
#include "rank.h"
#include "retro_common.h"
#include "thread_pool.h"
#include "position_rank.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xq {

// 32 KiB raw per LZ4 cache block = 16,384 u16 DTM entries.
constexpr uint32_t kDepBlockEntries = 16384;
constexpr size_t kDepBlockBytes = size_t(kDepBlockEntries) * sizeof(uint16_t);

struct DepTable {
    uint64_t key = 0;
    MaterialSignature sig;
    std::string name;
    bool symmetric = false;
    RankConfig cfg;
    uint64_t count = 0;
    int refCount = 0;

    // For symmetric tables, we need flipPair to fold stream 1 -> stream 0.
    // Built lazily only when symmetric == true (just 10 tiny arrays, <1 MB).
    std::unique_ptr<RetroLayout> symLayout;

    // Backing 1: uncompressed u16 planes in RAM (stream 0; stream 1 only if !symmetric).
    bool inRam = false;
    bool allZero = false;
    LargeBuf<uint16_t> ram[2];
    LargeBuf<uint8_t> ram8[2];
    bool narrow = false;
    bool sparse = false;
    PositionRank sparseRank[2];
    bool wdlOnly = false;

    uint64_t ram_bytes() const {
        if (allZero) return 0;
        if (sparse) return sparseRank[0].bytes() + sparseRank[1].bytes() +
            sizeof(uint16_t) * (ram[0].size() + ram[1].size());
        return (symmetric ? 1u : 2u) * (wdlOnly ? (count + 3) / 4 : count * (narrow ? 1u : 2u));
    }
    static bool encode_narrow(uint16_t word, uint8_t& out) {
        if (word == 0xFFFFu) { out = 0x80u; return true; }
        if ((word & ~0x087Fu) || word == 0x0800u) return false;
        out = uint8_t((word & 0x7Fu) | ((word & 0x0800u) >> 4));
        return true;
    }
    static uint8_t wdl_class(uint16_t word) {
        return word == 0xFFFFu ? 3 : (!word ? 0 : ((word & kWin) ? 2 : 1));
    }
    uint16_t ram_entry(int stream, uint64_t index) const {
        if (!(narrow | sparse | wdlOnly | allZero)) return ram[stream][index];
        if (allZero) return 0u;
        if (narrow) {
            const uint8_t word = ram8[stream][index];
            return word == 0x80u ? 0xFFFFu : uint16_t((word & 0x7Fu) | ((word & 0x80u) << 4));
        }
        if (sparse) {
            const auto slot = sparseRank[stream].slot(index);
            return slot == UINT64_MAX ? 0u : ram[stream][slot];
        }
        constexpr uint16_t words[] = {0, 1, kWin | 2, 0xFFFFu};
        return words[(ram8[stream][index / 4] >> (2 * (index % 4))) & 3u];
    }
    void prefetch_entry(int stream, uint64_t index) const {
        if (allZero) return;
        if (wdlOnly) prefetch_r(&ram8[stream][index / 4]);
        else if (narrow) prefetch_r(&ram8[stream][index]);
        else if (!sparse) prefetch_r(&ram[stream][index]);
    }

    // Backing 2: LZ4-chunked temp file (`tmp/dep_<NAME>.lz4`) served via DepStore LRU.
    bool onDisk = false;
    std::string lz4Path;
    std::vector<uint64_t> blockOff[2];
    std::vector<uint32_t> blockLen[2];
    bool streamAllZero[2] = {false, false};
    mutable std::mutex fileMtx;
    FILE* file = nullptr;

    ~DepTable();
};

// Sharded thread-safe LRU block cache (32 KiB raw blocks) for disk-backed DepTables.
class DepLruCache {
    static constexpr size_t kShards = 64;
    struct CacheKey {
        uint64_t tableKey;
        uint32_t streamBlock; // (stream << 31) | blockIdx
        bool operator==(const CacheKey& o) const {
            return tableKey == o.tableKey && streamBlock == o.streamBlock;
        }
    };
    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const noexcept {
            uint64_t x = k.tableKey ^ (uint64_t(k.streamBlock) * 0x9E3779B185EBCA87ULL);
            x ^= x >> 33; x *= 0xFF51AFD7ED558CCDULL; x ^= x >> 33;
            return (size_t)x;
        }
    };
    struct Entry {
        CacheKey key;
        std::vector<uint16_t> data; // kDepBlockEntries
    };
    struct Shard {
        std::mutex mtx;
        std::list<Entry> lru;
        std::unordered_map<CacheKey, std::list<Entry>::iterator, CacheKeyHash> map;
        size_t maxBlocks = 64;
    };
    Shard shards_[kShards];

public:
    struct BlockReq {
        uint32_t offset;
        uint32_t orig;
    };

    explicit DepLruCache(size_t budgetBytes = 256ull << 20);
    void set_budget(size_t budgetBytes);
    void evict_table(uint64_t tableKey);
    uint16_t read_entry(const DepTable& dep, int stream, uint64_t index);
    void read_block_batch(const DepTable& dep, int stream, uint32_t blockIdx,
                          const BlockReq* reqs, size_t n, uint16_t* results);
};

// Precomputed statistics from DTM stats pass to choose narrow/sparse/dense
// without a second full-table pre-scan.
struct DepRamHint {
    bool known = false;
    bool allZero = false;
    bool canNarrow = false;
    uint64_t nonZero[2] = {0, 0};
};

class DepStore {
    std::unordered_map<uint64_t, std::shared_ptr<DepTable>> tables_;
    std::unordered_map<uint64_t, std::string> diskPaths_; // known .lzdtm paths on disk
    std::unordered_map<uint64_t, int> plannedRefCounts_;  // planned refcounts for lazily loaded deps
    uint64_t ramBudgetBytes_ = 2048ull << 20;             // max RAM for uncompressed deps
    uint64_t lruBudgetBytes_ = 256ull << 20;              // max RAM for 32 KiB LZ4 block LRU
    uint64_t ramUsedBytes_ = 0;
    std::string tmpDir_ = "tmp";
    DepLruCache lru_;

    bool spill_to_lz4(DepTable& dep, int threads);
    void ensure_ram_headroom(uint64_t neededBytes, uint64_t protectedKey, int threads);

public:
    DepStore() = default;

    void configure(uint64_t ramBudgetBytes, uint64_t lruBudgetBytes, const std::string& tmpDir = "tmp");
    void reconfigure_budgets(uint64_t ramBudgetBytes, uint64_t lruBudgetBytes, int threads);

    // Register a table's refcount (how many ungenerated parents directly depend on it).
    void set_refcount(uint64_t key, int refs);
    void register_disk_path(uint64_t key, const std::string& lzdtmPath);
    const std::string* disk_path(uint64_t key) const {
        const auto it = diskPaths_.find(key);
        return it == diskPaths_.end() ? nullptr : &it->second;
    }

    // Find an already-loaded dependency table (nullptr if not loaded).
    const DepTable* find(uint64_t key) const;
    bool is_in_ram(uint64_t key) const;
    uint64_t ram_budget_bytes() const { return ramBudgetBytes_; }
    uint64_t lru_budget_bytes() const { return lruBudgetBytes_; }

    // Ensure a dependency is loaded (from disk `.lzdtm` if not in memory yet).
    const DepTable* ensure_loaded(const MaterialSignature& canonSig, int threads, bool wdlOnly = false);

    using RamHint = DepRamHint;

    // Store a constant-zero (all-draw) table occupying 0 bytes of RAM.
    bool store_all_zero(const MaterialSignature& canonSig, bool symmetric,
                        const RankConfig& cfg, int refCount);

    // Store a freshly generated table's DTM directly from RAM buffers (takes ownership
    // if kept in RAM, or immediately spills to LZ4 cache if over budget).
    bool store_from_ram(const MaterialSignature& canonSig, bool symmetric,
                        const RankConfig& cfg, LargeBuf<uint16_t> (&dtm)[2],
                        int refCount, int threads, const RamHint& hint = {});

    // Store a freshly generated table by streaming from its just-written `.lzdtm`
    // (used by Pawn Slicer / Bitmap / External backends that never hold full DTM in RAM).
    bool store_from_lzdtm_file(const MaterialSignature& canonSig, bool symmetric,
                               const RankConfig& cfg, const std::string& lzdtmPath,
                               int refCount, int threads, bool wdlOnly = false);

    // Decrement refcount for all direct children of `parentSig`; evicts any child
    // whose refcount drops to 0.
    void release_children(const MaterialSignature& parentSig, bool exclusiveOnly = false);

    // Probe a single DTM value from `dep` (handles RAM vs LZ4-LRU and symmetric folding).
    uint16_t probe(const DepTable& dep, int stream, uint64_t index);

    // Probe a Board position in `dep` (handles material flip when `flipped == true`).
    uint16_t probe_board(const DepTable& dep, int stream, bool flipped, const Board& pos);

    // Fast probe directly from a RetroLayout::Position + capture move (from -> to).
    uint16_t probe_capture(const DepTable& dep, int stream, bool flipped,
                           const RetroLayout& parentLayout,
                           const RetroLayout::Position& pos, int from, int to);

    // Batch probe: given (index, stream) queries for one DepTable, resolves all of them
    // in sorted block order (near 100% cache hit rate for disk-backed deps).
    // When `probeThreads > 1` and the dep is disk-backed, decompresses distinct 32 KiB
    // blocks in parallel across `probeThreads` workers.
    void probe_batch(const DepTable& dep, int stream,
                     const uint64_t* indices, uint16_t* results, size_t n,
                     int probeThreads = 1);

    uint64_t ram_used_bytes() const { return ramUsedBytes_; }
    void clear();
};

// Direct capture target table precomputed once per parent table before seeding.
struct CaptureTarget {
    const DepTable* dep = nullptr;
    bool flipped = false;
    bool isKing = false;
};

inline bool has_disk_capture_target(const CaptureTarget capTargets[16]) {
    for (int pc = 0; pc < 16; ++pc)
        if (capTargets[pc].dep && capTargets[pc].dep->onDisk) return true;
    return false;
}

// Batched capture resolver for seed passes when any dependency is disk-backed LZ4:
// collects capture child indices across a macro-batch of positions, sorts queries
// per (depTable, stream) via DepStore::probe_batch() so each 32 KiB LZ4 block is
// decompressed sequentially with near-100% cache hit rate!
struct BatchCaptureResolver {
    struct SlotSummary {
        uint16_t shortest = 0;
        uint16_t longest = 0;
        uint16_t quiet = 0;
        uint8_t blocked = 0;
        uint8_t invalid = 0;
    };
    struct PendingQuery {
        uint32_t slotIdx; // index into slots[]
        uint64_t childIdx;
    };
    // Grouped by (pieceCode in 0..15, childStream in 0..1) -> up to 32 queues
    std::vector<PendingQuery> queues[16][2];

    void clear() {
        for (int pc = 0; pc < 16; ++pc) {
            queues[pc][0].clear();
            queues[pc][1].clear();
        }
    }

    // Resolve all queued capture queries into `slots[]` (using sorted probe_batch!).
    void resolve(const CaptureTarget capTargets[16], DepStore& deps,
                 bool forDtm, SlotSummary* slots) {
        std::vector<uint64_t> idxs;
        std::vector<uint16_t> codes;
        for (int pc = 0; pc < 16; ++pc) {
            const auto& ct = capTargets[pc];
            if (!ct.dep) continue;
            for (int st = 0; st < 2; ++st) {
                auto& q = queues[pc][st];
                if (q.empty()) continue;
                const size_t n = q.size();
                idxs.resize(n);
                codes.resize(n);
                for (size_t i = 0; i < n; ++i) idxs[i] = q[i].childIdx;
                deps.probe_batch(*ct.dep, st, idxs.data(), codes.data(), n);
                for (size_t i = 0; i < n; ++i) {
                    auto& s = slots[q[i].slotIdx];
                    const uint16_t code = codes[i];
                    if (code == 0 || code == kBlocked) {
                        s.blocked = 1;
                    } else if (code & kWin) {
                        if (forDtm) s.longest = std::max(s.longest, uint16_t(code & kDistance));
                    } else {
                        const uint16_t d = forDtm ? (uint16_t)((code & kDistance) + 1) : 2u;
                        if (!s.shortest || d < s.shortest) s.shortest = d;
                    }
                }
                q.clear();
            }
        }
    }

    // Parallel resolve across per-thread resolvers: eliminates main-thread queue merge
    // copy, runs probe_batch() concurrently across (pc, stream) tasks (or parallel
    // LZ4 block decompression when only 1 task is active), and reduces results into
    // `slots[]` race-free without contending on shared SlotSummary entries.
    static void resolve_parallel(std::vector<BatchCaptureResolver>& resolvers,
                                 const CaptureTarget capTargets[16], DepStore& deps,
                                 bool forDtm, SlotSummary* slots, int threads) {
        struct Task {
            int pc;
            int st;
            size_t totalN;
            std::vector<uint32_t> slotIds;
            std::vector<uint16_t> codes;
        };
        std::vector<Task> tasks;
        tasks.reserve(32);
        const size_t nRes = resolvers.size();
        for (int pc = 0; pc < 16; ++pc) {
            if (!capTargets[pc].dep) continue;
            for (int st = 0; st < 2; ++st) {
                size_t tot = 0;
                for (size_t r = 0; r < nRes; ++r) tot += resolvers[r].queues[pc][st].size();
                if (tot) tasks.push_back({pc, st, tot, {}, {}});
            }
        }
        if (tasks.empty()) return;

        auto run_task = [&](Task& tk, int innerThreads) {
            const size_t n = tk.totalN;
            tk.slotIds.resize(n);
            tk.codes.resize(n);
            std::vector<uint64_t> idxs(n);
            size_t pos = 0;
            for (size_t r = 0; r < nRes; ++r) {
                auto& q = resolvers[r].queues[tk.pc][tk.st];
                for (const auto& pq : q) {
                    tk.slotIds[pos] = pq.slotIdx;
                    idxs[pos] = pq.childIdx;
                    ++pos;
                }
                q.clear();
            }
            deps.probe_batch(*capTargets[tk.pc].dep, tk.st, idxs.data(), tk.codes.data(), n, innerThreads);
        };

        if (threads <= 1 || tasks.size() == 1) {
            const int innerT = (tasks.size() == 1 && threads > 1) ? threads : 1;
            for (auto& tk : tasks) run_task(tk, innerT);
        } else {
            const int workers = (int)std::min<size_t>((size_t)threads, tasks.size());
            std::atomic<size_t> nextTask{0};
            parallel_workers(workers, [&](int) {
                for (size_t ti; (ti = nextTask.fetch_add(1, std::memory_order_relaxed)) < tasks.size();) {
                    run_task(tasks[ti], 1);
                }
            });
        }

        // Race-free deterministic reduction into shared `slots[]`.
        for (const auto& tk : tasks) {
            const size_t n = tk.totalN;
            const uint32_t* sids = tk.slotIds.data();
            const uint16_t* cds = tk.codes.data();
            for (size_t i = 0; i < n; ++i) {
                auto& s = slots[sids[i]];
                const uint16_t code = cds[i];
                if (code == 0 || code == kBlocked) {
                    s.blocked = 1;
                } else if (code & kWin) {
                    if (forDtm) s.longest = std::max(s.longest, uint16_t(code & kDistance));
                } else {
                    const uint16_t d = forDtm ? (uint16_t)((code & kDistance) + 1) : 2u;
                    if (!s.shortest || d < s.shortest) s.shortest = d;
                }
            }
        }
    }
};

} // namespace xq
