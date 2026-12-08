// dep_store.cpp - see dep_store.h
#include "dep_store.h"
#include "lz4.h"

#include <algorithm>
#include <cstring>
#include <set>

#ifdef _WIN32
#define xq_fseek64 _fseeki64
#define xq_ftell64 _ftelli64
#else
#define xq_fseek64 fseeko
#define xq_ftell64 ftello
#endif

namespace xq {

DepTable::~DepTable() {
    if (file) {
        std::fclose(file);
        file = nullptr;
    }
    if (onDisk && !lz4Path.empty()) {
        std::remove(lz4Path.c_str());
    }
}

// ---------------------------------------------------------------------------
// DepLruCache
// ---------------------------------------------------------------------------
DepLruCache::DepLruCache(size_t budgetBytes) {
    set_budget(budgetBytes);
}

void DepLruCache::set_budget(size_t budgetBytes) {
    const size_t totalBlocks = std::max<size_t>(kShards * 4, budgetBytes / kDepBlockBytes);
    const size_t perShard = std::max<size_t>(4, totalBlocks / kShards);
    for (auto& sh : shards_) {
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.maxBlocks = perShard;
        while (sh.lru.size() > sh.maxBlocks) {
            sh.map.erase(sh.lru.back().key);
            sh.lru.pop_back();
        }
    }
}

void DepLruCache::evict_table(uint64_t tableKey) {
    for (auto& sh : shards_) {
        std::lock_guard<std::mutex> lk(sh.mtx);
        for (auto it = sh.lru.begin(); it != sh.lru.end();) {
            if (it->key.tableKey == tableKey) {
                sh.map.erase(it->key);
                it = sh.lru.erase(it);
            } else {
                ++it;
            }
        }
    }
}

uint16_t DepLruCache::read_entry(const DepTable& dep, int stream, uint64_t index) {
    if (dep.streamAllZero[stream]) return 0;
    const uint32_t blockIdx = (uint32_t)(index / kDepBlockEntries);
    const uint32_t offset = (uint32_t)(index % kDepBlockEntries);
    if (blockIdx >= dep.blockOff[stream].size()) return 0;

    const CacheKey ck{dep.key, (uint32_t(stream) << 31) | blockIdx};
    const size_t shardIdx = CacheKeyHash{}(ck) & (kShards - 1);
    Shard& sh = shards_[shardIdx];

    {
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(ck);
        if (it != sh.map.end()) {
            sh.lru.splice(sh.lru.begin(), sh.lru, it->second);
            return it->second->data[offset];
        }
    }

    // Cache miss: read & LZ4-decompress one 32 KiB block.
    const uint64_t foff = dep.blockOff[stream][blockIdx];
    const uint32_t clen = dep.blockLen[stream][blockIdx];
    const uint64_t entriesLeft = dep.count - uint64_t(blockIdx) * kDepBlockEntries;
    const size_t rawEntries = (size_t)std::min<uint64_t>(kDepBlockEntries, entriesLeft);
    const size_t rawBytes = rawEntries * sizeof(uint16_t);

    std::vector<uint16_t> decoded(kDepBlockEntries, 0);
    if (clen > 0) {
        thread_local std::vector<uint8_t> comp;
        if (comp.size() < clen) comp.resize(clen);
        {
            std::lock_guard<std::mutex> flk(dep.fileMtx);
            if (!dep.file || xq_fseek64(dep.file, (int64_t)foff, SEEK_SET) != 0 ||
                std::fread(comp.data(), 1, clen, dep.file) != clen) {
                return 0;
            }
        }
        if (clen == rawBytes) {
            // Uncompressed fallback block
            std::memcpy(decoded.data(), comp.data(), rawBytes);
        } else {
            if (!lz4_fast_decompress(comp.data(), clen,
                                     reinterpret_cast<uint8_t*>(decoded.data()), rawBytes)) {
                return 0;
            }
        }
    }

    const uint16_t val = decoded[offset];
    {
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(ck);
        if (it == sh.map.end()) {
            if (sh.lru.size() >= sh.maxBlocks) {
                sh.map.erase(sh.lru.back().key);
                sh.lru.pop_back();
            }
            sh.lru.push_front(Entry{ck, std::move(decoded)});
            sh.map[ck] = sh.lru.begin();
        }
    }
    return val;
}

void DepLruCache::read_block_batch(const DepTable& dep, int stream, uint32_t blockIdx,
                                   const BlockReq* reqs, size_t n, uint16_t* results) {
    if (n == 0) return;
    if (dep.streamAllZero[stream] || blockIdx >= dep.blockOff[stream].size()) {
        for (size_t i = 0; i < n; ++i) results[reqs[i].orig] = 0;
        return;
    }

    const CacheKey ck{dep.key, (uint32_t(stream) << 31) | blockIdx};
    const size_t shardIdx = CacheKeyHash{}(ck) & (kShards - 1);
    Shard& sh = shards_[shardIdx];

    {
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(ck);
        if (it != sh.map.end()) {
            sh.lru.splice(sh.lru.begin(), sh.lru, it->second);
            const uint16_t* data = it->second->data.data();
            for (size_t i = 0; i < n; ++i) results[reqs[i].orig] = data[reqs[i].offset];
            return;
        }
    }

    const uint64_t foff = dep.blockOff[stream][blockIdx];
    const uint32_t clen = dep.blockLen[stream][blockIdx];
    const uint64_t entriesLeft = dep.count - uint64_t(blockIdx) * kDepBlockEntries;
    const size_t rawEntries = (size_t)std::min<uint64_t>(kDepBlockEntries, entriesLeft);
    const size_t rawBytes = rawEntries * sizeof(uint16_t);

    if (clen == 0) {
        for (size_t i = 0; i < n; ++i) results[reqs[i].orig] = 0;
        return;
    }

    std::vector<uint16_t> decoded(kDepBlockEntries, 0);
    thread_local std::vector<uint8_t> comp;
    if (comp.size() < clen) comp.resize(clen);
    {
        std::lock_guard<std::mutex> flk(dep.fileMtx);
        if (!dep.file || xq_fseek64(dep.file, (int64_t)foff, SEEK_SET) != 0 ||
            std::fread(comp.data(), 1, clen, dep.file) != clen) {
            for (size_t i = 0; i < n; ++i) results[reqs[i].orig] = 0;
            return;
        }
    }
    if (clen == rawBytes) {
        std::memcpy(decoded.data(), comp.data(), rawBytes);
    } else if (!lz4_fast_decompress(comp.data(), clen,
                                    reinterpret_cast<uint8_t*>(decoded.data()), rawBytes)) {
        for (size_t i = 0; i < n; ++i) results[reqs[i].orig] = 0;
        return;
    }

    for (size_t i = 0; i < n; ++i) results[reqs[i].orig] = decoded[reqs[i].offset];

    {
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(ck);
        if (it == sh.map.end()) {
            if (sh.lru.size() >= sh.maxBlocks) {
                sh.map.erase(sh.lru.back().key);
                sh.lru.pop_back();
            }
            sh.lru.push_front(Entry{ck, std::move(decoded)});
            sh.map[ck] = sh.lru.begin();
        }
    }
}

// ---------------------------------------------------------------------------
// DepStore
// ---------------------------------------------------------------------------
void DepStore::configure(uint64_t ramBudgetBytes, uint64_t lruBudgetBytes,
                         const std::string& tmpDir) {
    ramBudgetBytes_ = ramBudgetBytes;
    lruBudgetBytes_ = lruBudgetBytes;
    tmpDir_ = tmpDir;
    lru_.set_budget((size_t)lruBudgetBytes);
}

void DepStore::reconfigure_budgets(uint64_t ramBudgetBytes, uint64_t lruBudgetBytes, int threads) {
    ramBudgetBytes_ = ramBudgetBytes;
    lruBudgetBytes_ = lruBudgetBytes;
    lru_.set_budget((size_t)lruBudgetBytes);
    if (ramUsedBytes_ > ramBudgetBytes_) {
        ensure_ram_headroom(0, UINT64_MAX, threads);
    }
}

void DepStore::set_refcount(uint64_t key, int refs) {
    plannedRefCounts_[key] = refs;
    auto it = tables_.find(key);
    if (it != tables_.end()) it->second->refCount = refs;
}

void DepStore::register_disk_path(uint64_t key, const std::string& lzdtmPath) {
    diskPaths_[key] = lzdtmPath;
}

const DepTable* DepStore::find(uint64_t key) const {
    auto it = tables_.find(key);
    return it == tables_.end() ? nullptr : it->second.get();
}

bool DepStore::is_in_ram(uint64_t key) const {
    auto it = tables_.find(key);
    return it != tables_.end() && it->second->inRam;
}

bool DepStore::spill_to_lz4(DepTable& dep, int threads) {
    if (dep.allZero) return true;
    if (!dep.inRam) return dep.onDisk;
    const unsigned streams = dep.symmetric ? 1u : 2u;
    const std::string path = tmpDir_ + "/dep_" + dep.name + ".lz4";
    FILE* f = std::fopen(path.c_str(), "w+b");
    if (!f) return false;

    const size_t maxComp = lz4_fast_compress_bound(kDepBlockBytes);
    uint64_t curOff = 0;

    for (unsigned s = 0; s < streams; ++s) {
        const uint64_t nBlocks = (dep.count + kDepBlockEntries - 1) / kDepBlockEntries;
        dep.blockOff[s].resize((size_t)nBlocks);
        dep.blockLen[s].resize((size_t)nBlocks);
        bool allZero = true;

        const uint64_t batchCap = (uint64_t)std::max(threads * 8, 64);
        std::vector<std::vector<uint8_t>> compBatch((size_t)batchCap);
        std::vector<uint8_t> blockZero((size_t)batchCap);

        for (uint64_t base = 0; base < nBlocks; base += batchCap) {
            const uint64_t cnt = std::min(batchCap, nBlocks - base);
            const int workers = (int)std::min<uint64_t>(cnt, (uint64_t)std::max(1, threads));
            std::atomic<uint64_t> next{0};
            parallel_workers(workers, [&](int) {
                std::vector<uint8_t> tmp(maxComp);
                std::vector<uint16_t> expanded((dep.narrow || dep.sparse) ? kDepBlockEntries : 0);
                for (uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                    const uint64_t b = base + k;
                    const uint64_t start = b * kDepBlockEntries;
                    const size_t nEnt = (size_t)std::min<uint64_t>(kDepBlockEntries, dep.count - start);
                    if (dep.narrow || dep.sparse) {
                        for (size_t i = 0; i < nEnt; ++i) expanded[i] = dep.ram_entry(s, start + i);
                    }
                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(
                        (dep.narrow || dep.sparse) ? expanded.data() : dep.ram[s].data() + start);
                    const size_t rawBytes = nEnt * sizeof(uint16_t);

                    bool z = true;
                    for (size_t i = 0; i < rawBytes; ++i) if (raw[i]) { z = false; break; }
                    if (z) {
                        blockZero[(size_t)k] = 1;
                        compBatch[(size_t)k].clear();
                        continue;
                    }
                    blockZero[(size_t)k] = 0;
                    const size_t cn = lz4_fast_compress(raw, rawBytes, tmp.data(), tmp.size());
                    if (cn > 0 && cn < rawBytes) {
                        compBatch[(size_t)k].assign(tmp.begin(), tmp.begin() + cn);
                    } else {
                        compBatch[(size_t)k].assign(raw, raw + rawBytes);
                    }
                }
            });
            for (uint64_t k = 0; k < cnt; ++k) {
                const uint64_t b = base + k;
                if (blockZero[(size_t)k]) {
                    dep.blockOff[s][(size_t)b] = curOff;
                    dep.blockLen[s][(size_t)b] = 0;
                } else {
                    allZero = false;
                    const auto& c = compBatch[(size_t)k];
                    dep.blockOff[s][(size_t)b] = curOff;
                    dep.blockLen[s][(size_t)b] = (uint32_t)c.size();
                    if (std::fwrite(c.data(), 1, c.size(), f) != c.size()) {
                        std::fclose(f);
                        std::remove(path.c_str());
                        return false;
                    }
                    curOff += c.size();
                }
            }
        }
        dep.streamAllZero[s] = allZero;
        if (allZero) {
            dep.blockOff[s].clear();
            dep.blockLen[s].clear();
        }
    }
    std::fflush(f);
    dep.file = f;
    dep.lz4Path = path;
    dep.onDisk = true;

    const uint64_t freed = dep.ram_bytes();
    dep.ram8[0].reset();
    dep.ram8[1].reset();
    dep.ram[0].reset();
    dep.ram[1].reset();
    for (auto& rank : dep.sparseRank) rank.reset();
    dep.sparse = false;
    dep.inRam = false;
    ramUsedBytes_ = (ramUsedBytes_ > freed) ? (ramUsedBytes_ - freed) : 0;
    return true;
}

void DepStore::ensure_ram_headroom(uint64_t neededBytes, uint64_t protectedKey, int threads) {
    while (ramUsedBytes_ + neededBytes > ramBudgetBytes_) {
        // Spill the largest RAM-resident dependency table to LZ4 disk cache.
        DepTable* victim = nullptr;
        uint64_t maxBytes = 0;
        for (auto& kv : tables_) {
            if (kv.first == protectedKey || !kv.second->inRam || kv.second->wdlOnly) continue;
            const uint64_t sz = kv.second->ram_bytes();
            if (sz > maxBytes) { maxBytes = sz; victim = kv.second.get(); }
        }
        if (!victim) break;
        if (!spill_to_lz4(*victim, threads)) break;
    }
}

bool DepStore::store_all_zero(const MaterialSignature& canonSig, bool symmetric,
                              const RankConfig& cfg, int refCount) {
    const uint64_t key = pack_material_key(canonSig);
    if (refCount <= 0) return true;
    auto dep = std::make_shared<DepTable>();
    dep->key = key;
    dep->sig = canonSig;
    dep->name = material_name(canonSig);
    dep->symmetric = symmetric;
    dep->cfg = cfg;
    dep->count = cfg.logicalEntryCount;
    dep->refCount = refCount;
    dep->allZero = true;
    dep->inRam = true;
    tables_[key] = std::move(dep);
    return true;
}

bool DepStore::store_from_ram(const MaterialSignature& canonSig, bool symmetric,
                              const RankConfig& cfg, LargeBuf<uint16_t> (&dtm)[2],
                              int refCount, int threads, const RamHint& hint) {
    const uint64_t key = pack_material_key(canonSig);
    if (refCount <= 0) {
        // Nobody needs this table as a dependency -> release immediately!
        dtm[0].reset();
        dtm[1].reset();
        return true;
    }
    if (hint.known && hint.allZero) {
        dtm[0].reset();
        dtm[1].reset();
        return store_all_zero(canonSig, symmetric, cfg, refCount);
    }
    auto dep = std::make_shared<DepTable>();
    dep->key = key;
    dep->sig = canonSig;
    dep->name = material_name(canonSig);
    dep->symmetric = symmetric;
    dep->cfg = cfg;
    dep->count = cfg.logicalEntryCount;
    dep->refCount = refCount;
    if (symmetric) dep->symLayout.reset(new RetroLayout(cfg, true, /*buildMoves=*/false));

    const unsigned streams = symmetric ? 1u : 2u;
    const uint64_t denseBytes = dep->count * sizeof(uint16_t) * streams;
    const uint64_t narrowBytes = dep->count * streams;
    const uint64_t freeBytes = ramBudgetBytes_ > ramUsedBytes_ ? ramBudgetBytes_ - ramUsedBytes_ : 0;
    const bool noCompact = (std::getenv("XQ_NO_COMPACT_DEPS") != nullptr);
    const bool forceCompact = (std::getenv("XQ_FORCE_COMPACT_DEPS") != nullptr);
    const bool tight = (denseBytes > freeBytes) ||
                       (ramUsedBytes_ + denseBytes > (ramBudgetBytes_ * 3ull) / 4ull);

    bool trySparse = false;
    bool tryNarrow = false;
    if (hint.known) {
        uint64_t sparseBytes = 0;
        for (unsigned s = 0; s < streams; ++s)
            sparseBytes += PositionRank::storage_bytes(dep->count) + sizeof(uint16_t) * hint.nonZero[s];
        const bool canSparse = (sparseBytes < denseBytes) && (sparseBytes <= freeBytes);
        const bool canNarrow = hint.canNarrow && (narrowBytes <= freeBytes);
        if (!noCompact) {
            if (canSparse && (
                    (!hint.canNarrow && (tight || forceCompact || sparseBytes * 3ull < denseBytes)) ||
                    (hint.canNarrow && sparseBytes < narrowBytes &&
                     (forceCompact || !canNarrow ||
                      (sparseBytes * 3ull < narrowBytes && sparseBytes <= (32ull << 20)))))) {
                trySparse = true;
            } else if (canNarrow) {
                tryNarrow = true;
            }
        } else if (tight) {
            if (canNarrow) tryNarrow = true;
            else if (canSparse) trySparse = true;
        }
    } else {
        const bool wantShrink = !noCompact && (forceCompact || tight);
        tryNarrow = wantShrink && (narrowBytes <= freeBytes);
        trySparse = wantShrink;
    }

    if (tryNarrow && !hint.known) {
        std::atomic<bool> ok{true};
        for (unsigned s = 0; s < streams && ok.load(std::memory_order_relaxed); ++s) {
            const uint16_t* src = dtm[s].data();
            fast_parallel_for(0, dep->count, 16384, threads, [&](uint64_t lo, uint64_t hi) {
                if (!ok.load(std::memory_order_relaxed)) return;
                for (uint64_t i = lo; i < hi; ++i) {
                    uint8_t byte;
                    if (!DepTable::encode_narrow(src[i], byte)) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        tryNarrow = ok.load(std::memory_order_relaxed);
    }
    if (tryNarrow) {
        dep->narrow = true;
        for (unsigned s = 0; s < streams; ++s) {
            if (!dep->ram8[s].allocate(size_t(dep->count), false, threads)) {
                dep->narrow = false;
                dep->ram8[0].reset(); dep->ram8[1].reset();
                break;
            }
        }
    }
    if (!dep->narrow && trySparse && PositionRank::storage_bytes(dep->count) * streams < freeBytes) {
        uint64_t sparseBytes = 0;
        dep->sparse = true;
        for (unsigned s = 0; s < streams && dep->sparse; ++s) {
            auto& rank = dep->sparseRank[s];
            dep->sparse = rank.build(dep->count, threads, [&](uint64_t i) { return dtm[s][i] != 0; });
            sparseBytes += rank.bytes() + sizeof(uint16_t) * rank.size();
        }
        dep->sparse = dep->sparse && sparseBytes < denseBytes && sparseBytes <= freeBytes;
        for (unsigned s = 0; s < streams && dep->sparse; ++s)
            dep->sparse = dep->ram[s].allocate(size_t(dep->sparseRank[s].size()), false, threads);
        if (dep->sparse) {
            for (unsigned s = 0; s < streams; ++s) {
                const uint16_t* src = dtm[s].data();
                uint16_t* dst = dep->ram[s].data();
                const auto& rank = dep->sparseRank[s];
                const uint64_t nBlocks = (dep->count + 447) / 448;
                fast_parallel_for(0, nBlocks, 128, threads, [&](uint64_t lo, uint64_t hi) {
                    for (uint64_t b = lo; b < hi; ++b) {
                        const uint64_t base = b * 448;
                        const uint64_t end = std::min<uint64_t>(448, dep->count - base);
                        uint64_t out = rank.block_prefix(b);
                        for (uint64_t j = 0; j < end; ++j) {
                            const uint16_t w = src[base + j];
                            if (w) dst[out++] = w;
                        }
                    }
                });
                dtm[s].reset();
            }
        } else {
            for (auto& rank : dep->sparseRank) rank.reset();
            for (auto& plane : dep->ram) plane.reset();
        }
    }
    for (unsigned s = 0; s < streams && !dep->sparse; ++s) {
        if (!dep->narrow) {
            dep->ram[s] = std::move(dtm[s]);
            continue;
        }
        fast_parallel_for(0, dep->count, 16384, threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) DepTable::encode_narrow(dtm[s][i], dep->ram8[s][i]);
        });
        dtm[s].reset();
    }
    if (symmetric) dtm[1].reset();
    const uint64_t bytes = dep->ram_bytes();
    dep->inRam = true;
    ramUsedBytes_ += bytes;

    if (ramUsedBytes_ > ramBudgetBytes_) {
        ensure_ram_headroom(0, key, threads);
        if (ramUsedBytes_ > ramBudgetBytes_) {
            spill_to_lz4(*dep, threads);
        }
    }
    tables_[key] = std::move(dep);
    return true;
}

bool DepStore::store_from_lzdtm_file(const MaterialSignature& canonSig, bool symmetric,
                                     const RankConfig& cfg, const std::string& lzdtmPath,
                                     int refCount, int threads, bool wdlOnly) {
    const uint64_t key = pack_material_key(canonSig);
    diskPaths_[key] = lzdtmPath;
    if (refCount <= 0) return true;

    auto dep = std::make_shared<DepTable>();
    dep->key = key;
    dep->sig = canonSig;
    dep->name = material_name(canonSig);
    dep->symmetric = symmetric;
    dep->cfg = cfg;
    dep->count = cfg.logicalEntryCount;
    dep->refCount = refCount;
    if (symmetric) dep->symLayout.reset(new RetroLayout(cfg, true, /*buildMoves=*/false));

    const unsigned streams = symmetric ? 1u : 2u;
    LzdtFileMeta quickMeta;
    if (read_lzdt_meta(lzdtmPath, quickMeta) && quickMeta.mirrorCount == streams &&
        !quickMeta.stream[0].active && (streams == 1 || !quickMeta.stream[1].active)) {
        return store_all_zero(canonSig, symmetric, cfg, refCount);
    }
    const uint64_t bytes = dep->count * sizeof(uint16_t) * streams;
    const bool forceCompact = (std::getenv("XQ_FORCE_COMPACT_DEPS") != nullptr);
    const bool wantShrink = wdlOnly || forceCompact ||
                            (ramUsedBytes_ + bytes > (ramBudgetBytes_ * 3ull) / 4ull);
    // Try streaming into bytes when WDL-only or RAM is getting tight (avoids double/triple
    // LZMA decompression passes when full u16 fits comfortably inside DepStore RAM budget).
    const size_t entriesPerPlane = size_t(wdlOnly ? (dep->count + 3) / 4 : dep->count);
    const uint64_t narrowBytes = uint64_t(entriesPerPlane) * streams;
    if (wantShrink && ramUsedBytes_ <= ramBudgetBytes_ && narrowBytes <= ramBudgetBytes_ - ramUsedBytes_) {
        LzdtFileMeta narrowMeta;
        bool fits = read_lzdt_meta(lzdtmPath, narrowMeta) && narrowMeta.mirrorCount == streams;
        for (unsigned s = 0; s < streams && fits; ++s) {
            const auto& stream = narrowMeta.stream[s];
            if (stream.active && (!stream.numBlocks ||
                uint64_t(stream.numBlocks - 1) * stream.blockBytes + stream.tailRem != 2 * dep->count)) {
                fits = false;
                break;
            }
            fits = dep->ram8[s].allocate(entriesPerPlane, wdlOnly || !stream.active, threads);
        }
        if (fits) {
            const bool readOk = read_lzdt_stream(lzdtmPath, threads,
                [&](unsigned s, uint32_t block, const uint8_t* raw, size_t len) {
                    if (!fits) return;
                    const uint64_t base = uint64_t(block) * narrowMeta.stream[s].blockBytes / 2;
                    if ((len & 1) || base > dep->count || len / 2 > dep->count - base) {
                        fits = false;
                        return;
                    }
                    for (size_t i = 0; i < len / 2; ++i) {
                        const uint16_t word = uint16_t(raw[2 * i] | (uint16_t(raw[2 * i + 1]) << 8));
                        if (wdlOnly) {
                            const uint64_t index = base + i;
                            dep->ram8[s][index / 4] |= uint8_t(DepTable::wdl_class(word) << (2 * (index % 4)));
                            continue;
                        }
                        if (!DepTable::encode_narrow(word, dep->ram8[s][base + i])) {
                            fits = false;
                            break;
                        }
                    }
                });
            if (readOk && fits) {
                dep->narrow = !wdlOnly;
                dep->wdlOnly = wdlOnly;
                dep->inRam = true;
                ramUsedBytes_ += narrowBytes;
                tables_[key] = std::move(dep);
                return true;
            }
        }
        dep->ram8[0].reset(); dep->ram8[1].reset();
    }
    const uint64_t remainingBytes = ramBudgetBytes_ > ramUsedBytes_ ? ramBudgetBytes_ - ramUsedBytes_ : 0;
    if (wantShrink && !wdlOnly && PositionRank::storage_bytes(dep->count) * streams < remainingBytes) {
        LzdtFileMeta meta;
        bool ok = read_lzdt_meta(lzdtmPath, meta) && meta.mirrorCount == streams;
        for (unsigned s = 0; s < streams && ok; ++s) {
            const auto& sm = meta.stream[s];
            ok = (!sm.active || (sm.numBlocks && !(sm.blockBytes & 1u) &&
                uint64_t(sm.numBlocks - 1) * sm.blockBytes + sm.tailRem == 2 * dep->count))
                && dep->sparseRank[s].allocate(dep->count);
        }
        auto read_words = [&](auto&& consume) {
            bool bounded = true;
            const bool decoded = read_lzdt_stream(lzdtmPath, threads,
                [&](unsigned s, uint32_t block, const uint8_t* raw, size_t len) {
                    if (!bounded || s >= streams) { bounded = false; return; }
                    const uint64_t base = uint64_t(block) * meta.stream[s].blockBytes / 2;
                    if ((len & 1) || base > dep->count || len / 2 > dep->count - base) {
                        bounded = false;
                        return;
                    }
                    for (size_t i = 0; i < len / 2; ++i) {
                        const uint16_t word = uint16_t(raw[2 * i] | (uint16_t(raw[2 * i + 1]) << 8));
                        if (word) consume(s, base + i, word);
                    }
                });
            return decoded && bounded;
        };
        if (ok && read_words([&](unsigned s, uint64_t i, uint16_t) { dep->sparseRank[s].include(i); })) {
            dep->sparse = true;
            uint64_t sparseBytes = 0;
            for (unsigned s = 0; s < streams; ++s) {
                dep->sparseRank[s].finalize();
                sparseBytes += dep->sparseRank[s].bytes() + sizeof(uint16_t) * dep->sparseRank[s].size();
            }
            bool fits = sparseBytes < bytes && sparseBytes <= remainingBytes;
            for (unsigned s = 0; s < streams && fits; ++s)
                fits = dep->ram[s].allocate(size_t(dep->sparseRank[s].size()), false, threads);
            size_t cursor[2] = {};
            if (fits && read_words([&](unsigned s, uint64_t i, uint16_t word) {
                    if (cursor[s] < dep->ram[s].size() && dep->sparseRank[s].slot(i) == cursor[s])
                        dep->ram[s][cursor[s]++] = word;
                    else fits = false;
                }) && fits && cursor[0] == dep->ram[0].size() && cursor[1] == dep->ram[1].size()) {
                dep->inRam = true;
                ramUsedBytes_ += dep->ram_bytes();
                tables_[key] = std::move(dep);
                return true;
            }
        }
        dep->sparse = false;
        for (auto& rank : dep->sparseRank) rank.reset();
        for (auto& plane : dep->ram) plane.reset();
    }
    ensure_ram_headroom(bytes, key, threads);

    if (ramUsedBytes_ + bytes <= ramBudgetBytes_) {
        // Load directly into RAM.
        for (unsigned s = 0; s < streams; ++s) {
            if (!dep->ram[s].allocate((size_t)dep->count, true)) return false;
        }
        uint16_t* ptrs[2] = {dep->ram[0].data(), streams > 1 ? dep->ram[1].data() : nullptr};
        unsigned mc = 0;
        if (!read_lzdt_to_arrays(lzdtmPath, dep->count, ptrs, mc, threads)) return false;
        dep->inRam = true;
        ramUsedBytes_ += bytes;
        tables_[key] = std::move(dep);
        return true;
    }

    // Stream directly from 1 MiB LZMA `.lzdtm` -> 32 KiB LZ4 temp cache file!
    // Never allocates the full uncompressed dep table in RAM!
    const std::string path = tmpDir_ + "/dep_" + dep->name + ".lz4";
    FILE* f = std::fopen(path.c_str(), "w+b");
    if (!f) return false;

    LzdtFileMeta meta;
    if (!read_lzdt_meta(lzdtmPath, meta)) { std::fclose(f); std::remove(path.c_str()); return false; }

    for (unsigned s = 0; s < streams; ++s) {
        if (!meta.stream[s].active) {
            dep->streamAllZero[s] = true;
        } else {
            const uint64_t nBlocks = (dep->count + kDepBlockEntries - 1) / kDepBlockEntries;
            dep->blockOff[s].assign((size_t)nBlocks, 0);
            dep->blockLen[s].assign((size_t)nBlocks, 0);
            dep->streamAllZero[s] = false;
        }
    }

    uint64_t curOff = 0;
    const size_t maxComp = lz4_fast_compress_bound(kDepBlockBytes);
    std::vector<uint8_t> compBuf(maxComp);
    bool writeOk = true;

    const bool readOk = read_lzdt_stream(
        lzdtmPath, threads,
        [&](unsigned s, uint32_t lzmaBlockIdx, const uint8_t* data, size_t len) {
            if (!writeOk || s >= streams) return;
            // 1 MiB LZMA block = 32 consecutive 32 KiB LZ4 blocks!
            const uint64_t baseByte = uint64_t(lzmaBlockIdx) * meta.stream[s].blockBytes;
            size_t off = 0;
            while (off < len) {
                const uint64_t globalByte = baseByte + off;
                const uint64_t depBlock = globalByte / kDepBlockBytes;
                const size_t chunk = std::min(kDepBlockBytes, len - off);
                const uint8_t* ptr = data + off;
                bool z = true;
                for (size_t i = 0; i < chunk; ++i) if (ptr[i]) { z = false; break; }
                if (z) {
                    dep->blockOff[s][(size_t)depBlock] = curOff;
                    dep->blockLen[s][(size_t)depBlock] = 0;
                } else {
                    const size_t cn = lz4_fast_compress(ptr, chunk, compBuf.data(), compBuf.size());
                    const uint8_t* wptr = (cn > 0 && cn < chunk) ? compBuf.data() : ptr;
                    const size_t wlen = (cn > 0 && cn < chunk) ? cn : chunk;
                    dep->blockOff[s][(size_t)depBlock] = curOff;
                    dep->blockLen[s][(size_t)depBlock] = (uint32_t)wlen;
                    if (std::fwrite(wptr, 1, wlen, f) != wlen) { writeOk = false; return; }
                    curOff += wlen;
                }
                off += chunk;
            }
        });

    if (!readOk || !writeOk) {
        std::fclose(f);
        std::remove(path.c_str());
        return false;
    }
    std::fflush(f);
    dep->file = f;
    dep->lz4Path = path;
    dep->onDisk = true;
    tables_[key] = std::move(dep);
    return true;
}

const DepTable* DepStore::ensure_loaded(const MaterialSignature& canonSig, int threads, bool wdlOnly) {
    const uint64_t key = pack_material_key(canonSig);
    auto it = tables_.find(key);
    if (it != tables_.end() && (wdlOnly || !it->second->wdlOnly)) return it->second.get();
    int loadedRefs = 0;
    if (it != tables_.end()) {
        loadedRefs = it->second->refCount;
        ramUsedBytes_ -= it->second->ram_bytes();
        tables_.erase(it);
    }
    auto dit = diskPaths_.find(key);
    if (dit == diskPaths_.end()) return nullptr;
    auto cfgOpt = build_rank_config(canonSig);
    if (!cfgOpt) return nullptr;
    const bool sym = canonSig.red == canonSig.black;
    int plannedRefs = 1;
    auto pit = plannedRefCounts_.find(key);
    if (pit != plannedRefCounts_.end() && pit->second > 0) plannedRefs = pit->second;
    if (!store_from_lzdtm_file(canonSig, sym, *cfgOpt, dit->second,
                              loadedRefs > 0 ? loadedRefs : plannedRefs, threads, wdlOnly))
        return nullptr;
    return find(key);
}

void DepStore::release_children(const MaterialSignature& parentSig, bool exclusiveOnly) {
    std::set<uint64_t> childKeys;
    auto add_drop = [&](MaterialSignature s) {
        const bool has = s.red.rook || s.red.knight || s.red.cannon || s.red.pawn ||
                         s.black.rook || s.black.knight || s.black.cannon || s.black.pawn;
        if (!has) return;
        const auto canon = canonical_material(s, nullptr);
        childKeys.insert(pack_material_key(canon));
    };
    if (parentSig.red.advisor) { auto s = parentSig; --s.red.advisor; add_drop(s); }
    if (parentSig.red.bishop)  { auto s = parentSig; --s.red.bishop;  add_drop(s); }
    if (parentSig.red.knight)  { auto s = parentSig; --s.red.knight;  add_drop(s); }
    if (parentSig.red.rook)    { auto s = parentSig; --s.red.rook;    add_drop(s); }
    if (parentSig.red.cannon)  { auto s = parentSig; --s.red.cannon;  add_drop(s); }
    if (parentSig.red.pawn)    { auto s = parentSig; --s.red.pawn;    add_drop(s); }
    if (parentSig.black.advisor) { auto s = parentSig; --s.black.advisor; add_drop(s); }
    if (parentSig.black.bishop)  { auto s = parentSig; --s.black.bishop;  add_drop(s); }
    if (parentSig.black.knight)  { auto s = parentSig; --s.black.knight;  add_drop(s); }
    if (parentSig.black.rook)    { auto s = parentSig; --s.black.rook;    add_drop(s); }
    if (parentSig.black.cannon)  { auto s = parentSig; --s.black.cannon;  add_drop(s); }
    if (parentSig.black.pawn)    { auto s = parentSig; --s.black.pawn;    add_drop(s); }

    for (uint64_t ck : childKeys) {
        auto it = tables_.find(ck);
        const auto planned = plannedRefCounts_.find(ck);
        if (it == tables_.end()) {
            if (!exclusiveOnly && planned != plannedRefCounts_.end() && --planned->second <= 0)
                plannedRefCounts_.erase(planned);
            continue;
        }
        if (exclusiveOnly && it->second->refCount > 1) continue;
        const int remaining = --it->second->refCount;
        if (planned != plannedRefCounts_.end()) planned->second = remaining;
        if (remaining <= 0) {
            if (it->second->inRam) {
                const uint64_t freed = it->second->ram_bytes();
                ramUsedBytes_ = (ramUsedBytes_ > freed) ? (ramUsedBytes_ - freed) : 0;
            }
            if (it->second->onDisk) {
                lru_.evict_table(ck);
            }
            tables_.erase(it);
            plannedRefCounts_.erase(ck);
        }
    }
}

uint16_t DepStore::probe(const DepTable& dep, int stream, uint64_t index) {
    if (dep.allZero) return 0u;
    if (dep.symmetric && stream == 1) {
        index = dep.symLayout->flip_index(index);
        stream = 0;
    }
    if (dep.inRam) return dep.ram_entry(stream, index);
    if (dep.onDisk) return lru_.read_entry(dep, stream, index);
    return 0xFFFFu;
}

uint16_t DepStore::probe_board(const DepTable& dep, int stream, bool flipped, const Board& pos) {
    if (dep.allZero) return 0u;
    uint64_t idx = 0;
    if (flipped) {
        Board m = pos;
        m.flip_material();
        const int st = stream ^ 1;
        if (!rank_config_board_to_index(dep.cfg, m, idx)) return 0xFFFFu;
        return probe(dep, st, idx);
    }
    if (!rank_config_board_to_index(dep.cfg, pos, idx)) return 0xFFFFu;
    return probe(dep, stream, idx);
}

uint16_t DepStore::probe_capture(const DepTable& dep, int stream, bool flipped,
                                 const RetroLayout& parentLayout,
                                 const RetroLayout::Position& pos, int from, int to) {
    if (dep.allZero) return 0u;
    uint64_t idx = 0;
    // If symmetric and the final stream would be 1, combine the flip directly!
    const bool finalFlip = flipped ^ (dep.symmetric && ((stream ^ (flipped ? 1 : 0)) == 1));
    const int finalStream = dep.symmetric ? 0 : (stream ^ (flipped ? 1 : 0));
    if (!parentLayout.capture_child_index(pos, from, to, dep.cfg, finalFlip, idx))
        return 0xFFFFu;
    if (dep.inRam) return dep.ram_entry(finalStream, idx);
    if (dep.onDisk) return lru_.read_entry(dep, finalStream, idx);
    return 0xFFFFu;
}

void DepStore::probe_batch(const DepTable& dep, int stream,
                           const uint64_t* indices, uint16_t* results, size_t n,
                           int probeThreads) {
    if (n == 0) return;
    if (dep.allZero) {
        std::memset(results, 0, n * sizeof(uint16_t));
        return;
    }
    if (dep.inRam && !(dep.symmetric && stream == 1)) {
        constexpr size_t lookahead = 16;
        for (size_t i = 0; i < n; ++i) {
            if (i + lookahead < n) dep.prefetch_entry(stream, indices[i + lookahead]);
            results[i] = dep.ram_entry(stream, indices[i]);
        }
        return;
    }
    // Sort by (blockIdx, origIdx) so each 32 KiB LZ4 block is decompressed ONCE!
    struct Req { uint64_t idx; uint32_t orig; };
    std::vector<Req> reqs(n);
    const bool fold = dep.symmetric && stream == 1;
    const int st = fold ? 0 : stream;
    for (size_t i = 0; i < n; ++i) {
        reqs[i] = {fold ? dep.symLayout->flip_index(indices[i]) : indices[i], (uint32_t)i};
    }
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) { return a.idx < b.idx; });
    if (dep.inRam) {
        for (const auto& r : reqs) results[r.orig] = dep.ram_entry(st, r.idx);
        return;
    }
    if (dep.streamAllZero[st]) {
        for (size_t i = 0; i < n; ++i) results[i] = 0;
        return;
    }
    // Group sorted requests by 32 KiB blockIdx: 1 lock + 1 lookup/decompress per block!
    if (probeThreads > 1 && n >= 4096) {
        struct BlockRun { uint32_t blk; size_t beg; size_t end; };
        std::vector<BlockRun> runs;
        runs.reserve(std::min<size_t>(n, 4096));
        for (size_t i = 0; i < n;) {
            const uint32_t blk = (uint32_t)(reqs[i].idx / kDepBlockEntries);
            size_t j = i + 1;
            while (j < n && (uint32_t)(reqs[j].idx / kDepBlockEntries) == blk) ++j;
            runs.push_back({blk, i, j});
            i = j;
        }
        if (runs.size() >= 4) {
            const int workers = (int)std::min<size_t>((size_t)probeThreads, runs.size());
            std::atomic<size_t> nextRun{0};
            parallel_workers(workers, [&](int) {
                std::vector<DepLruCache::BlockReq> blkReqs;
                for (size_t ri; (ri = nextRun.fetch_add(1, std::memory_order_relaxed)) < runs.size();) {
                    const auto& r = runs[ri];
                    const size_t runLen = r.end - r.beg;
                    blkReqs.resize(runLen);
                    for (size_t k = 0; k < runLen; ++k) {
                        blkReqs[k] = {(uint32_t)(reqs[r.beg + k].idx % kDepBlockEntries), reqs[r.beg + k].orig};
                    }
                    lru_.read_block_batch(dep, st, r.blk, blkReqs.data(), runLen, results);
                }
            });
            return;
        }
    }
    thread_local std::vector<DepLruCache::BlockReq> blkReqs;
    for (size_t i = 0; i < n;) {
        const uint32_t blk = (uint32_t)(reqs[i].idx / kDepBlockEntries);
        size_t j = i + 1;
        while (j < n && (uint32_t)(reqs[j].idx / kDepBlockEntries) == blk) ++j;
        const size_t runLen = j - i;
        blkReqs.resize(runLen);
        for (size_t k = 0; k < runLen; ++k) {
            blkReqs[k] = {(uint32_t)(reqs[i + k].idx % kDepBlockEntries), reqs[i + k].orig};
        }
        lru_.read_block_batch(dep, st, blk, blkReqs.data(), runLen, results);
        i = j;
    }
}

void DepStore::clear() {
    for (auto& kv : tables_) {
        if (kv.second->onDisk) lru_.evict_table(kv.first);
    }
    tables_.clear();
    plannedRefCounts_.clear();
    ramUsedBytes_ = 0;
}

} // namespace xq
