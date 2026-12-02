// pawn_slicer.cpp - see pawn_slicer.h
#include "pawn_slicer.h"
#include "dtm_repetition.h"
#include "invalid_pack.h"
#include "lz4.h"
#include "thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define xq_fseek64 _fseeki64
#else
#define xq_fseek64 fseeko
#endif

namespace xq {

namespace {

inline bool bm_get(const uint8_t* bm, uint64_t i) { return (bm[i >> 3] >> (i & 7)) & 1u; }
inline void bm_set(uint8_t* bm, uint64_t i) { bm[i >> 3] |= (uint8_t)(1u << (i & 7)); }
inline void bm_clear(uint8_t* bm, uint64_t i) { bm[i >> 3] &= (uint8_t)~(1u << (i & 7)); }
inline bool bm_atomic_get(const std::atomic<uint8_t>* bm, uint64_t i) {
    return (bm[i >> 3].load(std::memory_order_relaxed) >> (i & 7)) & 1u;
}
inline bool bm_atomic_set(std::atomic<uint8_t>* bm, uint64_t i) {
    const uint8_t mask = (uint8_t)(1u << (i & 7));
    if (bm[i >> 3].load(std::memory_order_relaxed) & mask) return false;
    return (bm[i >> 3].fetch_or(mask, std::memory_order_relaxed) & mask) == 0;
}

// Up to 3 pawns per side: pack sorted ranks (0..9) into a uint32_t key.
using RankSig = uint32_t;

RankSig make_rank_sig(const uint8_t* sqs, uint8_t n) {
    uint8_t r[4] = {};
    for (uint8_t i = 0; i < n; ++i) r[i] = (uint8_t)rank_of(sqs[i]);
    std::sort(r, r + n);
    RankSig key = 0;
    for (uint8_t i = 0; i < n; ++i) key = (key << 4) | r[i];
    return key;
}

int red_progress(const uint8_t* sqs, uint8_t n) {
    int p = 0;
    for (uint8_t i = 0; i < n; ++i) p += rank_of(sqs[i]) - 3;
    return p;
}

int black_progress(const uint8_t* sqs, uint8_t n) {
    int p = 0;
    for (uint8_t i = 0; i < n; ++i) p += 6 - rank_of(sqs[i]);
    return p;
}

struct PawnPartition {
    bool hasRed = false;
    bool hasBlack = false;
    uint32_t radix4 = 1, radix9 = 1;
    uint64_t stride4 = 1, stride9 = 1;
    uint64_t midCount = 1;

    struct AxisSlice {
        RankSig sig = 0;
        int progress = 0;
        std::vector<uint16_t> globalRanks; // sorted ascending global ranks in [0, radix)
    };
    std::vector<AxisSlice> redSlices;   // size >= 1 (1 dummy slice if !hasRed)
    std::vector<AxisSlice> blackSlices; // size >= 1 (1 dummy slice if !hasBlack)

    // Global rank -> (axisSliceIdx, localRank)
    std::vector<int32_t> redSliceOf;
    std::vector<uint16_t> redLocalOf;
    std::vector<int32_t> blackSliceOf;
    std::vector<uint16_t> blackLocalOf;

    // Also map non-canonical ranks (for mirror lookups on pivot pawn group)
    std::vector<int32_t> redSliceOfFull;
    std::vector<int32_t> blackSliceOfFull;

    void build(const RetroLayout& layout) {
        hasRed = (layout.cfg.desc[4] != nullptr);
        hasBlack = (layout.cfg.desc[9] != nullptr);

        // Compute stride4 (product of active groups < 4), midCount (groups 5..8),
        // stride9 (product of active groups < 9).
        stride4 = 1;
        midCount = 1;
        for (uint8_t i = 0; i < layout.activeCount; ++i) {
            const uint8_t g = layout.activeGroups[i];
            const uint64_t r = layout.group[g].radix;
            if (g < 4) stride4 *= r;
            else if (g == 4) radix4 = (uint32_t)r;
            else if (g < 9) midCount *= r;
            else if (g == 9) radix9 = (uint32_t)r;
        }
        stride9 = stride4 * radix4 * midCount;

        if (hasRed) {
            const GroupDesc& d = *layout.cfg.desc[4];
            std::map<RankSig, int> sigToIdx;
            redSliceOf.assign(radix4, -1);
            redLocalOf.assign(radix4, 0);
            for (uint32_t r = 0; r < radix4; ++r) {
                const uint8_t* sqs = layout.group[4].sqs[r].sq;
                const RankSig rs = make_rank_sig(sqs, d.pieceCount);
                auto it = sigToIdx.find(rs);
                int si;
                if (it == sigToIdx.end()) {
                    si = (int)redSlices.size();
                    sigToIdx[rs] = si;
                    redSlices.push_back({rs, red_progress(sqs, d.pieceCount), {}});
                } else si = it->second;
                redSliceOf[r] = si;
                redLocalOf[r] = (uint16_t)redSlices[si].globalRanks.size();
                redSlices[si].globalRanks.push_back((uint16_t)r);
            }
            redSliceOfFull.assign(d.validCount, -1);
            for (const Combo& c : d.combos) {
                const RankSig rs = make_rank_sig(c.squares.data(), d.pieceCount);
                auto it = sigToIdx.find(rs);
                if (it != sigToIdx.end()) redSliceOfFull[c.normalRank] = it->second;
            }
        } else {
            redSlices.push_back({0, 0, {0}});
            redSliceOf = {0};
            redLocalOf = {0};
        }

        if (hasBlack) {
            const GroupDesc& d = *layout.cfg.desc[9];
            std::map<RankSig, int> sigToIdx;
            blackSliceOf.assign(radix9, -1);
            blackLocalOf.assign(radix9, 0);
            for (uint32_t r = 0; r < radix9; ++r) {
                const uint8_t* sqs = layout.group[9].sqs[r].sq;
                const RankSig rs = make_rank_sig(sqs, d.pieceCount);
                auto it = sigToIdx.find(rs);
                int si;
                if (it == sigToIdx.end()) {
                    si = (int)blackSlices.size();
                    sigToIdx[rs] = si;
                    blackSlices.push_back({rs, black_progress(sqs, d.pieceCount), {}});
                } else si = it->second;
                blackSliceOf[r] = si;
                blackLocalOf[r] = (uint16_t)blackSlices[si].globalRanks.size();
                blackSlices[si].globalRanks.push_back((uint16_t)r);
            }
            blackSliceOfFull.assign(d.validCount, -1);
            for (const Combo& c : d.combos) {
                const RankSig rs = make_rank_sig(c.squares.data(), d.pieceCount);
                auto it = sigToIdx.find(rs);
                if (it != sigToIdx.end()) blackSliceOfFull[c.normalRank] = it->second;
            }
        } else {
            blackSlices.push_back({0, 0, {0}});
            blackSliceOf = {0};
            blackLocalOf = {0};
        }
    }

    int num_slices() const { return (int)(redSlices.size() * blackSlices.size()); }
    int slice_id(int ri, int bi) const { return bi * (int)redSlices.size() + ri; }
};

// Buffered disk index bucket for optional in-slice Wu-Beal bitmap solver.
// Keeps small buckets (< 64 KiB) in RAM; automatically spills to disk when larger.
class SliceDiskIndexBucket {
    static constexpr size_t kRamCap = 8192;
    std::vector<uint64_t> ram_;
    std::string path_;
    FILE* f_ = nullptr;
    uint64_t total_ = 0;

    void spill() {
        if (!f_) f_ = std::fopen(path_.c_str(), "w+b");
        if (f_ && !ram_.empty()) {
            std::fwrite(ram_.data(), sizeof(uint64_t), ram_.size(), f_);
            ram_.clear();
        }
    }

public:
    SliceDiskIndexBucket() = default;
    ~SliceDiskIndexBucket() { reset(); }

    void set_path(const std::string& p) { path_ = p; }

    void push_batch(const uint64_t* data, size_t n) {
        if (n == 0) return;
        total_ += n;
        if (f_) { std::fwrite(data, sizeof(uint64_t), n, f_); return; }
        if (ram_.size() + n > kRamCap && !path_.empty()) {
            spill();
            if (f_) { std::fwrite(data, sizeof(uint64_t), n, f_); return; }
        }
        ram_.insert(ram_.end(), data, data + n);
    }

    bool empty() const { return total_ == 0; }

    template<class Fn>
    void consume(Fn&& fn) {
        if (f_) {
            std::fflush(f_);
            xq_fseek64(f_, 0, SEEK_SET);
            std::vector<uint64_t> buf(16384);
            for (;;) {
                const size_t n = std::fread(buf.data(), sizeof(uint64_t), buf.size(), f_);
                if (n == 0) break;
                for (size_t i = 0; i < n; ++i) fn(buf[i]);
            }
        }
        for (uint64_t v : ram_) fn(v);
        reset();
    }

    void reset() {
        ram_.clear();
        ram_.shrink_to_fit();
        if (f_) {
            std::fclose(f_);
            f_ = nullptr;
            if (!path_.empty()) std::remove(path_.c_str());
        }
        total_ = 0;
    }
};

// Sorted gap-varint delta layer for in-slice Wu-Beal bitmap solver.
struct SliceDeltaLayer {
    uint16_t code = 0;
    uint64_t count = 0;
    std::string path;
    bool created = false;
    std::vector<uint8_t> inlineBytes;

    ~SliceDeltaLayer() { remove_file(); }
    void remove_file() {
        inlineBytes.clear();
        inlineBytes.shrink_to_fit();
        if (created && !path.empty()) { std::remove(path.c_str()); created = false; }
    }

    static inline void put_varint(std::vector<uint8_t>& buf, uint64_t v) {
        while (v >= 0x80u) { buf.push_back((uint8_t)((v & 0x7Fu) | 0x80u)); v >>= 7; }
        buf.push_back((uint8_t)v);
    }

    bool write_from_frontier(const std::string& p, uint16_t outCode,
                             const std::atomic<uint8_t>* frontier,
                             const std::atomic<uint8_t>* winBm,
                             bool wantWin, uint64_t totalEntries) {
        code = outCode;
        path = p;
        count = 0;
        const uint64_t nWords = (totalEntries + 63) / 64;
        const uint8_t* fBytes = reinterpret_cast<const uint8_t*>(frontier);
        const uint8_t* wBytes = reinterpret_cast<const uint8_t*>(winBm);
        const size_t totalBmBytes = (size_t)((totalEntries + 7) / 8);

        std::vector<uint8_t> buf;
        buf.reserve(65536);
        FILE* f = nullptr;
        uint64_t prev = 0;

        auto flush_to_file = [&]() -> bool {
            if (!f) {
                f = std::fopen(path.c_str(), "wb");
                if (!f) return false;
                created = true;
            }
            if (!buf.empty()) {
                if (std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) return false;
                buf.clear();
            }
            return true;
        };

        for (uint64_t w = 0; w < nWords; ++w) {
            uint64_t fw = 0, ww = 0;
            const size_t boff = (size_t)(w * 8);
            const size_t rem = std::min<size_t>(8, totalBmBytes - boff);
            std::memcpy(&fw, fBytes + boff, rem);
            if (!fw) continue;
            std::memcpy(&ww, wBytes + boff, rem);
            uint64_t mask = wantWin ? (fw & ww) : (fw & ~ww);
            if (!mask) continue;
            const uint64_t base = w * 64;
            while (mask) {
                const unsigned bit = ctz64(mask);
                mask &= mask - 1;
                const uint64_t idx = base + bit;
                if (idx >= totalEntries) break;
                const uint64_t delta = (count == 0) ? idx : (idx - prev);
                prev = idx;
                ++count;
                put_varint(buf, delta);
                if (buf.size() >= 65536) {
                    if (!flush_to_file()) { std::fclose(f); remove_file(); return false; }
                }
            }
        }
        if (f) {
            if (!flush_to_file()) { std::fclose(f); remove_file(); return false; }
            std::fclose(f);
        } else if (!buf.empty()) {
            inlineBytes.swap(buf);
        }
        return true;
    }

    struct Reader {
        const SliceDeltaLayer* layer = nullptr;
        FILE* f = nullptr;
        std::vector<uint8_t> buf;
        size_t pos = 0, len = 0;
        uint64_t readCount = 0;
        uint64_t curIdx = UINT64_MAX;

        void open(const SliceDeltaLayer& dl) {
            close();
            layer = &dl;
            readCount = 0;
            curIdx = UINT64_MAX;
            if (dl.count == 0) return;
            if (!dl.inlineBytes.empty()) {
                pos = 0; len = dl.inlineBytes.size();
                advance();
            } else if (dl.created) {
                f = std::fopen(dl.path.c_str(), "rb");
                buf.resize(8192);
                pos = 0; len = 0;
                advance();
            }
        }
        void close() { if (f) { std::fclose(f); f = nullptr; } buf.clear(); }
        ~Reader() { close(); }

        inline bool next_byte(uint8_t& b) {
            if (f) {
                if (pos == len) {
                    len = std::fread(buf.data(), 1, buf.size(), f);
                    pos = 0;
                    if (len == 0) return false;
                }
                b = buf[pos++];
                return true;
            }
            if (pos >= len) return false;
            b = layer->inlineBytes[pos++];
            return true;
        }

        void advance() {
            if (readCount >= layer->count) { curIdx = UINT64_MAX; return; }
            uint64_t delta = 0;
            unsigned shift = 0;
            for (;;) {
                uint8_t b = 0;
                if (!next_byte(b)) { curIdx = UINT64_MAX; return; }
                delta |= uint64_t(b & 0x7Fu) << shift;
                if (!(b & 0x80u)) break;
                shift += 7;
            }
            curIdx = (readCount == 0) ? delta : (curIdx + delta);
            ++readCount;
        }
    };
};

class SliceDeltaMerger {
    std::vector<SliceDeltaLayer::Reader> readers_;
    std::vector<uint16_t> codes_;

public:
    explicit SliceDeltaMerger(const std::vector<std::unique_ptr<SliceDeltaLayer>>& layers) {
        readers_.reserve(layers.size());
        codes_.reserve(layers.size());
        for (const auto& l : layers) {
            if (!l || l->count == 0) continue;
            readers_.emplace_back();
            readers_.back().open(*l);
            codes_.push_back(l->code);
        }
    }

    void fill_window(uint64_t baseIdx, uint16_t* dst, size_t nEntries) {
        std::memset(dst, 0, nEntries * sizeof(uint16_t));
        const uint64_t endIdx = baseIdx + nEntries;
        for (size_t k = 0; k < readers_.size(); ++k) {
            auto& r = readers_[k];
            const uint16_t c = codes_[k];
            while (r.curIdx < endIdx) {
                if (r.curIdx >= baseIdx) dst[r.curIdx - baseIdx] = c;
                r.advance();
            }
        }
    }
};

// Lightweight LZ4-compressed temp file for one finished slice plane (16384 u16s per block).
constexpr size_t kSliceBlockEnt = 16384;

struct SliceTempFile {
    std::string path;
    uint64_t count = 0;
    std::vector<uint64_t> blockOff[2];
    std::vector<uint32_t> blockLen[2];
    bool created = false;

    ~SliceTempFile() { remove_file(); }
    void remove_file() {
        if (created && !path.empty()) {
            std::remove(path.c_str());
            created = false;
        }
    }

    bool write_from_ram(const std::string& p, uint64_t n,
                        const uint16_t* data0, const uint16_t* data1,
                        unsigned streams, int threads) {
        path = p;
        count = n;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        created = true;

        const uint16_t* ptrs[2] = {data0, data1};
        const size_t maxComp = lz4_fast_compress_bound(kSliceBlockEnt * sizeof(uint16_t));
        uint64_t curOff = 0;

        for (unsigned s = 0; s < streams; ++s) {
            const uint64_t nBlk = (n + kSliceBlockEnt - 1) / kSliceBlockEnt;
            blockOff[s].resize((size_t)nBlk);
            blockLen[s].resize((size_t)nBlk);
            const uint64_t batchCap = (uint64_t)std::max(threads * 8, 32);
            std::vector<std::vector<uint8_t>> comp((size_t)batchCap);
            std::vector<uint8_t> isZero((size_t)batchCap);

            for (uint64_t base = 0; base < nBlk; base += batchCap) {
                const uint64_t cnt = std::min(batchCap, nBlk - base);
                const int w = (int)std::min<uint64_t>(cnt, (uint64_t)std::max(1, threads));
                std::atomic<uint64_t> next{0};
                parallel_workers(w, [&](int) {
                    std::vector<uint8_t> tmp(maxComp);
                    for (uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                        const uint64_t b = base + k;
                        const uint64_t start = b * kSliceBlockEnt;
                        const size_t ent = (size_t)std::min<uint64_t>(kSliceBlockEnt, n - start);
                        const uint8_t* raw = reinterpret_cast<const uint8_t*>(ptrs[s] + start);
                        const size_t rawBytes = ent * sizeof(uint16_t);
                        bool z = true;
                        for (size_t i = 0; i < rawBytes; ++i) if (raw[i]) { z = false; break; }
                        if (z) { isZero[(size_t)k] = 1; comp[(size_t)k].clear(); continue; }
                        isZero[(size_t)k] = 0;
                        const size_t cn = lz4_fast_compress(raw, rawBytes, tmp.data(), tmp.size());
                        if (cn > 0 && cn < rawBytes) comp[(size_t)k].assign(tmp.begin(), tmp.begin() + cn);
                        else comp[(size_t)k].assign(raw, raw + rawBytes);
                    }
                });
                for (uint64_t k = 0; k < cnt; ++k) {
                    const uint64_t b = base + k;
                    blockOff[s][(size_t)b] = curOff;
                    if (isZero[(size_t)k]) {
                        blockLen[s][(size_t)b] = 0;
                    } else {
                        const auto& c = comp[(size_t)k];
                        blockLen[s][(size_t)b] = (uint32_t)c.size();
                        if (std::fwrite(c.data(), 1, c.size(), f) != c.size()) {
                            std::fclose(f);
                            remove_file();
                            return false;
                        }
                        curOff += c.size();
                    }
                }
            }
        }
        std::fclose(f);
        return true;
    }

    // Stream directly from Wu-Beal SliceDeltaLayers into LZ4 blocks (zero full-slice u16 RAM!).
    bool write_from_deltas(const std::string& p, uint64_t n,
                           const std::vector<std::unique_ptr<SliceDeltaLayer>> (&deltas)[2],
                           unsigned streams, int threads) {
        path = p;
        count = n;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        created = true;

        const size_t maxComp = lz4_fast_compress_bound(kSliceBlockEnt * sizeof(uint16_t));
        uint64_t curOff = 0;

        for (unsigned s = 0; s < streams; ++s) {
            const uint64_t nBlk = (n + kSliceBlockEnt - 1) / kSliceBlockEnt;
            blockOff[s].resize((size_t)nBlk);
            blockLen[s].resize((size_t)nBlk);
            SliceDeltaMerger merger(deltas[s]);
            const uint64_t batchCap = (uint64_t)std::max(threads * 8, 32);
            std::vector<std::vector<uint16_t>> rawBlocks((size_t)batchCap);
            std::vector<std::vector<uint8_t>> comp((size_t)batchCap);
            std::vector<uint8_t> isZero((size_t)batchCap);

            for (uint64_t base = 0; base < nBlk; base += batchCap) {
                const uint64_t cnt = std::min(batchCap, nBlk - base);
                for (uint64_t k = 0; k < cnt; ++k) {
                    const uint64_t b = base + k;
                    const uint64_t start = b * kSliceBlockEnt;
                    const size_t ent = (size_t)std::min<uint64_t>(kSliceBlockEnt, n - start);
                    rawBlocks[(size_t)k].resize(ent);
                    merger.fill_window(start, rawBlocks[(size_t)k].data(), ent);
                }
                const int w = (int)std::min<uint64_t>(cnt, (uint64_t)std::max(1, threads));
                std::atomic<uint64_t> next{0};
                parallel_workers(w, [&](int) {
                    std::vector<uint8_t> tmp(maxComp);
                    for (uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                        const uint8_t* raw = reinterpret_cast<const uint8_t*>(rawBlocks[(size_t)k].data());
                        const size_t rawBytes = rawBlocks[(size_t)k].size() * sizeof(uint16_t);
                        bool z = true;
                        for (size_t i = 0; i < rawBytes; ++i) if (raw[i]) { z = false; break; }
                        if (z) { isZero[(size_t)k] = 1; comp[(size_t)k].clear(); continue; }
                        isZero[(size_t)k] = 0;
                        const size_t cn = lz4_fast_compress(raw, rawBytes, tmp.data(), tmp.size());
                        if (cn > 0 && cn < rawBytes) comp[(size_t)k].assign(tmp.begin(), tmp.begin() + cn);
                        else comp[(size_t)k].assign(raw, raw + rawBytes);
                    }
                });
                for (uint64_t k = 0; k < cnt; ++k) {
                    const uint64_t b = base + k;
                    blockOff[s][(size_t)b] = curOff;
                    if (isZero[(size_t)k]) {
                        blockLen[s][(size_t)b] = 0;
                    } else {
                        const auto& c = comp[(size_t)k];
                        blockLen[s][(size_t)b] = (uint32_t)c.size();
                        if (std::fwrite(c.data(), 1, c.size(), f) != c.size()) {
                            std::fclose(f);
                            remove_file();
                            return false;
                        }
                        curOff += c.size();
                    }
                }
            }
        }
        std::fclose(f);
        return true;
    }

    // Read a single compressed block (thread-safe using a caller-owned or opened FILE*).
    bool read_block(unsigned s, uint64_t b, FILE* f,
                    std::vector<uint8_t>& compBuf,
                    std::vector<uint16_t>& outBuf) const {
        if (b >= blockLen[s].size()) return false;
        const size_t ent = (size_t)std::min<uint64_t>(kSliceBlockEnt, count - b * kSliceBlockEnt);
        const size_t rawBytes = ent * sizeof(uint16_t);
        outBuf.resize(ent);
        const uint32_t clen = blockLen[s][(size_t)b];
        if (clen == 0) {
            std::memset(outBuf.data(), 0, rawBytes);
            return true;
        }
        if (!f) return false;
        compBuf.resize(clen);
        if (xq_fseek64(f, (int64_t)blockOff[s][(size_t)b], SEEK_SET) != 0 ||
            std::fread(compBuf.data(), 1, clen, f) != clen)
            return false;
        if (clen == rawBytes) {
            std::memcpy(outBuf.data(), compBuf.data(), rawBytes);
            return true;
        }
        return lz4_fast_decompress(compBuf.data(), clen,
                                   reinterpret_cast<uint8_t*>(outBuf.data()), rawBytes);
    }

    // Parallel reload of both streams back into RAM buffers (used by Item 1 when
    // reloading progress==P slices after progress==P+1 has been evicted!).
    bool read_to_ram(LargeBuf<uint16_t> (&dst)[2], unsigned streams, int threads) const {
        if (!created || path.empty()) return false;
        for (unsigned s = 0; s < streams; ++s) {
            if (!dst[s].allocate((size_t)count, false)) return false;
            const uint64_t nBlk = blockLen[s].size();
            if (nBlk == 0) continue;
            const int w = (int)std::min<uint64_t>(nBlk, (uint64_t)std::max(1, threads));
            std::atomic<uint64_t> next{0};
            std::atomic<bool> failed{false};
            parallel_workers(w, [&](int) {
                FILE* lf = std::fopen(path.c_str(), "rb");
                if (!lf) { failed.store(true, std::memory_order_relaxed); return; }
                std::vector<uint8_t> compBuf;
                for (uint64_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < nBlk;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    const uint64_t start = b * kSliceBlockEnt;
                    const size_t ent = (size_t)std::min<uint64_t>(kSliceBlockEnt, count - start);
                    const size_t rawBytes = ent * sizeof(uint16_t);
                    uint8_t* rawOut = reinterpret_cast<uint8_t*>(dst[s].data() + start);
                    const uint32_t clen = blockLen[s][(size_t)b];
                    if (clen == 0) {
                        std::memset(rawOut, 0, rawBytes);
                        continue;
                    }
                    compBuf.resize(clen);
                    if (xq_fseek64(lf, (int64_t)blockOff[s][(size_t)b], SEEK_SET) != 0 ||
                        std::fread(compBuf.data(), 1, clen, lf) != clen) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (clen == rawBytes) {
                        std::memcpy(rawOut, compBuf.data(), rawBytes);
                    } else if (!lz4_fast_decompress(compBuf.data(), clen, rawOut, rawBytes)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
                std::fclose(lf);
            });
            if (failed.load(std::memory_order_relaxed)) return false;
        }
        return true;
    }

    // Sequential reader cursor over one stream of this slice file.
    struct SeqReader {
        const SliceTempFile* tf = nullptr;
        FILE* f = nullptr;
        unsigned stream = 0;
        uint64_t curBlock = UINT64_MAX;
        uint64_t cursor = 0;
        std::vector<uint16_t> buf;
        std::vector<uint8_t> compBuf;

        void open(const SliceTempFile& t, unsigned s) {
            close();
            tf = &t;
            stream = s;
            cursor = 0;
            curBlock = UINT64_MAX;
            f = std::fopen(t.path.c_str(), "rb");
            buf.resize(kSliceBlockEnt);
        }
        void close() {
            if (f) { std::fclose(f); f = nullptr; }
        }
        ~SeqReader() { close(); }

        bool load_block(uint64_t b) {
            if (b == curBlock) return true;
            curBlock = b;
            const uint32_t clen = tf->blockLen[stream][(size_t)b];
            const size_t ent = (size_t)std::min<uint64_t>(kSliceBlockEnt, tf->count - b * kSliceBlockEnt);
            const size_t rawBytes = ent * sizeof(uint16_t);
            if (clen == 0) {
                std::memset(buf.data(), 0, rawBytes);
                return true;
            }
            compBuf.resize(clen);
            if (xq_fseek64(f, (int64_t)tf->blockOff[stream][(size_t)b], SEEK_SET) != 0 ||
                std::fread(compBuf.data(), 1, clen, f) != clen)
                return false;
            if (clen == rawBytes) {
                std::memcpy(buf.data(), compBuf.data(), rawBytes);
                return true;
            }
            return lz4_fast_decompress(compBuf.data(), clen,
                                       reinterpret_cast<uint8_t*>(buf.data()), rawBytes);
        }

        // Read `n` sequential u16 values starting at current `cursor`.
        bool read_seq(uint16_t* dst, size_t n) {
            while (n > 0) {
                const uint64_t b = cursor / kSliceBlockEnt;
                const size_t off = (size_t)(cursor % kSliceBlockEnt);
                if (!load_block(b)) return false;
                const size_t avail = std::min<size_t>(kSliceBlockEnt - off, n);
                std::memcpy(dst, buf.data() + off, avail * sizeof(uint16_t));
                dst += avail;
                cursor += avail;
                n -= avail;
            }
            return true;
        }
    };
};

// Packed 1-bit valid bitmap per slice, compressed in 32 KiB LZ4-fast blocks
// (cuts ps_*.val disk usage by 3x-8x with ~5+ GB/s multi-thread throughput!).
struct SliceValidFile {
    static constexpr size_t kValBlockBytes = 32768; // 32 KiB
    std::string path;
    uint64_t count = 0;
    size_t bmBytes = 0;
    std::vector<uint64_t> blockOff[2];
    std::vector<uint32_t> blockLen[2]; // 0 => all-zero block; == rawLen => raw uncompressed
    bool created = false;

    ~SliceValidFile() { remove_file(); }
    void remove_file() {
        if (created && !path.empty()) { std::remove(path.c_str()); created = false; }
    }

    bool write(const std::string& p, uint64_t n, const uint8_t* v0, const uint8_t* v1, int threads = 1) {
        path = p;
        count = n;
        bmBytes = (size_t)((n + 7) / 8);
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        created = true;

        const uint8_t* ptrs[2] = {v0, v1};
        const size_t nBlk = (bmBytes + kValBlockBytes - 1) / kValBlockBytes;
        const size_t maxComp = lz4_fast_compress_bound(kValBlockBytes);
        uint64_t curOff = 0;

        for (unsigned s = 0; s < 2; ++s) {
            blockOff[s].resize(nBlk);
            blockLen[s].resize(nBlk);
            const size_t batchCap = (size_t)std::max(threads * 8, 32);
            std::vector<std::vector<uint8_t>> comp(batchCap);
            std::vector<uint8_t> isZero(batchCap);
            for (size_t base = 0; base < nBlk; base += batchCap) {
                const size_t cnt = std::min(batchCap, nBlk - base);
                const int w = (int)std::min<size_t>(cnt, (size_t)std::max(1, threads));
                std::atomic<size_t> next{0};
                parallel_workers(w, [&](int) {
                    std::vector<uint8_t> tmp(maxComp);
                    for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                        const size_t b = base + k;
                        const size_t off = b * kValBlockBytes;
                        const size_t rawLen = std::min(kValBlockBytes, bmBytes - off);
                        const uint8_t* raw = ptrs[s] + off;
                        bool z = true;
                        for (size_t i = 0; i < rawLen; ++i) if (raw[i]) { z = false; break; }
                        if (z) { isZero[k] = 1; comp[k].clear(); continue; }
                        isZero[k] = 0;
                        const size_t cn = lz4_fast_compress(raw, rawLen, tmp.data(), tmp.size());
                        if (cn > 0 && cn < rawLen) comp[k].assign(tmp.begin(), tmp.begin() + cn);
                        else comp[k].assign(raw, raw + rawLen);
                    }
                });
                for (size_t k = 0; k < cnt; ++k) {
                    const size_t b = base + k;
                    blockOff[s][b] = curOff;
                    if (isZero[k]) {
                        blockLen[s][b] = 0;
                    } else {
                        const auto& c = comp[k];
                        blockLen[s][b] = (uint32_t)c.size();
                        if (std::fwrite(c.data(), 1, c.size(), f) != c.size()) {
                            std::fclose(f);
                            remove_file();
                            return false;
                        }
                        curOff += c.size();
                    }
                }
            }
        }
        std::fclose(f);
        return true;
    }

    bool read_stream(unsigned s, std::vector<uint8_t>& out, int threads = 1) const {
        out.resize(bmBytes);
        const size_t nBlk = blockLen[s].size();
        if (nBlk == 0) return true;
        if (nBlk <= 4 || threads <= 1) {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) return false;
            std::vector<uint8_t> compBuf;
            for (size_t b = 0; b < nBlk; ++b) {
                const size_t off = b * kValBlockBytes;
                const size_t rawLen = std::min(kValBlockBytes, bmBytes - off);
                const uint32_t clen = blockLen[s][b];
                if (clen == 0) {
                    std::memset(out.data() + off, 0, rawLen);
                } else {
                    compBuf.resize(clen);
                    if (xq_fseek64(f, (int64_t)blockOff[s][b], SEEK_SET) != 0 ||
                        std::fread(compBuf.data(), 1, clen, f) != clen) {
                        std::fclose(f);
                        return false;
                    }
                    if (clen == rawLen) std::memcpy(out.data() + off, compBuf.data(), rawLen);
                    else if (!lz4_fast_decompress(compBuf.data(), clen, out.data() + off, rawLen)) {
                        std::fclose(f);
                        return false;
                    }
                }
            }
            std::fclose(f);
            return true;
        }
        const int w = (int)std::min<size_t>(nBlk, (size_t)threads);
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        parallel_workers(w, [&](int) {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { failed.store(true, std::memory_order_relaxed); return; }
            std::vector<uint8_t> compBuf;
            for (size_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < nBlk;) {
                if (failed.load(std::memory_order_relaxed)) break;
                const size_t off = b * kValBlockBytes;
                const size_t rawLen = std::min(kValBlockBytes, bmBytes - off);
                const uint32_t clen = blockLen[s][b];
                if (clen == 0) {
                    std::memset(out.data() + off, 0, rawLen);
                } else {
                    compBuf.resize(clen);
                    if (xq_fseek64(f, (int64_t)blockOff[s][b], SEEK_SET) != 0 ||
                        std::fread(compBuf.data(), 1, clen, f) != clen) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (clen == rawLen) std::memcpy(out.data() + off, compBuf.data(), rawLen);
                    else if (!lz4_fast_decompress(compBuf.data(), clen, out.data() + off, rawLen)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            std::fclose(f);
        });
        return !failed.load(std::memory_order_relaxed);
    }
};

// Geometry of one active slice (redIdx, blackIdx).
struct SliceGeom {
    int ri = 0, bi = 0, id = 0;
    uint64_t count = 0;
    uint64_t sliceStride[10] = {};
    uint32_t sliceRadix[10] = {};
    FastDiv sliceDiv[10];
    const uint16_t* redRanks = nullptr;
    const uint16_t* blackRanks = nullptr;

    void init(const RetroLayout& layout, const PawnPartition& part, int rIdx, int bIdx) {
        ri = rIdx;
        bi = bIdx;
        id = part.slice_id(ri, bi);
        redRanks = part.redSlices[ri].globalRanks.data();
        blackRanks = part.blackSlices[bi].globalRanks.data();
        uint64_t cur = 1;
        for (uint8_t idx = 0; idx < layout.activeCount; ++idx) {
            const uint8_t g = layout.activeGroups[idx];
            sliceStride[g] = cur;
            uint32_t rad = layout.group[g].radix;
            if (g == 4) rad = (uint32_t)part.redSlices[ri].globalRanks.size();
            else if (g == 9) rad = (uint32_t)part.blackSlices[bi].globalRanks.size();
            sliceRadix[g] = rad;
            sliceDiv[g].init(rad);
            cur *= rad;
        }
        count = cur;
    }

    // Decode slice-local index -> RetroLayout::Position (with GLOBAL ranks in p.rank[g]!).
    template<bool WithAttackers>
    inline bool decode(const RetroLayout& layout, uint64_t localIdx, RetroLayout::Position& p) const {
        p.board.clear();
        p.occupied = {};
        if (WithAttackers) p.attackCount[0] = p.attackCount[1] = 0;
        uint64_t cur = localIdx;
        for (uint8_t idx = 0; idx < layout.activeCount; ++idx) {
            const uint8_t idG = layout.activeGroups[idx];
            uint64_t rem = 0;
            cur = sliceDiv[idG].divmod(cur, rem);
            const uint16_t grank = (idG == 4) ? redRanks[rem]
                                 : (idG == 9) ? blackRanks[rem]
                                              : (uint16_t)rem;
            p.rank[idG] = grank;
            const auto& gr = layout.group[idG];
            const uint8_t* squares = gr.sqs[grank].sq;
            const uint8_t* codes = gr.pieceType;
            const uint8_t n = gr.pieceCount;
            for (uint8_t k = 0; k < n; ++k) {
                const uint8_t sq = squares[k], code = codes[k];
                if (WithAttackers && p.board.sq[sq]) return false;
                p.board.sq[sq] = code;
                p.occupied.toggle(sq);
                const uint8_t t = piece_type(code);
                const int side = side_of(code);
                if (t == QK) p.board.kingPos[side] = (int8_t)sq;
                else if (WithAttackers && (t <= QC || t == QP))
                    p.attackers[side][p.attackCount[side]++] = sq;
            }
        }
        return true;
    }

    // Convert global ranks p.rank[0..9] (with optional replacement of one group `mg`
    // to `newGlobalRank` and optional full mirror) to slice-local index of slice `destGeom`.
    static inline uint64_t ranks_to_local(const RetroLayout& layout,
                                          const PawnPartition& part,
                                          const SliceGeom& destGeom,
                                          const uint16_t ranks[10],
                                          uint8_t mg, uint16_t newGlobalRank,
                                          bool useMirror) {
        uint64_t res = 0;
        for (uint8_t idx = 0; idx < layout.activeCount; ++idx) {
            const uint8_t g = layout.activeGroups[idx];
            uint16_t rk;
            if (g == mg) rk = newGlobalRank;
            else rk = useMirror ? layout.group[g].rows[ranks[g]].mirror : ranks[g];
            uint64_t lr = rk;
            if (g == 4) lr = part.redLocalOf[rk];
            else if (g == 9) lr = part.blackLocalOf[rk];
            res += lr * destGeom.sliceStride[g];
        }
        return res;
    }

    // Forward quiet child from `localIdx` (position `p`).
    // Sets `destSliceId` and returns `destLocalIdx` (or UINT64_MAX if invalid).
    inline uint64_t quiet_child_any(const RetroLayout& layout, const PawnPartition& part,
                                    const std::vector<SliceGeom>& allGeoms,
                                    uint64_t localIdx, const RetroLayout::Position& p,
                                    uint32_t move, int& destSliceId) const {
        const int from = move_from(move), to = move_to(move);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const auto& gr = layout.group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* sqs = gr.sqs[r].sq;
        size_t slot = 0;
        while (slot < gr.pieceCount && sqs[slot] != from) ++slot;
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return UINT64_MAX;

        const bool useMirror = (g == layout.pivotGroup && uint16_t(pair) >= layout.pivotCanonical);
        const uint16_t newRank = useMirror ? uint16_t(pair >> 16) : uint16_t(pair);

        int dri = ri, dbi = bi;
        if (g == 4) dri = part.redSliceOf[newRank];
        else if (g == 9) dbi = part.blackSliceOf[newRank];
        destSliceId = part.slice_id(dri, dbi);

        if (destSliceId == id && !useMirror) {
            const uint64_t oldLr = (g == 4) ? part.redLocalOf[r] : (g == 9) ? part.blackLocalOf[r] : r;
            const uint64_t newLr = (g == 4) ? part.redLocalOf[newRank] : (g == 9) ? part.blackLocalOf[newRank] : newRank;
            return localIdx - oldLr * sliceStride[g] + newLr * sliceStride[g];
        }
        return ranks_to_local(layout, part, allGeoms[destSliceId], p.rank, g, newRank, useMirror);
    }

    // Intra-slice predecessors ONLY (skips pawn backward moves that come from a lower-progress slice!).
    template<class Index, class Emit>
    inline void intra_predecessors(const RetroLayout& layout, const PawnPartition& part,
                                   Index localIdx, int side, Emit&& emit) const {
        RetroLayout::Position p;
        decode<false>(layout, (uint64_t)localIdx, p);
        const auto& geo = retro_geo();
        const uint8_t piv = layout.pivotGroup;
        const uint16_t pivCanon = layout.pivotCanonical;
        const bool twoBoards = layout.group[piv].rows[p.rank[piv]].mirror != p.rank[piv];

        uint64_t mirrorLocal = 0;
        bool haveMirror = false;

        for (uint8_t idx = 0; idx < layout.activeCount; ++idx) {
            const uint8_t g = layout.activeGroups[idx];
            if (layout.group[g].side != side) continue;
            const auto& gr = layout.group[g];
            const uint16_t curRank = p.rank[g];
            const auto& row = gr.rows[curRank];
            const uint64_t stride = sliceStride[g];
            const uint64_t curLr = (g == 4) ? part.redLocalOf[curRank] : (g == 9) ? part.blackLocalOf[curRank] : curRank;
            const uint64_t base = (uint64_t)localIdx - curLr * stride;
            // For g == piv, row.mirror may be >= canonicalCount (non-canonical), and
            // its contribution cancels out with `mirrorLocal` below anyway (since
            // `mirrorLocal` omits `og == piv`).
            const uint64_t mirCurLr = (g == piv) ? 0ull
                                    : (g == 4)   ? (uint64_t)part.redLocalOf[row.mirror]
                                    : (g == 9)   ? (uint64_t)part.blackLocalOf[row.mirror]
                                                 : (uint64_t)row.mirror;

            for (uint32_t j = row.begin; j < row.end; ++j) {
                const auto& st = gr.reverse[j];
                // Skip cross-slice pawn pushes (from and to have different board ranks!).
                if ((g == 4 || g == 9) && rank_of(st.from) != rank_of(st.to)) continue;
                if (p.board.sq[st.from]) continue;
                if (st.blocker >= 0 && p.board.sq[st.blocker]) continue;
                if (st.blocker == -2 && p.occupied.intersects(geo.routes[st.from][st.to].between)) continue;

                const uint16_t normal = uint16_t(st.pair);
                const uint16_t reflected = uint16_t(st.pair >> 16);
                if (g != piv || normal < pivCanon) {
                    const uint64_t lr = (g == 4) ? part.redLocalOf[normal]
                                      : (g == 9) ? part.blackLocalOf[normal]
                                                 : normal;
                    emit((Index)(base + lr * stride));
                }
                const bool mirrorPivotCanon = (g == piv)
                    ? (reflected < pivCanon)
                    : (layout.group[piv].rows[p.rank[piv]].mirror < pivCanon);
                if (twoBoards && mirrorPivotCanon) {
                    if (!haveMirror) {
                        for (uint8_t gi = 0; gi < layout.activeCount; ++gi) {
                            const uint8_t og = layout.activeGroups[gi];
                            if (og == piv) continue; // added/replaced explicitly below
                            const uint16_t mr = layout.group[og].rows[p.rank[og]].mirror;
                            const uint64_t mlr = (og == 4) ? part.redLocalOf[mr]
                                               : (og == 9) ? part.blackLocalOf[mr]
                                                           : mr;
                            mirrorLocal += mlr * sliceStride[og];
                        }
                        haveMirror = true;
                    }
                    const uint64_t rlr = (g == 4) ? part.redLocalOf[reflected]
                                       : (g == 9) ? part.blackLocalOf[reflected]
                                                  : reflected;
                    if (g == piv) {
                        emit((Index)(mirrorLocal + rlr * stride));
                    } else {
                        const uint16_t pivMr = layout.group[piv].rows[p.rank[piv]].mirror;
                        const uint64_t pivMlr = (piv == 4) ? part.redLocalOf[pivMr]
                                              : (piv == 9) ? part.blackLocalOf[pivMr]
                                                           : pivMr;
                        emit((Index)(mirrorLocal + pivMlr * sliceStride[piv] - mirCurLr * stride + rlr * stride));
                    }
                }
            }
        }
    }
};

// In-RAM cache of finished child slices at progress == P + 1.
struct SolvedSliceRam {
    LargeBuf<uint16_t> dtc[2];
    LargeBuf<uint16_t> dtm[2]; // non-rep tables only (rep-rule tables only need dtc during slicing)
    uint8_t dtcLoop = 0;
    bool dtcExpand127 = false;
};

// Unified store for progress == P + 1 child slices:
// - RAM mode (ram-evict): holds ONLY the current P+1 layer in RAM (nextChildRam
//   is NEVER kept in RAM during layer P, cutting multi-slice layer peaks by ~50%).
// - Disk-LRU mode (disk-lru): automatically enabled per layer when P+1 child RAM
//   plus active slice RAM would exceed the solve budget; serves P+1 slices from
//   32 KiB LZ4 SliceTempFiles through a 64-shard LRU cache.
class SliceChildStore {
    struct DiskPlane {
        const SliceTempFile* tf = nullptr;
        FILE* f = nullptr;
        std::mutex mtx;
        void open(const SliceTempFile* t) {
            close();
            tf = t;
            if (tf && tf->created && !tf->path.empty())
                f = std::fopen(tf->path.c_str(), "rb");
        }
        void close() {
            if (f) { std::fclose(f); f = nullptr; }
            tf = nullptr;
        }
        ~DiskPlane() { close(); }
    };
    struct ChildEntry {
        std::shared_ptr<SolvedSliceRam> ram;
        std::unique_ptr<DiskPlane> disk[2]; // 0=dtc, 1=dtm
        bool expand127 = false;
        bool onDisk = false;
    };

    struct CacheKey {
        uint64_t tag; // ((uint64_t)sid << 40) | ((uint64_t)kind << 37) | ((uint64_t)stream << 36) | blockIdx
        bool operator==(const CacheKey& o) const { return tag == o.tag; }
    };
    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const noexcept {
            uint64_t x = k.tag;
            x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
            x ^= x >> 33;
            return (size_t)x;
        }
    };
    struct LruNode {
        CacheKey key;
        std::vector<uint16_t> data;
    };
    static constexpr size_t kShards = 64;
    struct LruShard {
        std::mutex mtx;
        size_t maxBlocks = 32;
        std::list<LruNode> lru;
        std::unordered_map<CacheKey, std::list<LruNode>::iterator, CacheKeyHash> map;
    };

    std::map<int, ChildEntry> entries_;
    mutable LruShard shards_[kShards];

    uint16_t read_disk(const ChildEntry& e, int sid, int kind, int s, uint64_t idx) const {
        const auto& dp = e.disk[kind];
        if (!dp || !dp->tf) return 0;
        const SliceTempFile& tf = *dp->tf;
        const uint64_t blk = idx / kSliceBlockEnt;
        const size_t off = (size_t)(idx % kSliceBlockEnt);
        if (blk >= tf.blockLen[s].size()) return 0;
        const uint32_t clen = tf.blockLen[s][(size_t)blk];
        if (clen == 0) return 0; // fast path: all-zero block!

        const CacheKey ck{ (uint64_t(uint32_t(sid)) << 40) | (uint64_t(kind) << 37) |
                           (uint64_t(s & 1) << 36) | blk };
        const size_t shIdx = CacheKeyHash{}(ck) & (kShards - 1);
        LruShard& sh = shards_[shIdx];
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            auto it = sh.map.find(ck);
            if (it != sh.map.end()) {
                sh.lru.splice(sh.lru.begin(), sh.lru, it->second);
                return it->second->data[off];
            }
        }

        // Cache miss: read compressed bytes under per-file lock, decompress lock-free.
        const size_t ent = (size_t)std::min<uint64_t>(kSliceBlockEnt, tf.count - blk * kSliceBlockEnt);
        const size_t rawBytes = ent * sizeof(uint16_t);
        std::vector<uint8_t> compBuf(clen);
        {
            std::lock_guard<std::mutex> flk(dp->mtx);
            if (!dp->f ||
                xq_fseek64(dp->f, (int64_t)tf.blockOff[s][(size_t)blk], SEEK_SET) != 0 ||
                std::fread(compBuf.data(), 1, clen, dp->f) != clen)
                return 0;
        }
        std::vector<uint16_t> decoded(ent);
        if (clen == rawBytes) {
            std::memcpy(decoded.data(), compBuf.data(), rawBytes);
        } else if (!lz4_fast_decompress(compBuf.data(), clen,
                                        reinterpret_cast<uint8_t*>(decoded.data()), rawBytes)) {
            return 0;
        }
        const uint16_t val = decoded[off];
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            auto it = sh.map.find(ck);
            if (it == sh.map.end()) {
                if (sh.lru.size() >= sh.maxBlocks) {
                    sh.map.erase(sh.lru.back().key);
                    sh.lru.pop_back();
                }
                sh.lru.push_front(LruNode{ck, std::move(decoded)});
                sh.map[ck] = sh.lru.begin();
            }
        }
        return val;
    }

public:
    void set_lru_budget(size_t bytes) {
        const size_t blkBytes = kSliceBlockEnt * sizeof(uint16_t);
        const size_t total = std::max<size_t>(kShards * 4, bytes / blkBytes);
        const size_t per = std::max<size_t>(4, total / kShards);
        for (auto& sh : shards_) {
            std::lock_guard<std::mutex> lk(sh.mtx);
            sh.maxBlocks = per;
            while (sh.lru.size() > sh.maxBlocks) {
                sh.map.erase(sh.lru.back().key);
                sh.lru.pop_back();
            }
        }
    }

    void clear() {
        entries_.clear();
        for (auto& sh : shards_) {
            std::lock_guard<std::mutex> lk(sh.mtx);
            sh.map.clear();
            sh.lru.clear();
        }
    }

    void add_ram(int sid, std::shared_ptr<SolvedSliceRam> r) {
        ChildEntry e;
        e.expand127 = r->dtcExpand127;
        e.ram = std::move(r);
        e.onDisk = false;
        entries_[sid] = std::move(e);
    }

    void add_disk(int sid, const SliceTempFile* dtcF, const SliceTempFile* dtmF, bool expand127) {
        ChildEntry e;
        e.expand127 = expand127;
        e.onDisk = true;
        if (dtcF && dtcF->created) { e.disk[0].reset(new DiskPlane()); e.disk[0]->open(dtcF); }
        if (dtmF && dtmF->created) { e.disk[1].reset(new DiskPlane()); e.disk[1]->open(dtmF); }
        entries_[sid] = std::move(e);
    }

    bool has(int sid) const { return entries_.find(sid) != entries_.end(); }

    bool expand127(int sid) const {
        auto it = entries_.find(sid);
        return it != entries_.end() && it->second.expand127;
    }

    uint16_t read_dtc(int sid, int s, uint64_t idx) const {
        auto it = entries_.find(sid);
        if (it == entries_.end()) return 0;
        if (!it->second.onDisk) return it->second.ram->dtc[s][idx];
        return read_disk(it->second, sid, 0, s, idx);
    }

    uint16_t read_dtm(int sid, int s, uint64_t idx) const {
        auto it = entries_.find(sid);
        if (it == entries_.end()) return 0;
        if (!it->second.onDisk) return it->second.ram->dtm[s][idx];
        return read_disk(it->second, sid, 1, s, idx);
    }
};

struct SliceSeed {
    uint16_t quiet = 0, shortest = 0, longest = 0;
    bool blocked = false;
    inline uint16_t code() const {
        if (shortest) return (uint16_t)(kWin | shortest);
        if (blocked) return (uint16_t)kBlocked;
        if (!quiet) return (uint16_t)(longest + 1);
        return (uint16_t)(kPending | longest);
    }
    inline uint8_t deg() const {
        if (shortest || blocked || !quiet) return 0xFFu;
        return (uint8_t)quiet;
    }
};

// Compact in-slice solver (reuses exact same u16 + u8 + dense-layer algorithm as Backend A).
template<class Index>
class SliceBuckets {
    struct Work {
        std::vector<std::vector<Index>> bucket[2];
        Work() { bucket[0].resize(kDistance + 1); bucket[1].resize(kDistance + 1); }
    };
    uint64_t count_;
    int threads_;
    size_t denseThresh_;
    std::vector<Work> work_;
    std::atomic<bool> dense_[2][kDistance + 1];
    LargeBuf<std::atomic<uint16_t>> code_[2];
    LargeBuf<std::atomic<uint8_t>> deg_[2];
    std::atomic<bool> overflow_{false};

public:
    SliceBuckets(uint64_t n, int t)
        : count_(n), threads_(std::max(1, t)),
          denseThresh_(std::max<size_t>(4096, (size_t)(n / (uint64_t(std::max(1, t)) * 16)))),
          work_(std::max(1, t)) {
        for (int s = 0; s < 2; ++s) {
            code_[s].allocate((size_t)n, false);
            deg_[s].allocate((size_t)n, false);
            for (uint32_t d = 0; d <= kDistance; ++d)
                dense_[s][d].store(false, std::memory_order_relaxed);
        }
    }

    inline void seed(int tid, int side, Index i, uint16_t c, uint8_t dg) {
        code_[side][i].store(c, std::memory_order_relaxed);
        deg_[side][i].store(dg, std::memory_order_relaxed);
        if (c < kPending) {
            const uint32_t d = c & kDistance;
            if (!dense_[side][d].load(std::memory_order_relaxed)) {
                auto& b = work_[tid].bucket[side][d];
                b.push_back(i);
                if (b.size() >= denseThresh_) {
                    dense_[side][d].store(true, std::memory_order_relaxed);
                    std::vector<Index>().swap(b);
                }
            }
        }
    }

    bool solve(const RetroLayout& layout, const PawnPartition& part, const SliceGeom& geom,
               LargeBuf<uint16_t> (&outPlanes)[2], bool dtm,
               LargeBuf<uint8_t> (*unresolvedOut)[2] = nullptr,
               uint32_t* maxDirectOut = nullptr) {
        struct Task { const Index* data; size_t size; int side; };
        std::vector<Task> tasks;
        constexpr size_t batch = 512;

        auto process_node = [&](int tid, int s, Index i, uint32_t d) {
            const uint16_t c = code_[s][i].load(std::memory_order_relaxed);
            if (c >= kPending || (c & kDistance) != d) return;
            const bool win = (c & kWin) != 0;
            const uint16_t newWin = (uint16_t)(kWin | (d + 1));
            const int pred = s ^ 1;

            Index preds[256];
            int np = 0;
            geom.intra_predecessors(layout, part, i, pred, [&](Index pi) {
                if (np < 256) {
                    preds[np++] = pi;
                    prefetch_w(&code_[pred][pi]);
                    if (win) prefetch_w(&deg_[pred][pi]);
                }
            });

            auto push_dest = [&](uint32_t nd, Index pi) {
                if (dense_[pred][nd].load(std::memory_order_relaxed)) return;
                auto& b = work_[tid].bucket[pred][nd];
                b.push_back(pi);
                if (b.size() >= denseThresh_) {
                    dense_[pred][nd].store(true, std::memory_order_relaxed);
                    std::vector<Index>().swap(b);
                }
            };

            auto* pCode = code_[pred].data();
            auto* pDeg = deg_[pred].data();
            for (int k = 0; k < np; ++k) {
                const Index pi = preds[k];
                if (!win) {
                    uint16_t state = pCode[pi].load(std::memory_order_relaxed);
                    for (;;) {
                        if (state == kInvalid) break;
                        if (state < kPending && (!(state & kWin) || (state & kDistance) <= d + 1)) break;
                        if (d == kDistance) { overflow_.store(true, std::memory_order_relaxed); break; }
                        if (pCode[pi].compare_exchange_weak(state, newWin, std::memory_order_relaxed)) {
                            push_dest(d + 1, pi);
                            break;
                        }
                    }
                } else {
                    uint16_t state = pCode[pi].load(std::memory_order_relaxed);
                    if (state < kPending || state >= kInvalid) continue;
                    const uint8_t curDeg = pDeg[pi].load(std::memory_order_relaxed);
                    if (curDeg == 0 || curDeg == 0xFFu) continue;
                    const uint8_t prev = pDeg[pi].fetch_sub(1, std::memory_order_acq_rel);
                    if (prev != 1) continue;
                    state = pCode[pi].load(std::memory_order_acquire);
                    for (;;) {
                        if (state < kPending || state >= kInvalid) break;
                        const uint32_t newLoss = std::max(d, uint32_t(state & kDistance)) + 1;
                        if (newLoss > kDistance) { overflow_.store(true, std::memory_order_relaxed); break; }
                        if (pCode[pi].compare_exchange_weak(state, (uint16_t)newLoss, std::memory_order_relaxed)) {
                            push_dest(newLoss, pi);
                            break;
                        }
                    }
                }
            }
        };

        for (uint32_t d = 1; d <= kDistance; ++d) {
            for (int s = 0; s < 2; ++s) {
                if (!dense_[s][d].load(std::memory_order_relaxed)) continue;
                for (auto& w : work_) std::vector<Index>().swap(w.bucket[s][d]);
                std::atomic<uint64_t> next{0};
                parallel_workers(threads_, [&](int tid) {
                    constexpr uint64_t chunk = 4096;
                    const auto* cArr = code_[s].data();
                    for (uint64_t start; (start = next.fetch_add(chunk, std::memory_order_relaxed)) < count_;) {
                        const uint64_t stop = std::min(count_, start + chunk);
                        for (uint64_t i = start; i < stop; ++i) {
                            const uint16_t c = cArr[i].load(std::memory_order_relaxed);
                            if (c < kPending && (c & kDistance) == d) process_node(tid, s, (Index)i, d);
                        }
                    }
                });
            }
            tasks.clear();
            for (int s = 0; s < 2; ++s) {
                if (dense_[s][d].load(std::memory_order_relaxed)) continue;
                for (auto& w : work_) {
                    const auto& items = w.bucket[s][d];
                    for (size_t i = 0; i < items.size(); i += batch)
                        tasks.push_back({items.data() + i, std::min(batch, items.size() - i), s});
                }
            }
            if (!tasks.empty()) {
                std::atomic<size_t> next{0};
                const int w = (int)std::min<size_t>((size_t)threads_, tasks.size());
                parallel_workers(w, [&](int tid) {
                    for (size_t t; (t = next.fetch_add(1, std::memory_order_relaxed)) < tasks.size();) {
                        const auto& tk = tasks[t];
                        for (size_t k = 0; k < tk.size; ++k) process_node(tid, tk.side, tk.data[k], d);
                    }
                });
                for (auto& wk : work_)
                    for (int s = 0; s < 2; ++s)
                        std::vector<Index>().swap(wk.bucket[s][d]);
            }
        }
        work_.clear();
        deg_[0].reset(); deg_[1].reset();

        if (unresolvedOut) {
            const size_t bmBytes = (size_t)((count_ + 7) / 8);
            (*unresolvedOut)[0].allocate(bmBytes, true);
            (*unresolvedOut)[1].allocate(bmBytes, true);
            std::atomic<uint32_t> maxD{0};
            for (int s = 0; s < 2; ++s) {
                if (!outPlanes[s].allocate((size_t)count_, false)) return false;
                auto* dst = outPlanes[s].data();
                const auto* src = code_[s].data();
                auto* unres = (*unresolvedOut)[s].data();
                fast_parallel_for(0, count_, 4096, threads_, [&](uint64_t lo, uint64_t hi) {
                    uint32_t localMax = 0;
                    for (uint64_t i = lo; i < hi; ++i) {
                        const uint16_t c = src[i].load(std::memory_order_relaxed);
                        if (c == kInvalid) dst[i] = 0xFFFFu;
                        else if (c < kPending) {
                            const uint32_t d = std::min<uint32_t>(c & kDistance, 0x3FCu);
                            dst[i] = (uint16_t)d;
                            if (d > localMax) localMax = d;
                        } else {
                            dst[i] = (c == kBlocked) ? 0x4000u : 0u;
                            bm_set(unres, i);
                        }
                    }
                    uint32_t prev = maxD.load(std::memory_order_relaxed);
                    while (localMax > prev &&
                           !maxD.compare_exchange_weak(prev, localMax, std::memory_order_relaxed)) {}
                });
                code_[s].reset();
            }
            if (maxDirectOut) *maxDirectOut = maxD.load(std::memory_order_relaxed);
        } else {
            for (int s = 0; s < 2; ++s) {
                if (!outPlanes[s].allocate((size_t)count_, false)) return false;
                auto* dst = outPlanes[s].data();
                const auto* src = code_[s].data();
                fast_parallel_for(0, count_, 4096, threads_, [&](uint64_t lo, uint64_t hi) {
                    for (uint64_t i = lo; i < hi; ++i) {
                        const uint16_t c = src[i].load(std::memory_order_relaxed);
                        dst[i] = (c < kPending) ? (uint16_t)(dtm ? c : (c & kDistance)) : 0u;
                    }
                });
                code_[s].reset();
            }
        }
        return !overflow_.load(std::memory_order_relaxed);
    }
};

// Solve one non-repetition slice (exact DTC and DTM).
template<class Index>
bool solve_slice_nonrep(const RetroLayout& layout, const PawnPartition& part,
                        const std::vector<SliceGeom>& allGeoms, int sid,
                        const SliceChildStore& childStore,
                        const CaptureTarget capTargets[16], DepStore& deps,
                        int threads,
                        LargeBuf<uint8_t> (&valid)[2],
                        LargeBuf<uint16_t> (&dtcOut)[2],
                        LargeBuf<uint16_t> (&dtmOut)[2]) {
    const SliceGeom& geom = allGeoms[sid];
    const uint64_t n = geom.count;
    const size_t bmBytes = (size_t)((n + 7) / 8);
    for (int s = 0; s < 2; ++s) valid[s].allocate(bmBytes, true);

    auto run_metric = [&](bool forDtm, LargeBuf<uint16_t> (&out)[2], bool buildValid) -> bool {
        SliceBuckets<Index> buckets(n, threads);
        const auto& g = retro_geo();
        std::atomic<uint64_t> next{0};
        std::atomic<bool> overflow{false};
        parallel_workers(threads, [&](int tid) {
            constexpr uint64_t batch = 1024;
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                const uint64_t stop = std::min(n, start + batch);
                for (uint64_t i = start; i < stop; ++i) {
                    RetroLayout::Position p;
                    const bool okBoard = geom.decode<true>(layout, i, p);
                    const auto& b = p.board;
                    const bool face = okBoard &&
                        (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                        !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                    for (int s = 0; s < 2; ++s) {
                        if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                            buckets.seed(tid, s, (Index)i, (uint16_t)kInvalid, 0xFFu);
                            continue;
                        }
                        if (buildValid) bm_set(valid[s].data(), i);
                        SliceSeed seed;
                        uint32_t moves[256];
                        const int nm = layout.gen_pseudo_pos(p, s, moves, 256);
                        for (int k = 0; k < nm; ++k) {
                            const uint32_t m = moves[k];
                            const int from = move_from(m), to = move_to(m);
                            const uint8_t cap = b.sq[to];
                            Squares after = p.occupied;
                            after.toggle(from);
                            if (!cap) after.toggle(to);
                            const uint8_t piece = b.sq[from], type = piece_type(piece);
                            const int king = (type == QK) ? to : b.kingPos[s];
                            if (layout.in_check(p, after, s, king, cap ? to : -1)) continue;
                            if (cap) {
                                const auto& ct = capTargets[cap];
                                uint16_t code = 0xFFFFu;
                                if (ct.isKing) code = 1;
                                else if (ct.dep) code = deps.probe_capture(*ct.dep, s ^ 1, ct.flipped, layout, p, from, to);
                                if (code == 0 || code == kBlocked) seed.blocked = true;
                                else if (code & kWin) {
                                    if (forDtm) seed.longest = std::max(seed.longest, uint16_t(code & kDistance));
                                } else {
                                    const uint16_t d = forDtm ? (uint16_t)((code & kDistance) + 1) : 2u;
                                    if (!seed.shortest || d < seed.shortest) seed.shortest = d;
                                }
                            } else if (type == QP && rank_of(from) != rank_of(to)) {
                                // Cross-slice pawn push -> look up already-solved child slice!
                                int destSid = -1;
                                const uint64_t dIdx = geom.quiet_child_any(layout, part, allGeoms, i, p, m, destSid);
                                if (dIdx == UINT64_MAX || !childStore.has(destSid)) { seed.blocked = true; continue; }
                                const uint16_t code = forDtm ? childStore.read_dtm(destSid, s ^ 1, dIdx)
                                                             : childStore.read_dtc(destSid, s ^ 1, dIdx);
                                if (code == 0) {
                                    seed.blocked = true;
                                } else if (forDtm) {
                                    if (code & kWin) seed.longest = std::max(seed.longest, uint16_t(code & kDistance));
                                    else {
                                        const uint16_t d = (uint16_t)((code & kDistance) + 1);
                                        if (!seed.shortest || d < seed.shortest) seed.shortest = d;
                                    }
                                } else {
                                    // DTC: even = opponent win, odd = opponent loss!
                                    const uint16_t d = (uint16_t)(code & kDistance);
                                    if ((d & 1u) == 0) {
                                        seed.longest = std::max(seed.longest, d);
                                    } else {
                                        const uint16_t wd = (uint16_t)(d + 1);
                                        if (!seed.shortest || wd < seed.shortest) seed.shortest = wd;
                                    }
                                }
                            } else {
                                // Intra-slice quiet move
                                const uint8_t grp = (uint8_t)(s * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
                                const uint16_t r = p.rank[grp];
                                const auto& gr = layout.group[grp];
                                const uint8_t* sqs = gr.sqs[r].sq;
                                size_t slot = 0;
                                while (slot < gr.pieceCount && sqs[slot] != from) ++slot;
                                if (gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                    seed.blocked = true;
                                else ++seed.quiet;
                            }
                        }
                        if (seed.shortest > kDistance || (!seed.quiet && seed.longest == kDistance)) {
                            overflow.store(true, std::memory_order_relaxed);
                            seed.blocked = true;
                            seed.shortest = 0;
                        }
                        buckets.seed(tid, s, (Index)i, seed.code(), seed.deg());
                    }
                }
            }
        });
        if (overflow.load(std::memory_order_relaxed)) return false;
        return buckets.solve(layout, part, geom, out, forDtm);
    };

    if (!run_metric(false, dtcOut, true)) return false;
    if (!run_metric(true, dtmOut, false)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Optional in-slice Wu-Beal 4-bit Bitmap Solver (`--slice-bitmap` / `SliceBitmap=1`)
// Replaces SliceBuckets's u16+u8 (6+ B/entry) with 5 bitmaps/stream (1.25 B/entry).
// Supports non-rep DTC, non-rep DTM, and repetition-rule direct DTC (loop == 0).
// ---------------------------------------------------------------------------
bool slice_wu_beal_solve(const RetroLayout& layout, const PawnPartition& part,
                         const std::vector<SliceGeom>& allGeoms, int sid,
                         const SliceChildStore& childStore,
                         const CaptureTarget capTargets[16], DepStore& deps,
                         const std::string& tmpPrefix,
                         bool forDtm, bool isRepDtc, int threads,
                         LargeBuf<uint8_t> (&valid)[2], bool buildValid,
                         LargeBuf<uint8_t> (*blockedOut)[2],
                         LargeBuf<std::atomic<uint8_t>> (&win)[2],
                         LargeBuf<std::atomic<uint8_t>> (&loss)[2],
                         std::vector<std::unique_ptr<SliceDeltaLayer>> (&deltasOut)[2],
                         uint32_t* maxDirectOut,
                         int* maxChildLoopOut,
                         std::string& errOut) {
    const SliceGeom& geom = allGeoms[sid];
    const uint64_t n = geom.count;
    const size_t bmBytes = (size_t)((n + 7) / 8);

    LargeBuf<std::atomic<uint8_t>> curF[2], nextF[2];
    for (int s = 0; s < 2; ++s) {
        if (buildValid && !valid[s].allocate(bmBytes, true)) { errOut = "OOM slice valid bm"; return false; }
        if (blockedOut && !(*blockedOut)[s].allocate(bmBytes, true)) { errOut = "OOM slice blocked bm"; return false; }
        if (!win[s].allocate(bmBytes, true) || !loss[s].allocate(bmBytes, true) ||
            !curF[s].allocate(bmBytes, true) || !nextF[s].allocate(bmBytes, true)) {
            errOut = "OOM slice wu-beal bitmaps";
            return false;
        }
        deltasOut[s].clear();
    }

    auto fast_capture = [&](uint8_t piece, int childStream,
                            const RetroLayout::Position& pos, int from, int to) -> uint16_t {
        const auto& ct = capTargets[piece];
        if (ct.isKing) return 1;
        if (!ct.dep) return 0xFFFFu;
        return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
    };

    auto decode_child_dtc = [&](int destSid, int opp, uint64_t dIdx, int& outLoop, uint16_t& outStep) {
        if (!childStore.has(destSid)) { outLoop = 0; outStep = 0; return; }
        const uint16_t w = childStore.read_dtc(destSid, opp, dIdx);
        if (!w || w == 0xFFFFu) { outLoop = 0; outStep = 0; return; }
        if (!childStore.expand127(destSid)) {
            outLoop = (int)(w >> 10);
            outStep = (uint16_t)(w & 0x3FFu);
        } else {
            outStep = (uint16_t)(w & 0x1FFu);
            const int hi = (int)(w >> 10);
            outLoop = (w & 0x200u) ? (hi | 0x40) : hi;
        }
    };

    std::vector<SliceDiskIndexBucket> seedWin[2], seedLoss[2];
    std::mutex bucketMtx[2];
    for (int s = 0; s < 2; ++s) {
        seedWin[s].resize(kDistance + 1);
        seedLoss[s].resize(kDistance + 1);
        for (uint32_t d = 1; d <= kDistance; ++d) {
            seedWin[s][d].set_path(tmpPrefix + "_sw" + char('0' + s) + "_" + std::to_string(d) + ".tmp");
            seedLoss[s][d].set_path(tmpPrefix + "_sl" + char('0' + s) + "_" + std::to_string(d) + ".tmp");
        }
    }

    // ---- Step 1: Parallel seed pass ----
    {
        const auto& g = retro_geo();
        std::atomic<uint64_t> next{0};
        std::atomic<bool> overflow{false};
        std::atomic<int> atomMaxChildLoop{0};

        parallel_workers(threads, [&](int) {
            std::vector<std::vector<uint64_t>> locW[2], locL[2];
            for (int s = 0; s < 2; ++s) {
                locW[s].resize(kDistance + 1);
                locL[s].resize(kDistance + 1);
            }
            auto flush_local = [&](int s, uint32_t d, bool isW) {
                auto& vec = isW ? locW[s][d] : locL[s][d];
                if (vec.empty()) return;
                std::lock_guard<std::mutex> lk(bucketMtx[s]);
                if (isW) seedWin[s][d].push_batch(vec.data(), vec.size());
                else seedLoss[s][d].push_batch(vec.data(), vec.size());
                vec.clear();
            };

            int localMaxLoop = 0;
            constexpr uint64_t batch = 1024; // multiple of 8 -> disjoint valid/blocked byte ownership!
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                const uint64_t stop = std::min(n, start + batch);
                for (uint64_t i = start; i < stop; ++i) {
                    RetroLayout::Position p;
                    const bool okBoard = geom.decode<true>(layout, i, p);
                    const auto& b = p.board;
                    const bool face = okBoard &&
                        (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                        !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                    for (int s = 0; s < 2; ++s) {
                        if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1]))
                            continue;
                        if (buildValid) bm_set(valid[s].data(), i);
                        uint16_t shortest = 0, longest = 0;
                        bool blocked = false, hasQuiet = false;
                        uint32_t moves[256];
                        const int nm = layout.gen_pseudo_pos(p, s, moves, 256);
                        for (int k = 0; k < nm; ++k) {
                            const uint32_t m = moves[k];
                            const int from = move_from(m), to = move_to(m);
                            const uint8_t cap = b.sq[to];
                            Squares after = p.occupied;
                            after.toggle(from);
                            if (!cap) after.toggle(to);
                            const uint8_t piece = b.sq[from], type = piece_type(piece);
                            const int king = (type == QK) ? to : b.kingPos[s];
                            if (layout.in_check(p, after, s, king, cap ? to : -1)) continue;
                            if (cap) {
                                const uint16_t code = fast_capture(cap, s ^ 1, p, from, to);
                                if (code == 0 || code == kBlocked) blocked = true;
                                else if (code & kWin) {
                                    if (forDtm) longest = std::max(longest, uint16_t(code & kDistance));
                                } else {
                                    const uint16_t d = forDtm ? (uint16_t)((code & kDistance) + 1) : 2u;
                                    if (!shortest || d < shortest) shortest = d;
                                }
                            } else if (type == QP && rank_of(from) != rank_of(to)) {
                                int destSid = -1;
                                const uint64_t dIdx = geom.quiet_child_any(layout, part, allGeoms, i, p, m, destSid);
                                if (isRepDtc) {
                                    if (dIdx == UINT64_MAX) { blocked = true; continue; }
                                    int cLoop = 0; uint16_t cStep = 0;
                                    decode_child_dtc(destSid, s ^ 1, dIdx, cLoop, cStep);
                                    if (cLoop > localMaxLoop) localMaxLoop = cLoop;
                                    if (cStep == 0 || cLoop > 0) {
                                        hasQuiet = true;
                                    } else if ((cStep & 1u) == 0) {
                                        longest = std::max(longest, cStep);
                                    } else {
                                        const uint16_t wd = (uint16_t)(cStep + 1);
                                        if (!shortest || wd < shortest) shortest = wd;
                                    }
                                } else {
                                    if (dIdx == UINT64_MAX || !childStore.has(destSid)) { blocked = true; continue; }
                                    const uint16_t code = forDtm ? childStore.read_dtm(destSid, s ^ 1, dIdx)
                                                                 : childStore.read_dtc(destSid, s ^ 1, dIdx);
                                    if (code == 0) {
                                        blocked = true;
                                    } else if (forDtm) {
                                        if (code & kWin) longest = std::max(longest, uint16_t(code & kDistance));
                                        else {
                                            const uint16_t d = (uint16_t)((code & kDistance) + 1);
                                            if (!shortest || d < shortest) shortest = d;
                                        }
                                    } else {
                                        const uint16_t d = (uint16_t)(code & kDistance);
                                        if ((d & 1u) == 0) longest = std::max(longest, d);
                                        else {
                                            const uint16_t wd = (uint16_t)(d + 1);
                                            if (!shortest || wd < shortest) shortest = wd;
                                        }
                                    }
                                }
                            } else {
                                const uint8_t grp = (uint8_t)(s * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
                                const uint16_t r = p.rank[grp];
                                const auto& gr = layout.group[grp];
                                const uint8_t* sqs = gr.sqs[r].sq;
                                size_t slot = 0;
                                while (slot < gr.pieceCount && sqs[slot] != from) ++slot;
                                if (gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                    blocked = true;
                                else hasQuiet = true;
                            }
                        }
                        if (isRepDtc && blocked && blockedOut) bm_set((*blockedOut)[s].data(), i);
                        if (!isRepDtc && (shortest > kDistance || (!hasQuiet && !blocked && longest == kDistance))) {
                            overflow.store(true, std::memory_order_relaxed);
                            continue;
                        }
                        if (shortest && shortest <= kDistance) {
                            locW[s][shortest].push_back(i);
                            if (locW[s][shortest].size() >= 2048) flush_local(s, shortest, true);
                        } else if (!blocked && !hasQuiet) {
                            const uint32_t ld = uint32_t(longest) + 1u;
                            if (ld <= kDistance) {
                                locL[s][ld].push_back(i);
                                if (locL[s][ld].size() >= 2048) flush_local(s, ld, false);
                            }
                        }
                    }
                }
            }
            for (int s = 0; s < 2; ++s) {
                for (uint32_t d = 1; d <= kDistance; ++d) {
                    flush_local(s, d, true);
                    flush_local(s, d, false);
                }
            }
            if (isRepDtc) {
                int prev = atomMaxChildLoop.load(std::memory_order_relaxed);
                while (localMaxLoop > prev && !atomMaxChildLoop.compare_exchange_weak(prev, localMaxLoop, std::memory_order_relaxed)) {}
            }
        });
        if (maxChildLoopOut) *maxChildLoopOut = atomMaxChildLoop.load();
        if (overflow.load(std::memory_order_relaxed)) {
            errOut = "slice wu-beal distance overflow (seed)";
            return false;
        }
    }

    // ---- Step 2: Distance-ordered Wu-Beal bitmap propagation inside slice ----
    uint32_t maxDirect = 0;
    const uint64_t nWords = (n + 63) / 64;
    std::atomic<bool> overflow{false};

    for (uint32_t d = 1; d <= kDistance; ++d) {
        for (int s = 0; s < 2; ++s) {
            seedWin[s][d].consume([&](uint64_t idx) {
                if (!bm_atomic_get(win[s].data(), idx) && !bm_atomic_get(loss[s].data(), idx)) {
                    bm_atomic_set(win[s].data(), idx);
                    bm_atomic_set(curF[s].data(), idx);
                }
            });
            seedLoss[s][d].consume([&](uint64_t idx) {
                if (!bm_atomic_get(win[s].data(), idx) && !bm_atomic_get(loss[s].data(), idx)) {
                    bm_atomic_set(loss[s].data(), idx);
                    bm_atomic_set(curF[s].data(), idx);
                }
            });
        }

        bool anyCur = false;
        for (int s = 0; s < 2; ++s) {
            const uint8_t* fb = reinterpret_cast<const uint8_t*>(curF[s].data());
            bool hasBit = false;
            for (size_t i = 0; i < bmBytes; ++i) if (fb[i]) { hasBit = true; break; }
            if (!hasBit) continue;
            anyCur = true;

            const uint16_t winCode = isRepDtc
                ? (uint16_t)std::min<uint32_t>(d, 0x3FCu)
                : (uint16_t)(forDtm ? (kWin | d) : d);
            const uint16_t lossCode = isRepDtc
                ? (uint16_t)std::min<uint32_t>(d, 0x3FCu)
                : (uint16_t)d;

            auto lw = std::make_unique<SliceDeltaLayer>();
            if (!lw->write_from_frontier(tmpPrefix + "_dw" + char('0' + s) + "_" + std::to_string(d) + ".dlt",
                                         winCode, curF[s].data(), win[s].data(), true, n)) {
                errOut = "slice wu-beal write delta win failed"; return false;
            }
            if (lw->count > 0) {
                if (isRepDtc && std::min<uint32_t>(d, 0x3FCu) > maxDirect) maxDirect = std::min<uint32_t>(d, 0x3FCu);
                deltasOut[s].push_back(std::move(lw));
            }
            auto ll = std::make_unique<SliceDeltaLayer>();
            if (!ll->write_from_frontier(tmpPrefix + "_dl" + char('0' + s) + "_" + std::to_string(d) + ".dlt",
                                         lossCode, curF[s].data(), win[s].data(), false, n)) {
                errOut = "slice wu-beal write delta loss failed"; return false;
            }
            if (ll->count > 0) {
                if (isRepDtc && std::min<uint32_t>(d, 0x3FCu) > maxDirect) maxDirect = std::min<uint32_t>(d, 0x3FCu);
                deltasOut[s].push_back(std::move(ll));
            }
        }

        if (!anyCur) {
            bool anyLater = false;
            for (int s = 0; s < 2 && !anyLater; ++s) {
                for (uint32_t dd = d + 1; dd <= kDistance; ++dd) {
                    if (!seedWin[s][dd].empty() || !seedLoss[s][dd].empty()) { anyLater = true; break; }
                }
            }
            if (!anyLater) break;
            continue;
        }

        // Strict two-pass propagation:
        //   pass 0: WIN children -> verify candidate LOSSes against win(<= d)
        //   pass 1: LOSS children -> mark new WINs at d + 1
        for (int pass = 0; pass < 2; ++pass) {
            const bool wantWinChild = (pass == 0);
            for (int s = 0; s < 2; ++s) {
                const int pred = s ^ 1;
                std::atomic<uint64_t> nextWord{0};

                parallel_workers(threads, [&](int) {
                    std::vector<std::pair<uint32_t, uint64_t>> delayed;
                    const uint8_t* fBytes = reinterpret_cast<const uint8_t*>(curF[s].data());
                    const uint8_t* wBytes = reinterpret_cast<const uint8_t*>(win[s].data());
                    const uint8_t* pValid = valid[pred].data();
                    const uint8_t* pBlocked = (isRepDtc && blockedOut) ? (*blockedOut)[pred].data() : nullptr;
                    auto* pWin = win[pred].data();
                    auto* pLoss = loss[pred].data();
                    auto* pNextF = nextF[pred].data();
                    const auto* oppWin = win[s].data();

                    constexpr uint64_t wordBatch = 64;
                    for (uint64_t wStart; (wStart = nextWord.fetch_add(wordBatch, std::memory_order_relaxed)) < nWords;) {
                        const uint64_t wStop = std::min(nWords, wStart + wordBatch);
                        for (uint64_t w = wStart; w < wStop; ++w) {
                            uint64_t fw = 0;
                            const size_t boff = (size_t)(w * 8);
                            const size_t rem = std::min<size_t>(8, bmBytes - boff);
                            std::memcpy(&fw, fBytes + boff, rem);
                            if (!fw) continue;
                            uint64_t ww = 0;
                            std::memcpy(&ww, wBytes + boff, rem);
                            uint64_t mask = wantWinChild ? (fw & ww) : (fw & ~ww);
                            if (!mask) continue;
                            const uint64_t base = w * 64;
                            while (mask) {
                                const unsigned bit = ctz64(mask);
                                mask &= mask - 1;
                                const uint64_t idx = base + bit;
                                if (idx >= n) break;

                                uint64_t preds[256];
                                int np = 0;
                                geom.intra_predecessors(layout, part, idx, pred, [&](uint64_t pi) {
                                    if (np < 256) {
                                        preds[np++] = pi;
                                        prefetch_r(&pValid[pi >> 3]);
                                        prefetch_w(&pWin[pi >> 3]);
                                        prefetch_w(&pLoss[pi >> 3]);
                                    }
                                });

                                if (!wantWinChild) {
                                    for (int k = 0; k < np; ++k) {
                                        const uint64_t pi = preds[k];
                                        if (!bm_get(pValid, pi) ||
                                            bm_atomic_get(pWin, pi) ||
                                            bm_atomic_get(pLoss, pi)) continue;
                                        if (d == kDistance) { overflow.store(true, std::memory_order_relaxed); continue; }
                                        if (bm_atomic_set(pWin, pi)) {
                                            bm_atomic_set(pNextF, pi);
                                        }
                                    }
                                } else {
                                    for (int k = 0; k < np; ++k) {
                                        const uint64_t pi = preds[k];
                                        if (!bm_get(pValid, pi) ||
                                            (pBlocked && bm_get(pBlocked, pi)) ||
                                            bm_atomic_get(pWin, pi) ||
                                            bm_atomic_get(pLoss, pi)) continue;

                                        RetroLayout::Position pp;
                                        geom.decode<true>(layout, pi, pp);
                                        const Board& pb = pp.board;
                                        uint32_t moves[256];
                                        const int nm = layout.gen_pseudo_pos(pp, pred, moves, 256);
                                        bool allWin = true;
                                        uint16_t extLongest = 0;
                                        for (int j = 0; j < nm; ++j) {
                                            const uint32_t m = moves[j];
                                            const int from = move_from(m), to = move_to(m);
                                            const uint8_t cap = pb.sq[to];
                                            Squares after = pp.occupied;
                                            after.toggle(from);
                                            if (!cap) after.toggle(to);
                                            const uint8_t pc = pb.sq[from], tp = piece_type(pc);
                                            const int king = (tp == QK) ? to : pb.kingPos[pred];
                                            if (layout.in_check(pp, after, pred, king, cap ? to : -1)) continue;
                                            if (cap) {
                                                const uint16_t code = fast_capture(cap, s, pp, from, to);
                                                if (code == 0 || code == kBlocked || !(code & kWin)) {
                                                    allWin = false; break;
                                                }
                                                if (forDtm) extLongest = std::max(extLongest, uint16_t(code & kDistance));
                                            } else if (tp == QP && rank_of(from) != rank_of(to)) {
                                                int destSid = -1;
                                                const uint64_t dIdx = geom.quiet_child_any(layout, part, allGeoms, pi, pp, m, destSid);
                                                if (isRepDtc) {
                                                    if (dIdx == UINT64_MAX) { allWin = false; break; }
                                                    int cLoop = 0; uint16_t cStep = 0;
                                                    decode_child_dtc(destSid, s, dIdx, cLoop, cStep);
                                                    if (cStep == 0 || cLoop > 0 || (cStep & 1u) != 0) { allWin = false; break; }
                                                    extLongest = std::max(extLongest, cStep);
                                                } else {
                                                    if (dIdx == UINT64_MAX || !childStore.has(destSid)) { allWin = false; break; }
                                                    const uint16_t code = forDtm ? childStore.read_dtm(destSid, s, dIdx)
                                                                                 : childStore.read_dtc(destSid, s, dIdx);
                                                    if (code == 0) { allWin = false; break; }
                                                    if (forDtm) {
                                                        if (!(code & kWin)) { allWin = false; break; }
                                                        extLongest = std::max(extLongest, uint16_t(code & kDistance));
                                                    } else {
                                                        const uint16_t cd = (uint16_t)(code & kDistance);
                                                        if ((cd & 1u) != 0) { allWin = false; break; }
                                                        extLongest = std::max(extLongest, cd);
                                                    }
                                                }
                                            } else {
                                                int destSid = -1;
                                                const uint64_t ch = geom.quiet_child_any(layout, part, allGeoms, pi, pp, m, destSid);
                                                if (ch >= n || destSid != sid || !bm_atomic_get(oppWin, ch)) {
                                                    allWin = false; break;
                                                }
                                            }
                                        }
                                        if (!allWin) continue;
                                        const uint32_t finalD = std::max<uint32_t>(d, extLongest) + 1u;
                                        if (finalD > kDistance) { overflow.store(true, std::memory_order_relaxed); continue; }
                                        if (finalD == d + 1) {
                                            if (bm_atomic_set(pLoss, pi)) bm_atomic_set(pNextF, pi);
                                        } else {
                                            delayed.push_back({finalD, pi});
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!delayed.empty()) {
                        std::lock_guard<std::mutex> lk(bucketMtx[pred]);
                        for (const auto& pr : delayed) {
                            uint64_t idx = pr.second;
                            seedLoss[pred][pr.first].push_batch(&idx, 1);
                        }
                    }
                });
            }
        }

        for (int s = 0; s < 2; ++s) {
            std::swap(curF[s], nextF[s]);
            std::memset(nextF[s].data(), 0, bmBytes);
        }
    }

    if (maxDirectOut) *maxDirectOut = maxDirect;
    if (overflow.load(std::memory_order_relaxed)) {
        errOut = "slice wu-beal distance overflow (solve)";
        return false;
    }
    return true;
}

// Solve one non-repetition slice using Wu-Beal bitmaps (~1.25 B/entry peak RAM)
// and stream directly to LZ4 SliceTempFiles (zero full-slice u16 buffers allocated!).
bool solve_slice_nonrep_bitmap(const RetroLayout& layout, const PawnPartition& part,
                               const std::vector<SliceGeom>& allGeoms, int sid,
                               const SliceChildStore& childStore,
                               const CaptureTarget capTargets[16], DepStore& deps,
                               const std::string& pfx, int threads,
                               SliceTempFile& dtcFile, SliceTempFile& dtmFile,
                               SliceValidFile& validFile, std::string& errOut) {
    const uint64_t n = allGeoms[sid].count;
    LargeBuf<uint8_t> valid[2];

    // Pass 1: DTC + valid
    {
        LargeBuf<std::atomic<uint8_t>> win[2], loss[2];
        std::vector<std::unique_ptr<SliceDeltaLayer>> dtcDeltas[2];
        if (!slice_wu_beal_solve(layout, part, allGeoms, sid, childStore, capTargets, deps,
                                 pfx + "_bmdtc", false, false, threads,
                                 valid, true, nullptr, win, loss, dtcDeltas, nullptr, nullptr, errOut))
            return false;
        win[0].reset(); win[1].reset();
        loss[0].reset(); loss[1].reset();
        if (!dtcFile.write_from_deltas(pfx + ".dtc", n, dtcDeltas, 2, threads)) {
            errOut = "pawn slice bitmap write .dtc failed"; return false;
        }
        if (!validFile.write(pfx + ".val", n, valid[0].data(), valid[1].data(), threads)) {
            errOut = "pawn slice bitmap write .val failed"; return false;
        }
    }

    // Pass 2: DTM (reuses `valid` bitmap, still ~1.25 B/entry peak!)
    {
        LargeBuf<std::atomic<uint8_t>> win[2], loss[2];
        std::vector<std::unique_ptr<SliceDeltaLayer>> dtmDeltas[2];
        if (!slice_wu_beal_solve(layout, part, allGeoms, sid, childStore, capTargets, deps,
                                 pfx + "_bmdtm", true, false, threads,
                                 valid, false, nullptr, win, loss, dtmDeltas, nullptr, nullptr, errOut))
            return false;
        win[0].reset(); win[1].reset();
        loss[0].reset(); loss[1].reset();
        valid[0].reset(); valid[1].reset();
        if (!dtmFile.write_from_deltas(pfx + ".dtm", n, dtmDeltas, 2, threads)) {
            errOut = "pawn slice bitmap write .dtm failed"; return false;
        }
    }
    return true;
}

// Repetition-rule slice DTC solver: direct DTC + exact in-slice cycle adjudication
// (propagating cross-slice pawn-push loop numbers cleanly across the DAG!).
// Repetition-rule DTM is then solved globally from the exact merged WDL oracle so
// cross-slice check/chase entry paths and layer-synchronized refinement match 18.2 100%.
template<class Index>
bool solve_slice_rep_dtc(const RetroLayout& layout, const PawnPartition& part,
                         const std::vector<SliceGeom>& allGeoms, int sid,
                         const SliceChildStore& childStore,
                         const CaptureTarget capTargets[16], DepStore& deps,
                         bool useBitmap, const std::string& pfx,
                         int threads,
                         LargeBuf<uint8_t> (&valid)[2],
                         LargeBuf<uint16_t> (&dtcOut)[2],
                         uint8_t& maxLoopOut, bool& expand127Out) {
    const SliceGeom& geom = allGeoms[sid];
    const uint64_t n = geom.count;
    const size_t bmBytes = (size_t)((n + 7) / 8);
    if (!useBitmap) {
        for (int s = 0; s < 2; ++s) valid[s].allocate(bmBytes, true);
    }

    // Helper: decode child slice DTC (loop, step) regardless of child's expand127.
    auto decode_child_dtc = [&](int destSid, int opp, uint64_t dIdx, int& outLoop, uint16_t& outStep) {
        if (!childStore.has(destSid)) { outLoop = 0; outStep = 0; return; }
        const uint16_t w = childStore.read_dtc(destSid, opp, dIdx);
        if (!w || w == 0xFFFFu) { outLoop = 0; outStep = 0; return; }
        if (!childStore.expand127(destSid)) {
            outLoop = (int)(w >> 10);
            outStep = (uint16_t)(w & 0x3FFu);
        } else {
            outStep = (uint16_t)(w & 0x1FFu);
            const int hi = (int)(w >> 10);
            outLoop = (w & 0x200u) ? (hi | 0x40) : hi;
        }
    };

    // 1. Direct DTC (loop == 0): only loop==0 resolved pawn-push children are seeded!
    //    Any loop>=1 child is treated as unresolved (still blocks direct loss).
    LargeBuf<uint8_t> unresolved[2];
    uint32_t maxDirectDtc = 0;
    bool hasLaterLoopPush = false;
    int maxChildLoop = 0;
    if (useBitmap) {
        LargeBuf<uint8_t> blockedBm[2];
        LargeBuf<std::atomic<uint8_t>> win[2], loss[2];
        std::vector<std::unique_ptr<SliceDeltaLayer>> dtcDeltas[2];
        std::string bmErr;
        if (!slice_wu_beal_solve(layout, part, allGeoms, sid, childStore, capTargets, deps,
                                 pfx + "_bmrep", false, true, threads,
                                 valid, true, &blockedBm, win, loss, dtcDeltas,
                                 &maxDirectDtc, &maxChildLoop, bmErr))
            return false;
        hasLaterLoopPush = (maxChildLoop > 0);
        for (int s = 0; s < 2; ++s) {
            if (!unresolved[s].allocate(bmBytes, true)) return false;
            const uint8_t* vBytes = valid[s].data();
            const uint8_t* wBytes = reinterpret_cast<const uint8_t*>(win[s].data());
            const uint8_t* lBytes = reinterpret_cast<const uint8_t*>(loss[s].data());
            uint8_t* uBytes = unresolved[s].data();
            fast_parallel_for(0, bmBytes, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                for (uint64_t b = lo; b < hi; ++b)
                    uBytes[b] = (uint8_t)(vBytes[b] & ~(wBytes[b] | lBytes[b]));
            });
            win[s].reset();
            loss[s].reset();
        }
        // Materialize direct DTC plane for in-slice cycle adjudication (~4 B/entry),
        // then free delta layers & blockedBm immediately.
        for (int s = 0; s < 2; ++s) {
            if (!dtcOut[s].allocate((size_t)n, false)) return false;
            SliceDeltaMerger merger(dtcDeltas[s]);
            constexpr size_t kChunk = 65536;
            for (uint64_t base = 0; base < n; base += kChunk) {
                const size_t ent = (size_t)std::min<uint64_t>(kChunk, n - base);
                uint16_t* dst = dtcOut[s].data() + base;
                merger.fill_window(base, dst, ent);
                const uint8_t* vb = valid[s].data();
                const uint8_t* ub = unresolved[s].data();
                const uint8_t* bb = blockedBm[s].data();
                for (size_t k = 0; k < ent; ++k) {
                    const uint64_t i = base + k;
                    if (!bm_get(vb, i)) dst[k] = 0xFFFFu;
                    else if (bm_get(ub, i)) dst[k] = bm_get(bb, i) ? 0x4000u : 0u;
                }
            }
            dtcDeltas[s].clear();
            blockedBm[s].reset();
        }
    } else {
        SliceBuckets<Index> buckets(n, threads);
        const auto& g = retro_geo();
        std::atomic<uint64_t> next{0};
        std::atomic<int> atomMaxChildLoop{0};
        parallel_workers(threads, [&](int tid) {
            constexpr uint64_t batch = 1024;
            int localMaxLoop = 0;
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                const uint64_t stop = std::min(n, start + batch);
                for (uint64_t i = start; i < stop; ++i) {
                    RetroLayout::Position p;
                    const bool okBoard = geom.decode<true>(layout, i, p);
                    const auto& b = p.board;
                    const bool face = okBoard &&
                        (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                        !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                    for (int s = 0; s < 2; ++s) {
                        if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                            buckets.seed(tid, s, (Index)i, (uint16_t)kInvalid, 0xFFu);
                            continue;
                        }
                        bm_set(valid[s].data(), i);
                        SliceSeed seed;
                        uint32_t moves[256];
                        const int nm = b.gen_pseudo(s, moves, 256);
                        for (int k = 0; k < nm; ++k) {
                            const uint32_t m = moves[k];
                            const int from = move_from(m), to = move_to(m);
                            const uint8_t cap = b.sq[to];
                            Squares after = p.occupied;
                            after.toggle(from);
                            if (!cap) after.toggle(to);
                            const uint8_t piece = b.sq[from], type = piece_type(piece);
                            const int king = (type == QK) ? to : b.kingPos[s];
                            if (layout.in_check(p, after, s, king, cap ? to : -1)) continue;
                            if (cap) {
                                const auto& ct = capTargets[cap];
                                uint16_t code = 0xFFFFu;
                                if (ct.isKing) code = 1;
                                else if (ct.dep) code = deps.probe_capture(*ct.dep, s ^ 1, ct.flipped, layout, p, from, to);
                                if (code == 0 || code == kBlocked) seed.blocked = true;
                                else if (!(code & kWin)) {
                                    if (!seed.shortest || 2u < seed.shortest) seed.shortest = 2u;
                                }
                            } else if (type == QP && rank_of(from) != rank_of(to)) {
                                int destSid = -1;
                                const uint64_t dIdx = geom.quiet_child_any(layout, part, allGeoms, i, p, m, destSid);
                                if (dIdx == UINT64_MAX) { seed.blocked = true; continue; }
                                int cLoop = 0; uint16_t cStep = 0;
                                decode_child_dtc(destSid, s ^ 1, dIdx, cLoop, cStep);
                                if (cLoop > localMaxLoop) localMaxLoop = cLoop;
                                if (cStep == 0 || cLoop > 0) {
                                    // Unresolved at loop 0 (or draw): blocks direct loss;
                                    // note: ONLY true draw sets 0x4000 (draw capture), NOT pawn push!
                                    // Wait: in global solver, a pawn push is a quiet move, so we don't
                                    // set kBlocked (0x4000); we just keep quiet >= 1 so it stays unresolved!
                                    ++seed.quiet;
                                } else if ((cStep & 1u) == 0) {
                                    // Opponent wins in loop 0 -> counts as already-proved quiet opponent win
                                    seed.longest = std::max(seed.longest, cStep);
                                } else {
                                    const uint16_t wd = (uint16_t)(cStep + 1);
                                    if (!seed.shortest || wd < seed.shortest) seed.shortest = wd;
                                }
                            } else {
                                const uint8_t grp = (uint8_t)(s * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
                                const uint16_t r = p.rank[grp];
                                const auto& gr = layout.group[grp];
                                const uint8_t* sqs = gr.sqs[r].sq;
                                size_t slot = 0;
                                while (slot < gr.pieceCount && sqs[slot] != from) ++slot;
                                if (gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                    seed.blocked = true;
                                else ++seed.quiet;
                            }
                        }
                        buckets.seed(tid, s, (Index)i, seed.code(), seed.deg());
                    }
                }
            }
            int prev = atomMaxChildLoop.load(std::memory_order_relaxed);
            while (localMaxLoop > prev && !atomMaxChildLoop.compare_exchange_weak(prev, localMaxLoop, std::memory_order_relaxed)) {}
        });
        maxChildLoop = atomMaxChildLoop.load();
        hasLaterLoopPush = (maxChildLoop > 0);
        if (!buckets.solve(layout, part, geom, dtcOut, false, &unresolved, &maxDirectDtc))
            return false;
    }

    // Helper for intra-slice quiet child lookup during adjudication/DTM.
    auto intra_child = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t m) -> uint64_t {
        int dsid = -1;
        const uint64_t r = geom.quiet_child_any(layout, part, allGeoms, idx, p, m, dsid);
        return (dsid == sid) ? r : UINT64_MAX;
    };

    // Dual-orientation intra-slice quiet child (matches layout.quiet_child_dual when
    // a pivot move lands on a self-symmetric pivot rank).
    auto intra_child_dual = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t m, uint64_t out[2]) -> int {
        const int from = move_from(m), to = move_to(m);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        if (type == QP && rank_of(from) != rank_of(to)) return 0; // cross-slice
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const auto& gr = layout.group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* sqs = gr.sqs[r].sq;
        size_t slot = 0;
        while (slot < gr.pieceCount && sqs[slot] != from) ++slot;
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return 0;
        const uint16_t normal = uint16_t(pair);
        const uint16_t reflected = uint16_t(pair >> 16);
        if (g != layout.pivotGroup) {
            const uint64_t oldLr = (g == 4) ? part.redLocalOf[r] : (g == 9) ? part.blackLocalOf[r] : r;
            const uint64_t newLr = (g == 4) ? part.redLocalOf[normal] : (g == 9) ? part.blackLocalOf[normal] : normal;
            out[0] = idx - oldLr * geom.sliceStride[g] + newLr * geom.sliceStride[g];
            return 1;
        }
        int cnt = 0;
        if (normal < layout.pivotCanonical) {
            const uint64_t oldLr = (g == 4) ? part.redLocalOf[r] : (g == 9) ? part.blackLocalOf[r] : r;
            const uint64_t newLr = (g == 4) ? part.redLocalOf[normal] : (g == 9) ? part.blackLocalOf[normal] : normal;
            out[cnt++] = idx - oldLr * geom.sliceStride[g] + newLr * geom.sliceStride[g];
            if (normal != reflected) return cnt;
        }
        const uint64_t d1 = SliceGeom::ranks_to_local(layout, part, geom, p.rank, g, reflected, true);
        if (cnt == 0 || d1 != out[0]) out[cnt++] = d1;
        return cnt;
    };

    // Child-slice DTC state at current adjudication `loop`:
    //   returns 0 = unresolved at this loop (or draw), 1 = known loss (odd), 2 = known win (even).
    auto child_dtc_status = [&](int destSid, int opp, uint64_t dIdx, int curLoop) -> int {
        int cLoop = 0; uint16_t cStep = 0;
        decode_child_dtc(destSid, opp, dIdx, cLoop, cStep);
        if (cStep == 0 || cLoop >= curLoop) return 0; // not yet settled before curLoop
        return (cStep & 1u) ? 1 : 2;
    };

    auto encode_dtc = [](int loop, uint32_t step, bool expand127) -> uint16_t {
        if (!expand127) {
            return (uint16_t)((std::min(loop, 0x3f) << 10) + std::min<uint32_t>(step, 0x3fc));
        }
        const int l = std::min(loop, 0x7f);
        uint16_t v = (uint16_t)((l << 10) + std::min<uint32_t>(step, 0x1fe));
        if (l >= 0x40) v = (uint16_t)(v + 0x200);
        return v;
    };

    // 2. In-slice DTC cycle adjudication (mirrors global adjudicate_dtc with cross-slice
    //    pawn pushes resolved cleanly by loop number; zero markChase/markCheck vectors!).
    std::atomic<bool> anyMarkedAtom{false};
    for (int side = 0; side < 2; ++side) {
        const int opp = side ^ 1;
        std::atomic<uint64_t> next{0};
        uint16_t* dtcSide = dtcOut[side].data();
        uint16_t* dtcOpp = dtcOut[opp].data();
        parallel_workers(threads, [&](int) {
            constexpr uint64_t batch = 4096;
            bool locMarked = false;
            for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < n;) {
                const uint64_t stop = std::min(n, start + batch);
                for (uint64_t i = start; i < stop; ++i) {
                    if (!bm_get(unresolved[side].data(), i)) continue;
                    RetroLayout::Position p;
                    geom.decode<false>(layout, i, p);
                    const auto& b = p.board;
                    uint32_t moves[256];
                    if (!b.in_check(side)) {
                        const int nm = gen_chase_escape_candidates(b, side, moves, 256);
                        bool markedSelf = false;
                        for (int k = 0; k < nm; ++k) {
                            uint64_t ch[2];
                            const int nc = intra_child_dual(i, p, moves[k], ch);
                            for (int q = 0; q < nc; ++q) {
                                if (ch[q] < n && bm_get(unresolved[opp].data(), ch[q])) {
                                    atomic_u16_or_relaxed(&dtcOpp[ch[q]], 0x1100u);
                                    markedSelf = true;
                                }
                            }
                        }
                        if (markedSelf) {
                            atomic_u16_or_relaxed(&dtcSide[i], 0x0600u);
                            locMarked = true;
                        }
                    } else {
                        const int nm = b.gen_legal(side, moves, 256);
                        bool markedSelf = false;
                        for (int k = 0; k < nm; ++k) {
                            if (b.sq[move_to(moves[k])]) continue;
                            uint64_t ch[2];
                            const int nc = intra_child_dual(i, p, moves[k], ch);
                            for (int q = 0; q < nc; ++q) {
                                if (ch[q] < n && bm_get(unresolved[opp].data(), ch[q])) {
                                    atomic_u16_or_relaxed(&dtcOpp[ch[q]], 0x2040u);
                                    markedSelf = true;
                                }
                            }
                        }
                        if (markedSelf) {
                            atomic_u16_or_relaxed(&dtcSide[i], 0x0880u);
                            locMarked = true;
                        }
                    }
                }
            }
            if (locMarked) anyMarkedAtom.store(true, std::memory_order_relaxed);
        });
    }
    const bool anyMarked = anyMarkedAtom.load(std::memory_order_relaxed);

    int loop = 0;
    bool expand127 = false;
    if (anyMarked || hasLaterLoopPush) {
        auto is_not_known_win = [&](int s, uint64_t idx, uint16_t distMask) -> bool {
            if (bm_get(unresolved[s].data(), idx)) return true;
            const uint16_t w = dtcOut[s][idx];
            return (w & distMask) == 0 || (w & 1u) != 0;
        };

        auto lookup_intra_child2 = [&](const Board& b1, uint32_t move, int destSide, uint64_t& idxOut) -> uint16_t {
            Board b2 = b1;
            b2.make(move);
            uint64_t gidx = 0;
            if (!rank_config_board_to_index(layout.cfg, b2, gidx)) return 0xFFFFu;
            // Decode global ranks to verify same slice
            uint16_t ranks[10] = {};
            uint64_t cur = gidx;
            for (uint8_t idx = 0; idx < layout.activeCount; ++idx) {
                const uint8_t g = layout.activeGroups[idx];
                uint64_t rem = 0;
                cur = layout.group[g].radixDiv.divmod(cur, rem);
                ranks[g] = (uint16_t)rem;
            }
            if ((part.hasRed && part.redSliceOf[ranks[4]] != geom.ri) ||
                (part.hasBlack && part.blackSliceOf[ranks[9]] != geom.bi))
                return 0xFFFFu;
            idxOut = SliceGeom::ranks_to_local(layout, part, geom, ranks, 255, 0, false);
            return dtcOut[destSide][idxOut];
        };

        auto prune_attacker = [&](int side, uint64_t idx, uint16_t& w, int mode, uint16_t distMask, int curLoop) -> bool {
            const int opp = side ^ 1;
            if (w & 0x4000u) {
                bool cleared = false;
                if ((w & 0x0040u) && !(w & 0x0080u)) { w &= ~0x0040u; cleared = true; }
                if ((w & 0x0100u) && !(w & 0x0200u)) { w &= ~0x0100u; cleared = true; }
                if (cleared) return true;
            }
            RetroLayout::Position p;
            geom.decode<false>(layout, idx, p);
            const Board& b = p.board;
            uint32_t moves[256];
            const int nm = b.gen_pseudo(side, moves, 256);

            const bool bothCheck = (w & 0x00C0u) == 0x00C0u;
            const bool bothChase = (w & 0x0300u) == 0x0300u;

            if (bothCheck) {
                bool hasMutualCheck = false, hasNonEvading = false, hasCheckingOnly = false;
                int evadingCount = 0;
                for (int k = 0; k < nm; ++k) {
                    if (b.sq[move_to(moves[k])]) continue;
                    int dsid = -1;
                    const uint64_t c = geom.quiet_child_any(layout, part, allGeoms, idx, p, moves[k], dsid);
                    if (c == UINT64_MAX) continue;
                    if (dsid != sid) {
                        // Cross-slice pawn push: legal non-evading move if not opponent known-win
                        if (child_dtc_status(dsid, opp, c, curLoop) != 2) hasNonEvading = true;
                        continue;
                    }
                    const uint16_t cw = dtcOut[opp][c];
                    if (cw == 0xFFFFu) continue;
                    const bool unres = bm_get(unresolved[opp].data(), c);
                    if (is_not_known_win(opp, c, distMask)) {
                        if (!unres || !(cw & 0x0080u)) {
                            hasNonEvading = true;
                            if (mode == 2 && !hasCheckingOnly && unres && (cw & 0x0040u)) hasCheckingOnly = true;
                        } else ++evadingCount;
                    }
                    if (!hasMutualCheck && unres && (cw & 0x00C0u) == 0x00C0u) hasMutualCheck = true;
                }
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
                if (mode == 0 || !b.in_check(side)) return changed;
                for (int k = 0; k < chaseCount; ++k) {
                    Board b1 = b; b1.make(chaseMoves[k]);
                    uint32_t replies[256];
                    const int nr = b1.gen_pseudo(opp, replies, 256);
                    bool found = false;
                    for (int r = 0; r < nr; ++r) {
                        if (b1.sq[move_to(replies[r])]) continue;
                        uint64_t c2 = 0;
                        const uint16_t cw2 = lookup_intra_child2(b1, replies[r], side, c2);
                        if (cw2 != 0xFFFFu && bm_get(unresolved[side].data(), c2) && (cw2 & 0x0100u) &&
                            !gives_check(b1, replies[r]) && escaped_chase_targets(b1, replies[r])) {
                            found = true; break;
                        }
                    }
                    if (!found) { w &= ~0x0100u; return true; }
                }
                return changed;
            };

            if (bothChase) {
                bool checkActive = (w & 0x0040u) != 0, changed = false;
                bool hasMutualChase = false, hasNonEscaping = false, hasChasingNonEvade = false;
                uint32_t chaseMoves[256]; int chaseCount = 0;
                for (int k = 0; k < nm; ++k) {
                    const uint32_t m = moves[k];
                    if (b.sq[move_to(m)]) continue;
                    int dsid = -1;
                    const uint64_t c = geom.quiet_child_any(layout, part, allGeoms, idx, p, m, dsid);
                    if (c == UINT64_MAX) continue;
                    if (dsid != sid) {
                        if (child_dtc_status(dsid, opp, c, curLoop) != 2) {
                            if (checkActive) { checkActive = false; changed = true; w &= ~0x0040u; }
                            hasNonEscaping = true;
                        }
                        continue;
                    }
                    const uint16_t cw = dtcOut[opp][c];
                    if (cw == 0xFFFFu) continue;
                    const bool unres = bm_get(unresolved[opp].data(), c);
                    const bool notWin = is_not_known_win(opp, c, distMask);
                    if (checkActive && notWin && (!unres || !(cw & 0x0080u))) {
                        checkActive = false; changed = true; w &= ~0x0040u;
                    }
                    if (notWin) {
                        if (!unres || !(cw & 0x0200u)) {
                            hasNonEscaping = true;
                            if (mode == 2 && !hasChasingNonEvade && unres &&
                                (cw & 0x0100u) && !(cw & 0x0080u) && escaped_chase_targets(b, m))
                                hasChasingNonEvade = true;
                        } else chaseMoves[chaseCount++] = m;
                    }
                    if (!hasMutualChase && unres && (cw & 0x0300u) == 0x0300u &&
                        escaped_chase_targets(b, m) && new_chase_targets(b, m))
                        hasMutualChase = true;
                }
                if (hasMutualChase && (mode < 2 || !hasChasingNonEvade)) return changed;
                if (hasNonEscaping) { w &= ~0x0100u; return true; }
                return check_chase_moves(chaseMoves, chaseCount, changed);
            }

            bool checkActive = (w & 0x0040u) != 0, chaseActive = (w & 0x0100u) != 0, changed = false;
            int evadingCount = 0; uint32_t chaseMoves[256]; int chaseCount = 0;
            for (int k = 0; k < nm; ++k) {
                const uint32_t m = moves[k];
                if (b.sq[move_to(m)]) continue;
                int dsid = -1;
                const uint64_t c = geom.quiet_child_any(layout, part, allGeoms, idx, p, m, dsid);
                if (c == UINT64_MAX) continue;
                if (dsid != sid) {
                    if (child_dtc_status(dsid, opp, c, curLoop) != 2) {
                        if (checkActive) { checkActive = false; changed = true; w &= ~0x0040u; }
                        if (chaseActive) { chaseActive = false; changed = true; w &= ~0x0100u; }
                        if (!checkActive && !chaseActive) return changed;
                    }
                    continue;
                }
                const uint16_t cw = dtcOut[opp][c];
                if (cw == 0xFFFFu) continue;
                const bool unres = bm_get(unresolved[opp].data(), c);
                const bool notWin = is_not_known_win(opp, c, distMask);
                if (checkActive && notWin) {
                    if (!unres || !(cw & 0x0080u)) { checkActive = false; changed = true; w &= ~0x0040u; }
                    else ++evadingCount;
                }
                if (chaseActive && notWin) {
                    if (!unres || !(cw & 0x0200u)) { chaseActive = false; changed = true; w &= ~0x0100u; }
                    else chaseMoves[chaseCount++] = m;
                }
                if (!checkActive && !chaseActive) return changed;
            }
            if (!chaseActive) {
                if (!checkActive || evadingCount > 0) return changed;
                if (w & 0x4000u) { w &= ~0x00C0u; return true; }
                return changed;
            }
            if (!checkActive) return check_chase_moves(chaseMoves, chaseCount, changed);
            return changed;
        };

        auto prune_defender = [&](int side, uint64_t idx, uint16_t& w, int mode, uint16_t distMask, int curLoop) -> bool {
            const int opp = side ^ 1;
            RetroLayout::Position p;
            geom.decode<false>(layout, idx, p);
            const Board& b = p.board;
            uint32_t moves[256];
            const int nm = b.gen_pseudo(side, moves, 256);

            if (w & 0x0080u) {
                for (int k = 0; k < nm; ++k) {
                    if (b.sq[move_to(moves[k])]) continue;
                    const uint64_t c = intra_child(idx, p, moves[k]);
                    if (c >= n) continue;
                    const uint16_t cw = dtcOut[opp][c];
                    if (cw != 0xFFFFu && bm_get(unresolved[opp].data(), c) && (cw & 0x0040u))
                        return false;
                }
                w &= ~0x0080u;
                return true;
            }

            if ((w & 0x0300u) == 0x0300u) {
                bool hasNonEscOrDraw = (w & 0x4000u) != 0;
                struct Cand { uint32_t move; uint64_t child; ChaseTargets esc; };
                Cand cands[256]; int nCand = 0;
                for (int k = 0; k < nm; ++k) {
                    const uint32_t m = moves[k];
                    if (b.sq[move_to(m)]) continue;
                    int dsid = -1;
                    const uint64_t c = geom.quiet_child_any(layout, part, allGeoms, idx, p, m, dsid);
                    if (c == UINT64_MAX) continue;
                    if (dsid != sid) {
                        if (!hasNonEscOrDraw && child_dtc_status(dsid, opp, c, curLoop) != 2) hasNonEscOrDraw = true;
                        continue;
                    }
                    const uint16_t cw = dtcOut[opp][c];
                    if (cw == 0xFFFFu) continue;
                    const bool unres = bm_get(unresolved[opp].data(), c);
                    if (unres && (cw & 0x0100u)) {
                        const ChaseTargets esc = escaped_chase_targets(b, m);
                        if (esc) { if (mode == 0) return false; cands[nCand++] = {m, c, esc}; }
                    }
                    if (!hasNonEscOrDraw && (!unres || !(cw & 0x0200u)) && is_not_known_win(opp, c, distMask))
                        hasNonEscOrDraw = true;
                }
                if (nCand > 0) {
                    const bool checkDC = (!hasNonEscOrDraw || mode > 1);
                    for (int ci = 0; ci < nCand; ++ci) {
                        const auto& cd = cands[ci];
                        const bool isCounter = checkDC && bm_get(unresolved[opp].data(), cd.child) &&
                            (dtcOut[opp][cd.child] & 0x0200u) && (bool)new_chase_targets(b, cd.move);
                        Board b1 = b; b1.make(cd.move);
                        uint32_t replies[256];
                        const int nr = b1.gen_pseudo(opp, replies, 256);
                        bool hasDCReply = false, allNonLosingEsc = true, hasNonEvadeChasing = false;
                        uint32_t escReplies[256]; int nEsc = 0;
                        uint32_t dcReplies[256]; int nDC = 0;
                        for (int r = 0; r < nr; ++r) {
                            const uint32_t rm = replies[r];
                            if (b1.sq[move_to(rm)]) continue;
                            uint64_t c2 = 0;
                            const uint16_t cw2 = lookup_intra_child2(b1, rm, side, c2);
                            if (cw2 == 0xFFFFu) continue;
                            const bool unres2 = bm_get(unresolved[side].data(), c2);
                            if (is_not_known_win(side, c2, distMask)) {
                                if (!unres2 || !(cw2 & 0x0200u)) {
                                    allNonLosingEsc = false;
                                    if (!isCounter) break;
                                    if (mode == 2 && !hasNonEvadeChasing && unres2 &&
                                        (cw2 & 0x0100u) && !(cw2 & 0x0080u) && escaped_chase_targets(b1, rm))
                                        hasNonEvadeChasing = true;
                                } else escReplies[nEsc++] = rm;
                            }
                            if (isCounter && unres2 && (cw2 & 0x0300u) == 0x0300u && escaped_chase_targets(b1, rm)) {
                                hasDCReply = true; dcReplies[nDC++] = rm;
                            }
                        }
                        if (hasDCReply && (!hasNonEvadeChasing || mode < 2)) {
                            for (int d = 0; d < nDC; ++d)
                                if (cd.esc.overlaps(new_chase_targets(b1, dcReplies[d]))) return false;
                        }
                        if (allNonLosingEsc && nEsc > 0) {
                            ChaseTargets common = cd.esc;
                            for (int e = 0; e < nEsc && common; ++e)
                                common.intersect(new_chase_targets(b1, escReplies[e]));
                            if (common) return false;
                        }
                    }
                }
                w &= ~0x0200u;
                return true;
            }

            for (int k = 0; k < nm; ++k) {
                const uint32_t m = moves[k];
                if (b.sq[move_to(m)]) continue;
                const uint64_t c = intra_child(idx, p, m);
                if (c >= n) continue;
                const uint16_t cw = dtcOut[opp][c];
                if (cw == 0xFFFFu || !bm_get(unresolved[opp].data(), c) || !(cw & 0x0100u)) continue;
                const ChaseTargets esc = escaped_chase_targets(b, m);
                if (!esc) continue;
                if (mode == 0) return false;
                Board b1 = b; b1.make(m);
                uint32_t replies[256];
                const int nr = b1.gen_pseudo(opp, replies, 256);
                bool ok = true; int nEsc = 0; ChaseTargets common = esc;
                for (int r = 0; r < nr; ++r) {
                    const uint32_t rm = replies[r];
                    if (b1.sq[move_to(rm)]) continue;
                    uint64_t c2 = 0;
                    const uint16_t cw2 = lookup_intra_child2(b1, rm, side, c2);
                    if (cw2 == 0xFFFFu) continue;
                    if (is_not_known_win(side, c2, distMask)) {
                        if (!bm_get(unresolved[side].data(), c2) || !(cw2 & 0x0200u)) { ok = false; break; }
                        common.intersect(new_chase_targets(b1, rm));
                        ++nEsc;
                    }
                }
                if (ok && nEsc > 0 && common) return false;
            }
            w &= ~0x0200u;
            return true;
        };

        bool done[2] = {false, false};
        std::vector<Index> activeList[2];
        bool activeSparse[2] = {false, false};
        LargeBuf<uint8_t> winKnown;
        winKnown.allocate(bmBytes, true);
        LargeBuf<std::atomic<uint8_t>> seenBm;
        seenBm.allocate(bmBytes, true);
        const uint64_t sliceSparseCap = std::min<uint64_t>(
            std::max<uint64_t>(4096, n / 128ull),
            sizeof(Index) == 8 ? (8ull << 20) : (16ull << 20));

        auto build_slice_active = [&](int s, uint64_t expectedCnt) {
            activeList[s].clear();
            activeList[s].reserve((size_t)expectedCnt);
            std::vector<std::vector<Index>> loc(threads);
            std::atomic<uint64_t> next{0};
            const uint8_t* unS = unresolved[s].data();
            const uint16_t* dtcS = dtcOut[s].data();
            parallel_workers(threads, [&](int tid) {
                auto& out = loc[tid];
                for (uint64_t start; (start = next.fetch_add(8192, std::memory_order_relaxed)) < n;) {
                    const uint64_t stop = std::min(n, start + 8192);
                    for (uint64_t i = start; i < stop; ++i) {
                        if (bm_get(unS, i) && (dtcS[i] & 0x03C0u)) out.push_back((Index)i);
                    }
                }
            });
            for (int t = 0; t < threads; ++t)
                activeList[s].insert(activeList[s].end(), loc[t].begin(), loc[t].end());
            std::sort(activeList[s].begin(), activeList[s].end());
            activeSparse[s] = true;
        };

        loop = 1;
        for (;;) {
            const uint16_t distMask = expand127 ? 0x1FFu : 0x3FFu;
            for (int s = 0; s < 2; ++s) {
                std::vector<Index>().swap(activeList[s]);
                activeSparse[s] = false;
                std::atomic<uint64_t> activeCnt{0};
                const uint8_t* unS = unresolved[s].data();
                uint16_t* dtcS = dtcOut[s].data();
                fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                    uint64_t lc = 0;
                    for (uint64_t i = lo; i < hi; ++i) {
                        if (!bm_get(unS, i)) continue;
                        const uint16_t u = dtcS[i];
                        if ((u & 0x3C00u) == 0) continue;
                        uint16_t v = u & 0xFC3Fu;
                        if (u & 0x0800u) v |= 0x0080u;
                        if (u & 0x0400u) v |= 0x0200u;
                        if (u & 0x2000u) v |= 0x0040u;
                        if (u & 0x1000u) v |= 0x0100u;
                        if (v & 0x4000u) {
                            if ((v & 0x00C0u) == 0x0040u) v &= ~0x0040u;
                            if ((v & 0x0300u) == 0x0100u) v &= ~0x0100u;
                        }
                        if (v != u) dtcS[i] = v;
                        if (v & 0x03C0u) ++lc;
                    }
                    if (lc) activeCnt.fetch_add(lc, std::memory_order_relaxed);
                });
                const uint64_t cnt = activeCnt.load(std::memory_order_relaxed);
                if (cnt <= sliceSparseCap) build_slice_active(s, cnt);
            }

            auto run_prune = [&](int step, int mode) -> bool {
                bool anyChanged = false;
                for (int side = 0; side < 2; ++side) {
                    if (!activeSparse[side]) {
                        const uint8_t* unS = unresolved[side].data();
                        uint16_t* dtcS = dtcOut[side].data();
                        if (mode == 3) {
                            std::atomic<bool> chgAtom{false};
                            fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                                bool lc = false;
                                for (uint64_t i = lo; i < hi; ++i) {
                                    if (!bm_get(unS, i)) continue;
                                    const uint16_t w = dtcS[i];
                                    uint16_t nw = w;
                                    if ((nw & 0x00C0u) == 0x00C0u) nw &= ~0x00C0u;
                                    if ((nw & 0x0300u) == 0x0300u) nw &= ~0x0300u;
                                    if (nw != w) { dtcS[i] = nw; lc = true; }
                                }
                                if (lc) chgAtom.store(true, std::memory_order_relaxed);
                            });
                            if (chgAtom.load(std::memory_order_relaxed)) anyChanged = true;
                            continue;
                        }
                        const bool att = (step & 1) != 0;
                        const uint16_t mask = att ? 0x0140u : 0x0280u;
                        const uint16_t bit0 = att ? 0x0040u : 0x0080u;
                        const uint16_t bit1 = att ? 0x0100u : 0x0200u;
                        std::memset(winKnown.data(), 0, bmBytes);
                        std::memset(seenBm.data(), 0, bmBytes);
                        uint8_t* clr0 = winKnown.data();
                        uint8_t* clr1 = reinterpret_cast<uint8_t*>(seenBm.data());
                        std::atomic<bool> chgAtom{false};
                        std::atomic<uint64_t> survAtom{0};
                        fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                            bool lc = false;
                            uint64_t ls = 0;
                            for (uint64_t i = lo; i < hi; ++i) {
                                if (!bm_get(unS, i)) continue;
                                const uint16_t w = dtcS[i];
                                if ((w & 0x03C0u) == 0) continue;
                                uint16_t nw = w;
                                if (w & mask) {
                                    const bool ch = att
                                        ? prune_attacker(side, (Index)i, nw, mode, distMask, loop)
                                        : prune_defender(side, (Index)i, nw, mode, distMask, loop);
                                    if (ch) {
                                        const uint16_t diff = (uint16_t)(w ^ nw);
                                        if (diff & bit0) bm_set(clr0, i);
                                        if (diff & bit1) bm_set(clr1, i);
                                        lc = true;
                                    }
                                }
                                if (nw & 0x03C0u) ++ls;
                            }
                            if (lc) chgAtom.store(true, std::memory_order_relaxed);
                            if (ls) survAtom.fetch_add(ls, std::memory_order_relaxed);
                        });
                        if (chgAtom.load(std::memory_order_relaxed)) {
                            anyChanged = true;
                            fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                                for (uint64_t i = lo; i < hi; ++i) {
                                    uint16_t clr = 0;
                                    if (bm_get(clr0, i)) clr |= bit0;
                                    if (bm_get(clr1, i)) clr |= bit1;
                                    if (clr) dtcS[i] &= (uint16_t)~clr;
                                }
                            });
                        }
                        std::memset(seenBm.data(), 0, bmBytes);
                        const uint64_t surv = survAtom.load(std::memory_order_relaxed);
                        if (surv <= sliceSparseCap) build_slice_active(side, surv);
                        continue;
                    }

                    auto& act = activeList[side];
                    if (act.empty()) continue;
                    struct Update { Index idx; uint16_t word; };
                    std::vector<std::vector<Update>> updates(threads);
                    std::atomic<size_t> next{0};
                    const size_t an = act.size();
                    parallel_workers(threads, [&](int tid) {
                        auto& up = updates[tid];
                        for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < an;) {
                            const size_t stop = std::min(an, start + 256);
                            for (size_t k = start; k < stop; ++k) {
                                const Index i = act[k];
                                if (!bm_get(unresolved[side].data(), i)) continue;
                                uint16_t w = dtcOut[side][i];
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
                                        ? prune_attacker(side, i, nw, mode, distMask, loop)
                                        : prune_defender(side, i, nw, mode, distMask, loop);
                                    if (ch) up.push_back({i, nw});
                                }
                            }
                        }
                    });
                    bool sideChanged = false;
                    for (int t = 0; t < threads; ++t)
                        for (const auto& u : updates[t]) { dtcOut[side][u.idx] = u.word; sideChanged = true; }
                    if (sideChanged) {
                        anyChanged = true;
                        if (mode != 3) {
                            act.erase(std::remove_if(act.begin(), act.end(), [&](Index i) {
                                return !bm_get(unresolved[side].data(), i) || (dtcOut[side][i] & 0x03C0u) == 0;
                            }), act.end());
                        }
                    }
                }
                return anyChanged;
            };

            { int step = 1; bool ch = false; do { do { ch = run_prune(step++, 0); } while (step < 3); } while (ch); }
            { int step = 1; do { while (run_prune(step++, 1)) {} } while (step < 3); }
            { int step = 1; do { while (run_prune(step++, 2)) {} } while (step < 3); }
            if (run_prune(0, 3)) { int step = 1; do { while (run_prune(step++, 1)) {} } while (step < 3); }

            // Collect cross-slice pawn-push seeds that become active at this exact `loop`!
            std::vector<std::vector<Index>> pushWinSeed[2];
            std::vector<std::vector<Index>> pushLossAtD[2];
            uint32_t maxPushWinD[2] = {0, 0};
            uint32_t maxPushLossD[2] = {0, 0};
            if (loop <= maxChildLoop) {
                for (int s = 0; s < 2; ++s) {
                    pushWinSeed[s].resize(kDistance + 1);
                    pushLossAtD[s].resize(kDistance + 1);
                }
                for (uint64_t i = 0; i < n; ++i) {
                    bool dec = false;
                    RetroLayout::Position p;
                    for (int s = 0; s < 2; ++s) {
                        if (!bm_get(unresolved[s].data(), i)) continue;
                        if (!dec) { geom.decode<false>(layout, i, p); dec = true; }
                        const Board& b = p.board;
                        uint32_t moves[256];
                        const int nm = b.gen_pseudo(s, moves, 256);
                        uint16_t bestWin = 0;
                        uint16_t maxOppWinStep = 0;
                        for (int k = 0; k < nm; ++k) {
                            const uint32_t m = moves[k];
                            if (b.sq[move_to(m)]) continue;
                            if (piece_type(b.sq[move_from(m)]) != QP || rank_of(move_from(m)) == rank_of(move_to(m))) continue;
                            int dsid = -1;
                            const uint64_t c = geom.quiet_child_any(layout, part, allGeoms, i, p, m, dsid);
                            if (c == UINT64_MAX || dsid == sid) continue;
                            int cLoop = 0; uint16_t cStep = 0;
                            decode_child_dtc(dsid, s ^ 1, c, cLoop, cStep);
                            if (cLoop == loop && cStep > 0) {
                                if (cStep & 1u) {
                                    const uint16_t wd = (uint16_t)(cStep + 1);
                                    if (!bestWin || wd < bestWin) bestWin = wd;
                                } else {
                                    if (cStep > maxOppWinStep) maxOppWinStep = cStep;
                                }
                            }
                        }
                        if (bestWin && bestWin <= kDistance) {
                            pushWinSeed[s][bestWin].push_back((Index)i);
                            if (bestWin > maxPushWinD[s]) maxPushWinD[s] = bestWin;
                        } else if (maxOppWinStep && maxOppWinStep <= kDistance && !(dtcOut[s][i] & 0x4000u)) {
                            pushLossAtD[s][maxOppWinStep].push_back((Index)i);
                            if (maxOppWinStep > maxPushLossD[s]) maxPushLossD[s] = maxOppWinStep;
                        }
                    }
                }
            }

            for (int winner = 0; winner < 2; ++winner) {
                if (done[winner] && loop > maxChildLoop) continue;
                const int loser = winner ^ 1;
                std::vector<Index> frontierLoss;
                const uint16_t seedLossWord = encode_dtc(loop, 1, expand127);
                if (activeSparse[loser]) {
                    for (Index i : activeList[loser]) {
                        if (!bm_get(unresolved[loser].data(), i)) continue;
                        const uint16_t u = dtcOut[loser][i];
                        if (u & 0x4000u) continue;
                        bool pureViol = false;
                        if (u & 0x00C0u) { if ((u & 0x00C0u) == 0x0040u) pureViol = true; }
                        else if (u & 0x0300u) { if ((u & 0x0300u) == 0x0100u) pureViol = true; }
                        if (pureViol) {
                            dtcOut[loser][i] = seedLossWord;
                            bm_clear(unresolved[loser].data(), i);
                            frontierLoss.push_back(i);
                        }
                    }
                } else {
                    std::vector<std::vector<Index>> locL(threads);
                    std::atomic<uint64_t> next{0};
                    uint16_t* dl = dtcOut[loser].data();
                    uint8_t* ul = unresolved[loser].data();
                    parallel_workers(threads, [&](int tid) {
                        auto& out = locL[tid];
                        for (uint64_t start; (start = next.fetch_add(4096, std::memory_order_relaxed)) < n;) {
                            const uint64_t stop = std::min(n, start + 4096);
                            for (uint64_t i = start; i < stop; ++i) {
                                if (!bm_get(ul, i)) continue;
                                const uint16_t u = dl[i];
                                if (u & 0x4000u) continue;
                                bool pureViol = false;
                                if (u & 0x00C0u) { if ((u & 0x00C0u) == 0x0040u) pureViol = true; }
                                else if (u & 0x0300u) { if ((u & 0x0300u) == 0x0100u) pureViol = true; }
                                if (pureViol) {
                                    dl[i] = seedLossWord;
                                    bm_clear(ul, i);
                                    out.push_back((Index)i);
                                }
                            }
                        }
                    });
                    for (int t = 0; t < threads; ++t)
                        frontierLoss.insert(frontierLoss.end(), locL[t].begin(), locL[t].end());
                }

                const uint32_t maxPushD = std::max(maxPushWinD[winner], maxPushLossD[loser]);
                if (frontierLoss.empty() && maxPushD == 0) {
                    if (loop >= maxChildLoop) done[winner] = true;
                    continue;
                }

                std::memset(winKnown.data(), 0, bmBytes);
                fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                    for (uint64_t i = lo; i < hi; ++i) {
                        if (bm_get(unresolved[winner].data(), i)) continue;
                        const uint16_t w = dtcOut[winner][i];
                        if (w != 0xFFFFu && (w & distMask) != 0 && (w & 1u) == 0) bm_set(winKnown.data(), i);
                    }
                });

                uint32_t maxCov = 1;
                std::vector<Index> frontierWin;
                for (uint32_t d = 1; d <= kDistance; ++d) {
                    if (d & 1u) {
                        std::vector<Index> nextWin;
                        if (!frontierLoss.empty()) {
                            for (Index k : frontierLoss) {
                                geom.intra_predecessors(layout, part, k, winner, [&](Index pred) {
                                    if (bm_get(unresolved[winner].data(), pred) && bm_atomic_set(seenBm.data(), pred))
                                        nextWin.push_back(pred);
                                });
                            }
                        }
                        if (loop <= maxChildLoop && d + 1 <= kDistance) {
                            for (Index pi : pushWinSeed[winner][d + 1]) {
                                if (bm_get(unresolved[winner].data(), pi) && bm_atomic_set(seenBm.data(), pi))
                                    nextWin.push_back(pi);
                            }
                        }
                        for (Index p : nextWin) seenBm[p >> 3].store(0, std::memory_order_relaxed);
                        frontierWin.swap(nextWin);
                        if (frontierWin.empty()) {
                            if (d >= maxPushD) break;
                            continue;
                        }
                        const uint16_t winWord = encode_dtc(loop, d + 1, expand127);
                        for (Index p : frontierWin) {
                            dtcOut[winner][p] = winWord;
                            bm_clear(unresolved[winner].data(), p);
                            bm_set(winKnown.data(), p);
                        }
                        if (d + 1 > maxCov) maxCov = d + 1;
                    } else {
                        std::vector<Index> candLoss;
                        for (Index k : frontierWin) {
                            geom.intra_predecessors(layout, part, k, loser, [&](Index pred) {
                                if (bm_get(unresolved[loser].data(), pred) && !(dtcOut[loser][pred] & 0x4000u) &&
                                    bm_atomic_set(seenBm.data(), pred))
                                    candLoss.push_back(pred);
                            });
                        }
                        if (loop <= maxChildLoop && d <= kDistance) {
                            for (Index pi : pushLossAtD[loser][d]) {
                                if (bm_get(unresolved[loser].data(), pi) && !(dtcOut[loser][pi] & 0x4000u) &&
                                    bm_atomic_set(seenBm.data(), pi))
                                    candLoss.push_back(pi);
                            }
                        }
                        for (Index p : candLoss) seenBm[p >> 3].store(0, std::memory_order_relaxed);
                        frontierLoss.clear();
                        for (Index idx : candLoss) {
                            RetroLayout::Position p;
                            geom.decode<false>(layout, idx, p);
                            const Board& b = p.board;
                            uint32_t moves[256];
                            const int nm = b.gen_pseudo(loser, moves, 256);
                            bool allLose = true;
                            for (int j = 0; j < nm; ++j) {
                                if (b.sq[move_to(moves[j])]) continue;
                                int dsid = -1;
                                const uint64_t c = geom.quiet_child_any(layout, part, allGeoms, idx, p, moves[j], dsid);
                                if (c == UINT64_MAX) continue;
                                if (dsid != sid) {
                                    int cLoop = 0; uint16_t cStep = 0;
                                    decode_child_dtc(dsid, winner, c, cLoop, cStep);
                                    if (!(cStep > 0 && (cStep & 1u) == 0 && (cLoop < loop || (cLoop == loop && cStep <= d)))) {
                                        allLose = false; break;
                                    }
                                    continue;
                                }
                                if (dtcOut[winner][c] == 0xFFFFu) continue;
                                if (!bm_get(winKnown.data(), c)) { allLose = false; break; }
                            }
                            if (allLose) frontierLoss.push_back(idx);
                        }
                        if (frontierLoss.empty()) {
                            if (d >= maxPushD) break;
                            continue;
                        }
                        const uint16_t lossWord = encode_dtc(loop, d + 1, expand127);
                        for (Index p : frontierLoss) {
                            dtcOut[loser][p] = lossWord;
                            bm_clear(unresolved[loser].data(), p);
                        }
                        if (d + 1 > maxCov) maxCov = d + 1;
                    }
                }
                if (!expand127 && maxCov > maxDirectDtc) maxDirectDtc = maxCov;
            }
            if (done[0] && done[1] && loop >= maxChildLoop) break;
            ++loop;
            if (loop > 0x3f && !expand127 && maxDirectDtc < 0x1fe) expand127 = true;
        }
    }

    const uint16_t finalMask = expand127 ? 0x1FFu : 0x3FFu;
    fast_parallel_for(0, n, 4096, threads, [&](uint64_t lo, uint64_t hi) {
        for (int s = 0; s < 2; ++s)
            for (uint64_t i = lo; i < hi; ++i)
                if (dtcOut[s][i] == 0xFFFFu || bm_get(unresolved[s].data(), i) || (dtcOut[s][i] & finalMask) == 0)
                    dtcOut[s][i] = 0;
    });
    maxLoopOut = (uint8_t)loop;
    expand127Out = expand127;
    return true;
}

// Strictly sequential multi-way streaming merger: merges slice temp files directly
// in global 10-group index order (0..count-1). Preserves per-slice cursors across
// black-slice canonical/non-canonical switches with a bounded pool of open FILE*s.
struct SliceStreamMerger {
    const PawnPartition& part;
    const std::vector<SliceTempFile>& files;
    unsigned stream = 0;

    int curBi = -1;
    std::vector<uint64_t> savedCursor;             // [num_slices]
    std::vector<SliceTempFile::SeqReader> readers; // [redSlices.size()] for curBi

    uint64_t curR9 = 0, curMid = 0, curR4 = 0, curInner = 0;
    std::vector<uint16_t> runBuf;
    bool runLoaded = false;

    SliceStreamMerger(const PawnPartition& p, const std::vector<SliceTempFile>& f, unsigned s)
        : part(p), files(f), stream(s),
          savedCursor(p.num_slices(), 0),
          readers(p.redSlices.size()) {
        runBuf.resize((size_t)part.stride4);
        ensure_black_slice(part.blackSliceOf[0]);
    }

    void ensure_black_slice(int bi) {
        if (bi == curBi) return;
        if (curBi >= 0) {
            for (size_t ri = 0; ri < part.redSlices.size(); ++ri) {
                savedCursor[part.slice_id((int)ri, curBi)] = readers[ri].cursor;
                readers[ri].close();
            }
        }
        curBi = bi;
        for (size_t ri = 0; ri < part.redSlices.size(); ++ri) {
            const int sid = part.slice_id((int)ri, bi);
            readers[ri].open(files[sid], stream);
            readers[ri].cursor = savedCursor[sid];
        }
    }

    // Read next `n` sequential global entries into `dst`.
    bool read_next(uint16_t* dst, size_t n) {
        while (n > 0) {
            if (!runLoaded) {
                const int bi = part.blackSliceOf[(size_t)curR9];
                ensure_black_slice(bi);
                const int ri = part.redSliceOf[(size_t)curR4];
                if (!readers[ri].read_seq(runBuf.data(), (size_t)part.stride4)) return false;
                runLoaded = true;
            }
            const size_t avail = (size_t)std::min<uint64_t>(part.stride4 - curInner, n);
            std::memcpy(dst, runBuf.data() + curInner, avail * sizeof(uint16_t));
            dst += avail;
            curInner += avail;
            n -= avail;
            if (curInner == part.stride4) {
                curInner = 0;
                runLoaded = false;
                if (++curR4 == part.radix4) {
                    curR4 = 0;
                    if (++curMid == part.midCount) {
                        curMid = 0;
                        ++curR9;
                    }
                }
            }
        }
        return true;
    }
};

inline uint64_t ps_mul_sat(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > UINT64_MAX / b) return UINT64_MAX;
    return a * b;
}

inline uint64_t ps_add_sat(uint64_t a, uint64_t b) {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

inline uint64_t ps_mul_div_ceil(uint64_t a, uint64_t num, uint64_t den) {
    if (a == 0 || num == 0) return 0;
    if (a <= UINT64_MAX / num) {
        const uint64_t p = a * num;
        return (p > UINT64_MAX - (den - 1)) ? UINT64_MAX : ((p + den - 1) / den);
    }
    const uint64_t q = a / den;
    const uint64_t r = a % den;
    return ps_add_sat(ps_mul_sat(q, num), (r * num + den - 1) / den);
}

} // namespace

// ---------------------------------------------------------------------------
// Fast exact Pawn Slicer preflight planner (no RetroLayout build needed)
// ---------------------------------------------------------------------------
PawnSliceGeometry pawn_slice_geometry(const RankConfig& cfg) {
    uint32_t radix4 = 1, radix9 = 1;
    uint64_t stride4 = 1;
    uint64_t nonPawnProduct = 1;
    for (uint8_t idx = 0; idx < cfg.activeGroupCount; ++idx) {
        const uint8_t g = cfg.activeGroups[idx];
        const GroupDesc* gd = cfg.desc[g];
        if (!gd) continue;
        const uint32_t rad = (g == cfg.pivotGroup) ? gd->canonicalCount : gd->validCount;
        if (g < 4) stride4 = ps_mul_sat(stride4, rad);
        if (g == 4) radix4 = rad;
        else if (g == 9) radix9 = rad;
        else nonPawnProduct = ps_mul_sat(nonPawnProduct, rad);
    }

    struct AxisInfo { int progress = 0; uint64_t rankCount = 0; };
    auto build_axis = [](const GroupDesc* gd, uint32_t radix, bool isRed) -> std::vector<AxisInfo> {
        if (!gd) return {{0, 1}};
        std::map<RankSig, size_t> sigToIdx;
        std::vector<AxisInfo> out;
        for (const Combo& c : gd->combos) {
            if (c.normalRank >= radix) continue;
            const RankSig rs = make_rank_sig(c.squares.data(), gd->pieceCount);
            auto it = sigToIdx.find(rs);
            if (it == sigToIdx.end()) {
                sigToIdx[rs] = out.size();
                const int prog = isRed ? red_progress(c.squares.data(), gd->pieceCount)
                                       : black_progress(c.squares.data(), gd->pieceCount);
                out.push_back({prog, 1});
            } else {
                ++out[it->second].rankCount;
            }
        }
        if (out.empty()) out.push_back({0, 1});
        return out;
    };

    const std::vector<AxisInfo> redAxis = build_axis(cfg.desc[4], radix4, true);
    const std::vector<AxisInfo> blackAxis = build_axis(cfg.desc[9], radix9, false);

    uint64_t maxBlackAxisRanks = 1;
    for (const auto& ba : blackAxis) maxBlackAxisRanks = std::max(maxBlackAxisRanks, ba.rankCount);

    PawnSliceGeometry out;
    out.nonPawnProduct = nonPawnProduct;
    out.mergeStride = stride4;
    out.redAxisCount = redAxis.size();
    out.mergeEntriesFactor = ps_mul_sat(radix4, maxBlackAxisRanks);
    std::map<int, PawnSliceGeometry::Layer, std::greater<int>> byProgress;
    for (const auto& ba : blackAxis) {
        for (const auto& ra : redAxis) {
            const uint64_t n = ps_mul_sat(ra.rankCount, ba.rankCount);
            const int prog = ra.progress + ba.progress;
            auto& agg = byProgress[prog];
            agg.progress = prog;
            agg.totalFactor = ps_add_sat(agg.totalFactor, n);
            agg.maxSliceFactor = std::max(agg.maxSliceFactor, n);
            ++out.numSlices;
        }
    }
    for (const auto& entry : byProgress) out.layers.push_back(entry.second);
    return out;
}

PawnSlicePlan plan_pawn_slicer(const MaterialSignature& sig,
                               const RankConfig& cfg,
                               uint64_t solveBudgetBytes,
                               uint64_t totalHashBytes,
                               bool needDtm,
                               bool forceSliceBitmap,
                               bool packInvalidDist) {
    PawnSlicePlan plan;
    if (!can_pawn_slice(sig)) return plan;

    const uint64_t count = cfg.logicalEntryCount;
    const bool sym = (sig.red == sig.black);
    const bool repRules = has_repetition_rules_sig(sig);
    const uint64_t effTotal = std::max(totalHashBytes, solveBudgetBytes);

    const PawnSliceGeometry geometry = pawn_slice_geometry(cfg);
    plan.numSlices = geometry.numSlices;
    plan.numLayers = (int)geometry.layers.size();
    plan.valid = (plan.numSlices > 0);

    // Per-entry memory constants (PawnSlice always solves 2 streams inside each slice).
    const uint64_t childBpe = repRules ? 4ull : 8ull;
    const uint64_t bucketsBpe = repRules ? 7ull : 11ull;
    const uint64_t bitmapBpe = repRules ? 5ull : 2ull;
    const uint64_t lruFloor = std::min<uint64_t>(64ull << 20, std::max<uint64_t>(4ull << 20, solveBudgetBytes / 16ull));

    // Pass 1/2 merge working buffers: active black-axis valid bitmaps + merger block buffers +
    // optional global valid/wdl (rep-rule Phase 2) + small streaming writer pad.
    const uint64_t mergeValEntries = ps_mul_sat(geometry.nonPawnProduct, geometry.mergeEntriesFactor);
    const uint64_t mergeValBytes = (mergeValEntries + 7ull) / 8ull;
    const uint64_t mergeMergerBytes = ps_add_sat(ps_mul_sat(geometry.redAxisCount, 32ull << 10),
                                                 ps_mul_sat(geometry.mergeStride, sizeof(uint16_t)));
    const uint64_t mergeGlobalBytes = repRules
        ? (needDtm ? ps_mul_div_ceil(count, sym ? 3ull : 6ull, 8ull)
                   : (packInvalidDist ? ps_mul_div_ceil(count, sym ? 1ull : 2ull, 8ull) : 0ull))
        : 0ull;
    const uint64_t mergeWriterPad = std::min<uint64_t>(16ull << 20, ps_mul_sat(count, 2ull));
    plan.estMergeBufBytes = ps_add_sat(ps_add_sat(mergeValBytes, mergeMergerBytes),
                                       ps_add_sat(mergeGlobalBytes, mergeWriterPad));

    bool layerOom = false;
    uint64_t peakSolveRam = plan.estMergeBufBytes;
    uint64_t minReqRam = plan.estMergeBufBytes;
    uint64_t maxBitmapSlice = 0;

    const PawnSliceGeometry::Layer* above = nullptr;
    for (const auto& layer : geometry.layers) {
        const uint64_t layerMaxSlice = ps_mul_sat(geometry.nonPawnProduct, layer.maxSliceFactor);
        plan.maxSliceEntries = std::max(plan.maxSliceEntries, layerMaxSlice);
        const uint64_t childEntries = (above && above->progress == layer.progress + 1)
            ? ps_mul_sat(geometry.nonPawnProduct, above->totalFactor)
            : 0ull;
        above = &layer;
        const uint64_t childRamFull = ps_mul_sat(childEntries, childBpe);
        const uint64_t minChildRam = (childEntries > 0) ? std::min(childRamFull, lruFloor) : 0ull;

        // Per-layer solver selection: keep buckets whenever it fits; switch ONLY layers
        // whose active slice exceeds budget (or when --slice-bitmap is explicitly set) to bitmap.
        bool useBm = forceSliceBitmap;
        if (!useBm && ps_add_sat(ps_mul_sat(layerMaxSlice, bucketsBpe), minChildRam) > solveBudgetBytes) {
            useBm = true;
        }
        if (useBm) {
            ++plan.bitmapLayers;
            maxBitmapSlice = std::max(maxBitmapSlice, layerMaxSlice);
        } else {
            ++plan.bucketLayers;
        }

        const uint64_t actBpe = useBm ? bitmapBpe : bucketsBpe;
        const uint64_t activeRam = ps_mul_sat(layerMaxSlice, actBpe);

        // Minimum possible RAM for this layer (even with bitmap + minimal disk-lru).
        const uint64_t minLayerChild = (childEntries > 0) ? std::min<uint64_t>(childRamFull, 64ull << 20) : 0ull;
        const uint64_t minLayerRam = ps_add_sat(ps_mul_sat(layerMaxSlice, bitmapBpe), minLayerChild);
        minReqRam = std::max(minReqRam, minLayerRam);

        if (ps_add_sat(activeRam, minChildRam) > solveBudgetBytes) {
            layerOom = true;
        }

        uint64_t layerPeak = activeRam;
        if (childEntries > 0) {
            if (ps_add_sat(childRamFull, activeRam) <= solveBudgetBytes) {
                ++plan.ramChildLayers;
                layerPeak = ps_add_sat(childRamFull, activeRam);
            } else {
                ++plan.diskChildLayers;
                const uint64_t avail = (solveBudgetBytes > activeRam) ? (solveBudgetBytes - activeRam) : minChildRam;
                const uint64_t lruEst = std::min(childRamFull,
                                                 std::max(minChildRam, std::min(avail / 2ull, effTotal / 4ull)));
                layerPeak = ps_add_sat(activeRam, lruEst);
            }
        }
        peakSolveRam = std::max(peakSolveRam, layerPeak);
    }

    // Repetition-rule tables with DTM still run Phase 2 global repetition DTM.
    if (repRules && needDtm) {
        const uint64_t repDtmBytes = calc_rep_dtm_ram_bytes(count, sym);
        minReqRam = std::max(minReqRam, repDtmBytes);
        peakSolveRam = std::max(peakSolveRam, repDtmBytes);
    }

    plan.estPeakRamBytes = peakSolveRam;
    plan.minRequiredRamBytes = minReqRam;

    // Temp disk: LZ4-compressed 2-stream slice files (+ active bitmap delta scratch).
    // Rep-rule Phase 1 writes only .dtc + .val (~2.5N); non-rep writes .dtc + .dtm + .val (~4.0N).
    uint64_t tmpBytes = repRules ? ps_mul_div_ceil(count, 5ull, 2ull) : ps_mul_sat(count, 4ull);
    if (!repRules && maxBitmapSlice > 0) {
        tmpBytes = ps_add_sat(tmpBytes, ps_mul_sat(maxBitmapSlice, 2ull));
    }
    plan.estTmpDiskBytes = tmpBytes;

    plan.feasible = (!layerOom && peakSolveRam <= solveBudgetBytes);
    if (!plan.feasible) {
        const uint64_t needMiB = (minReqRam + (1ull << 20) - 1ull) >> 20;
        const uint64_t budMiB = solveBudgetBytes >> 20;
        if (repRules && needDtm && calc_rep_dtm_ram_bytes(count, sym) > solveBudgetBytes) {
            plan.reason = "Phase 2 repetition-rule DTM requires ~" + std::to_string(needMiB) +
                          " MiB RAM (exceeds solve budget " + std::to_string(budMiB) + " MiB)";
        } else {
            plan.reason = "max active slice / merge buffer requires >= ~" + std::to_string(needMiB) +
                          " MiB RAM even with per-layer bitmap + disk-lru (exceeds solve budget " +
                          std::to_string(budMiB) + " MiB)";
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Public Pawn Slicer entry point
// ---------------------------------------------------------------------------
bool run_pawn_slicer(const MaterialSignature& sig, const RankConfig& cfg,
                     const GenConfig& genCfg, DepStore& deps, int parentRefs,
                     bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                     std::string& errOut) {
    const uint64_t count = cfg.logicalEntryCount;
    const bool sym = (sig.red == sig.black);
    const unsigned streamCount = sym ? 1u : 2u;
    const std::string name = material_name(sig);
    const bool repRules = has_repetition_rules_sig(sig);
    const bool needDtm = genCfg.want_dtm() || (parentRefs > 0);
    const int threads = std::max(1, genCfg.threads);

    // Fail fast BEFORE spending hours slicing if per-layer peak or Phase 2 global
    // repetition-rule DTM cannot fit inside the calibrated solve budget!
    const uint64_t totalBytes = genCfg.hashMB * (1024ull * 1024ull);
    const uint64_t solveBudget = calc_table_solve_budget(genCfg, calc_direct_deps_ram_bytes(sig));
    const PawnSlicePlan prePlan = plan_pawn_slicer(sig, cfg, solveBudget, totalBytes,
                                                   needDtm, genCfg.sliceBitmap, genCfg.packInvalidDist);
    if (!prePlan.feasible) {
        const uint64_t minHashMB = calc_min_hash_mb_for_solve(prePlan.minRequiredRamBytes);
        errOut = "pawn slice backend: " + name + " " + prePlan.reason +
                 "; set -m / Hash >= " + std::to_string(minHashMB) +
                 (repRules && needDtm && parentRefs == 0 ? ", or pass --no-dtm for WDL+DTC only" : "");
        return false;
    }

    RetroLayout layout(cfg, false);
    PawnPartition part;
    part.build(layout);

    const int nSlices = part.num_slices();
    std::vector<SliceGeom> allGeoms(nSlices);
    std::map<int, std::vector<int>> byProgress; // totalProgress -> sliceIds
    int maxProg = 0;
    for (int bi = 0; bi < (int)part.blackSlices.size(); ++bi) {
        for (int ri = 0; ri < (int)part.redSlices.size(); ++ri) {
            const int sid = part.slice_id(ri, bi);
            allGeoms[sid].init(layout, part, ri, bi);
            const int prog = part.redSlices[ri].progress + part.blackSlices[bi].progress;
            byProgress[prog].push_back(sid);
            if (prog > maxProg) maxProg = prog;
        }
    }

    CaptureTarget capTargets[16];
    build_capture_targets(sig, deps, threads, capTargets);

    std::vector<SliceTempFile> dtcFiles(nSlices);
    std::vector<SliceTempFile> dtmFiles(repRules ? 0 : nSlices);
    std::vector<SliceValidFile> validFiles(nSlices);
    std::vector<uint8_t> sliceExpand127(nSlices, 0);

    // Automatic per-layer solver (buckets vs bitmap) & child-store (ram-evict vs disk-lru):
    // - Keep fast buckets on every layer whose active slice fits; switch ONLY peak-exceeding
    //   layers (or all layers if --slice-bitmap is set) to Wu-Beal bitmap.
    // - Keep P+1 child layer in RAM (ram-evict) whenever childLayerRam + activeSliceRam <= solveBudget;
    //   automatically switch P+1 child layer to 32 KiB LZ4 disk LRU (disk-lru) otherwise.
    // Note: for repetition-rule tables, Phase 1 slices ONLY DTC (4 B/entry child RAM,
    // no .dtm/.pdtm temp files); Phase 2 runs exact global repetition DTM from merged WDL.
    const uint64_t childBytesPerEntry = repRules ? 4ull : 8ull;
    const uint64_t bucketsActiveBpe = repRules ? 7ull : 11ull;
    const uint64_t bitmapActiveBpe = repRules ? 5ull : 2ull;
    const uint64_t lruFloor = std::min<uint64_t>(64ull << 20, std::max<uint64_t>(4ull << 20, solveBudget / 16ull));

    std::vector<bool> layerUseBitmap(maxProg + 1, genCfg.sliceBitmap);
    std::vector<bool> layerUseDiskCache(maxProg + 1, false);
    int bucketLayers = 0, bitmapLayers = 0;
    int ramLayers = 0, diskLayers = 0;
    uint64_t maxActiveRamOnDisk = 0;

    for (int prog = maxProg; prog >= 0; --prog) {
        auto it = byProgress.find(prog);
        if (it == byProgress.end()) continue;
        uint64_t layerMaxSlice = 0;
        for (int sid : it->second) layerMaxSlice = std::max(layerMaxSlice, allGeoms[sid].count);

        uint64_t childEntries = 0;
        if (prog < maxProg) {
            auto itChild = byProgress.find(prog + 1);
            if (itChild != byProgress.end()) {
                for (int sid : itChild->second) childEntries += allGeoms[sid].count;
            }
        }
        const uint64_t childRamFull = ps_mul_sat(childEntries, childBytesPerEntry);
        const uint64_t minChildRam = (childEntries > 0) ? std::min(childRamFull, lruFloor) : 0ull;

        bool useBm = genCfg.sliceBitmap;
        if (!useBm && ps_add_sat(ps_mul_sat(layerMaxSlice, bucketsActiveBpe), minChildRam) > solveBudget) {
            useBm = true;
        }
        layerUseBitmap[prog] = useBm;
        if (useBm) ++bitmapLayers;
        else ++bucketLayers;

        const uint64_t activeRam = ps_mul_sat(layerMaxSlice, useBm ? bitmapActiveBpe : bucketsActiveBpe);
        if (prog < maxProg && childEntries > 0) {
            if (ps_add_sat(childRamFull, activeRam) > solveBudget) {
                layerUseDiskCache[prog + 1] = true;
                ++diskLayers;
                maxActiveRamOnDisk = std::max(maxActiveRamOnDisk, activeRam);
            } else {
                ++ramLayers;
            }
        }
    }

    SliceChildStore childStore;
    if (diskLayers > 0) {
        const uint64_t avail = (solveBudget > maxActiveRamOnDisk) ? (solveBudget - maxActiveRamOnDisk) : lruFloor;
        const uint64_t lruBytes = std::max<uint64_t>(
            lruFloor, std::min<uint64_t>(avail / 2ull, totalBytes / 4ull));
        childStore.set_lru_budget((size_t)lruBytes);
    }
    if (prof_enabled()) {
        uint64_t maxSlice = 0;
        for (const auto& g : allGeoms) maxSlice = std::max(maxSlice, g.count);
        std::fprintf(stderr,
                     "[prof] pawn-slice %s: %d slices, max slice = %llu (%.1f%% of full), solver=auto(buckets:%d, bitmap:%d), child-store=auto(ram:%d, disk-lru:%d)\n",
                     name.c_str(), nSlices, (unsigned long long)maxSlice,
                     100.0 * double(maxSlice) / double(count),
                     bucketLayers, bitmapLayers,
                     ramLayers, diskLayers);
        std::fflush(stderr);
    }

    uint8_t globalDtcLoop = 0;
    bool globalExpand127 = false;

    for (int prog = maxProg; prog >= 0; --prog) {
        auto it = byProgress.find(prog);
        if (it == byProgress.end()) continue;

        const auto& layerSids = it->second;
        const bool useSliceBitmap = layerUseBitmap[prog];
        const bool useDiskCache = (prog > 0) && layerUseDiskCache[prog];
        std::shared_ptr<SolvedSliceRam> lastSolved;
        int lastSid = -1;

        for (size_t idxInLayer = 0; idxInLayer < layerSids.size(); ++idxInLayer) {
            const int sid = layerSids[idxInLayer];
            const bool isLastInLayer = (idxInLayer + 1 == layerSids.size());
            const uint64_t sn = allGeoms[sid].count;
            const int sThreads = (int)std::min<uint64_t>((uint64_t)threads, (sn + 1023) / 1024);
            const std::string pfx = genCfg.tmpDir + "/ps_" + name + "_" + std::to_string(sid);
            const bool keepInHand = (!useDiskCache && prog > 0 && isLastInLayer && (repRules || !useSliceBitmap));

            if (!repRules && useSliceBitmap) {
                if (!solve_slice_nonrep_bitmap(layout, part, allGeoms, sid, childStore, capTargets, deps,
                                               pfx, sThreads, dtcFiles[sid], dtmFiles[sid], validFiles[sid], errOut))
                    return false;
                sliceExpand127[sid] = 0;
                continue;
            }

            LargeBuf<uint8_t> sValid[2];
            auto solved = std::make_shared<SolvedSliceRam>();
            bool ok = false;
            if (!repRules) {
                ok = (sn <= UINT32_MAX)
                    ? solve_slice_nonrep<uint32_t>(layout, part, allGeoms, sid, childStore, capTargets, deps, sThreads, sValid, solved->dtc, solved->dtm)
                    : solve_slice_nonrep<uint64_t>(layout, part, allGeoms, sid, childStore, capTargets, deps, sThreads, sValid, solved->dtc, solved->dtm);
            } else {
                ok = (sn <= UINT32_MAX)
                    ? solve_slice_rep_dtc<uint32_t>(layout, part, allGeoms, sid, childStore, capTargets, deps,
                                                    useSliceBitmap, pfx, sThreads, sValid, solved->dtc,
                                                    solved->dtcLoop, solved->dtcExpand127)
                    : solve_slice_rep_dtc<uint64_t>(layout, part, allGeoms, sid, childStore, capTargets, deps,
                                                    useSliceBitmap, pfx, sThreads, sValid, solved->dtc,
                                                    solved->dtcLoop, solved->dtcExpand127);
                if (solved->dtcLoop > globalDtcLoop) globalDtcLoop = solved->dtcLoop;
                if (solved->dtcExpand127) globalExpand127 = true;
            }
            if (!ok) { errOut = "pawn slice solve failed: " + name; return false; }
            sliceExpand127[sid] = solved->dtcExpand127 ? 1 : 0;

            if (!dtcFiles[sid].write_from_ram(pfx + ".dtc", sn, solved->dtc[0].data(), solved->dtc[1].data(), 2, sThreads) ||
                (!repRules && !dtmFiles[sid].write_from_ram(pfx + ".dtm", sn, solved->dtm[0].data(), solved->dtm[1].data(), 2, sThreads)) ||
                !validFiles[sid].write(pfx + ".val", sn, sValid[0].data(), sValid[1].data(), sThreads)) {
                errOut = "pawn slice temp write failed: " + name;
                return false;
            }
            // Item 1: immediately release `solved` unless it's the single last slice handed straight into next layer!
            if (keepInHand) {
                lastSolved = std::move(solved);
                lastSid = sid;
            }
            // `solved` (and `sValid`) freed right here before the next slice in layer P starts!
        }

        // Evict progress == P + 1 completely BEFORE populating progress == P!
        childStore.clear();

        if (prog > 0) {
            if (useDiskCache) {
                for (int sid : layerSids) {
                    const SliceTempFile* dtmF = repRules ? nullptr : &dtmFiles[sid];
                    childStore.add_disk(sid, &dtcFiles[sid], dtmF, sliceExpand127[sid] != 0);
                }
            } else {
                for (int sid : layerSids) {
                    if (sid == lastSid && lastSolved) {
                        childStore.add_ram(sid, std::move(lastSolved));
                        continue;
                    }
                    auto reloaded = std::make_shared<SolvedSliceRam>();
                    reloaded->dtcExpand127 = (sliceExpand127[sid] != 0);
                    const int rThreads = (int)std::min<uint64_t>((uint64_t)threads, (allGeoms[sid].count + 1023) / 1024);
                    if (!dtcFiles[sid].read_to_ram(reloaded->dtc, 2, rThreads) ||
                        (!repRules && !dtmFiles[sid].read_to_ram(reloaded->dtm, 2, rThreads))) {
                        errOut = "pawn slice reload failed: " + name;
                        return false;
                    }
                    childStore.add_ram(sid, std::move(reloaded));
                }
            }
        }
    }
    childStore.clear();
    prof_mark(repRules ? "slice:dtc" : "slice:solve");

    // -----------------------------------------------------------------------
    // Streaming sequential merge -> stats + .lzw + .lzdtc + .lzdtm
    // -----------------------------------------------------------------------
    const uint32_t auxKey = material_aux(sig);
    const uint16_t distMask = globalExpand127 ? 0x1FFu : (repRules ? 0x3FFu : 0x7FFu);

    const std::vector<size_t> wdlStrides = compute_wdl_byte_strides(cfg);
    const std::vector<size_t> u16Strides = genCfg.packInvalidDist ? compute_u16_strides(cfg) : std::vector<size_t>{};

    // Pass 1: Merge DTC + valid -> compute dtcStat and stream-compress `.lzw` directly
    // (ZERO raw uncompressed WDL temp files written to disk!).
    StatBlock dtcStat;
    bool dtcEmpty[2] = {true, true};
    std::string validTmpPath[2];
    FILE* validTmpF[2] = {nullptr, nullptr};

    LzwStreamWriter lzwWriter;
    if (!lzwWriter.init("sjk/" + name + ".lzw", count, streamCount, auxKey, threads, &wdlStrides, genCfg.lzwFast)) {
        errOut = "pawn slice init .lzw writer failed"; return false;
    }
    if (keepWdl) {
        const size_t wdlBytes = (size_t)((count + 3) / 4);
        for (unsigned s = 0; s < streamCount; ++s) { wdlOut[s].clear(); wdlOut[s].reserve(wdlBytes); }
        if (sym) wdlOut[1].clear();
    }

    // For repetition-rule tables, collect compact 1-bit valid + 2-bit WDL (0.75 B/idx
    // total, or 0.375 B/idx symmetric) during Pass 1 ONLY when needed (Phase 2 DTM or
    // packInvalidDist), so --no-dtm slice skips the global WDL/valid planes entirely.
    const bool needGlobalWdl = repRules && needDtm;
    const bool needGlobalValid = repRules && (needDtm || genCfg.packInvalidDist);
    LargeBuf<uint8_t> gValid[2], gWdl[2];
    if (needGlobalValid || needGlobalWdl) {
        const size_t vBytes = (size_t)((count + 7) / 8);
        const size_t wBytes = (size_t)((count + 3) / 4);
        for (unsigned s = 0; s < streamCount; ++s) {
            if ((needGlobalValid && !gValid[s].allocate(vBytes, true)) ||
                (needGlobalWdl && !gWdl[s].allocate(wBytes, true))) {
                errOut = "OOM pawn slice global valid/wdl"; return false;
            }
        }
    }

    for (unsigned s = 0; s < 2; ++s) {
        // Load valid bitmaps per active black slice on the fly while streaming DTC.
        SliceStreamMerger dtcMerger(part, dtcFiles, s);
        const bool writeWdlStream = (s < streamCount);
        if (writeWdlStream) {
            if (!lzwWriter.begin_stream(s)) { errOut = "pawn slice begin .lzw stream failed"; return false; }
            if (genCfg.packInvalidDist && !repRules) {
                validTmpPath[s] = genCfg.tmpDir + "/ps_" + name + ".val" + char('0' + s);
                validTmpF[s] = std::fopen(validTmpPath[s].c_str(), "wb");
                if (!validTmpF[s]) { errOut = "open valid tmp failed"; return false; }
            }
        }
        int curBi = -1;
        std::vector<std::vector<uint8_t>> valBm(part.redSlices.size());
        std::vector<uint64_t> valPos(part.num_slices(), 0);
        std::vector<uint16_t> runDtc((size_t)part.stride4);
        std::vector<uint8_t> wdlBuf, valOutBuf;
        wdlBuf.reserve(65536);
        if (validTmpF[s]) valOutBuf.reserve(65536);
        uint8_t wdlByte = 0, valByte = 0;
        int wdlShift = 0, valBit = 0;
        uint8_t* gValidPtr = (needGlobalValid && writeWdlStream) ? gValid[s].data() : nullptr;
        uint8_t* gWdlPtr = (needGlobalWdl && writeWdlStream) ? gWdl[s].data() : nullptr;

        uint64_t gi = 0;
        uint16_t maxD = 0;
        uint64_t maxIdx = 0;

        auto flush_wdl_buf = [&]() -> bool {
            if (wdlBuf.empty()) return true;
            if (!lzwWriter.push_bytes(s, wdlBuf.data(), wdlBuf.size())) return false;
            if (keepWdl) {
                for (uint8_t b : wdlBuf) wdlOut[s].push_back(strip_wdl_dontcare(b));
            }
            wdlBuf.clear();
            return true;
        };

        for (uint64_t r9 = 0; r9 < part.radix9; ++r9) {
            const int bi = part.blackSliceOf[(size_t)r9];
            if (bi != curBi) {
                curBi = bi;
                for (size_t ri = 0; ri < part.redSlices.size(); ++ri) {
                    validFiles[part.slice_id((int)ri, bi)].read_stream(s, valBm[ri], threads);
                }
            }
            for (uint64_t mid = 0; mid < part.midCount; ++mid) {
                for (uint64_t r4 = 0; r4 < part.radix4; ++r4) {
                    const int ri = part.redSliceOf[(size_t)r4];
                    const int sid = part.slice_id(ri, bi);
                    if (!dtcMerger.read_next(runDtc.data(), (size_t)part.stride4)) {
                        errOut = "slice dtc merge read failed"; return false;
                    }
                    const uint8_t* vbm = valBm[ri].data();
                    uint64_t& vp = valPos[sid];
                    for (uint64_t k = 0; k < part.stride4; ++k, ++gi, ++vp) {
                        const uint16_t raw = runDtc[(size_t)k];
                        if (raw) dtcEmpty[s] = false;
                        uint8_t w = 0;
                        const bool isVal = bm_get(vbm, vp);
                        if (!isVal) {
                            ++dtcStat.invalidCount[s];
                            w = 3u; // mark illegal slot as don't-care for P0/P1 packing
                        } else {
                            const uint16_t d = (uint16_t)(raw & distMask);
                            if (d && !(d & 1u)) {
                                w = 2;
                                ++dtcStat.longwinCount[s];
                                if (d > maxD) { maxD = d; maxIdx = gi; }
                            } else if (d) {
                                w = 1;
                                ++dtcStat.normalCount[s];
                            } else {
                                ++dtcStat.zeroCount[s];
                            }
                        }
                        if (writeWdlStream) {
                            if (gValidPtr && isVal) {
                                bm_set(gValidPtr, gi);
                                if (gWdlPtr && w) gWdlPtr[gi >> 2] |= (uint8_t)(w << ((gi & 3) * 2));
                            }
                            wdlByte |= (uint8_t)(w << wdlShift);
                            wdlShift += 2;
                            if (wdlShift == 8) {
                                wdlBuf.push_back(wdlByte);
                                wdlByte = 0; wdlShift = 0;
                                if (wdlBuf.size() >= 65536) {
                                    if (!flush_wdl_buf()) { errOut = "pawn slice stream .lzw failed"; return false; }
                                }
                            }
                            if (validTmpF[s]) {
                                if (isVal) valByte |= (uint8_t)(1u << valBit);
                                if (++valBit == 8) {
                                    valOutBuf.push_back(valByte);
                                    valByte = 0; valBit = 0;
                                    if (valOutBuf.size() >= 65536) {
                                        std::fwrite(valOutBuf.data(), 1, valOutBuf.size(), validTmpF[s]);
                                        valOutBuf.clear();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (writeWdlStream) {
            if (wdlShift > 0) {
                while (wdlShift < 8) { wdlByte |= (uint8_t)(3u << wdlShift); wdlShift += 2; }
                wdlBuf.push_back(wdlByte);
            }
            if (!flush_wdl_buf() || !lzwWriter.end_stream(s, wdl_constant_from_stats(dtcStat, s))) {
                errOut = "pawn slice finalize .lzw stream failed"; return false;
            }
            if (validTmpF[s]) {
                if (valBit > 0) valOutBuf.push_back(valByte);
                if (!valOutBuf.empty()) std::fwrite(valOutBuf.data(), 1, valOutBuf.size(), validTmpF[s]);
                std::fclose(validTmpF[s]);
                validTmpF[s] = nullptr;
            }
        }
        dtcStat.maxDistance[s] = (uint16_t)(maxD && !(sym && s == 1) ? maxD - 1 : maxD);
        dtcStat.maxIdx[s] = maxIdx;
        if (maxD && !(sym && s == 1)) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx, p);
            dtcStat.text[s] = format_info_board_text(p.board, (int)s);
        }
    }
    dtcStat.sideFlag[0] = dtcStat.sideFlag[1] = globalDtcLoop;

    if (!lzwWriter.finish()) { errOut = "pawn slice write .lzw failed"; return false; }

    FILE* validReadF[2] = {nullptr, nullptr};
    std::mutex validReadMtx;
    if (genCfg.packInvalidDist && !repRules) {
        for (unsigned s = 0; s < streamCount; ++s)
            validReadF[s] = std::fopen(validTmpPath[s].c_str(), "rb");
    }
    auto make_valid_prod = [&]() -> ValidBitsProducer {
        if (!genCfg.packInvalidDist) return nullptr;
        if (repRules) {
            return [&](unsigned s, uint32_t b, uint8_t* validDst, size_t nEntries) {
                constexpr uint64_t kWordsPerBlk = 0x100000 / sizeof(uint16_t);
                const uint64_t vByteOff = (uint64_t(b) * kWordsPerBlk) >> 3;
                const size_t vBytes = (nEntries + 7) / 8;
                std::memcpy(validDst, gValid[s].data() + vByteOff, vBytes);
            };
        }
        return [&](unsigned s, uint32_t b, uint8_t* validDst, size_t nEntries) {
            constexpr uint64_t kWordsPerBlk = 0x100000 / sizeof(uint16_t);
            const uint64_t vByteOff = (uint64_t(b) * kWordsPerBlk) >> 3;
            const size_t vBytes = (nEntries + 7) / 8;
            std::lock_guard<std::mutex> lk(validReadMtx);
            xq_fseek64(validReadF[s], (int64_t)vByteOff, SEEK_SET);
            std::fread(validDst, 1, vBytes, validReadF[s]);
        };
    };

    // Stream `.lzdtc` directly from sequential slice merger (note: write_lzdt_stream calls
    // producer in parallel per batch, so we pre-fill a batch via one sequential merger!)
    if (genCfg.saveDtc) {
        std::unique_ptr<SliceStreamMerger> mergers[2];
        for (unsigned s = 0; s < streamCount; ++s)
            mergers[s].reset(new SliceStreamMerger(part, dtcFiles, s));
        std::mutex mMtx;
        uint32_t nextExpected[2] = {0, 0};
        // Small staging map for out-of-order parallel worker requests within a batch
        std::map<uint64_t, std::vector<uint8_t>> staged;
        constexpr size_t kBlkBytes = 0x100000;
        const uint64_t liveDtcBytes = deps.ram_used_bytes()
            + (gValid[0].empty() ? 0ull : ((count + 7) / 8) * streamCount)
            + (gWdl[0].empty() ? 0ull : ((count + 3) / 4) * streamCount)
            + uint64_t(part.redSlices.size()) * (32ull << 10)
            + uint64_t(streamCount) * part.stride4 * sizeof(uint16_t);
        const uint64_t dtcCompBudget = calc_compress_mem_budget(totalBytes, liveDtcBytes);
        const bool ok = write_lzdt_stream(
            "cjk/" + name + ".lzdtc", 0xB19122DEu, count, streamCount, dtcEmpty,
            [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                std::lock_guard<std::mutex> lk(mMtx);
                const uint64_t key = (uint64_t(s) << 32) | b;
                auto it = staged.find(key);
                if (it != staged.end()) {
                    std::memcpy(dst, it->second.data(), len);
                    staged.erase(it);
                    return;
                }
                while (nextExpected[s] < b) {
                    const uint32_t nb = nextExpected[s]++;
                    const uint64_t totalB = count * sizeof(uint16_t);
                    const size_t nlen = (size_t)std::min<uint64_t>(kBlkBytes, totalB - uint64_t(nb) * kBlkBytes);
                    std::vector<uint8_t> tmp(nlen);
                    mergers[s]->read_next(reinterpret_cast<uint16_t*>(tmp.data()), nlen / 2);
                    staged[(uint64_t(s) << 32) | nb] = std::move(tmp);
                }
                ++nextExpected[s];
                mergers[s]->read_next(reinterpret_cast<uint16_t*>(dst), len / 2);
            },
            auxKey, threads, globalExpand127 ? 1 : 0,
            make_valid_prod(), genCfg.packInvalidDist ? &u16Strides : nullptr,
            dtcCompBudget);
        if (!ok || !write_file_simple("cjk/" + name + ".info", build_stat_block(dtcStat))) {
            for (unsigned s = 0; s < streamCount; ++s) {
                if (validReadF[s]) std::fclose(validReadF[s]);
                if (!validTmpPath[s].empty()) std::remove(validTmpPath[s].c_str());
            }
            errOut = "pawn slice write .lzdtc failed"; return false;
        }
    }
    // Remove DTC slice temp files immediately!
    for (auto& f : dtcFiles) f.remove_file();

    // ---- Phase 2 (Repetition-Rule Tables): Exact Global 18.2 Repetition DTM ----
    // Uses ONLY compact gValid + gWdl (0.75 B/idx, or 0.375 B/idx symmetric) + u16 DTM
    // plane so cross-slice check/chase entry paths and layer-synchronized refinement are
    // 100% byte-identical to Backend A and GenNewTb 18.2!
    if (repRules) {
        for (auto& vf : validFiles) vf.remove_file();
        prof_mark("slice:dtc-write");

        if (!genCfg.want_dtm() && parentRefs == 0) {
            gWdl[0].reset(); gWdl[1].reset();
            gValid[0].reset(); gValid[1].reset();
            return true;
        }

        const int kStreams = sym ? 1 : 2;
        const int dtmThreads = (int)std::min<uint64_t>((uint64_t)threads, (count + 1023) / 1024);
        RetroLayout dtmLayout(cfg, sym);

        // Fold gValid into gWdl (code 3 = invalid) and free gValid BEFORE allocating dtm[0..1]
        // when packInvalidDist is off (saves 0.25*N = ~11.8 GiB on KABCCKBPP!).
        const bool foldedValid = !genCfg.packInvalidDist;
        if (foldedValid) {
            for (int s = 0; s < kStreams; ++s) {
                const uint8_t* vArr = gValid[s].data();
                uint8_t* wArr = gWdl[s].data();
                fast_parallel_for(0, count, 4096, dtmThreads, [&](uint64_t lo, uint64_t hi) {
                    for (uint64_t i = lo; i < hi; ++i) {
                        if (!bm_get(vArr, i)) wArr[i >> 2] |= (uint8_t)(3u << ((i & 3) * 2));
                    }
                });
            }
            gValid[0].reset();
            gValid[1].reset();
        }

        LargeBuf<uint16_t> dtm[2];
        for (int s = 0; s < kStreams; ++s) {
            if (!dtm[s].allocate((size_t)count, true)) {
                errOut = "OOM pawn slice repetition DTM: " + name; return false;
            }
        }
        auto fastCap = [&](uint8_t piece, int childStream,
                           const RetroLayout::Position& pos, int from, int to) -> uint16_t {
            const auto& ct = capTargets[piece];
            if (ct.isKing) return 1;
            if (!ct.dep) return 0xFFFFu;
            return deps.probe_capture(*ct.dep, childStream, ct.flipped, dtmLayout, pos, from, to);
        };
        auto boardCap = [&](uint8_t piece, int childStream, const Board& childBoard) -> uint16_t {
            const auto& ct = capTargets[piece];
            if (ct.isKing) return 1;
            if (!ct.dep) return 0xFFFFu;
            return deps.probe_board(*ct.dep, childStream, ct.flipped, childBoard);
        };
        auto isValidFn = [&](int s, uint64_t i) -> bool {
            if (foldedValid) return ((gWdl[s][i >> 2] >> ((i & 3) * 2)) & 3u) != 3u;
            return bm_get(gValid[s].data(), i);
        };
        auto wdlClassFn = [&](int s, uint64_t i) -> uint8_t {
            return (uint8_t)((gWdl[s][i >> 2] >> ((i & 3) * 2)) & 3u);
        };

        const uint64_t bmBytes = (count + 7) / 8;
        const uint64_t stage5TableBytes =
            count * sizeof(uint16_t) * kStreams +
            ((count + 3) / 4) * kStreams +
            (foldedValid ? 0ull : bmBytes * kStreams) +
            bmBytes * (uint64_t)(kStreams + 2);
        const uint64_t remDegBudget = calc_rep_dtm_remdeg_budget(
            solveBudget, totalBytes, deps.ram_used_bytes(), stage5TableBytes);
        if (!seed_repetition_dtm_from_wdl_fn(dtmLayout, isValidFn, wdlClassFn, dtm, sym,
                                             genCfg.thinkDoubleChase, fastCap, dtmThreads, remDegBudget)) {
            errOut = "pawn slice repetition DTM seed failed: " + name; return false;
        }
        gWdl[0].reset(); gWdl[1].reset();
        prof_mark("slice:dtm-seed");

        uint16_t* dtmPtrs[2] = {dtm[0].data(), sym ? nullptr : dtm[1].data()};
        if (!refine_repetition_dtm_fast(dtmLayout, dtmPtrs, sym, genCfg.thinkDoubleChase, boardCap, dtmThreads)) {
            errOut = "pawn slice repetition DTM refine failed: " + name; return false;
        }
        prof_mark("slice:dtm-ref");

        if (!foldedValid) {
            fast_parallel_for(0, count, 4096, dtmThreads, [&](uint64_t lo, uint64_t hi) {
                for (int s = 0; s < kStreams; ++s)
                    for (uint64_t i = lo; i < hi; ++i)
                        dtm[s][i] = bm_get(gValid[s].data(), i) ? (dtm[s][i] & (kDtmWin | kDtmPly)) : 0u;
            });
        }

        StatBlock dtmStat;
        for (int s = 0; s < 2; ++s) {
            struct Partial { uint64_t lw = 0, norm = 0, zero = 0, inv = 0; uint16_t maxD = 0; uint64_t maxIdx = 0; };
            std::vector<Partial> parts(dtmThreads);
            const uint64_t nChunks = (count + 4095) / 4096;
            std::atomic<uint64_t> next{0};
            const bool deriveFlip = sym && s == 1;
            const uint8_t* vArr = foldedValid ? nullptr : gValid[deriveFlip ? 0 : s].data();
            const uint16_t* dArr = dtm[deriveFlip ? 0 : s].data();
            parallel_workers(dtmThreads, [&](int tid) {
                auto& P = parts[tid];
                for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                    const uint64_t lo = c * 4096;
                    const uint64_t hi = std::min(count, lo + 4096);
                    for (uint64_t i = lo; i < hi; ++i) {
                        const uint64_t src = deriveFlip ? dtmLayout.flip_index(i) : i;
                        const uint16_t raw = dArr[src];
                        if (foldedValid ? (raw == 0xFFFFu) : !bm_get(vArr, src)) { ++P.inv; continue; }
                        const uint16_t cv = foldedValid ? (raw & (kDtmWin | kDtmPly)) : raw;
                        if (cv == 0) { ++P.zero; continue; }
                        const uint16_t d = (uint16_t)(cv & 0x7FFu);
                        if (cv & 0x800u) {
                            ++P.lw;
                            if (d > P.maxD || (d == P.maxD && i < P.maxIdx)) { P.maxD = d; P.maxIdx = i; }
                        } else ++P.norm;
                    }
                }
            });
            uint16_t maxD = 0; uint64_t maxIdx = 0;
            for (const auto& P : parts) {
                dtmStat.longwinCount[s] += P.lw; dtmStat.normalCount[s] += P.norm;
                dtmStat.zeroCount[s] += P.zero; dtmStat.invalidCount[s] += P.inv;
                if (P.maxD > maxD || (P.maxD == maxD && P.maxD > 0 && P.maxIdx < maxIdx)) {
                    maxD = P.maxD; maxIdx = P.maxIdx;
                }
            }
            dtmStat.maxDistance[s] = maxD;
            dtmStat.maxIdx[s] = maxIdx;
            if (maxD) {
                RetroLayout::Position p; dtmLayout.decode<false>(maxIdx, p);
                dtmStat.text[s] = format_info_board_text(p.board, s);
            }
        }
        if (foldedValid) {
            fast_parallel_for(0, count, 4096, dtmThreads, [&](uint64_t lo, uint64_t hi) {
                for (int s = 0; s < kStreams; ++s)
                    for (uint64_t i = lo; i < hi; ++i)
                        dtm[s][i] = (dtm[s][i] == 0xFFFFu) ? 0u : (dtm[s][i] & (kDtmWin | kDtmPly));
            });
        } else if (!genCfg.packInvalidDist) {
            gValid[0].reset(); gValid[1].reset();
        }

        const std::string dtmPath = "dtm/" + name + ".lzdtm";
        bool dtmEmpty[2] = {true, true};
        for (unsigned s = 0; s < streamCount; ++s) {
            const uint16_t* p = dtm[s].data();
            for (uint64_t i = 0; i < count; ++i) if (p[i]) { dtmEmpty[s] = false; break; }
        }
        constexpr size_t kLzdtBlock = 0x100000;
        const uint64_t liveRepDtmBytes = deps.ram_used_bytes()
            + count * sizeof(uint16_t) * kStreams
            + (gValid[0].empty() ? 0ull : ((count + 7) / 8) * kStreams);
        const uint64_t repDtmCompBudget = calc_compress_mem_budget(totalBytes, liveRepDtmBytes);
        if (!write_lzdt_stream(
                dtmPath, 0xC7B382A6u, count, streamCount, dtmEmpty,
                [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(dtm[s].data());
                    std::memcpy(dst, base + uint64_t(b) * kLzdtBlock, len);
                },
                auxKey, genCfg.threads, 0,
                make_valid_prod(), genCfg.packInvalidDist ? &u16Strides : nullptr,
                repDtmCompBudget) ||
            !write_file_simple("dtm/" + name + ".info", build_stat_block(dtmStat))) {
            errOut = "pawn slice rep write .lzdtm failed: " + name; return false;
        }
        gValid[0].reset(); gValid[1].reset();
        deps.register_disk_path(pack_material_key(sig), dtmPath);
        deps.store_from_ram(sig, sym, cfg, dtm, parentRefs, genCfg.threads);
        return true;
    }

    // Pass 2 (Non-Repetition Tables): DTM stats + stream `.lzdtm`
    StatBlock dtmStat;
    bool dtmEmpty[2] = {true, true};
    for (unsigned s = 0; s < 2; ++s) {
        SliceStreamMerger dtmMerger(part, dtmFiles, s);
        int curBi = -1;
        std::vector<std::vector<uint8_t>> valBm(part.redSlices.size());
        std::vector<uint64_t> valPos(part.num_slices(), 0);
        std::vector<uint16_t> runDtm((size_t)part.stride4);
        uint64_t gi = 0, maxIdx = 0;
        uint16_t maxD = 0;
        for (uint64_t r9 = 0; r9 < part.radix9; ++r9) {
            const int bi = part.blackSliceOf[(size_t)r9];
            if (bi != curBi) {
                curBi = bi;
                for (size_t ri = 0; ri < part.redSlices.size(); ++ri) {
                    validFiles[part.slice_id((int)ri, bi)].read_stream(s, valBm[ri], threads);
                }
            }
            for (uint64_t mid = 0; mid < part.midCount; ++mid) {
                for (uint64_t r4 = 0; r4 < part.radix4; ++r4) {
                    const int ri = part.redSliceOf[(size_t)r4];
                    const int sid = part.slice_id(ri, bi);
                    if (!dtmMerger.read_next(runDtm.data(), (size_t)part.stride4)) {
                        errOut = "slice dtm merge read failed"; return false;
                    }
                    const uint8_t* vbm = valBm[ri].data();
                    uint64_t& vp = valPos[sid];
                    for (uint64_t k = 0; k < part.stride4; ++k, ++gi, ++vp) {
                        const uint16_t cval = runDtm[(size_t)k];
                        if (cval) dtmEmpty[s] = false;
                        if (!bm_get(vbm, vp)) { ++dtmStat.invalidCount[s]; continue; }
                        if (cval == 0) { ++dtmStat.zeroCount[s]; continue; }
                        const uint16_t d = (uint16_t)(cval & 0x7FFu);
                        if (cval & 0x800u) {
                            ++dtmStat.longwinCount[s];
                            if (d > maxD) { maxD = d; maxIdx = gi; }
                        } else {
                            ++dtmStat.normalCount[s];
                        }
                    }
                }
            }
        }
        dtmStat.maxDistance[s] = maxD;
        dtmStat.maxIdx[s] = maxIdx;
        if (maxD) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx, p);
            dtmStat.text[s] = format_info_board_text(p.board, (int)s);
        }
    }
    for (auto& vf : validFiles) vf.remove_file();

    const std::string dtmPath = "dtm/" + name + ".lzdtm";
    {
        std::unique_ptr<SliceStreamMerger> mergers[2];
        for (unsigned s = 0; s < streamCount; ++s)
            mergers[s].reset(new SliceStreamMerger(part, dtmFiles, s));
        std::mutex mMtx;
        uint32_t nextExpected[2] = {0, 0};
        std::map<uint64_t, std::vector<uint8_t>> staged;
        constexpr size_t kBlkBytes = 0x100000;
        const uint64_t liveDtmBytes = deps.ram_used_bytes()
            + uint64_t(part.redSlices.size()) * (32ull << 10)
            + uint64_t(streamCount) * part.stride4 * sizeof(uint16_t);
        const uint64_t dtmCompBudget = calc_compress_mem_budget(totalBytes, liveDtmBytes);
        const bool ok = write_lzdt_stream(
            dtmPath, 0xC7B382A6u, count, streamCount, dtmEmpty,
            [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                std::lock_guard<std::mutex> lk(mMtx);
                const uint64_t key = (uint64_t(s) << 32) | b;
                auto it = staged.find(key);
                if (it != staged.end()) {
                    std::memcpy(dst, it->second.data(), len);
                    staged.erase(it);
                    return;
                }
                while (nextExpected[s] < b) {
                    const uint32_t nb = nextExpected[s]++;
                    const uint64_t totalB = count * sizeof(uint16_t);
                    const size_t nlen = (size_t)std::min<uint64_t>(kBlkBytes, totalB - uint64_t(nb) * kBlkBytes);
                    std::vector<uint8_t> tmp(nlen);
                    mergers[s]->read_next(reinterpret_cast<uint16_t*>(tmp.data()), nlen / 2);
                    staged[(uint64_t(s) << 32) | nb] = std::move(tmp);
                }
                ++nextExpected[s];
                mergers[s]->read_next(reinterpret_cast<uint16_t*>(dst), len / 2);
            },
            auxKey, threads, 0,
            make_valid_prod(), genCfg.packInvalidDist ? &u16Strides : nullptr,
            dtmCompBudget);
        for (unsigned s = 0; s < streamCount; ++s) {
            if (validReadF[s]) std::fclose(validReadF[s]);
            if (!validTmpPath[s].empty()) std::remove(validTmpPath[s].c_str());
        }
        if (!ok || !write_file_simple("dtm/" + name + ".info", build_stat_block(dtmStat))) {
            errOut = "pawn slice write .lzdtm failed"; return false;
        }
    }
    for (auto& f : dtmFiles) f.remove_file();

    // Register finished table in DepStore (reloads into RAM or LZ4 cache if parentRefs > 0).
    deps.store_from_lzdtm_file(sig, sym, cfg, dtmPath, parentRefs, threads);
    return true;
}

} // namespace xq
