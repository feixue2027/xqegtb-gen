// solver_bitmap.cpp - see solver_bitmap.h
#include "solver_bitmap.h"
#include "dtm_repetition.h"
#include "invalid_pack.h"
#include "lz4.h"
#include "thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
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
inline void bm_atomic_clear(std::atomic<uint8_t>* bm, uint64_t i) {
    const uint8_t mask = (uint8_t)~(1u << (i & 7));
    bm[i >> 3].fetch_and(mask, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Buffered compressed disk index bucket (for capture-win seeds & delayed losses).
// Keeps small buckets in RAM; spills sorted gap-varint + LZ4 chunks when > 64 KiB
// (~3-6x smaller temp disk footprint & I/O on large tables).
// ---------------------------------------------------------------------------
class DiskIndexBucket {
    static constexpr size_t kRamCap = 16384; // 16384 u64s = 128 KiB before spilling
    struct ChunkHdr {
        uint32_t nItems;
        uint32_t rawBytes;
        uint32_t compBytes; // 0 => raw varint bytes
    };
    std::vector<uint64_t> ram_;
    std::vector<uint8_t> varScratch_;
    std::string path_;
    FILE* f_ = nullptr;
    uint64_t total_ = 0;

    static inline uint8_t* put_varint_fast(uint8_t* p, uint64_t v) {
        while (v >= 0x80u) { *p++ = (uint8_t)((v & 0x7Fu) | 0x80u); v >>= 7; }
        *p++ = (uint8_t)v;
        return p;
    }
    static inline uint64_t get_varint(const uint8_t*& p, const uint8_t* end) {
        if (p >= end) return 0;
        const uint8_t b0 = *p++;
        if ((b0 & 0x80u) == 0) return b0;
        uint64_t v = b0 & 0x7Fu;
        unsigned shift = 7;
        while (p < end) {
            const uint8_t b = *p++;
            v |= uint64_t(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) break;
            shift += 7;
        }
        return v;
    }

    void spill() {
        if (ram_.empty() || path_.empty()) return;
        if (!f_) f_ = std::fopen(path_.c_str(), "w+b");
        if (!f_) return;
        std::sort(ram_.begin(), ram_.end());
        const size_t n = size_t(std::unique(ram_.begin(), ram_.end()) - ram_.begin());
        varScratch_.resize(n * 10 + 16);
        uint8_t* p = varScratch_.data();
        uint64_t prev = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t v = ram_[i];
            p = put_varint_fast(p, v - prev);
            prev = v;
        }
        const size_t vBytes = size_t(p - varScratch_.data());
        const ChunkHdr hdr{(uint32_t)n, (uint32_t)vBytes, 0u};
        std::fwrite(&hdr, sizeof(hdr), 1, f_);
        std::fwrite(varScratch_.data(), 1, vBytes, f_);
        ram_.clear();
    }

public:
    DiskIndexBucket() = default;
    ~DiskIndexBucket() { reset(); }

    void set_path(const std::string& p) { path_ = p; }

    void push_batch(const uint64_t* data, size_t n) {
        if (n == 0) return;
        total_ += n;
        size_t off = 0;
        while (off < n) {
            const size_t space = (ram_.size() < kRamCap) ? (kRamCap - ram_.size()) : 0;
            if (space == 0 && !path_.empty()) {
                spill();
                continue;
            }
            const size_t take = space ? std::min(n - off, space) : (n - off);
            ram_.insert(ram_.end(), data + off, data + off + take);
            off += take;
            if (ram_.size() >= kRamCap && !path_.empty()) spill();
        }
    }

    uint64_t size() const { return total_; }
    bool empty() const { return total_ == 0; }

    // Stream all indices in this bucket to `fn(uint64_t idx)` and immediately free/delete!
    template<class Fn>
    void consume(Fn&& fn) {
        if (f_) {
            std::fflush(f_);
            xq_fseek64(f_, 0, SEEK_SET);
            std::vector<uint8_t> cbuf, rbuf;
            for (;;) {
                ChunkHdr hdr{};
                if (std::fread(&hdr, sizeof(hdr), 1, f_) != 1) break;
                const uint8_t* payload = nullptr;
                if (hdr.compBytes > 0) {
                    cbuf.resize(hdr.compBytes);
                    if (std::fread(cbuf.data(), 1, hdr.compBytes, f_) != hdr.compBytes) break;
                    rbuf.resize(hdr.rawBytes);
                    if (!lz4_fast_decompress(cbuf.data(), hdr.compBytes, rbuf.data(), hdr.rawBytes)) break;
                    payload = rbuf.data();
                } else {
                    rbuf.resize(hdr.rawBytes);
                    if (std::fread(rbuf.data(), 1, hdr.rawBytes, f_) != hdr.rawBytes) break;
                    payload = rbuf.data();
                }
                const uint8_t* p = payload;
                const uint8_t* end = payload + hdr.rawBytes;
                uint64_t cur = 0;
                for (uint32_t i = 0; i < hdr.nItems; ++i) {
                    cur += get_varint(p, end);
                    fn(cur);
                }
            }
        }
        for (uint64_t v : ram_) fn(v);
        reset();
    }

    void reset() {
        ram_.clear();
        ram_.shrink_to_fit();
        varScratch_.clear();
        varScratch_.shrink_to_fit();
        if (f_) {
            std::fclose(f_);
            f_ = nullptr;
            if (!path_.empty()) std::remove(path_.c_str());
        }
        total_ = 0;
    }
};

// ---------------------------------------------------------------------------
// Sorted gap-varint delta file on disk (stores strictly ascending indices for
// one settled (stream, distance/code) layer at ~1-2 bytes per index!).
// ---------------------------------------------------------------------------
struct DeltaLayer {
    uint16_t code = 0;          // final u16 output code for all indices in this layer
    uint64_t count = 0;
    std::string path;
    bool created = false;
    // Small layers (< 16 KiB encoded) stay in RAM to avoid creating hundreds of tiny files!
    std::vector<uint8_t> inlineBytes;

    ~DeltaLayer() { remove_file(); }
    void remove_file() {
        inlineBytes.clear();
        inlineBytes.shrink_to_fit();
        if (created && !path.empty()) { std::remove(path.c_str()); created = false; }
    }

    static inline void put_varint(std::vector<uint8_t>& buf, uint64_t v) {
        while (v >= 0x80u) { buf.push_back((uint8_t)((v & 0x7Fu) | 0x80u)); v >>= 7; }
        buf.push_back((uint8_t)v);
    }

    // Write all set bits in bitmap `bm` (filtered by `isWin` against `winBm`) in
    // strictly ascending order using 64-bit word scan + ctz64!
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

    // Write from an explicitly sorted vector of indices (used by adjudication loop).
    bool write_from_sorted(const std::string& p, uint16_t outCode, const std::vector<uint64_t>& idxs) {
        code = outCode;
        path = p;
        count = idxs.size();
        if (idxs.empty()) return true;
        std::vector<uint8_t> buf;
        buf.reserve(std::min<size_t>(idxs.size() * 2 + 16, 65536));
        FILE* f = nullptr;
        uint64_t prev = 0;
        for (size_t k = 0; k < idxs.size(); ++k) {
            const uint64_t delta = (k == 0) ? idxs[k] : (idxs[k] - prev);
            prev = idxs[k];
            put_varint(buf, delta);
            if (buf.size() >= 65536) {
                if (!f) { f = std::fopen(path.c_str(), "wb"); if (!f) return false; created = true; }
                if (std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); remove_file(); return false; }
                buf.clear();
            }
        }
        if (f) {
            if (!buf.empty() && std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) {
                std::fclose(f); remove_file(); return false;
            }
            std::fclose(f);
        } else {
            inlineBytes.swap(buf);
        }
        return true;
    }

    // Sequential cursor for streaming 1 MiB-window merge.
    struct Reader {
        const DeltaLayer* layer = nullptr;
        FILE* f = nullptr;
        std::vector<uint8_t> buf;
        size_t pos = 0, len = 0;
        uint64_t readCount = 0;
        uint64_t curIdx = UINT64_MAX;

        void open(const DeltaLayer& dl) {
            close();
            layer = &dl;
            readCount = 0;
            curIdx = UINT64_MAX;
            if (dl.count == 0) return;
            if (!dl.inlineBytes.empty()) {
                pos = 0;
                len = dl.inlineBytes.size();
                advance();
            } else if (dl.created) {
                f = std::fopen(dl.path.c_str(), "rb");
                buf.resize(8192);
                pos = 0; len = 0;
                advance();
            }
        }
        void close() {
            if (f) { std::fclose(f); f = nullptr; }
            buf.clear();
        }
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

// Streaming 1 MiB-window merger over a list of sorted DeltaLayers.
// Materializes consecutive blocks [blockIdx * 524288, ...) in O(numLayers * 8 KiB) RAM!
class DeltaStreamMerger {
    std::vector<DeltaLayer::Reader> readers_;
    std::vector<uint16_t> codes_;

public:
    explicit DeltaStreamMerger(const std::vector<std::unique_ptr<DeltaLayer>>& layers) {
        readers_.reserve(layers.size());
        codes_.reserve(layers.size());
        for (const auto& l : layers) {
            if (!l || l->count == 0) continue;
            readers_.emplace_back();
            readers_.back().open(*l);
            codes_.push_back(l->code);
        }
    }

    // Fill `dst[0..nEntries)` corresponding to global indices `[baseIdx, baseIdx + nEntries)`.
    // Caller must call strictly sequentially in ascending `baseIdx` order!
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

// ---------------------------------------------------------------------------
// Core Wu-Beal 4-bit Bitmap Engine (non-rep DTC / DTM and rep direct-DTC)
// Peak RAM: 3 bits/stream (packed outcome, next frontier)
//           = 1.25 B/index (2-stream) or 0.625 B/index (symmetric 1-stream).
// ---------------------------------------------------------------------------
template<bool SingleStream>
bool wu_beal_solve(const RetroLayout& layout,
                   const CaptureTarget capTargets[16], DepStore& deps,
                   const std::string& tmpPrefix,
                   bool forDtm, bool isRepDtc, int threads,
                   LargeBuf<std::atomic<uint8_t>> (&valid)[2], bool buildValid,
                   LargeBuf<std::atomic<uint8_t>> (&win)[2],
                   LargeBuf<std::atomic<uint8_t>> (&loss)[2],
                   std::vector<std::unique_ptr<DeltaLayer>> (&deltasOut)[2],
                   uint32_t* maxDirectOut,
                   std::string& errOut) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const uint64_t count = layout.count;
    const size_t bmBytes = (size_t)((count + 7) / 8);

    LargeBuf<std::atomic<uint8_t>> frontierBits[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        if (!win[s].allocate(bmBytes, false) || !loss[s].allocate(bmBytes, false)) {
            errOut = "OOM wu-beal bitmaps";
            return false;
        }
        // Two outcome bits encode unknown (00), win, loss, and illegal (11).
        fast_parallel_for(0, bmBytes, 4096, threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) {
                const uint8_t illegal = buildValid ? uint8_t(0xFFu)
                    : uint8_t(~valid[s][i].load(std::memory_order_relaxed));
                win[s][i].store(illegal, std::memory_order_relaxed);
                loss[s][i].store(illegal, std::memory_order_relaxed);
            }
        });
        valid[s].reset();
        deltasOut[s].clear();
    }
    for (auto& frontier : frontierBits) {
        if (!frontier.allocate(bmBytes, true)) { errOut = "OOM bitmap frontier"; return false; }
    }

    auto mark_valid = [&](int side, uint64_t index) {
        bm_atomic_clear(win[side].data(), index);
        bm_atomic_clear(loss[side].data(), index);
    };

    auto fast_capture = [&](uint8_t piece, int childStream,
                            const RetroLayout::Position& pos, int from, int to) -> uint16_t {
        const auto& ct = capTargets[piece];
        if (ct.isKing) return 1;
        if (!ct.dep) return 0xFFFFu;
        return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
    };

    // Optional 1-bit capture-summary bitmap per stream (0.125 B/idx, freed before output valid[]):
    // - !forDtm (DTC): bit=1 iff `!blocked && shortest == 0` -> bit=0 skips candidate BEFORE decode,
    //                  bit=1 guarantees all legal captures lead to opponent win (skips capture probes!).
    // -  forDtm (DTM): bit=1 iff `!blocked && shortest == 0 && longest == 0` -> guarantees zero legal
    //                  captures (`capLongest == 0`), skipping capture probes during verification!
    LargeBuf<uint8_t> capFast[kStreams];
    bool hasCapFast = true;
    for (int s = 0; s < kStreams; ++s) {
        if (!capFast[s].allocate(bmBytes, true)) { hasCapFast = false; break; }
    }
    if (!hasCapFast) { for (int s = 0; s < kStreams; ++s) capFast[s].reset(); }

    // Per-distance seed buckets (compressed disk-spilling when > 64 KiB).
    std::vector<DiskIndexBucket> seedWin[kStreams];
    std::vector<DiskIndexBucket> seedLoss[kStreams];
    std::mutex bucketMtx[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        seedWin[s].resize(kDistance + 1);
        seedLoss[s].resize(kDistance + 1);
        for (uint32_t d = 1; d <= kDistance; ++d) {
            seedWin[s][d].set_path(tmpPrefix + "_sw" + char('0' + s) + "_" + std::to_string(d) + ".tmp");
            seedLoss[s][d].set_path(tmpPrefix + "_sl" + char('0' + s) + "_" + std::to_string(d) + ".tmp");
        }
    }

    // ---- Step 1: Seed pass (capture wins & no-quiet-move losses -> disk buckets) ----
    {
        const auto& g = retro_geo();
        std::atomic<bool> overflow{false};

        if (has_disk_capture_target(capTargets)) {
            // Batched sorted capture probing for disk-backed LZ4 dependencies!
            constexpr uint64_t kMacro = 65536;
            std::vector<BatchCaptureResolver::SlotSummary> slots(size_t(kMacro) * kStreams);
            std::vector<BatchCaptureResolver> resolvers(threads);
            for (uint64_t macroLo = 0; macroLo < count; macroLo += kMacro) {
                const uint64_t macroHi = std::min(count, macroLo + kMacro);
                const uint64_t macroLen = macroHi - macroLo;
                std::atomic<uint64_t> next{0};
                parallel_workers(threads, [&](int tid) {
                    auto& res = resolvers[tid];
                    res.clear();
                    constexpr uint64_t chunk = 1024;
                    for (uint64_t relLo; (relLo = next.fetch_add(chunk, std::memory_order_relaxed)) < macroLen;) {
                        const uint64_t relHi = std::min(macroLen, relLo + chunk);
                        for (uint64_t rel = relLo; rel < relHi; ++rel) {
                            const uint64_t i = macroLo + rel;
                            RetroLayout::Position p;
                            const bool okBoard = layout.decode<true>(i, p);
                            const auto& b = p.board;
                            const bool face = okBoard &&
                                (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                                !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                            for (int s = 0; s < kStreams; ++s) {
                                const uint32_t slotId = (uint32_t)(rel * kStreams + s);
                                auto& ss = slots[slotId];
                                ss = {};
                                if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                                    ss.invalid = 1;
                                    continue;
                                }
                                if (buildValid) mark_valid(s, i);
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
                                        if (ct.isKing) {
                                            if (!ss.shortest || 2u < ss.shortest) ss.shortest = 2u;
                                        } else if (!ct.dep) {
                                            ss.blocked = 1;
                                        } else if (ct.dep->inRam) {
                                            const uint16_t code = deps.probe_capture(*ct.dep, s ^ 1, ct.flipped, layout, p, from, to);
                                            if (code == 0 || code == kBlocked) ss.blocked = 1;
                                            else if (code & kWin) {
                                                if (forDtm) ss.longest = std::max(ss.longest, uint16_t(code & kDistance));
                                            } else {
                                                const uint16_t d = forDtm ? (uint16_t)((code & kDistance) + 1) : 2u;
                                                if (!ss.shortest || d < ss.shortest) ss.shortest = d;
                                            }
                                        } else {
                                            const bool finalFlip = ct.flipped ^ (ct.dep->symmetric && (((s ^ 1) ^ (ct.flipped ? 1 : 0)) == 1));
                                            const int finalStream = ct.dep->symmetric ? 0 : ((s ^ 1) ^ (ct.flipped ? 1 : 0));
                                            uint64_t cidx = 0;
                                            if (layout.capture_child_index(p, from, to, ct.dep->cfg, finalFlip, cidx))
                                                res.queues[cap][finalStream].push_back({slotId, cidx});
                                            else ss.blocked = 1;
                                        }
                                    } else {
                                        const uint8_t grp = (uint8_t)(s * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
                                        const uint16_t r = p.rank[grp];
                                        const auto& gr = layout.group[grp];
                                        const uint8_t* sqs = gr.sqs[r].sq;
                                        size_t slot = 0;
                                        while (slot < gr.pieceCount && sqs[slot] != from) ++slot;
                                        if (gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to] == kNoRank) ss.blocked = 1;
                                        else ss.quiet = 1;
                                    }
                                }
                            }
                        }
                    }
                });
                BatchCaptureResolver merged;
                for (int t = 0; t < threads; ++t)
                    for (int pc = 0; pc < 16; ++pc)
                        for (int st = 0; st < 2; ++st)
                            if (!resolvers[t].queues[pc][st].empty())
                                merged.queues[pc][st].insert(merged.queues[pc][st].end(),
                                                             resolvers[t].queues[pc][st].begin(),
                                                             resolvers[t].queues[pc][st].end());
                merged.resolve(capTargets, deps, forDtm, slots.data());

                for (uint64_t rel = 0; rel < macroLen; ++rel) {
                    const uint64_t i = macroLo + rel;
                    for (int s = 0; s < kStreams; ++s) {
                        const auto& ss = slots[(size_t)(rel * kStreams + s)];
                        if (ss.invalid) continue;
                        if (hasCapFast && !ss.blocked && ss.shortest == 0 && (!forDtm || ss.longest == 0))
                            bm_set(capFast[s].data(), i);
                        if (!isRepDtc && (ss.shortest > kDistance || (!ss.quiet && !ss.blocked && ss.longest == kDistance))) {
                            overflow.store(true, std::memory_order_relaxed); continue;
                        }
                        if (ss.shortest && ss.shortest <= kDistance) {
                            seedWin[s][ss.shortest].push_batch(&i, 1);
                        } else if (!ss.blocked && !ss.quiet) {
                            const uint32_t ld = (forDtm ? ss.longest : 0u) + 1u;
                            if (ld <= kDistance) seedLoss[s][ld].push_batch(&i, 1);
                        }
                    }
                }
            }
        } else {
            std::atomic<uint64_t> next{0};
            parallel_workers(threads, [&](int) {
                std::vector<std::vector<uint64_t>> locW[kStreams], locL[kStreams];
                for (int s = 0; s < kStreams; ++s) {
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

                constexpr uint64_t batch = 4096; // aligned to 8 for valid bitmap byte ownership
                for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                    const uint64_t stop = std::min(count, start + batch);
                    for (uint64_t i = start; i < stop; ++i) {
                        RetroLayout::Position p;
                        const bool okBoard = layout.decode<true>(i, p);
                        const auto& b = p.board;
                        const bool face = okBoard &&
                            (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                            !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                        for (int s = 0; s < kStreams; ++s) {
                            if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1]))
                                continue;
                            if (buildValid) mark_valid(s, i);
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
                            if (hasCapFast && !blocked && shortest == 0 && (!forDtm || longest == 0))
                                bm_set(capFast[s].data(), i);
                            if (!isRepDtc && (shortest > kDistance || (!hasQuiet && !blocked && longest == kDistance))) {
                                overflow.store(true, std::memory_order_relaxed);
                                continue;
                            }
                            if (shortest && shortest <= kDistance) {
                                locW[s][shortest].push_back(i);
                                if (locW[s][shortest].size() >= 2048) flush_local(s, shortest, true);
                            } else if (!blocked && !hasQuiet) {
                                const uint32_t ld = (forDtm ? longest : 0u) + 1u;
                                if (ld <= kDistance) {
                                    locL[s][ld].push_back(i);
                                    if (locL[s][ld].size() >= 2048) flush_local(s, ld, false);
                                }
                            }
                        }
                    }
                }
                for (int s = 0; s < kStreams; ++s) {
                    for (uint32_t d = 1; d <= kDistance; ++d) {
                        flush_local(s, d, true);
                        flush_local(s, d, false);
                    }
                }
            });
        }
        if (overflow.load(std::memory_order_relaxed)) {
            errOut = "retrograde distance overflow (bitmap seed)";
            return false;
        }
    }

    // ---- Step 2: Distance-ordered Wu-Beal bitmap propagation ----
    uint32_t maxDirect = 0;
    const uint64_t nWords = (count + 63) / 64;
    std::atomic<bool> overflow{false};

    for (uint32_t d = 1; d <= kDistance; ++d) {
        // Inject seed wins & losses scheduled for distance `d` (ignoring already-settled positions!)
        for (int s = 0; s < kStreams; ++s) {
            seedWin[s][d].consume([&](uint64_t idx) {
                if (!bm_atomic_get(win[s].data(), idx) && !bm_atomic_get(loss[s].data(), idx)) {
                    bm_atomic_set(win[s].data(), idx);
                    bm_atomic_set(frontierBits[s].data(), idx);
                }
            });
            seedLoss[s][d].consume([&](uint64_t idx) {
                if (!bm_atomic_get(win[s].data(), idx) && !bm_atomic_get(loss[s].data(), idx)) {
                    bm_atomic_set(loss[s].data(), idx);
                    bm_atomic_set(frontierBits[s].data(), idx);
                }
            });
        }

        // Write settled WIN and LOSS deltas for layer `d` to disk (sorted gap-varint!).
        const DeltaLayer* layers[2][kStreams] = {};
        bool anyCur = false;
        for (int s = 0; s < kStreams; ++s) {
            // Quick check if frontierBits[s] has any set bit
            const uint8_t* fb = reinterpret_cast<const uint8_t*>(frontierBits[s].data());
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

            auto lw = std::make_unique<DeltaLayer>();
            if (!lw->write_from_frontier(tmpPrefix + "_dw" + char('0' + s) + "_" + std::to_string(d) + ".dlt",
                                         winCode, frontierBits[s].data(), win[s].data(), true, count)) {
                errOut = "write delta win layer failed"; return false;
            }
            if (lw->count > 0) {
                if (isRepDtc && std::min<uint32_t>(d, 0x3FCu) > maxDirect) maxDirect = std::min<uint32_t>(d, 0x3FCu);
                layers[0][s] = lw.get();
                deltasOut[s].push_back(std::move(lw));
            }
            auto ll = std::make_unique<DeltaLayer>();
            if (!ll->write_from_frontier(tmpPrefix + "_dl" + char('0' + s) + "_" + std::to_string(d) + ".dlt",
                                         lossCode, frontierBits[s].data(), win[s].data(), false, count)) {
                errOut = "write delta loss layer failed"; return false;
            }
            if (ll->count > 0) {
                if (isRepDtc && std::min<uint32_t>(d, 0x3FCu) > maxDirect) maxDirect = std::min<uint32_t>(d, 0x3FCu);
                layers[1][s] = ll.get();
                deltasOut[s].push_back(std::move(ll));
            }
            frontierBits[s].zero_all(threads);
        }

        if (!anyCur) {
            bool anyLater = false;
            for (int s = 0; s < kStreams && !anyLater; ++s) {
                for (uint32_t dd = d + 1; dd <= kDistance; ++dd) {
                    if (!seedWin[s][dd].empty() || !seedLoss[s][dd].empty()) { anyLater = true; break; }
                }
            }
            if (!anyLater) break;
            continue;
        }

        // Keep win states fixed at distance d until all candidate losses are checked.
        for (int pass = 0; pass < 2; ++pass) {
            const bool wantWinChild = pass == 0;
            for (int s = 0; s < kStreams; ++s) {
                const int pred = SingleStream ? 0 : (s ^ 1);
                auto* pWin = win[pred].data();
                auto* pLoss = loss[pred].data();
                auto* pNextF = frontierBits[pred].data();
                const auto* childWin = win[s].data();
                const auto* childLoss = loss[s].data();
                const auto* layer = layers[pass][s];
                if (!layer) continue;
                DeltaLayer::Reader reader;
                reader.open(*layer);
                std::mutex readMutex;
                parallel_workers(int(std::min<uint64_t>(threads, (layer->count + 511) / 512)), [&](int) {
                    uint64_t batch[512];
                    auto visit = [&](uint64_t pi) {
                        if (bm_atomic_get(pWin, pi) || bm_atomic_get(pLoss, pi)) return;
                        if (wantWinChild) {
                            bm_atomic_set(pNextF, pi);
                        } else if (d == kDistance) {
                            overflow.store(true, std::memory_order_relaxed);
                        } else if (bm_atomic_set(pWin, pi)) {
                            bm_atomic_set(pNextF, pi);
                        }
                    };
                    for (;;) {
                        size_t n = 0;
                        {
                            std::lock_guard<std::mutex> lock(readMutex);
                            while (n < 512 && reader.curIdx != UINT64_MAX) {
                                batch[n++] = reader.curIdx;
                                reader.advance();
                            }
                        }
                        if (!n) break;
                        for (size_t i = 0; i < n; ++i) {
                            if (SingleStream) layout.predecessors_sym(batch[i], visit);
                            else layout.predecessors(batch[i], pred, visit);
                        }
                    }
                });
                if (reader.readCount != layer->count) {
                    errOut = "read bitmap frontier delta failed";
                    return false;
                }
                if (!wantWinChild) continue;

                // Before this pass, frontierBits contains only candidates for this stream.
                // Use odometer incremental decoding when stride[activeGroups[0]] == 1, plus
                // `capFast` 1-bit capture summary to skip blocked candidates and capture probes!
                const bool canOdometer = (layout.activeCount >= 2 && layout.group[layout.activeGroups[0]].stride == 1);
                const uint8_t* cfPred = hasCapFast ? capFast[pred].data() : nullptr;
                fast_parallel_for(0, nWords, 64, threads, [&](uint64_t lo, uint64_t hi) {
                    std::vector<std::pair<uint32_t, uint64_t>> delayed;
                    auto verify_cand = [&](uint64_t pi, const RetroLayout::Position& pp, bool skipCapCheck) {
                        uint32_t moves[256];
                        const int nm = layout.gen_pseudo_pos(pp, pred, moves, 256);
                        auto legal = [&](int from, int to, uint8_t cap) {
                            Squares after = pp.occupied;
                            after.toggle(from);
                            if (!cap) after.toggle(to);
                            const int king = piece_type(pp.board.sq[from]) == QK ? to : pp.board.kingPos[pred];
                            return !layout.in_check(pp, after, pred, king, cap ? to : -1);
                        };
                        bool allWin = true;
                        for (int j = 0; j < nm; ++j) {
                            const int to = move_to(moves[j]);
                            if (pp.board.sq[to]) continue;
                            const uint64_t ch = SingleStream ? layout.quiet_child_sym(pp, moves[j])
                                                             : layout.quiet_child(pi, pp, moves[j]);
                            if (ch < count && bm_atomic_get(childWin, ch) && !bm_atomic_get(childLoss, ch)) continue;
                            if (legal(move_from(moves[j]), to, 0)) { allWin = false; break; }
                        }
                        if (!allWin) return;
                        uint16_t capLongest = 0;
                        if (!skipCapCheck) {
                            for (int j = 0; j < nm; ++j) {
                                const int from = move_from(moves[j]), to = move_to(moves[j]);
                                const uint8_t cap = pp.board.sq[to];
                                if (!cap || !legal(from, to, cap)) continue;
                                const uint16_t code = fast_capture(cap, pred ^ 1, pp, from, to);
                                if (code == 0 || code == kBlocked || !(code & kWin)) { allWin = false; break; }
                                if (forDtm) capLongest = std::max(capLongest, uint16_t(code & kDistance));
                            }
                            if (!allWin) return;
                        }
                        const uint32_t finalD = std::max<uint32_t>(d, capLongest) + 1u;
                        if (finalD > kDistance) {
                            overflow.store(true, std::memory_order_relaxed);
                        } else if (finalD == d + 1) {
                            bm_atomic_set(pLoss, pi);
                            bm_atomic_set(pNextF, pi);
                        } else {
                            delayed.push_back({finalD, pi});
                        }
                    };

                    // Extract and clear all candidate indices in word range [lo, hi) first
                    // so pNextF can safely receive newly settled losses for d+1 without collision.
                    std::vector<uint64_t> cands;
                    for (uint64_t w = lo; w < hi; ++w) {
                        const size_t off = size_t(w * 8);
                        const size_t len = std::min<size_t>(8, bmBytes - off);
                        uint64_t mask = 0;
                        for (size_t b = 0; b < len; ++b) {
                            mask |= uint64_t(pNextF[off + b].load(std::memory_order_relaxed)) << (b * 8);
                            pNextF[off + b].store(0, std::memory_order_relaxed);
                        }
                        while (mask) {
                            const uint64_t pi = w * 64 + ctz64(mask);
                            mask &= mask - 1;
                            if (pi >= count) break;
                            // In DTC (!forDtm), cfPred==0 proves a draw/blocked/winning capture -> cannot lose!
                            if (!forDtm && cfPred && !bm_get(cfPred, pi)) continue;
                            cands.push_back(pi);
                        }
                    }
                    if (!cands.empty()) {
                        if (canOdometer) {
                            const uint8_t g0 = layout.activeGroups[0];
                            const auto& gr0 = layout.group[g0];
                            const uint8_t n0 = gr0.pieceCount;
                            uint64_t curOuter = UINT64_MAX;
                            RetroLayout::Position pp;
                            bool outerValid = false;
                            Squares outerOcc;
                            int8_t outerK0 = 0, outerK1 = 0;
                            uint8_t outerAtk0 = 0, outerAtk1 = 0;
                            for (uint64_t pi : cands) {
                                uint64_t r0 = 0;
                                const uint64_t outerIdx = gr0.radixDiv.divmod(pi, r0);
                                if (outerIdx != curOuter) {
                                    curOuter = outerIdx;
                                    outerValid = layout.decode_outer<true>(outerIdx, pp);
                                    if (outerValid) {
                                        outerOcc = pp.occupied;
                                        outerK0 = pp.board.kingPos[0]; outerK1 = pp.board.kingPos[1];
                                        outerAtk0 = pp.attackCount[0]; outerAtk1 = pp.attackCount[1];
                                    }
                                }
                                if (!outerValid) continue;
                                const uint8_t* sqs0 = gr0.sqs[(uint16_t)r0].sq;
                                bool collide = false;
                                for (uint8_t k = 0; k < n0; ++k) {
                                    if (pp.board.sq[sqs0[k]]) { collide = true; break; }
                                }
                                if (collide) continue;
                                pp.rank[g0] = (uint16_t)r0;
                                for (uint8_t k = 0; k < n0; ++k) {
                                    const uint8_t sq = sqs0[k], code = gr0.pieceType[k];
                                    pp.board.sq[sq] = code;
                                    pp.occupied.toggle(sq);
                                    const uint8_t t = piece_type(code);
                                    const int side = side_of(code);
                                    if (t == QK) pp.board.kingPos[side] = (int8_t)sq;
                                    else if (t <= QC || t == QP) pp.attackers[side][pp.attackCount[side]++] = sq;
                                }
                                const bool skipCap = cfPred ? bm_get(cfPred, pi) : false;
                                verify_cand(pi, pp, skipCap);
                                for (uint8_t k = 0; k < n0; ++k) pp.board.sq[sqs0[k]] = 0;
                                pp.occupied = outerOcc;
                                pp.board.kingPos[0] = outerK0; pp.board.kingPos[1] = outerK1;
                                pp.attackCount[0] = outerAtk0; pp.attackCount[1] = outerAtk1;
                            }
                        } else {
                            for (uint64_t pi : cands) {
                                RetroLayout::Position pp;
                                layout.decode<true>(pi, pp);
                                const bool skipCap = cfPred ? bm_get(cfPred, pi) : false;
                                verify_cand(pi, pp, skipCap);
                            }
                        }
                    }
                    if (!delayed.empty()) {
                        std::lock_guard<std::mutex> lk(bucketMtx[pred]);
                        for (const auto& pr : delayed) seedLoss[pred][pr.first].push_batch(&pr.second, 1);
                    }
                });
            }
        }


    }

    if (maxDirectOut) *maxDirectOut = maxDirect;
    if (overflow.load(std::memory_order_relaxed)) {
        errOut = "retrograde distance overflow (bitmap solve)";
        return false;
    }
    for (int s = 0; s < kStreams; ++s) {
        frontierBits[s].reset();
        capFast[s].reset();
    }
    for (int s = 0; s < kStreams; ++s) {
        if (!valid[s].allocate(bmBytes, false)) { errOut = "OOM bitmap output validity"; return false; }
        fast_parallel_for(0, bmBytes, 4096, threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t i = lo; i < hi; ++i) {
                const uint8_t w = win[s][i].load(std::memory_order_relaxed);
                const uint8_t l = loss[s][i].load(std::memory_order_relaxed);
                const uint8_t ok = uint8_t(~(w & l));
                valid[s][i].store(ok, std::memory_order_relaxed);
                win[s][i].store(w & ok, std::memory_order_relaxed);
                loss[s][i].store(l & ok, std::memory_order_relaxed);
            }
        });
    }
    return true;
}

// Stream-merge DeltaLayers into `.lzdtc`/`.lzdtm` (1 MiB window), compute exact
// StatBlock (including symmetric stream-1 derivation via flip_index!), and
// optionally emit `.lzw`. Zero full-table u16 array ever allocated!
bool stream_merge_and_write(const RetroLayout& layout,
                            const MaterialSignature& sig,
                            const LargeBuf<std::atomic<uint8_t>> (&valid)[2],
                            const LargeBuf<std::atomic<uint8_t>> (&win)[2],
                            const LargeBuf<std::atomic<uint8_t>> (&loss)[2],
                            const std::vector<std::unique_ptr<DeltaLayer>> (&deltas)[2],
                            bool isDtc, bool repRules, uint8_t dtcLoop, bool dtcExpand127,
                            bool saveFile, const std::string& filePath, uint32_t magic,
                            const std::string& infoPath,
                            bool emitLzw, const std::string& lzwPath,
                            bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                            bool packInvalidDist,
                            const std::string& tmpPrefix,
                            int threads, uint64_t compMemBudgetBytes, std::string& errOut,
                            bool lzwFast = false) {
    const uint64_t count = layout.count;
    const bool sym = layout.symmetric;
    const unsigned streamCount = sym ? 1u : 2u;
    const uint32_t auxKey = material_aux(sig);
    const uint16_t distMask = dtcExpand127 ? 0x1FFu : (repRules ? 0x3FFu : 0x7FFu);

    constexpr size_t kBlockEnt = 0x100000 / sizeof(uint16_t); // 524,288 u16s = 1 MiB
    const uint32_t nBlocks = (uint32_t)((count + kBlockEnt - 1) / kBlockEnt);

    StatBlock st;
    bool streamEmpty[2] = {true, true};

    std::vector<uint64_t> maxDIndices0; // for exact symmetric stream-1 maxIdx derivation
    uint16_t rawMaxD0 = 0;

    LzwStreamWriter lzwWriter;
    if (emitLzw) {
        const std::vector<size_t> wdlStrides = compute_wdl_byte_strides(layout.cfg);
        if (!lzwWriter.init(lzwPath, count, streamCount, auxKey, threads, &wdlStrides, lzwFast)) {
            errOut = "bitmap init .lzw writer failed"; return false;
        }
        if (keepWdl) {
            const size_t wdlBytes = (size_t)((count + 3) / 4);
            for (unsigned s = 0; s < streamCount; ++s) { wdlOut[s].clear(); wdlOut[s].reserve(wdlBytes); }
            if (sym) wdlOut[1].clear();
        }
    }

    const unsigned scanStreams = sym ? 1u : 2u;
    for (unsigned s = 0; s < scanStreams; ++s) {
        DeltaStreamMerger merger(deltas[s]);
        std::vector<uint16_t> winBuf(kBlockEnt);
        if (emitLzw && !lzwWriter.begin_stream(s)) {
            errOut = "bitmap begin .lzw stream failed"; return false;
        }
        std::vector<uint8_t> wdlChunk;
        wdlChunk.reserve(kBlockEnt / 4 + 4);
        const auto* vArr = valid[s].data();
        uint16_t maxD = 0;
        uint64_t maxIdx = 0;

        for (uint32_t b = 0; b < nBlocks; ++b) {
            const uint64_t base = uint64_t(b) * kBlockEnt;
            const size_t ent = (size_t)std::min<uint64_t>(kBlockEnt, count - base);
            merger.fill_window(base, winBuf.data(), ent);
            wdlChunk.clear();
            uint8_t curByte = 0;
            int shift = 0;

            for (size_t k = 0; k < ent; ++k) {
                const uint64_t gi = base + k;
                const uint16_t val = winBuf[k];
                if (val) streamEmpty[s] = false;
                uint8_t w2 = 0;
                if (!bm_atomic_get(vArr, gi)) {
                    ++st.invalidCount[s];
                    w2 = 3u; // mark illegal slot as don't-care for P0/P1 packing
                } else if (isDtc) {
                    const uint16_t d = (uint16_t)(val & distMask);
                    if (d && !(d & 1u)) {
                        w2 = 2; ++st.longwinCount[s];
                        if (d > maxD) {
                            maxD = d; maxIdx = gi;
                            if (sym && s == 0) { maxDIndices0.clear(); maxDIndices0.push_back(gi); }
                        } else if (sym && s == 0 && d == maxD) {
                            maxDIndices0.push_back(gi);
                        }
                    } else if (d) {
                        w2 = 1; ++st.normalCount[s];
                    } else {
                        ++st.zeroCount[s];
                    }
                } else {
                    if (val == 0) {
                        ++st.zeroCount[s];
                    } else {
                        const uint16_t d = (uint16_t)(val & 0x7FFu);
                        if (val & 0x800u) {
                            ++st.longwinCount[s];
                            if (d > maxD) {
                                maxD = d; maxIdx = gi;
                                if (sym && s == 0) { maxDIndices0.clear(); maxDIndices0.push_back(gi); }
                            } else if (sym && s == 0 && d == maxD) {
                                maxDIndices0.push_back(gi);
                            }
                        } else {
                            ++st.normalCount[s];
                        }
                    }
                }
                if (emitLzw) {
                    curByte |= (uint8_t)(w2 << shift);
                    shift += 2;
                    if (shift == 8) { wdlChunk.push_back(curByte); curByte = 0; shift = 0; }
                }
            }
            if (emitLzw) {
                if (shift > 0) {
                    while (shift < 8) { curByte |= (uint8_t)(3u << shift); shift += 2; }
                    wdlChunk.push_back(curByte);
                }
                if (!wdlChunk.empty()) {
                    if (!lzwWriter.push_bytes(s, wdlChunk.data(), wdlChunk.size())) {
                        errOut = "bitmap stream .lzw failed"; return false;
                    }
                    if (keepWdl) {
                        for (uint8_t by : wdlChunk) wdlOut[s].push_back(strip_wdl_dontcare(by));
                    }
                }
            }
        }
        if (emitLzw && !lzwWriter.end_stream(s, wdl_constant_from_stats(st, s))) {
            errOut = "bitmap end .lzw stream failed"; return false;
        }

        if (s == 0) rawMaxD0 = maxD;
        st.maxDistance[s] = isDtc
            ? (uint16_t)(maxD && !(sym && s == 1) ? maxD - 1 : maxD)
            : maxD;
        st.maxIdx[s] = maxIdx;
        if (maxD && !(isDtc && sym && s == 1)) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx, p);
            st.text[s] = format_info_board_text(p.board, (int)s);
        }
    }

    // Gap 1 fix: derive exact stream-1 `.info` stats for symmetric tables via flip_index!
    if (sym) {
        std::sort(maxDIndices0.begin(), maxDIndices0.end());
        struct Part { uint64_t lw = 0, norm = 0, zero = 0, inv = 0; uint64_t minMaxIdx = UINT64_MAX; };
        std::vector<Part> parts(threads);
        const uint64_t nChunks = (count + 4095) / 4096;
        std::atomic<uint64_t> next{0};
        const auto* v0 = valid[0].data();
        const auto* w0 = win[0].data();
        const auto* l0 = loss[0].data();
        parallel_workers(threads, [&](int tid) {
            auto& P = parts[tid];
            for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                const uint64_t lo = c * 4096;
                const uint64_t hi = std::min(count, lo + 4096);
                for (uint64_t i = lo; i < hi; ++i) {
                    const uint64_t src = layout.flip_index(i);
                    if (!bm_atomic_get(v0, src)) { ++P.inv; continue; }
                    if (bm_atomic_get(w0, src)) {
                        ++P.lw;
                        if (P.minMaxIdx == UINT64_MAX && rawMaxD0 > 0 &&
                            std::binary_search(maxDIndices0.begin(), maxDIndices0.end(), src)) {
                            P.minMaxIdx = i;
                        }
                    } else if (bm_atomic_get(l0, src)) {
                        ++P.norm;
                    } else {
                        ++P.zero;
                    }
                }
            }
        });
        uint64_t maxIdx1 = UINT64_MAX;
        for (const auto& P : parts) {
            st.longwinCount[1] += P.lw;
            st.normalCount[1] += P.norm;
            st.zeroCount[1] += P.zero;
            st.invalidCount[1] += P.inv;
            if (P.minMaxIdx < maxIdx1) maxIdx1 = P.minMaxIdx;
        }
        st.maxDistance[1] = rawMaxD0; // symmetric DTC does NOT subtract 1 on s==1; DTM keeps rawMaxD0
        st.maxIdx[1] = (maxIdx1 == UINT64_MAX) ? 0ull : maxIdx1;
        if (rawMaxD0 && !isDtc && maxIdx1 != UINT64_MAX) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx1, p);
            st.text[1] = format_info_board_text(p.board, 1);
        }
    }
    if (isDtc) st.sideFlag[0] = st.sideFlag[1] = dtcLoop;

    if (emitLzw) {
        if (!lzwWriter.finish()) { errOut = "bitmap write .lzw failed"; return false; }
    }

    if (saveFile) {
        std::unique_ptr<DeltaStreamMerger> mergers[2];
        for (unsigned s = 0; s < streamCount; ++s)
            mergers[s].reset(new DeltaStreamMerger(deltas[s]));
        std::mutex mMtx;
        uint32_t nextExp[2] = {0, 0};
        std::map<uint64_t, std::vector<uint8_t>> staged;
        const std::vector<size_t> u16Strides = packInvalidDist ? compute_u16_strides(layout.cfg) : std::vector<size_t>{};
        ValidBitsProducer validProd = nullptr;
        if (packInvalidDist) {
            validProd = [&](unsigned s, uint32_t b, uint8_t* validDst, size_t nEntries) {
                const uint64_t vByteOff = (uint64_t(b) * kBlockEnt) >> 3;
                const size_t vBytes = (nEntries + 7) / 8;
                const auto* vPtr = valid[s].data() + vByteOff;
                for (size_t i = 0; i < vBytes; ++i)
                    validDst[i] = vPtr[i].load(std::memory_order_relaxed);
            };
        }

        const bool ok = write_lzdt_stream(
            filePath, magic, count, streamCount, streamEmpty,
            [&](unsigned s, uint32_t b, uint8_t* dst, size_t len) {
                std::lock_guard<std::mutex> lk(mMtx);
                const uint64_t key = (uint64_t(s) << 32) | b;
                auto it = staged.find(key);
                if (it != staged.end()) {
                    std::memcpy(dst, it->second.data(), len);
                    staged.erase(it);
                    return;
                }
                while (nextExp[s] < b) {
                    const uint32_t nb = nextExp[s]++;
                    const uint64_t base = uint64_t(nb) * kBlockEnt;
                    const size_t ent = (size_t)std::min<uint64_t>(kBlockEnt, count - base);
                    std::vector<uint8_t> tmp(ent * sizeof(uint16_t));
                    mergers[s]->fill_window(base, reinterpret_cast<uint16_t*>(tmp.data()), ent);
                    staged[(uint64_t(s) << 32) | nb] = std::move(tmp);
                }
                ++nextExp[s];
                mergers[s]->fill_window(uint64_t(b) * kBlockEnt,
                                        reinterpret_cast<uint16_t*>(dst), len / 2);
            },
            auxKey, threads, (isDtc && dtcExpand127) ? 1 : 0,
            validProd, packInvalidDist ? &u16Strides : nullptr,
            compMemBudgetBytes);
        if (!ok) { errOut = "bitmap write lzdt failed"; return false; }
        if (!write_file_simple(infoPath, build_stat_block(st))) {
            errOut = "bitmap write .info failed"; return false;
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public Backend B entry point (Wu-Beal 4-bit Bitmap + Disk Delta Merge)
// ---------------------------------------------------------------------------
bool run_backend_bitmap(const MaterialSignature& sig, const RankConfig& cfg,
                        const GenConfig& genCfg, DepStore& deps, int parentRefs,
                        bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                        std::string& errOut) {
    const uint64_t count = cfg.logicalEntryCount;
    const bool sym = (sig.red == sig.black);
    const std::string name = material_name(sig);
    const int threads = (int)std::min<uint64_t>(std::max(1, genCfg.threads), (count + 1023) / 1024);
    const bool repRules = has_repetition_rules_sig(sig);
    const bool needDtm = genCfg.want_dtm() || (parentRefs > 0);
    const std::string tmpPrefix = genCfg.tmpDir + "/bm_" + name;

    // Never silently skip repetition-rule DTM when budget is below the calibrated global DTM + bitmaps threshold:
    // fail fast BEFORE writing any files so `.lzw` and `.lzdtm` can never disagree!
    const uint64_t solveBudget = genCfg.selectedSolveBudget ? genCfg.selectedSolveBudget
        : calc_table_solve_budget(genCfg, calc_direct_deps_ram_bytes(sig));
    const uint64_t repDtmBytes = calc_rep_dtm_route_bytes(count, sym, genCfg.repDtmPackedBytes);
    if (repRules && needDtm && repDtmBytes > solveBudget) {
        const uint64_t minHashMB = calc_min_hash_mb_for_solve(repDtmBytes);
        const uint64_t needMiB = (repDtmBytes + (1ull << 20) - 1ull) >> 20;
        errOut = "bitmap backend: repetition-rule DTM for " + name + " requires ~" +
                 std::to_string(needMiB) + " MiB (set -m / Hash >= " +
                 std::to_string(minHashMB) + ", or use --no-dtm for exact .lzw/.lzdtc only); refusing to silently skip repetition rules";
        return false;
    }

    RetroLayout layout(cfg, sym);
    CaptureTarget capTargets[16];
    build_capture_targets(sig, deps, threads, capTargets);

    if (prof_enabled()) {
        std::fprintf(stderr, "[prof] bitmap-backend %s (%llu/side%s, ~%.1f MB bitmaps)\n",
                     name.c_str(), (unsigned long long)count,
                     sym ? ", sym-1stream" : "",
                     double(count) * (sym ? 0.625 : 1.25) / (1024.0 * 1024.0));
    }

    LargeBuf<std::atomic<uint8_t>> valid[2], win[2], loss[2];
    std::vector<std::unique_ptr<DeltaLayer>> dtcDeltas[2];
    uint32_t maxDirectDtc = 0;

    // ---- Phase B1: Wu-Beal Bitmap DTC ----
    const bool dtcOk = sym
        ? wu_beal_solve<true>(layout, capTargets, deps, tmpPrefix + "_dtc", false, repRules, threads,
                              valid, true, win, loss, dtcDeltas, &maxDirectDtc, errOut)
        : wu_beal_solve<false>(layout, capTargets, deps, tmpPrefix + "_dtc", false, repRules, threads,
                               valid, true, win, loss, dtcDeltas, &maxDirectDtc, errOut);
    if (!dtcOk) return false;
    prof_mark("bm:dtc");

    // ---- Phase B1.5: Repetition-rule DTC cycle adjudication (compact 1 B/idx flags) ----
    uint8_t dtcLoop = 0;
    bool dtcExpand127 = false;
    if (repRules) {
        // For repetition tables under Backend B, adjudicate ONLY unresolved positions
        // using a compact 1-byte/entry flag plane (`flags[s]`):
        //   bits 0..3 = working (0x03C0 >> 6)
        //   bits 4..7 = persistent (0x3C00 >> 10)
        // plus 1-bit `blocked[s]` bitmap for draw captures!
        // Resolved positions are tested directly via `win[s]` / `loss[s]` bitmaps (zero u16 DTC!).
        const int kStreams = sym ? 1 : 2;
        const size_t bmBytes = (size_t)((count + 7) / 8);
        LargeBuf<uint8_t> flags[2];
        LargeBuf<uint8_t> blocked[2];
        for (int s = 0; s < kStreams; ++s) {
            if (!flags[s].allocate((size_t)count, true) || !blocked[s].allocate(bmBytes, true)) {
                errOut = "OOM bitmap rep flags"; return false;
            }
        }
        auto is_unres = [&](int s, uint64_t i) -> bool {
            return bm_atomic_get(valid[s].data(), i) &&
                   !bm_atomic_get(win[s].data(), i) &&
                   !bm_atomic_get(loss[s].data(), i);
        };
        auto get_child = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t m) -> uint64_t {
            return sym ? layout.quiet_child_sym(p, m) : layout.quiet_child(idx, p, m);
        };
        auto get_child_dual = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t m, uint64_t out[2]) -> int {
            return sym ? layout.quiet_child_sym_dual(p, m, out) : layout.quiet_child_dual(idx, p, m, out);
        };
        auto fast_capture = [&](uint8_t piece, int childStream,
                                const RetroLayout::Position& pos, int from, int to) -> uint16_t {
            const auto& ct = capTargets[piece];
            if (ct.isKing) return 1;
            if (!ct.dep) return 0xFFFFu;
            return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
        };
        auto encode_dtc = [](int loop, uint32_t step, bool exp) -> uint16_t {
            if (!exp) return (uint16_t)((std::min(loop, 0x3f) << 10) + std::min<uint32_t>(step, 0x3fc));
            const int l = std::min(loop, 0x7f);
            uint16_t v = (uint16_t)((l << 10) + std::min<uint32_t>(step, 0x1fe));
            if (l >= 0x40) v = (uint16_t)(v + 0x200);
            return v;
        };

        // Mark draw-capture `blocked` bit AND initial check/chase candidates on unresolved slots
        // using atomic_u8_or_relaxed (zero markChase/markCheck vectors!).
        std::atomic<bool> anyMarkedAtom{false};
        for (int side = 0; side < kStreams; ++side) {
            const int opp = sym ? 0 : (side ^ 1);
            std::atomic<uint64_t> next{0};
            uint8_t* flagsSide = flags[side].data();
            uint8_t* flagsOpp = flags[opp].data();
            parallel_workers(threads, [&](int) {
                constexpr uint64_t batch = 4096;
                bool locMarked = false;
                for (uint64_t start; (start = next.fetch_add(batch, std::memory_order_relaxed)) < count;) {
                    const uint64_t stop = std::min(count, start + batch);
                    for (uint64_t i = start; i < stop; ++i) {
                        if (!is_unres(side, i)) continue;
                        RetroLayout::Position p;
                        layout.decode<true>(i, p);
                        const Board& b = p.board;
                        uint32_t moves[256];
                        const int nmAll = b.gen_pseudo(side, moves, 256);
                        for (int k = 0; k < nmAll; ++k) {
                            const int from = move_from(moves[k]), to = move_to(moves[k]);
                            const uint8_t cap = b.sq[to];
                            if (!cap) continue;
                            Squares after = p.occupied; after.toggle(from);
                            const int king = (piece_type(b.sq[from]) == QK) ? to : b.kingPos[side];
                            if (layout.in_check(p, after, side, king, to)) continue;
                            const uint16_t code = fast_capture(cap, side ^ 1, p, from, to);
                            if (code == 0 || code == kBlocked) { bm_set(blocked[side].data(), i); break; }
                        }
                        if (!layout.in_check(p, p.occupied, side, b.kingPos[side])) {
                            if (layout.canSideChase[side ^ 1] && layout.sideHasChaseableVictim[side]) {
                                uint32_t oppChase[64];
                                int nOppChase = 0;
                                layout.for_each_chase_cap_pos(p, side ^ 1, [&](int from, int to) {
                                    if (has_chase_capture_on(b, from, to) && nOppChase < 64)
                                        oppChase[nOppChase++] = make_move(from, to);
                                });
                                if (nOppChase > 0) {
                                    uint32_t legalQuiet[256];
                                    int nQuiet = 0;
                                    layout.for_each_legal_move(
                                        p, side,
                                        [](uint8_t, int, int) {},
                                        [&](uint8_t, uint8_t, int from, int to) {
                                            if (nQuiet < 256) legalQuiet[nQuiet++] = make_move(from, to);
                                        });
                                    const int nm = nQuiet > 0
                                        ? gen_chase_escape_candidates_fast(b, oppChase, nOppChase, legalQuiet, nQuiet, moves, 256)
                                        : 0;
                                    bool ms = false;
                                    for (int k = 0; k < nm; ++k) {
                                        uint64_t ch[2]; const int nc = get_child_dual(i, p, moves[k], ch);
                                        for (int q = 0; q < nc; ++q)
                                            if (is_unres(opp, ch[q])) {
                                                atomic_u8_or_relaxed(&flagsOpp[ch[q]], 0x44u); // pers 0x1000 + work 0x0100
                                                ms = true;
                                            }
                                    }
                                    if (ms) {
                                        atomic_u8_or_relaxed(&flagsSide[i], 0x18u); // pers 0x0400 + work 0x0200
                                        locMarked = true;
                                    }
                                }
                            }
                        } else {
                            const int nm = b.gen_legal(side, moves, 256);
                            bool ms = false;
                            for (int k = 0; k < nm; ++k) {
                                if (b.sq[move_to(moves[k])]) continue;
                                uint64_t ch[2]; const int nc = get_child_dual(i, p, moves[k], ch);
                                for (int q = 0; q < nc; ++q)
                                    if (is_unres(opp, ch[q])) {
                                        atomic_u8_or_relaxed(&flagsOpp[ch[q]], 0x81u); // pers 0x2000 + work 0x0040
                                        ms = true;
                                    }
                            }
                            if (ms) {
                                atomic_u8_or_relaxed(&flagsSide[i], 0x22u); // pers 0x0800 + work 0x0080
                                locMarked = true;
                            }
                        }
                    }
                }
                if (locMarked) anyMarkedAtom.store(true, std::memory_order_relaxed);
            });
        }
        const bool anyMarked = anyMarkedAtom.load(std::memory_order_relaxed);

        if (anyMarked) {
            auto expand_word = [&](int s, uint64_t i) -> uint16_t {
                const uint8_t f = flags[s][i];
                uint16_t w = (uint16_t)((uint16_t(f & 0x0Fu) << 6) | (uint16_t(f >> 4) << 10));
                if (bm_get(blocked[s].data(), i)) w |= 0x4000u;
                return w;
            };
            auto store_work = [&](int s, uint64_t i, uint16_t w) {
                flags[s][i] = (uint8_t)((flags[s][i] & 0xF0u) | ((w >> 6) & 0x0Fu));
            };
            auto is_not_known_win = [&](int s, uint64_t idx) -> bool {
                return !bm_atomic_get(win[s].data(), idx);
            };
            auto lookup_child2_unres = [&](const Board& b1, uint32_t m, int destSide, uint64_t& idxOut) -> bool {
                Board b2 = b1; b2.make(m);
                if (!rank_config_board_to_index(layout.cfg, b2, idxOut)) return false;
                return bm_atomic_get(valid[sym ? 0 : destSide].data(), idxOut);
            };

            auto prune_att = [&](int side, uint64_t idx, uint16_t& w, int mode) -> bool {
                const int opp = sym ? 0 : (side ^ 1);
                const int oppColor = side ^ 1;
                if (w & 0x4000u) {
                    bool cleared = false;
                    if ((w & 0x0040u) && !(w & 0x0080u)) { w &= ~0x0040u; cleared = true; }
                    if ((w & 0x0100u) && !(w & 0x0200u)) { w &= ~0x0100u; cleared = true; }
                    if (cleared) return true;
                }
                RetroLayout::Position p; layout.decode<false>(idx, p);
                const Board& b = p.board; uint32_t moves[256];
                const int nm = b.gen_pseudo(side, moves, 256);
                const bool bothCheck = (w & 0x00C0u) == 0x00C0u;
                const bool bothChase = (w & 0x0300u) == 0x0300u;
                if (bothCheck) {
                    bool hasMutual = false, hasNonEv = false, hasChkOnly = false; int evCnt = 0;
                    for (int k = 0; k < nm; ++k) {
                        if (b.sq[move_to(moves[k])]) continue;
                        const uint64_t c = get_child(idx, p, moves[k]);
                        if (c >= count || !bm_atomic_get(valid[opp].data(), c)) continue;
                        const bool unres = is_unres(opp, c);
                        const uint16_t cw = unres ? expand_word(opp, c) : 0u;
                        if (is_not_known_win(opp, c)) {
                            if (!unres || !(cw & 0x0080u)) {
                                hasNonEv = true;
                                if (mode == 2 && !hasChkOnly && unres && (cw & 0x0040u)) hasChkOnly = true;
                            } else ++evCnt;
                        }
                        if (!hasMutual && unres && (cw & 0x00C0u) == 0x00C0u) hasMutual = true;
                    }
                    if (hasMutual && (mode < 2 || !hasChkOnly)) return false;
                    if (hasNonEv) { w &= ~0x0040u; return true; }
                    if (evCnt > 0) return false;
                    if (w & 0x4000u) { w &= ~0x00C0u; return true; }
                    return false;
                }
                auto check_cm = [&](const uint32_t* cm, int cc, bool chg) -> bool {
                    if (cc == 0) { if (w & 0x4000u) { w &= ~0x0300u; return true; } return chg; }
                    ChaseTargets common = new_chase_targets(b, cm[0]);
                    for (int k = 1; k < cc && common; ++k) common.intersect(new_chase_targets(b, cm[k]));
                    if (!common) { w &= ~0x0100u; return true; }
                    if (mode == 0 || !b.in_check(side)) return chg;
                    for (int k = 0; k < cc; ++k) {
                        Board b1 = b; b1.make(cm[k]); uint32_t rep[256];
                        const int nr = b1.gen_pseudo(oppColor, rep, 256);
                        bool found = false;
                        for (int r = 0; r < nr; ++r) {
                            if (b1.sq[move_to(rep[r])]) continue;
                            uint64_t c2 = 0;
                            if (lookup_child2_unres(b1, rep[r], side, c2) && is_unres(side, c2) &&
                                (expand_word(side, c2) & 0x0100u) && !gives_check(b1, rep[r]) &&
                                escaped_chase_targets(b1, rep[r])) { found = true; break; }
                        }
                        if (!found) { w &= ~0x0100u; return true; }
                    }
                    return chg;
                };
                if (bothChase) {
                    bool chkAct = (w & 0x0040u) != 0, chg = false, hasMut = false, hasNonEsc = false, hasCNE = false;
                    uint32_t cm[256]; int cc = 0;
                    for (int k = 0; k < nm; ++k) {
                        const uint32_t m = moves[k]; if (b.sq[move_to(m)]) continue;
                        const uint64_t c = get_child(idx, p, m);
                        if (c >= count || !bm_atomic_get(valid[opp].data(), c)) continue;
                        const bool unres = is_unres(opp, c);
                        const uint16_t cw = unres ? expand_word(opp, c) : 0u;
                        const bool nw = is_not_known_win(opp, c);
                        if (chkAct && nw && (!unres || !(cw & 0x0080u))) { chkAct = false; chg = true; w &= ~0x0040u; }
                        if (nw) {
                            if (!unres || !(cw & 0x0200u)) {
                                hasNonEsc = true;
                                if (mode == 2 && !hasCNE && unres && (cw & 0x0100u) && !(cw & 0x0080u) && escaped_chase_targets(b, m)) hasCNE = true;
                            } else cm[cc++] = m;
                        }
                        if (!hasMut && unres && (cw & 0x0300u) == 0x0300u && escaped_chase_targets(b, m) && new_chase_targets(b, m)) hasMut = true;
                    }
                    if (hasMut && (mode < 2 || !hasCNE)) return chg;
                    if (hasNonEsc) { w &= ~0x0100u; return true; }
                    return check_cm(cm, cc, chg);
                }
                bool chkAct = (w & 0x0040u) != 0, chsAct = (w & 0x0100u) != 0, chg = false;
                int evCnt = 0; uint32_t cm[256]; int cc = 0;
                for (int k = 0; k < nm; ++k) {
                    const uint32_t m = moves[k]; if (b.sq[move_to(m)]) continue;
                    const uint64_t c = get_child(idx, p, m);
                    if (c >= count || !bm_atomic_get(valid[opp].data(), c)) continue;
                    const bool unres = is_unres(opp, c);
                    const uint16_t cw = unres ? expand_word(opp, c) : 0u;
                    const bool nw = is_not_known_win(opp, c);
                    if (chkAct && nw) { if (!unres || !(cw & 0x0080u)) { chkAct = false; chg = true; w &= ~0x0040u; } else ++evCnt; }
                    if (chsAct && nw) { if (!unres || !(cw & 0x0200u)) { chsAct = false; chg = true; w &= ~0x0100u; } else cm[cc++] = m; }
                    if (!chkAct && !chsAct) return chg;
                }
                if (!chsAct) { if (!chkAct || evCnt > 0) return chg; if (w & 0x4000u) { w &= ~0x00C0u; return true; } return chg; }
                if (!chkAct) return check_cm(cm, cc, chg);
                return chg;
            };

            auto prune_def = [&](int side, uint64_t idx, uint16_t& w, int mode) -> bool {
                const int opp = sym ? 0 : (side ^ 1);
                const int oppColor = side ^ 1;
                RetroLayout::Position p; layout.decode<false>(idx, p);
                const Board& b = p.board; uint32_t moves[256];
                const int nm = b.gen_pseudo(side, moves, 256);
                if (w & 0x0080u) {
                    for (int k = 0; k < nm; ++k) {
                        if (b.sq[move_to(moves[k])]) continue;
                        const uint64_t c = get_child(idx, p, moves[k]);
                        if (c < count && is_unres(opp, c) && (expand_word(opp, c) & 0x0040u)) return false;
                    }
                    w &= ~0x0080u; return true;
                }
                if ((w & 0x0300u) == 0x0300u) {
                    bool hasNonEscOrDraw = (w & 0x4000u) != 0;
                    struct Cand { uint32_t m; uint64_t c; ChaseTargets esc; };
                    Cand cands[256]; int nCand = 0;
                    for (int k = 0; k < nm; ++k) {
                        const uint32_t m = moves[k]; if (b.sq[move_to(m)]) continue;
                        const uint64_t c = get_child(idx, p, m);
                        if (c >= count || !bm_atomic_get(valid[opp].data(), c)) continue;
                        const bool unres = is_unres(opp, c);
                        const uint16_t cw = unres ? expand_word(opp, c) : 0u;
                        if (unres && (cw & 0x0100u)) {
                            const ChaseTargets esc = escaped_chase_targets(b, m);
                            if (esc) { if (mode == 0) return false; cands[nCand++] = {m, c, esc}; }
                        }
                        if (!hasNonEscOrDraw && (!unres || !(cw & 0x0200u)) && is_not_known_win(opp, c)) hasNonEscOrDraw = true;
                    }
                    if (nCand > 0) {
                        const bool checkDC = (!hasNonEscOrDraw || mode > 1);
                        for (int ci = 0; ci < nCand; ++ci) {
                            const auto& cd = cands[ci];
                            const bool isCnt = checkDC && is_unres(opp, cd.c) && (expand_word(opp, cd.c) & 0x0200u) && (bool)new_chase_targets(b, cd.m);
                            Board b1 = b; b1.make(cd.m); uint32_t rep[256];
                            const int nr = b1.gen_pseudo(oppColor, rep, 256);
                            bool hasDC = false, allNLE = true, hasNEC = false;
                            uint32_t escR[256]; int nE = 0; uint32_t dcR[256]; int nD = 0;
                            for (int r = 0; r < nr; ++r) {
                                const uint32_t rm = rep[r]; if (b1.sq[move_to(rm)]) continue;
                                uint64_t c2 = 0;
                                if (!lookup_child2_unres(b1, rm, side, c2)) continue;
                                const bool un2 = is_unres(side, c2);
                                const uint16_t cw2 = un2 ? expand_word(side, c2) : 0u;
                                if (is_not_known_win(side, c2)) {
                                    if (!un2 || !(cw2 & 0x0200u)) {
                                        allNLE = false; if (!isCnt) break;
                                        if (mode == 2 && !hasNEC && un2 && (cw2 & 0x0100u) && !(cw2 & 0x0080u) && escaped_chase_targets(b1, rm)) hasNEC = true;
                                    } else escR[nE++] = rm;
                                }
                                if (isCnt && un2 && (cw2 & 0x0300u) == 0x0300u && escaped_chase_targets(b1, rm)) { hasDC = true; dcR[nD++] = rm; }
                            }
                            if (hasDC && (!hasNEC || mode < 2)) {
                                for (int dd = 0; dd < nD; ++dd) if (cd.esc.overlaps(new_chase_targets(b1, dcR[dd]))) return false;
                            }
                            if (allNLE && nE > 0) {
                                ChaseTargets common = cd.esc;
                                for (int e = 0; e < nE && common; ++e) common.intersect(new_chase_targets(b1, escR[e]));
                                if (common) return false;
                            }
                        }
                    }
                    w &= ~0x0200u; return true;
                }
                for (int k = 0; k < nm; ++k) {
                    const uint32_t m = moves[k]; if (b.sq[move_to(m)]) continue;
                    const uint64_t c = get_child(idx, p, m);
                    if (c >= count || !is_unres(opp, c) || !(expand_word(opp, c) & 0x0100u)) continue;
                    const ChaseTargets esc = escaped_chase_targets(b, m);
                    if (!esc) continue;
                    if (mode == 0) return false;
                    Board b1 = b; b1.make(m); uint32_t rep[256];
                    const int nr = b1.gen_pseudo(oppColor, rep, 256);
                    bool ok = true; int nE = 0; ChaseTargets common = esc;
                    for (int r = 0; r < nr; ++r) {
                        const uint32_t rm = rep[r]; if (b1.sq[move_to(rm)]) continue;
                        uint64_t c2 = 0; if (!lookup_child2_unres(b1, rm, side, c2)) continue;
                        if (is_not_known_win(side, c2)) {
                            if (!is_unres(side, c2) || !(expand_word(side, c2) & 0x0200u)) { ok = false; break; }
                            common.intersect(new_chase_targets(b1, rm)); ++nE;
                        }
                    }
                    if (ok && nE > 0 && common) return false;
                }
                w &= ~0x0200u; return true;
            };

            bool done[2] = {false, false};
            std::vector<uint64_t> activeList[2];
            bool activeSparse[2] = {false, false};
            LargeBuf<std::atomic<uint8_t>> seenBm;
            seenBm.allocate(bmBytes, true);
            LargeBuf<uint8_t> clr1Bm; // allocated lazily only if dense pruning triggers!
            const uint64_t bmSparseCap = std::min<uint64_t>(
                std::max<uint64_t>(4096, count / 128ull), 8ull << 20);

            auto build_bm_active = [&](int s, uint64_t expectedCnt) {
                activeList[s].clear();
                activeList[s].reserve((size_t)expectedCnt);
                std::vector<std::vector<uint64_t>> loc(threads);
                std::atomic<uint64_t> next{0};
                parallel_workers(threads, [&](int tid) {
                    auto& out = loc[tid];
                    for (uint64_t start; (start = next.fetch_add(8192, std::memory_order_relaxed)) < count;) {
                        const uint64_t stop = std::min(count, start + 8192);
                        for (uint64_t i = start; i < stop; ++i) {
                            if (is_unres(s, i) && (flags[s][i] & 0x0Fu)) out.push_back(i);
                        }
                    }
                });
                for (int t = 0; t < threads; ++t)
                    activeList[s].insert(activeList[s].end(), loc[t].begin(), loc[t].end());
                std::sort(activeList[s].begin(), activeList[s].end());
                activeSparse[s] = true;
            };

            int loop = 1;
            for (;;) {
                for (int s = 0; s < kStreams; ++s) {
                    std::vector<uint64_t>().swap(activeList[s]);
                    activeSparse[s] = false;
                    std::atomic<uint64_t> activeCnt{0};
                    fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                        uint64_t lc = 0;
                        for (uint64_t i = lo; i < hi; ++i) {
                            if (!is_unres(s, i)) continue;
                            const uint8_t f = flags[s][i];
                            if ((f & 0xF0u) == 0) continue;
                            uint16_t w = expand_word(s, i);
                            w = (w & 0xFC3Fu);
                            if (f & 0x20u) w |= 0x0080u;
                            if (f & 0x10u) w |= 0x0200u;
                            if (f & 0x80u) w |= 0x0040u;
                            if (f & 0x40u) w |= 0x0100u;
                            if (w & 0x4000u) {
                                if ((w & 0x00C0u) == 0x0040u) w &= ~0x0040u;
                                if ((w & 0x0300u) == 0x0100u) w &= ~0x0100u;
                            }
                            store_work(s, i, w);
                            if (w & 0x03C0u) ++lc;
                        }
                        if (lc) activeCnt.fetch_add(lc, std::memory_order_relaxed);
                    });
                    const uint64_t cnt = activeCnt.load(std::memory_order_relaxed);
                    if (cnt <= bmSparseCap) build_bm_active(s, cnt);
                }
                auto run_prune = [&](int step, int mode) -> bool {
                    bool anyChg = false;
                    for (int side = 0; side < kStreams; ++side) {
                        if (!activeSparse[side]) {
                            if (mode == 3) {
                                std::atomic<bool> chgAtom{false};
                                fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                                    bool lc = false;
                                    for (uint64_t i = lo; i < hi; ++i) {
                                        if (!is_unres(side, i)) continue;
                                        uint16_t w = expand_word(side, i);
                                        uint16_t nw = w;
                                        if ((nw & 0x00C0u) == 0x00C0u) nw &= ~0x00C0u;
                                        if ((nw & 0x0300u) == 0x0300u) nw &= ~0x0300u;
                                        if (nw != w) { store_work(side, i, nw); lc = true; }
                                    }
                                    if (lc) chgAtom.store(true, std::memory_order_relaxed);
                                });
                                if (chgAtom.load(std::memory_order_relaxed)) anyChg = true;
                                continue;
                            }
                            if (clr1Bm.empty()) clr1Bm.allocate(bmBytes, true);
                            std::memset(seenBm.data(), 0, bmBytes);
                            std::memset(clr1Bm.data(), 0, bmBytes);
                            uint8_t* clr0 = reinterpret_cast<uint8_t*>(seenBm.data());
                            uint8_t* clr1 = clr1Bm.data();
                            const bool att = (step & 1) != 0;
                            const uint16_t mask = att ? 0x0140u : 0x0280u;
                            const uint16_t bit0 = att ? 0x0040u : 0x0080u;
                            const uint16_t bit1 = att ? 0x0100u : 0x0200u;
                            const uint8_t fBit0 = (uint8_t)((bit0 >> 6) & 0x0Fu);
                            const uint8_t fBit1 = (uint8_t)((bit1 >> 6) & 0x0Fu);
                            std::atomic<bool> chgAtom{false};
                            std::atomic<uint64_t> survAtom{0};
                            fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                                bool lc = false;
                                uint64_t ls = 0;
                                for (uint64_t i = lo; i < hi; ++i) {
                                    if (!is_unres(side, i) || (flags[side][i] & 0x0Fu) == 0) continue;
                                    uint16_t w = expand_word(side, i);
                                    uint16_t nw = w;
                                    if (w & mask) {
                                        const bool ch = att ? prune_att(side, i, nw, mode) : prune_def(side, i, nw, mode);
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
                                anyChg = true;
                                uint8_t* fSide = flags[side].data();
                                fast_parallel_for(0, count, 4096, threads, [&](uint64_t lo, uint64_t hi) {
                                    for (uint64_t i = lo; i < hi; ++i) {
                                        uint8_t clr = 0;
                                        if (bm_get(clr0, i)) clr |= fBit0;
                                        if (bm_get(clr1, i)) clr |= fBit1;
                                        if (clr) fSide[i] &= (uint8_t)~clr;
                                    }
                                });
                            }
                            std::memset(seenBm.data(), 0, bmBytes);
                            const uint64_t surv = survAtom.load(std::memory_order_relaxed);
                            if (surv <= bmSparseCap) build_bm_active(side, surv);
                            continue;
                        }

                        auto& act = activeList[side];
                        if (act.empty()) continue;
                        struct Up { uint64_t idx; uint16_t w; };
                        std::vector<std::vector<Up>> ups(threads);
                        std::atomic<size_t> next{0};
                        const size_t an = act.size();
                        parallel_workers(threads, [&](int tid) {
                            auto& u = ups[tid];
                            for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < an;) {
                                const size_t stop = std::min(an, start + 256);
                                for (size_t k = start; k < stop; ++k) {
                                    const uint64_t i = act[k];
                                    if (!is_unres(side, i)) continue;
                                    uint16_t w = expand_word(side, i);
                                    uint16_t nw = w;
                                    if (mode == 3) {
                                        if ((nw & 0x00C0u) == 0x00C0u) nw &= ~0x00C0u;
                                        if ((nw & 0x0300u) == 0x0300u) nw &= ~0x0300u;
                                        if (nw != w) u.push_back({i, nw});
                                    } else {
                                        const uint16_t mask = (step & 1) ? 0x0140u : 0x0280u;
                                        if ((w & mask) == 0) continue;
                                        const bool ch = (step & 1) ? prune_att(side, i, nw, mode) : prune_def(side, i, nw, mode);
                                        if (ch) u.push_back({i, nw});
                                    }
                                }
                            }
                        });
                        bool sc = false;
                        for (int t = 0; t < threads; ++t)
                            for (const auto& u : ups[t]) { store_work(side, u.idx, u.w); sc = true; }
                        if (sc) {
                            anyChg = true;
                            if (mode != 3)
                                act.erase(std::remove_if(act.begin(), act.end(), [&](uint64_t i) {
                                    return !is_unres(side, i) || (flags[side][i] & 0x0Fu) == 0;
                                }), act.end());
                        }
                    }
                    return anyChg;
                };
                { int stp = 1; bool ch = false; do { do { ch = run_prune(stp++, 0); } while (stp < 3); } while (ch); }
                { int stp = 1; do { while (run_prune(stp++, 1)) {} } while (stp < 3); }
                { int stp = 1; do { while (run_prune(stp++, 2)) {} } while (stp < 3); }
                if (run_prune(0, 3)) { int stp = 1; do { while (run_prune(stp++, 1)) {} } while (stp < 3); }

                for (int winner = 0; winner < kStreams; ++winner) {
                    if (done[winner]) continue;
                    const int loser = sym ? 0 : (winner ^ 1);
                    std::vector<uint64_t> fLoss;
                    if (activeSparse[loser]) {
                        for (uint64_t i : activeList[loser]) {
                            if (!is_unres(loser, i)) continue;
                            const uint16_t u = expand_word(loser, i);
                            if (u & 0x4000u) continue;
                            bool pv = false;
                            if (u & 0x00C0u) { if ((u & 0x00C0u) == 0x0040u) pv = true; }
                            else if (u & 0x0300u) { if ((u & 0x0300u) == 0x0100u) pv = true; }
                            if (pv) { bm_atomic_set(loss[loser].data(), i); fLoss.push_back(i); }
                        }
                    } else {
                        std::vector<std::vector<uint64_t>> locL(threads);
                        std::atomic<uint64_t> next{0};
                        parallel_workers(threads, [&](int tid) {
                            auto& out = locL[tid];
                            for (uint64_t start; (start = next.fetch_add(4096, std::memory_order_relaxed)) < count;) {
                                const uint64_t stop = std::min(count, start + 4096);
                                for (uint64_t i = start; i < stop; ++i) {
                                    if (!is_unres(loser, i) || (flags[loser][i] & 0x0Fu) == 0) continue;
                                    const uint16_t u = expand_word(loser, i);
                                    if (u & 0x4000u) continue;
                                    bool pv = false;
                                    if (u & 0x00C0u) { if ((u & 0x00C0u) == 0x0040u) pv = true; }
                                    else if (u & 0x0300u) { if ((u & 0x0300u) == 0x0100u) pv = true; }
                                    if (pv) { bm_atomic_set(loss[loser].data(), i); out.push_back(i); }
                                }
                            }
                        });
                        for (int t = 0; t < threads; ++t)
                            fLoss.insert(fLoss.end(), locL[t].begin(), locL[t].end());
                    }
                    if (fLoss.empty()) { done[winner] = true; continue; }
                    std::sort(fLoss.begin(), fLoss.end());
                    auto dl0 = std::make_unique<DeltaLayer>();
                    dl0->write_from_sorted(tmpPrefix + "_adj_l" + std::to_string(loop) + "_1.dlt",
                                           encode_dtc(loop, 1, dtcExpand127), fLoss);
                    dtcDeltas[loser].push_back(std::move(dl0));

                    uint32_t maxCov = 1;
                    std::vector<uint64_t> fWin;
                    for (uint32_t d = 1; ; ++d) {
                        if (d & 1u) {
                            if (fLoss.empty()) break;
                            std::vector<std::vector<uint64_t>> locWin(threads);
                            std::atomic<size_t> next{0};
                            const size_t n = fLoss.size();
                            const int w = (n >= 512) ? threads : 1;
                            parallel_workers(w, [&](int tid) {
                                auto& out = locWin[tid];
                                for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < n;) {
                                    const size_t stop = std::min(n, start + 256);
                                    for (size_t k = start; k < stop; ++k) {
                                        auto em = [&](uint64_t pred) {
                                            if (is_unres(winner, pred) && bm_atomic_set(seenBm.data(), pred)) out.push_back(pred);
                                        };
                                        if (sym) layout.predecessors_sym(fLoss[k], em); else layout.predecessors(fLoss[k], winner, em);
                                    }
                                }
                            });
                            fWin.clear();
                            for (int t = 0; t < w; ++t) fWin.insert(fWin.end(), locWin[t].begin(), locWin[t].end());
                            for (uint64_t p : fWin) seenBm[p >> 3].store(0, std::memory_order_relaxed);
                            if (fWin.empty()) break;
                            std::sort(fWin.begin(), fWin.end());
                            for (uint64_t p : fWin) bm_atomic_set(win[winner].data(), p);
                            auto dl = std::make_unique<DeltaLayer>();
                            dl->write_from_sorted(tmpPrefix + "_adj_w" + std::to_string(loop) + "_" + std::to_string(d + 1) + ".dlt",
                                                  encode_dtc(loop, d + 1, dtcExpand127), fWin);
                            dtcDeltas[winner].push_back(std::move(dl));
                            if (d + 1 > maxCov) maxCov = d + 1;
                        } else {
                            if (fWin.empty()) break;
                            std::vector<std::vector<uint64_t>> locCand(threads);
                            std::atomic<size_t> next{0};
                            const size_t n = fWin.size();
                            const int w = (n >= 512) ? threads : 1;
                            parallel_workers(w, [&](int tid) {
                                auto& out = locCand[tid];
                                for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < n;) {
                                    const size_t stop = std::min(n, start + 256);
                                    for (size_t k = start; k < stop; ++k) {
                                        auto em = [&](uint64_t pred) {
                                            if (is_unres(loser, pred) && !bm_get(blocked[loser].data(), pred) &&
                                                bm_atomic_set(seenBm.data(), pred)) out.push_back(pred);
                                        };
                                        if (sym) layout.predecessors_sym(fWin[k], em); else layout.predecessors(fWin[k], loser, em);
                                    }
                                }
                            });
                            std::vector<uint64_t> cand;
                            for (int t = 0; t < w; ++t) cand.insert(cand.end(), locCand[t].begin(), locCand[t].end());
                            for (uint64_t p : cand) seenBm[p >> 3].store(0, std::memory_order_relaxed);
                            if (cand.empty()) break;

                            std::vector<std::vector<uint64_t>> locLoss(threads);
                            next.store(0, std::memory_order_relaxed);
                            const size_t nc = cand.size();
                            const int w2 = (nc >= 512) ? threads : 1;
                            parallel_workers(w2, [&](int tid) {
                                auto& out = locLoss[tid];
                                for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < nc;) {
                                    const size_t stop = std::min(nc, start + 256);
                                    for (size_t k = start; k < stop; ++k) {
                                        const uint64_t idx = cand[k];
                                        RetroLayout::Position p; layout.decode<false>(idx, p);
                                        const Board& b = p.board; uint32_t moves[256];
                                        const int nm = b.gen_pseudo(loser, moves, 256);
                                        bool allLose = true;
                                        for (int j = 0; j < nm; ++j) {
                                            if (b.sq[move_to(moves[j])]) continue;
                                            const uint64_t c = get_child(idx, p, moves[j]);
                                            if (c >= count || !bm_atomic_get(valid[winner].data(), c)) continue;
                                            if (!bm_atomic_get(win[winner].data(), c)) { allLose = false; break; }
                                        }
                                        if (allLose) out.push_back(idx);
                                    }
                                }
                            });
                            fLoss.clear();
                            for (int t = 0; t < w2; ++t) fLoss.insert(fLoss.end(), locLoss[t].begin(), locLoss[t].end());
                            if (fLoss.empty()) break;
                            std::sort(fLoss.begin(), fLoss.end());
                            for (uint64_t p : fLoss) bm_atomic_set(loss[loser].data(), p);
                            auto dl = std::make_unique<DeltaLayer>();
                            dl->write_from_sorted(tmpPrefix + "_adj_l" + std::to_string(loop) + "_" + std::to_string(d + 1) + ".dlt",
                                                  encode_dtc(loop, d + 1, dtcExpand127), fLoss);
                            dtcDeltas[loser].push_back(std::move(dl));
                            if (d + 1 > maxCov) maxCov = d + 1;
                        }
                    }
                    if (!dtcExpand127 && maxCov > maxDirectDtc) maxDirectDtc = maxCov;
                }
                bool allDone = true;
                for (int s = 0; s < kStreams; ++s) if (!done[s]) allDone = false;
                if (allDone) break;
                ++loop;
                if (loop > 0x3f && !dtcExpand127 && maxDirectDtc < 0x1fe) dtcExpand127 = true;
            }
            dtcLoop = (uint8_t)loop;
        }
        prof_mark("bm:dtc-adj");
    }

    // ---- Phase B2: Stream-merge DTC deltas -> `.lzw` & `.lzdtc` ----
    const uint64_t totalHashBytes = genCfg.hashMB * (1024ull * 1024ull);
    const uint64_t bmBytes = (count + 7) / 8;
    const uint64_t dtcLiveBytes = deps.ram_used_bytes() + bmBytes * (sym ? 3ull : 6ull);
    const uint64_t dtcCompBudget = calc_compress_mem_budget(totalHashBytes, dtcLiveBytes);
    if (!stream_merge_and_write(
            layout, sig, valid, win, loss, dtcDeltas, true, repRules, dtcLoop, dtcExpand127,
            genCfg.saveDtc, "cjk/" + name + ".lzdtc", 0xB19122DEu, "cjk/" + name + ".info",
            true, "sjk/" + name + ".lzw", keepWdl, wdlOut, genCfg.packInvalidDist,
            tmpPrefix + "_dtc", threads, dtcCompBudget, errOut, genCfg.lzwFast)) {
        return false;
    }
    // Delete all DTC delta temp files immediately!
    dtcDeltas[0].clear(); dtcDeltas[1].clear();
    prof_mark("bm:dtc-write");

    if (!needDtm) {
        win[0].reset(); win[1].reset();
        loss[0].reset(); loss[1].reset();
        valid[0].reset(); valid[1].reset();
        return true;
    }

    const std::string dtmPath = "dtm/" + name + ".lzdtm";

    if (repRules) {
        // ---- Phase B3 (Repetition-Rule Exact 18.2 DTM) ----
        // The shared solver uses the valid and outcome bitmaps during seeding.
        auto fastCap = [&](uint8_t piece, int childStream,
                           const RetroLayout::Position& pos, int from, int to) -> uint16_t {
            const auto& ct = capTargets[piece];
            if (ct.isKing) return 1;
            if (!ct.dep) return 0xFFFFu;
            return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
        };
        auto isValidFn = [&](int s, uint64_t i) -> bool {
            return bm_atomic_get(valid[s].data(), i);
        };
        auto wdlClassFn = [&](int s, uint64_t i) -> uint8_t {
            if (bm_atomic_get(win[s].data(), i)) return 2u;
            if (bm_atomic_get(loss[s].data(), i)) return 1u;
            return 0u;
        };
        const bool ok = finish_repetition_dtm(layout, sig, genCfg, deps, parentRefs, solveBudget, threads,
            isValidFn, wdlClassFn, fastCap, [&] {
                for (auto& plane : valid) plane.reset();
                for (auto& plane : win) plane.reset();
                for (auto& plane : loss) plane.reset();
            }, errOut);
        return ok;
    }

    // ---- Phase B3 (Non-Rep / Ultra-Low-RAM Wu-Beal Bitmap DTM, 1.25 B/idx) ----
    win[0].reset(); win[1].reset();
    loss[0].reset(); loss[1].reset();
    std::vector<std::unique_ptr<DeltaLayer>> dtmDeltas[2];
    const bool dtmOk = sym
        ? wu_beal_solve<true>(layout, capTargets, deps, tmpPrefix + "_dtm", true, false, threads,
                              valid, false, win, loss, dtmDeltas, nullptr, errOut)
        : wu_beal_solve<false>(layout, capTargets, deps, tmpPrefix + "_dtm", true, false, threads,
                               valid, false, win, loss, dtmDeltas, nullptr, errOut);
    if (!dtmOk) return false;
    prof_mark("bm:dtm");

    const uint64_t dtmLiveBytes = deps.ram_used_bytes() + bmBytes * (sym ? 3ull : 6ull);
    const uint64_t dtmCompBudget = calc_compress_mem_budget(totalHashBytes, dtmLiveBytes);
    if (!stream_merge_and_write(
            layout, sig, valid, win, loss, dtmDeltas, false, false, 0, false,
            true, dtmPath, 0xC7B382A6u, "dtm/" + name + ".info",
            false, "", false, wdlOut, genCfg.packInvalidDist,
            tmpPrefix + "_dtm", threads, dtmCompBudget, errOut)) {
        return false;
    }
    dtmDeltas[0].clear(); dtmDeltas[1].clear();
    win[0].reset(); win[1].reset();
    loss[0].reset(); loss[1].reset();
    valid[0].reset(); valid[1].reset();

    // Register in DepStore via streaming `.lzdtm` -> RAM or LZ4 cache!
    deps.store_from_lzdtm_file(sig, sym, cfg, dtmPath, parentRefs, threads);
    return true;
}

} // namespace xq
