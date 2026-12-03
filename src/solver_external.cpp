// solver_external.cpp - see solver_external.h
#include "solver_external.h"
#include "dtm_repetition.h"
#include "invalid_pack.h"
#include "lz4.h"
#include "thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <direct.h>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#define xq_fseek64 _fseeki64
#define xq_ftell64 _ftelli64
#else
#define xq_fseek64 fseeko
#define xq_ftell64 ftello
#endif

namespace xq {

namespace {

inline bool bm_get(const uint8_t* bm, uint64_t i) { return (bm[i >> 3] >> (i & 7)) & 1u; }
inline void bm_set(uint8_t* bm, uint64_t i) { bm[i >> 3] |= (uint8_t)(1u << (i & 7)); }
inline bool bm_atomic_set(std::atomic<uint8_t>* bm, uint64_t i) {
    const uint8_t mask = (uint8_t)(1u << (i & 7));
    if (bm[i >> 3].load(std::memory_order_relaxed) & mask) return false;
    return (bm[i >> 3].fetch_or(mask, std::memory_order_relaxed) & mask) == 0;
}

bool ext_file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

void atomic_replace_file(const std::string& tmpPath, const std::string& dstPath) {
    std::remove(dstPath.c_str());
    std::rename(tmpPath.c_str(), dstPath.c_str());
}

// Append-only compressed binary bucket file on disk (sequential I/O only).
// Integer buckets (`uint64_t` / `uint32_t`) are sorted, deduplicated per chunk,
// and gap-varint encoded (lossless set semantics, ~4-8x smaller temp disk I/O
// with zero LZ4 CPU overhead). Struct buckets are LZ4-compressed per chunk.
// Supports off-lock parallel chunk encoding via `encode_chunk` + `push_encoded`.
template<class T>
class SeqBucketFile {
public:
    struct EncodedChunk {
        uint32_t nItems = 0;
        uint32_t rawBytes = 0;
        uint32_t compBytes = 0; // 0 => uncompressed rawBytes payload
        std::vector<uint8_t> payload;
    };

private:
    std::string path_;
    FILE* f_ = nullptr;
    std::vector<T> buf_;
    EncodedChunk encScratch_;
    uint64_t count_ = 0;
    bool fileExists_ = false;
    bool keepOnDestroy_ = false;
    static constexpr size_t kFlushItems = 16384;

    struct ChunkHdr {
        uint32_t nItems;
        uint32_t rawBytes;
        uint32_t compBytes; // 0 => uncompressed rawBytes payload
    };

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

    bool ensure_append_open() {
        if (f_) return true;
        if (fileExists_) {
            f_ = std::fopen(path_.c_str(), "r+b");
            if (f_) xq_fseek64(f_, 0, SEEK_END);
        } else {
            f_ = std::fopen(path_.c_str(), "w+b");
        }
        if (f_) fileExists_ = true;
        return f_ != nullptr;
    }

    void write_encoded_locked(const EncodedChunk& enc) {
        if (enc.nItems == 0 || enc.payload.empty() || !ensure_append_open()) return;
        const ChunkHdr hdr{enc.nItems, enc.rawBytes, enc.compBytes};
        std::fwrite(&hdr, sizeof(hdr), 1, f_);
        std::fwrite(enc.payload.data(), 1, enc.payload.size(), f_);
    }

    void write_chunk_locked(std::vector<T>& chunk) {
        if (chunk.empty()) return;
        encode_chunk(chunk, encScratch_);
        write_encoded_locked(encScratch_);
    }

    void flush_locked() {
        if (buf_.empty()) return;
        write_chunk_locked(buf_);
        buf_.clear();
    }

public:
    static void encode_chunk(std::vector<T>& chunk, EncodedChunk& out, bool dedupInt = true) {
        out.nItems = 0;
        out.rawBytes = 0;
        out.compBytes = 0;
        out.payload.clear();
        if (chunk.empty()) return;
        if constexpr (std::is_same_v<T, uint64_t> || std::is_same_v<T, uint32_t>) {
            std::sort(chunk.begin(), chunk.end());
            size_t n = chunk.size();
            if (dedupInt) {
                n = size_t(std::unique(chunk.begin(), chunk.end()) - chunk.begin());
            }
            out.payload.resize(n * 10 + 16);
            uint8_t* p = out.payload.data();
            uint64_t prev = 0;
            for (size_t i = 0; i < n; ++i) {
                const uint64_t v = (uint64_t)chunk[i];
                p = put_varint_fast(p, v - prev);
                prev = v;
            }
            const size_t vBytes = size_t(p - out.payload.data());
            out.payload.resize(vBytes);
            out.nItems = (uint32_t)n;
            out.rawBytes = (uint32_t)vBytes;
            out.compBytes = 0;
        } else {
            const size_t n = chunk.size();
            const size_t rawBytes = n * sizeof(T);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(chunk.data());
            const size_t bound = lz4_fast_compress_bound(rawBytes);
            out.payload.resize(bound);
            const size_t cn = lz4_fast_compress(src, rawBytes, out.payload.data(), bound);
            out.nItems = (uint32_t)n;
            out.rawBytes = (uint32_t)rawBytes;
            if (cn > 0 && cn < rawBytes) {
                out.compBytes = (uint32_t)cn;
                out.payload.resize(cn);
            } else {
                out.compBytes = 0;
                out.payload.assign(src, src + rawBytes);
            }
        }
    }

    SeqBucketFile() = default;
    ~SeqBucketFile() {
        if (keepOnDestroy_) {
            flush_to_disk();
        } else {
            reset();
        }
    }

    void init(const std::string& p) { path_ = p; }
    const std::string& path() const { return path_; }
    void set_keep(bool v) { keepOnDestroy_ = v; }
    bool empty() const { return count_ == 0; }
    uint64_t size() const { return count_; }

    bool open_existing(const std::string& p, uint64_t cnt) {
        if (!ext_file_exists(p)) return false;
        path_ = p;
        count_ = cnt;
        fileExists_ = true;
        f_ = nullptr;
        buf_.clear();
        return true;
    }

    bool flush_to_disk() {
        if (count_ == 0) return true;
        if (!buf_.empty()) flush_locked();
        if (f_) {
            std::fflush(f_);
            std::fclose(f_);
            f_ = nullptr;
            fileExists_ = true;
        }
        return fileExists_;
    }

    void push(const T& item) {
        buf_.push_back(item);
        ++count_;
        if (buf_.size() >= kFlushItems) flush_locked();
    }

    void push_many(const T* items, size_t n) {
        if (!n) return;
        count_ += n;
        size_t off = 0;
        while (off < n) {
            const size_t take = std::min(n - off, kFlushItems - buf_.size());
            buf_.insert(buf_.end(), items + off, items + off + take);
            off += take;
            if (buf_.size() >= kFlushItems) flush_locked();
        }
    }

    void push_encoded(const EncodedChunk& enc) {
        if (enc.nItems == 0 || enc.payload.empty()) return;
        if (!buf_.empty()) flush_locked();
        write_encoded_locked(enc);
        count_ += enc.nItems;
    }

    template<class Fn>
    void consume(Fn&& fn) {
        if (fileExists_) {
            if (f_) {
                flush_locked();
                std::fflush(f_);
                xq_fseek64(f_, 0, SEEK_SET);
            } else {
                f_ = std::fopen(path_.c_str(), "rb");
            }
            if (f_) {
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
                    if constexpr (std::is_same_v<T, uint64_t> || std::is_same_v<T, uint32_t>) {
                        const uint8_t* p = payload;
                        const uint8_t* end = payload + hdr.rawBytes;
                        uint64_t cur = 0;
                        for (uint32_t i = 0; i < hdr.nItems; ++i) {
                            cur += get_varint(p, end);
                            fn((T)cur);
                        }
                    } else {
                        const T* items = reinterpret_cast<const T*>(payload);
                        for (uint32_t i = 0; i < hdr.nItems; ++i) fn(items[i]);
                    }
                }
            }
            for (const auto& v : buf_) fn(v);
        } else {
            for (const auto& v : buf_) fn(v);
        }
        reset();
    }

    void reset() {
        buf_.clear();
        buf_.shrink_to_fit();
        encScratch_.payload.clear();
        encScratch_.payload.shrink_to_fit();
        if (f_) {
            std::fclose(f_);
            f_ = nullptr;
        }
        if (fileExists_ && !path_.empty()) {
            std::remove(path_.c_str());
        }
        fileExists_ = false;
        count_ = 0;
    }
};

// Sorted gap-varint delta file for one (shard, stream, distance) settled layer.
// Always persisted to disk when count > 0 so checkpoint/resume can reload it.
struct ExtDeltaLayer {
    uint16_t code = 0;
    uint64_t count = 0;
    std::string path;
    bool created = false;
    bool keepOnDestroy = false;

    ~ExtDeltaLayer() { if (!keepOnDestroy) remove_file(); }
    void remove_file() {
        if (created && !path.empty()) { std::remove(path.c_str()); created = false; }
    }

    bool load_existing(const std::string& p, uint16_t outCode, uint64_t cnt) {
        if (!ext_file_exists(p)) return false;
        path = p;
        code = outCode;
        count = cnt;
        created = true;
        return true;
    }

    static inline void put_varint(std::vector<uint8_t>& buf, uint64_t v) {
        while (v >= 0x80u) { buf.push_back((uint8_t)((v & 0x7Fu) | 0x80u)); v >>= 7; }
        buf.push_back((uint8_t)v);
    }

    bool write_from_shard_frontier(const std::string& p, uint16_t outCode,
                                   const uint8_t* frontier, const uint8_t* winBm,
                                   bool wantWin, uint64_t shardLen) {
        code = outCode;
        path = p;
        count = 0;
        const size_t bmBytes = (size_t)((shardLen + 7) / 8);
        const uint64_t nWords = (shardLen + 63) / 64;
        std::vector<uint8_t> buf;
        buf.reserve(16384);
        FILE* f = nullptr;
        uint64_t prev = 0;

        auto flush = [&]() -> bool {
            if (!f) { f = std::fopen(path.c_str(), "wb"); if (!f) return false; created = true; }
            if (!buf.empty()) {
                if (std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) return false;
                buf.clear();
            }
            return true;
        };

        for (uint64_t w = 0; w < nWords; ++w) {
            uint64_t fw = 0, ww = 0;
            const size_t boff = (size_t)(w * 8);
            const size_t rem = std::min<size_t>(8, bmBytes - boff);
            std::memcpy(&fw, frontier + boff, rem);
            if (!fw) continue;
            std::memcpy(&ww, winBm + boff, rem);
            uint64_t mask = wantWin ? (fw & ww) : (fw & ~ww);
            if (!mask) continue;
            const uint64_t base = w * 64;
            while (mask) {
                const unsigned bit = ctz64(mask);
                mask &= mask - 1;
                const uint64_t li = base + bit;
                if (li >= shardLen) break;
                const uint64_t delta = (count == 0) ? li : (li - prev);
                prev = li;
                ++count;
                put_varint(buf, delta);
                if (buf.size() >= 65536) {
                    if (!flush()) { std::fclose(f); remove_file(); return false; }
                }
            }
        }
        if (count > 0) {
            if (!flush()) { if (f) std::fclose(f); remove_file(); return false; }
            std::fclose(f);
        }
        return true;
    }

    // Write strictly ascending shard-local indices (used by sparse DTC adjudication).
    bool write_from_sorted_local(const std::string& p, uint16_t outCode,
                                 const uint64_t* localIdxs, size_t n) {
        code = outCode;
        path = p;
        count = n;
        if (n == 0) return true;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        created = true;
        std::vector<uint8_t> buf;
        buf.reserve(std::min<size_t>(n * 2 + 16, 65536));
        uint64_t prev = 0;
        for (size_t k = 0; k < n; ++k) {
            const uint64_t delta = (k == 0) ? localIdxs[k] : (localIdxs[k] - prev);
            prev = localIdxs[k];
            put_varint(buf, delta);
            if (buf.size() >= 65536) {
                if (std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) {
                    std::fclose(f); remove_file(); return false;
                }
                buf.clear();
            }
        }
        if (!buf.empty() && std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) {
            std::fclose(f); remove_file(); return false;
        }
        std::fclose(f);
        return true;
    }

    struct Reader {
        const ExtDeltaLayer* layer = nullptr;
        FILE* f = nullptr;
        std::vector<uint8_t> buf;
        size_t pos = 0, len = 0;
        uint64_t readCount = 0;
        uint64_t curLocalIdx = UINT64_MAX;

        void open(const ExtDeltaLayer& dl) {
            close();
            layer = &dl;
            readCount = 0;
            curLocalIdx = UINT64_MAX;
            if (dl.count == 0 || !dl.created) return;
            f = std::fopen(dl.path.c_str(), "rb");
            if (!f) return;
            buf.resize(8192);
            pos = 0; len = 0;
            advance();
        }
        void close() { if (f) { std::fclose(f); f = nullptr; } buf.clear(); }
        ~Reader() { close(); }

        inline bool next_byte(uint8_t& b) {
            if (!f) return false;
            if (pos == len) {
                len = std::fread(buf.data(), 1, buf.size(), f);
                pos = 0;
                if (!len) return false;
            }
            b = buf[pos++];
            return true;
        }
        void advance() {
            if (readCount >= layer->count) { curLocalIdx = UINT64_MAX; return; }
            uint64_t delta = 0;
            unsigned shift = 0;
            for (;;) {
                uint8_t b = 0;
                if (!next_byte(b)) { curLocalIdx = UINT64_MAX; return; }
                delta |= uint64_t(b & 0x7Fu) << shift;
                if (!(b & 0x80u)) break;
                shift += 7;
            }
            curLocalIdx = (readCount == 0) ? delta : (curLocalIdx + delta);
            ++readCount;
        }
    };
};

// On-disk bitmap store for one shard: [valid, win, loss, curF] per stream.
struct ShardFile {
    uint64_t start = 0;
    uint64_t len = 0;
    size_t bmBytes = 0;
    std::string path;
    bool created = false;
    bool keepOnDestroy = false;

    ~ShardFile() { if (!keepOnDestroy) remove_file(); }
    void remove_file() {
        if (created && !path.empty()) { std::remove(path.c_str()); created = false; }
    }

    // Plane layout inside shard file: for s = 0..kStreams-1:
    //   0: valid, 1: win, 2: loss, 3: curF
    bool create_zero(const std::string& p, uint64_t lo, uint64_t length, int kStreams) {
        path = p;
        start = lo;
        len = length;
        bmBytes = (size_t)((len + 7) / 8);
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        created = true;
        std::vector<uint8_t> zeros(std::min<size_t>(bmBytes, 65536), 0);
        const uint64_t totalBytes = uint64_t(bmBytes) * 4u * (uint64_t)kStreams;
        uint64_t rem = totalBytes;
        while (rem > 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(rem, zeros.size());
            if (std::fwrite(zeros.data(), 1, chunk, f) != chunk) { std::fclose(f); remove_file(); return false; }
            rem -= chunk;
        }
        std::fclose(f);
        return true;
    }

    bool open_existing(const std::string& p, uint64_t lo, uint64_t length, int kStreams) {
        path = p;
        start = lo;
        len = length;
        bmBytes = (size_t)((len + 7) / 8);
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        const uint64_t expected = uint64_t(bmBytes) * 4u * (uint64_t)kStreams;
        const bool ok = (xq_fseek64(f, 0, SEEK_END) == 0) &&
                        ((uint64_t)xq_ftell64(f) == expected);
        std::fclose(f);
        if (!ok) return false;
        created = true;
        return true;
    }

    uint64_t plane_offset(int s, int plane) const {
        return (uint64_t(s) * 4u + (uint64_t)plane) * uint64_t(bmBytes);
    }

    bool read_plane(int s, int plane, uint8_t* dst) const {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        const bool ok = (xq_fseek64(f, (int64_t)plane_offset(s, plane), SEEK_SET) == 0) &&
                        (std::fread(dst, 1, bmBytes, f) == bmBytes);
        std::fclose(f);
        return ok;
    }

    bool write_plane(int s, int plane, const uint8_t* src) const {
        FILE* f = std::fopen(path.c_str(), "r+b");
        if (!f) return false;
        const bool ok = (xq_fseek64(f, (int64_t)plane_offset(s, plane), SEEK_SET) == 0) &&
                        (std::fwrite(src, 1, bmBytes, f) == bmBytes);
        std::fclose(f);
        return ok;
    }
};

struct CrossQuery {
    uint64_t targetGlobalIdx;
    uint32_t ownerShard;
    uint32_t candId;
    uint8_t oppStream;
};

struct PendingLossCand {
    uint64_t globalIdx;
    uint16_t capLongest;
    uint8_t side;
    uint8_t rejected;
};

struct ExtCheckpoint {
    int metric = -1; // 0 = DTC, 1 = DTM
    uint32_t completedD = 0;
    uint32_t numShards = 0;
    uint64_t shardEntries = 0;
};

void write_checkpoint(const std::string& dir, int metric, uint32_t completedD,
                      uint32_t numShards, uint64_t shardEntries) {
    const std::string tmp = dir + "/checkpoint.meta.tmp";
    const std::string dst = dir + "/checkpoint.meta";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "metric=%d d=%u shards=%u shardEntries=%llu\n",
                 metric, completedD, numShards, (unsigned long long)shardEntries);
    std::fclose(f);
    atomic_replace_file(tmp, dst);
}

bool read_checkpoint(const std::string& dir, ExtCheckpoint& cp) {
    const std::string p = dir + "/checkpoint.meta";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    unsigned long long se = 0;
    const int n = std::fscanf(f, "metric=%d d=%u shards=%u shardEntries=%llu",
                              &cp.metric, &cp.completedD, &cp.numShards, &se);
    std::fclose(f);
    if (n != 4) return false;
    cp.shardEntries = (uint64_t)se;
    return (cp.metric == 0 || cp.metric == 1) && cp.numShards > 0 && cp.shardEntries > 0;
}

bool save_deltas_manifest(const std::string& dir, const char* tag, int kStreams,
                          const std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> (&deltas)[2]) {
    const std::string tmp = dir + "/deltas_" + tag + ".manifest.tmp";
    const std::string dst = dir + "/deltas_" + tag + ".manifest";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    for (int s = 0; s < kStreams; ++s) {
        for (size_t m = 0; m < deltas[s].size(); ++m) {
            for (const auto& dl : deltas[s][m]) {
                if (!dl || dl->count == 0 || !dl->created) continue;
                std::fprintf(f, "%zu %d %u %llu %s\n",
                             m, s, (unsigned)dl->code, (unsigned long long)dl->count, dl->path.c_str());
            }
        }
    }
    std::fclose(f);
    atomic_replace_file(tmp, dst);
    return true;
}

bool load_deltas_manifest(const std::string& dir, const char* tag, int kStreams, uint32_t numShards,
                          std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> (&deltas)[2]) {
    const std::string p = dir + "/deltas_" + tag + ".manifest";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    char line[1024];
    while (std::fgets(line, sizeof(line), f)) {
        uint32_t m = 0; int s = 0; unsigned code = 0; unsigned long long cnt = 0;
        char pathBuf[768];
        if (std::sscanf(line, "%u %d %u %llu %767[^\r\n]", &m, &s, &code, &cnt, pathBuf) != 5) {
            std::fclose(f);
            return false;
        }
        if (s < 0 || s >= kStreams || m >= numShards) { std::fclose(f); return false; }
        auto dl = std::make_unique<ExtDeltaLayer>();
        if (!dl->load_existing(pathBuf, (uint16_t)code, (uint64_t)cnt)) {
            std::fclose(f);
            return false;
        }
        deltas[s][m].push_back(std::move(dl));
    }
    std::fclose(f);
    return true;
}

using ExtBucketKey = uint64_t;
inline ExtBucketKey ext_bkey(uint32_t d, int s, uint32_t m) {
    return (uint64_t(d) << 33) | (uint64_t(s) << 32) | m;
}
inline void ext_decode_bkey(ExtBucketKey k, uint32_t& d, int& s, uint32_t& m) {
    m = (uint32_t)(k & 0xFFFFFFFFull);
    s = (int)((k >> 32) & 1ull);
    d = (uint32_t)(k >> 33);
}

bool save_seeds_manifest(const std::string& dir, const char* tag,
                         std::map<ExtBucketKey, std::unique_ptr<SeqBucketFile<uint64_t>>>& seedWin,
                         std::map<ExtBucketKey, std::unique_ptr<SeqBucketFile<uint64_t>>>& seedLoss) {
    const std::string tmp = dir + "/seeds_" + tag + ".manifest.tmp";
    const std::string dst = dir + "/seeds_" + tag + ".manifest";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    auto dump = [&](int isWin, std::map<ExtBucketKey, std::unique_ptr<SeqBucketFile<uint64_t>>>& mp) {
        for (auto& kv : mp) {
            if (!kv.second || kv.second->empty()) continue;
            kv.second->flush_to_disk();
            uint32_t d = 0, m = 0; int s = 0;
            ext_decode_bkey(kv.first, d, s, m);
            std::fprintf(f, "%d %u %d %u %llu %s\n",
                         isWin, d, s, m, (unsigned long long)kv.second->size(),
                         kv.second->path().c_str());
        }
    };
    dump(1, seedWin);
    dump(0, seedLoss);
    std::fclose(f);
    atomic_replace_file(tmp, dst);
    return true;
}

bool load_seeds_manifest(const std::string& dir, const char* tag, int kStreams, uint32_t numShards,
                         std::map<ExtBucketKey, std::unique_ptr<SeqBucketFile<uint64_t>>>& seedWin,
                         std::map<ExtBucketKey, std::unique_ptr<SeqBucketFile<uint64_t>>>& seedLoss) {
    const std::string p = dir + "/seeds_" + tag + ".manifest";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    char line[1024];
    while (std::fgets(line, sizeof(line), f)) {
        int isWin = 0, s = 0; uint32_t d = 0, m = 0; unsigned long long cnt = 0;
        char pathBuf[768];
        if (std::sscanf(line, "%d %u %d %u %llu %767[^\r\n]",
                        &isWin, &d, &s, &m, &cnt, pathBuf) != 6) {
            std::fclose(f);
            return false;
        }
        if (s < 0 || s >= kStreams || m >= numShards) { std::fclose(f); return false; }
        auto bf = std::make_unique<SeqBucketFile<uint64_t>>();
        if (!bf->open_existing(pathBuf, (uint64_t)cnt)) {
            std::fclose(f);
            return false;
        }
        auto& mp = isWin ? seedWin : seedLoss;
        mp[ext_bkey(d, s, m)] = std::move(bf);
    }
    std::fclose(f);
    return true;
}

// Run one external-memory sharded Wu-Beal pass (DTC or DTM).
template<bool SingleStream>
bool external_wu_beal_pass(const RetroLayout& layout,
                           const CaptureTarget capTargets[16], DepStore& deps,
                           const std::string& dir, const char* tag,
                           bool forDtm, bool isRepDtc, int threads,
                           std::vector<ShardFile>& shards,
                           uint64_t shardEntries, bool buildValid,
                           bool resume, uint32_t startD,
                           std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> (&deltasOut)[2],
                           uint32_t* maxDirectOut,
                           std::string& errOut) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const uint64_t count = layout.count;
    const uint32_t numShards = (uint32_t)shards.size();
    const int metricId = forDtm ? 1 : 0;

    for (int s = 0; s < kStreams; ++s) {
        deltasOut[s].clear();
        deltasOut[s].resize(numShards);
    }

    auto shard_of = [&](uint64_t idx) -> uint32_t {
        return (uint32_t)(idx / shardEntries);
    };
    auto fast_capture = [&](uint8_t piece, int childStream,
                            const RetroLayout::Position& pos, int from, int to) -> uint16_t {
        const auto& ct = capTargets[piece];
        if (ct.isKing) return 1;
        if (!ct.dep) return 0xFFFFu;
        return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
    };

    // Per-(shard, stream, distance) seed buckets (on-disk append-only).
    std::map<ExtBucketKey, std::unique_ptr<SeqBucketFile<uint64_t>>> seedWin, seedLoss;
    std::mutex seedMtx;

    auto push_seed = [&](bool isWin, uint32_t d, int s, uint32_t m, const uint64_t* idxs, size_t n) {
        if (!n) return;
        std::lock_guard<std::mutex> lk(seedMtx);
        auto& mp = isWin ? seedWin : seedLoss;
        const ExtBucketKey k = ext_bkey(d, s, m);
        auto it = mp.find(k);
        if (it == mp.end()) {
            auto bf = std::make_unique<SeqBucketFile<uint64_t>>();
            bf->init(dir + "/" + tag + (isWin ? "_sw_" : "_sl_") +
                     std::to_string(m) + "_" + char('0' + s) + "_" + std::to_string(d) + ".bkt");
            it = mp.emplace(k, std::move(bf)).first;
        }
        it->second->push_many(idxs, n);
    };

    // Reusable single-shard RAM working buffers (ONLY 1 shard in RAM at a time!).
    const size_t maxBmBytes = shards[0].bmBytes;
    LargeBuf<uint8_t> validBuf[2], winBuf[2], lossBuf[2], curFBuf[2], nextFBuf[2];
    for (int s = 0; s < kStreams; ++s) {
        if (!validBuf[s].allocate(maxBmBytes, true) ||
            !winBuf[s].allocate(maxBmBytes, true) ||
            !lossBuf[s].allocate(maxBmBytes, true) ||
            !curFBuf[s].allocate(maxBmBytes, true) ||
            !nextFBuf[s].allocate(maxBmBytes, true)) {
            errOut = "OOM external shard working buffers";
            return false;
        }
    }

    // ---- Step 1: Seed shard-by-shard (or reload manifests on resume!) ----
    const auto& g = retro_geo();
    std::atomic<bool> overflow{false};
    uint32_t firstD = 1;
    if (resume) {
        if (!load_deltas_manifest(dir, tag, kStreams, numShards, deltasOut) ||
            !load_seeds_manifest(dir, tag, kStreams, numShards, seedWin, seedLoss)) {
            // Fall back to fresh pass if manifests are missing/corrupt
            for (int s = 0; s < kStreams; ++s) {
                deltasOut[s].clear();
                deltasOut[s].resize(numShards);
            }
            seedWin.clear();
            seedLoss.clear();
            resume = false;
        } else {
            firstD = std::max<uint32_t>(1u, startD);
            if (prof_enabled()) {
                std::fprintf(stderr, "[prof] external-backend %s resumed at d=%u\n", tag, firstD);
            }
        }
    }
    if (!resume) {
        const bool useBatchCap = has_disk_capture_target(capTargets);
        for (uint32_t m = 0; m < numShards; ++m) {
            const ShardFile& sh = shards[m];
            for (int s = 0; s < kStreams; ++s) {
                if (buildValid) std::memset(validBuf[s].data(), 0, sh.bmBytes);
                else sh.read_plane(s, 0, validBuf[s].data());
                std::memset(winBuf[s].data(), 0, sh.bmBytes);
                std::memset(lossBuf[s].data(), 0, sh.bmBytes);
                std::memset(curFBuf[s].data(), 0, sh.bmBytes);
            }

            std::atomic<uint64_t> next{0};
            if (useBatchCap) {
                // Gap 3: macro-batch disk LZ4 capture queries via DepStore::probe_batch
                constexpr uint64_t kMacro = 65536;
                std::vector<BatchCaptureResolver::SlotSummary> slots;
                std::vector<BatchCaptureResolver> resolvers(threads);
                for (uint64_t macroLo = 0; macroLo < sh.len; macroLo += kMacro) {
                    const uint64_t macroHi = std::min(sh.len, macroLo + kMacro);
                    const uint64_t macroLen = macroHi - macroLo;
                    slots.assign((size_t)(macroLen * kStreams), BatchCaptureResolver::SlotSummary{});
                    for (auto& r : resolvers) r.clear();
                    std::atomic<uint64_t> nextRel{0};
                    parallel_workers(threads, [&](int tid) {
                        auto& res = resolvers[tid];
                        constexpr uint64_t batch = 4096; // aligned to 8 for validBuf byte ownership
                        for (uint64_t rLo; (rLo = nextRel.fetch_add(batch, std::memory_order_relaxed)) < macroLen;) {
                            const uint64_t rHi = std::min(macroLen, rLo + batch);
                            for (uint64_t rel = rLo; rel < rHi; ++rel) {
                                const uint64_t li = macroLo + rel;
                                const uint64_t gi = sh.start + li;
                                RetroLayout::Position p;
                                const bool okBoard = layout.decode<true>(gi, p);
                                const auto& b = p.board;
                                const bool face = okBoard &&
                                    (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                                    !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                                for (int s = 0; s < kStreams; ++s) {
                                    const uint32_t slotId = (uint32_t)(rel * kStreams + s);
                                    auto& ss = slots[slotId];
                                    if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1])) {
                                        ss.invalid = 1;
                                        continue;
                                    }
                                    if (buildValid) bm_set(validBuf[s].data(), li);
                                    uint32_t moves[256];
                                    const int nm = b.gen_pseudo(s, moves, 256);
                                    for (int k = 0; k < nm; ++k) {
                                        const uint32_t mv = moves[k];
                                        const int from = move_from(mv), to = move_to(mv);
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
                                            if (gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to] == kNoRank)
                                                ss.blocked = 1;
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
                        const uint64_t gi = sh.start + macroLo + rel;
                        for (int s = 0; s < kStreams; ++s) {
                            const auto& ss = slots[(size_t)(rel * kStreams + s)];
                            if (ss.invalid) continue;
                            if (!isRepDtc && (ss.shortest > kDistance || (!ss.quiet && !ss.blocked && ss.longest == kDistance))) {
                                overflow.store(true, std::memory_order_relaxed);
                                continue;
                            }
                            if (ss.shortest && ss.shortest <= kDistance) {
                                push_seed(true, ss.shortest, s, m, &gi, 1);
                            } else if (!ss.blocked && !ss.quiet) {
                                const uint32_t ld = (forDtm ? ss.longest : 0u) + 1u;
                                if (ld <= kDistance) push_seed(false, ld, s, m, &gi, 1);
                            }
                        }
                    }
                }
            } else {
                parallel_workers(threads, [&](int) {
                    std::map<uint32_t, std::vector<uint64_t>> locW[kStreams], locL[kStreams];
                    constexpr uint64_t batch = 4096; // aligned to 8 for validBuf byte ownership
                    for (uint64_t lo; (lo = next.fetch_add(batch, std::memory_order_relaxed)) < sh.len;) {
                        const uint64_t hi = std::min(sh.len, lo + batch);
                        for (uint64_t li = lo; li < hi; ++li) {
                            const uint64_t gi = sh.start + li;
                            RetroLayout::Position p;
                            const bool okBoard = layout.decode<true>(gi, p);
                            const auto& b = p.board;
                            const bool face = okBoard &&
                                (g.routes[b.kingPos[0]][b.kingPos[1]].flags & RetroGeometry::File) &&
                                !p.occupied.intersects(g.routes[b.kingPos[0]][b.kingPos[1]].between);
                            for (int s = 0; s < kStreams; ++s) {
                                if (!okBoard || face || layout.in_check(p, p.occupied, s ^ 1, b.kingPos[s ^ 1]))
                                    continue;
                                if (buildValid) bm_set(validBuf[s].data(), li);
                                uint16_t shortest = 0, longest = 0;
                                bool blocked = false, hasQuiet = false;
                                uint32_t moves[256];
                                const int nm = b.gen_pseudo(s, moves, 256);
                                for (int k = 0; k < nm; ++k) {
                                    const uint32_t mv = moves[k];
                                    const int from = move_from(mv), to = move_to(mv);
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
                                if (!isRepDtc && (shortest > kDistance || (!hasQuiet && !blocked && longest == kDistance))) {
                                    overflow.store(true, std::memory_order_relaxed);
                                    continue;
                                }
                                if (shortest && shortest <= kDistance) {
                                    auto& vec = locW[s][shortest];
                                    vec.push_back(gi);
                                    if (vec.size() >= 2048) { push_seed(true, shortest, s, m, vec.data(), vec.size()); vec.clear(); }
                                } else if (!blocked && !hasQuiet) {
                                    const uint32_t ld = (forDtm ? longest : 0u) + 1u;
                                    if (ld <= kDistance) {
                                        auto& vec = locL[s][ld];
                                        vec.push_back(gi);
                                        if (vec.size() >= 2048) { push_seed(false, ld, s, m, vec.data(), vec.size()); vec.clear(); }
                                    }
                                }
                            }
                        }
                    }
                    for (int s = 0; s < kStreams; ++s) {
                        for (auto& kv : locW[s]) push_seed(true, kv.first, s, m, kv.second.data(), kv.second.size());
                        for (auto& kv : locL[s]) push_seed(false, kv.first, s, m, kv.second.data(), kv.second.size());
                    }
                });
            }

            for (int s = 0; s < kStreams; ++s) {
                if (buildValid && !sh.write_plane(s, 0, validBuf[s].data())) { errOut = "shard write valid failed"; return false; }
                if (!sh.write_plane(s, 1, winBuf[s].data()) ||
                    !sh.write_plane(s, 2, lossBuf[s].data()) ||
                    !sh.write_plane(s, 3, curFBuf[s].data())) {
                    errOut = "shard write init planes failed"; return false;
                }
            }
        }
        if (overflow.load()) { errOut = "external seed distance overflow"; return false; }
        // Persist initial d=0 checkpoint (all seeds flushed + empty deltas manifest)
        save_deltas_manifest(dir, tag, kStreams, deltasOut);
        save_seeds_manifest(dir, tag, seedWin, seedLoss);
        write_checkpoint(dir, metricId, 0, numShards, shardEntries);
    }

    // Optional test hook: stop cleanly after completing layer `stopAfterD` (preserving checkpoint)
    uint32_t stopAfterD = 0;
    int stopMetric = -1;
    if (const char* envD = std::getenv("XQ_EXT_STOP_AFTER_D")) {
        const int v = std::atoi(envD);
        if (v > 0) stopAfterD = (uint32_t)v;
    }
    if (const char* envM = std::getenv("XQ_EXT_STOP_METRIC")) {
        stopMetric = std::atoi(envM);
    }

    // ---- Step 2: Distance-ordered External-Memory Sharded Propagation ----
    uint32_t maxDirect = 0;
    if (isRepDtc && resume) {
        for (int s = 0; s < kStreams; ++s)
            for (const auto& vec : deltasOut[s])
                for (const auto& dl : vec)
                    if (dl && dl->count > 0 && dl->code > maxDirect) maxDirect = dl->code;
    }
    LargeBuf<uint8_t> seenLocal[2];
    for (int s = 0; s < kStreams; ++s) seenLocal[s].allocate(maxBmBytes, true);

    for (uint32_t d = firstD; d <= kDistance; ++d) {
        // Per-shard cross-shard message buckets for layer `d`
        std::vector<SeqBucketFile<uint64_t>> winMsg[kStreams];
        std::vector<SeqBucketFile<uint64_t>> candLossMsg[kStreams];
        for (int s = 0; s < kStreams; ++s) {
            winMsg[s].resize(numShards);
            candLossMsg[s].resize(numShards);
            for (uint32_t m = 0; m < numShards; ++m) {
                winMsg[s][m].init(dir + "/" + tag + "_wm_" + char('0' + s) + "_" + std::to_string(m) + ".bkt");
                candLossMsg[s][m].init(dir + "/" + tag + "_cm_" + char('0' + s) + "_" + std::to_string(m) + ".bkt");
            }
        }

        // ---- Phase 2.1: Inject seeds, emit delta layers, generate predecessor messages ----
        bool anyCur = false;
        for (uint32_t m = 0; m < numShards; ++m) {
            const ShardFile& sh = shards[m];
            for (int s = 0; s < kStreams; ++s) {
                bool dirty = false;
                sh.read_plane(s, 1, winBuf[s].data());
                sh.read_plane(s, 2, lossBuf[s].data());
                sh.read_plane(s, 3, curFBuf[s].data());

                auto itW = seedWin.find(ext_bkey(d, s, m));
                if (itW != seedWin.end()) {
                    itW->second->consume([&](uint64_t gi) {
                        const uint64_t li = gi - sh.start;
                        if (!bm_get(winBuf[s].data(), li) && !bm_get(lossBuf[s].data(), li)) {
                            bm_set(winBuf[s].data(), li);
                            bm_set(curFBuf[s].data(), li);
                            dirty = true;
                        }
                    });
                    seedWin.erase(itW);
                }
                auto itL = seedLoss.find(ext_bkey(d, s, m));
                if (itL != seedLoss.end()) {
                    itL->second->consume([&](uint64_t gi) {
                        const uint64_t li = gi - sh.start;
                        if (!bm_get(winBuf[s].data(), li) && !bm_get(lossBuf[s].data(), li)) {
                            bm_set(lossBuf[s].data(), li);
                            bm_set(curFBuf[s].data(), li);
                            dirty = true;
                        }
                    });
                    seedLoss.erase(itL);
                }
                if (dirty) {
                    sh.write_plane(s, 1, winBuf[s].data());
                    sh.write_plane(s, 2, lossBuf[s].data());
                }

                // Check if curF has any bits set
                bool hasBit = false;
                for (size_t i = 0; i < sh.bmBytes; ++i) if (curFBuf[s][i]) { hasBit = true; break; }
                if (!hasBit) continue;
                anyCur = true;

                // Emit sorted delta files for this shard at distance `d`
                const uint16_t winCode = isRepDtc
                    ? (uint16_t)std::min<uint32_t>(d, 0x3FCu)
                    : (uint16_t)(forDtm ? (kWin | d) : d);
                const uint16_t lossCode = isRepDtc
                    ? (uint16_t)std::min<uint32_t>(d, 0x3FCu)
                    : (uint16_t)d;
                auto dw = std::make_unique<ExtDeltaLayer>();
                if (!dw->write_from_shard_frontier(
                        dir + "/" + tag + "_dw_" + std::to_string(m) + "_" + char('0' + s) + "_" + std::to_string(d) + ".dlt",
                        winCode, curFBuf[s].data(), winBuf[s].data(), true, sh.len)) {
                    errOut = "ext write delta win failed"; return false;
                }
                if (dw->count) {
                    if (isRepDtc && winCode > maxDirect) maxDirect = winCode;
                    deltasOut[s][m].push_back(std::move(dw));
                }

                auto dl = std::make_unique<ExtDeltaLayer>();
                if (!dl->write_from_shard_frontier(
                        dir + "/" + tag + "_dl_" + std::to_string(m) + "_" + char('0' + s) + "_" + std::to_string(d) + ".dlt",
                        lossCode, curFBuf[s].data(), winBuf[s].data(), false, sh.len)) {
                    errOut = "ext write delta loss failed"; return false;
                }
                if (dl->count) {
                    if (isRepDtc && lossCode > maxDirect) maxDirect = lossCode;
                    deltasOut[s][m].push_back(std::move(dl));
                }

                // Scan curF in parallel -> emit predecessor messages into winMsg / candLossMsg.
                // Sort + dedup + gap-varint encode off-lock on all worker threads, holding per-shard
                // mutex only for the sequential fwrite.
                const int pred = SingleStream ? 0 : (s ^ 1);
                const uint64_t nWords = (sh.len + 63) / 64;
                std::atomic<uint64_t> nextWord{0};
                std::unique_ptr<std::mutex[]> msgMtx(new std::mutex[numShards]);
                constexpr size_t kMsgFlush = 65536;
                parallel_workers(threads, [&](int) {
                    std::vector<std::vector<uint64_t>> lWin(numShards), lCand(numShards);
                    SeqBucketFile<uint64_t>::EncodedChunk enc;
                    auto flush_vec = [&](std::vector<uint64_t>& vec, SeqBucketFile<uint64_t>& dst, uint32_t pm) {
                        if (vec.empty()) return;
                        SeqBucketFile<uint64_t>::encode_chunk(vec, enc, /*dedupInt=*/true);
                        vec.clear();
                        std::lock_guard<std::mutex> lk(msgMtx[pm]);
                        dst.push_encoded(enc);
                    };
                    for (uint64_t wStart; (wStart = nextWord.fetch_add(64, std::memory_order_relaxed)) < nWords;) {
                        const uint64_t wStop = std::min(nWords, wStart + 64);
                        for (uint64_t w = wStart; w < wStop; ++w) {
                            uint64_t fw = 0, ww = 0;
                            const size_t boff = (size_t)(w * 8);
                            const size_t rem = std::min<size_t>(8, sh.bmBytes - boff);
                            std::memcpy(&fw, curFBuf[s].data() + boff, rem);
                            if (!fw) continue;
                            std::memcpy(&ww, winBuf[s].data() + boff, rem);
                            const uint64_t base = w * 64;
                            while (fw) {
                                const unsigned bit = ctz64(fw);
                                fw &= fw - 1;
                                const uint64_t li = base + bit;
                                if (li >= sh.len) break;
                                const uint64_t gi = sh.start + li;
                                const bool isWin = ((ww >> bit) & 1u) != 0;
                                auto emit = [&](uint64_t pi) {
                                    const uint32_t pm = shard_of(pi);
                                    if (!isWin) {
                                        lWin[pm].push_back(pi);
                                        if (lWin[pm].size() >= kMsgFlush) flush_vec(lWin[pm], winMsg[pred][pm], pm);
                                    } else {
                                        lCand[pm].push_back(pi);
                                        if (lCand[pm].size() >= kMsgFlush) flush_vec(lCand[pm], candLossMsg[pred][pm], pm);
                                    }
                                };
                                if (SingleStream) layout.predecessors_sym(gi, emit);
                                else layout.predecessors(gi, pred, emit);
                            }
                        }
                    }
                    for (uint32_t pm = 0; pm < numShards; ++pm) {
                        if (!lWin[pm].empty()) flush_vec(lWin[pm], winMsg[pred][pm], pm);
                        if (!lCand[pm].empty()) flush_vec(lCand[pm], candLossMsg[pred][pm], pm);
                    }
                });
            }
        }

        if (!anyCur) {
            if (seedWin.empty() && seedLoss.empty()) break;
            continue;
        }

        // ---- Phase 2.2a: Per-shard candidate LOSS check (intra-shard immediate, cross-shard queued) ----
        std::vector<SeqBucketFile<CrossQuery>> queryBkt(numShards);
        std::vector<SeqBucketFile<uint32_t>> rejectBkt(numShards);
        for (uint32_t m = 0; m < numShards; ++m) {
            queryBkt[m].init(dir + "/" + tag + "_q_" + std::to_string(m) + ".bkt");
            rejectBkt[m].init(dir + "/" + tag + "_r_" + std::to_string(m) + ".bkt");
        }
        std::vector<std::string> pendPaths(numShards);
        std::vector<uint32_t> pendCounts(numShards, 0);
        // Immediate intra-shard proven losses for shard m -> stored in a small bucket
        std::vector<SeqBucketFile<uint64_t>> immediateLoss[kStreams];
        for (int s = 0; s < kStreams; ++s) {
            immediateLoss[s].resize(numShards);
            for (uint32_t m = 0; m < numShards; ++m)
                immediateLoss[s][m].init(dir + "/" + tag + "_il_" + char('0' + s) + "_" + std::to_string(m) + ".bkt");
        }

        for (uint32_t m = 0; m < numShards; ++m) {
            bool anyCand = false;
            for (int s = 0; s < kStreams; ++s) if (!candLossMsg[s][m].empty()) anyCand = true;
            if (!anyCand) continue;

            const ShardFile& sh = shards[m];
            for (int s = 0; s < kStreams; ++s) {
                sh.read_plane(s, 0, validBuf[s].data());
                sh.read_plane(s, 1, winBuf[s].data());
                sh.read_plane(s, 2, lossBuf[s].data());
                std::memset(seenLocal[s].data(), 0, sh.bmBytes);
            }

            std::vector<PendingLossCand> pends;
            for (int s = 0; s < kStreams; ++s) {
                if (candLossMsg[s][m].empty()) continue;
                const int opp = SingleStream ? 0 : (s ^ 1);
                std::vector<uint64_t> uniqueCands;
                candLossMsg[s][m].consume([&](uint64_t gi) {
                    const uint64_t li = gi - sh.start;
                    if (!bm_get(validBuf[s].data(), li) ||
                        bm_get(winBuf[s].data(), li) ||
                        bm_get(lossBuf[s].data(), li) ||
                        bm_get(seenLocal[s].data(), li)) return;
                    bm_set(seenLocal[s].data(), li);
                    uniqueCands.push_back(gi);
                });
                if (uniqueCands.empty()) continue;

                // Evaluate candidates in parallel against intra-shard winBuf[opp] + captures
                std::mutex pMtx;
                std::unique_ptr<std::mutex[]> qBktMtx(new std::mutex[numShards]);
                std::atomic<size_t> next{0};
                const size_t n = uniqueCands.size();
                parallel_workers(threads, [&](int) {
                    std::vector<PendingLossCand> locPend;
                    std::vector<std::pair<size_t, CrossQuery>> locQ; // (idx into locPend, query)
                    std::vector<uint64_t> locImm;
                    std::vector<std::pair<uint32_t, uint64_t>> locDelay;
                    for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < n;) {
                        const size_t stop = std::min(n, start + 256);
                        for (size_t k = start; k < stop; ++k) {
                            const uint64_t pi = uniqueCands[k];
                            RetroLayout::Position pp;
                            layout.decode<true>(pi, pp);
                            const Board& pb = pp.board;
                            uint32_t moves[256];
                            const int nm = pb.gen_pseudo(s, moves, 256);
                            bool ok = true;
                            uint16_t capLongest = 0;
                            uint64_t crossChildren[128];
                            int nCross = 0;
                            for (int j = 0; j < nm; ++j) {
                                const uint32_t mv = moves[j];
                                const int from = move_from(mv), to = move_to(mv);
                                const uint8_t cap = pb.sq[to];
                                Squares after = pp.occupied;
                                after.toggle(from);
                                if (!cap) after.toggle(to);
                                const uint8_t pc = pb.sq[from], tp = piece_type(pc);
                                const int king = (tp == QK) ? to : pb.kingPos[s];
                                if (layout.in_check(pp, after, s, king, cap ? to : -1)) continue;
                                if (cap) {
                                    const uint16_t code = fast_capture(cap, s ^ 1, pp, from, to);
                                    if (code == 0 || code == kBlocked || !(code & kWin)) { ok = false; break; }
                                    if (forDtm) capLongest = std::max(capLongest, uint16_t(code & kDistance));
                                } else {
                                    const uint64_t ch = SingleStream
                                        ? layout.quiet_child_sym(pp, mv)
                                        : layout.quiet_child(pi, pp, mv);
                                    if (ch >= count) { ok = false; break; }
                                    const uint32_t cm = shard_of(ch);
                                    if (cm == m) {
                                        if (!bm_get(winBuf[opp].data(), ch - sh.start)) { ok = false; break; }
                                    } else {
                                        if (nCross < 128) crossChildren[nCross++] = ch;
                                    }
                                }
                            }
                            if (!ok) continue;
                            if (nCross == 0) {
                                const uint32_t finalD = std::max<uint32_t>(d, forDtm ? capLongest : 0u) + 1u;
                                if (finalD > kDistance) { overflow.store(true, std::memory_order_relaxed); continue; }
                                if (finalD == d + 1) locImm.push_back(pi);
                                else locDelay.push_back({finalD, pi});
                            } else {
                                const size_t lpIdx = locPend.size();
                                locPend.push_back({pi, capLongest, (uint8_t)s, 0});
                                for (int q = 0; q < nCross; ++q)
                                    locQ.push_back({lpIdx, CrossQuery{crossChildren[q], m, 0, (uint8_t)opp}});
                            }
                        }
                    }
                    SeqBucketFile<uint64_t>::EncodedChunk immEnc;
                    if (!locImm.empty()) SeqBucketFile<uint64_t>::encode_chunk(locImm, immEnc, /*dedupInt=*/true);
                    uint32_t baseCid = 0;
                    {
                        std::lock_guard<std::mutex> lk(pMtx);
                        if (immEnc.nItems) immediateLoss[s][m].push_encoded(immEnc);
                        for (const auto& pr : locDelay) push_seed(false, pr.first, s, m, &pr.second, 1);
                        baseCid = (uint32_t)pends.size();
                        pends.insert(pends.end(), locPend.begin(), locPend.end());
                    }
                    if (!locQ.empty()) {
                        std::vector<std::vector<CrossQuery>> byShard(numShards);
                        for (auto& pq : locQ) {
                            pq.second.candId = baseCid + (uint32_t)pq.first;
                            byShard[shard_of(pq.second.targetGlobalIdx)].push_back(pq.second);
                        }
                        SeqBucketFile<CrossQuery>::EncodedChunk qEnc;
                        for (uint32_t cm = 0; cm < numShards; ++cm) {
                            auto& vec = byShard[cm];
                            if (vec.empty()) continue;
                            constexpr size_t kQChunk = 16384;
                            for (size_t off = 0; off < vec.size(); off += kQChunk) {
                                const size_t take = std::min(kQChunk, vec.size() - off);
                                std::vector<CrossQuery> slice(vec.begin() + (ptrdiff_t)off,
                                                              vec.begin() + (ptrdiff_t)(off + take));
                                SeqBucketFile<CrossQuery>::encode_chunk(slice, qEnc, false);
                                std::lock_guard<std::mutex> lk(qBktMtx[cm]);
                                queryBkt[cm].push_encoded(qEnc);
                            }
                        }
                    }
                });
            }

            if (!pends.empty()) {
                pendCounts[m] = (uint32_t)pends.size();
                pendPaths[m] = dir + "/" + tag + "_pend_" + std::to_string(m) + ".bin";
                FILE* pf = std::fopen(pendPaths[m].c_str(), "wb");
                if (!pf || std::fwrite(pends.data(), sizeof(PendingLossCand), pends.size(), pf) != pends.size()) {
                    if (pf) std::fclose(pf);
                    errOut = "write pending loss cands failed"; return false;
                }
                std::fclose(pf);
            }
        }

        // ---- Phase 2.2b: Answer cross-shard win queries (1 sequential pass!) ----
        for (uint32_t cm = 0; cm < numShards; ++cm) {
            if (queryBkt[cm].empty()) continue;
            const ShardFile& sh = shards[cm];
            for (int s = 0; s < kStreams; ++s) sh.read_plane(s, 1, winBuf[s].data());
            queryBkt[cm].consume([&](const CrossQuery& q) {
                const uint64_t li = q.targetGlobalIdx - sh.start;
                if (!bm_get(winBuf[q.oppStream].data(), li)) {
                    rejectBkt[q.ownerShard].push(q.candId);
                }
            });
        }

        // ---- Phase 2.2c: Commit proven LOSSes + new WINs into nextF -> curF ----
        for (uint32_t m = 0; m < numShards; ++m) {
            const ShardFile& sh = shards[m];
            for (int s = 0; s < kStreams; ++s) {
                sh.read_plane(s, 0, validBuf[s].data());
                sh.read_plane(s, 1, winBuf[s].data());
                sh.read_plane(s, 2, lossBuf[s].data());
                std::memset(nextFBuf[s].data(), 0, sh.bmBytes);
            }

            // 1. Commit cross-shard proven losses
            if (pendCounts[m] > 0) {
                std::vector<PendingLossCand> pends(pendCounts[m]);
                FILE* pf = std::fopen(pendPaths[m].c_str(), "rb");
                if (pf) {
                    std::fread(pends.data(), sizeof(PendingLossCand), pends.size(), pf);
                    std::fclose(pf);
                }
                std::remove(pendPaths[m].c_str());
                rejectBkt[m].consume([&](uint32_t cid) {
                    if (cid < pends.size()) pends[cid].rejected = 1;
                });
                for (const auto& c : pends) {
                    if (c.rejected) continue;
                    const uint32_t finalD = std::max<uint32_t>(d, forDtm ? c.capLongest : 0u) + 1u;
                    if (finalD > kDistance) { overflow.store(true); continue; }
                    if (finalD == d + 1) {
                        const uint64_t li = c.globalIdx - sh.start;
                        if (!bm_get(winBuf[c.side].data(), li) && !bm_get(lossBuf[c.side].data(), li)) {
                            bm_set(lossBuf[c.side].data(), li);
                            bm_set(nextFBuf[c.side].data(), li);
                        }
                    } else {
                        push_seed(false, finalD, c.side, m, &c.globalIdx, 1);
                    }
                }
            }

            // 2. Commit intra-shard immediate losses
            for (int s = 0; s < kStreams; ++s) {
                immediateLoss[s][m].consume([&](uint64_t gi) {
                    const uint64_t li = gi - sh.start;
                    if (!bm_get(winBuf[s].data(), li) && !bm_get(lossBuf[s].data(), li)) {
                        bm_set(lossBuf[s].data(), li);
                        bm_set(nextFBuf[s].data(), li);
                    }
                });
            }

            // 3. Commit new d+1 WINs from winMsg
            for (int s = 0; s < kStreams; ++s) {
                winMsg[s][m].consume([&](uint64_t gi) {
                    const uint64_t li = gi - sh.start;
                    if (bm_get(validBuf[s].data(), li) &&
                        !bm_get(winBuf[s].data(), li) &&
                        !bm_get(lossBuf[s].data(), li)) {
                        if (d == kDistance) { overflow.store(true); return; }
                        bm_set(winBuf[s].data(), li);
                        bm_set(nextFBuf[s].data(), li);
                    }
                });
            }

            // Write updated win, loss, and curF (= nextF) back to shard file!
            for (int s = 0; s < kStreams; ++s) {
                if (!sh.write_plane(s, 1, winBuf[s].data()) ||
                    !sh.write_plane(s, 2, lossBuf[s].data()) ||
                    !sh.write_plane(s, 3, nextFBuf[s].data())) {
                    errOut = "shard write updated planes failed"; return false;
                }
            }
        }

        save_deltas_manifest(dir, tag, kStreams, deltasOut);
        save_seeds_manifest(dir, tag, seedWin, seedLoss);
        write_checkpoint(dir, metricId, d, numShards, shardEntries);
        if (overflow.load()) { errOut = "external retro distance overflow"; return false; }

        if (stopAfterD > 0 && d == stopAfterD && (stopMetric < 0 || stopMetric == metricId)) {
            for (auto& sh : shards) sh.keepOnDestroy = true;
            for (int s = 0; s < kStreams; ++s)
                for (auto& vec : deltasOut[s])
                    for (auto& dl : vec) if (dl) dl->keepOnDestroy = true;
            for (auto& kv : seedWin) if (kv.second) kv.second->set_keep(true);
            for (auto& kv : seedLoss) if (kv.second) kv.second->set_keep(true);
            if (prof_enabled()) {
                std::fprintf(stderr, "[prof] external-backend %s checkpoint-stop at metric=%d d=%u\n",
                             tag, metricId, d);
            }
            errOut = "stopped at checkpoint d=" + std::to_string(d) + " (XQ_EXT_STOP_AFTER_D)";
            return false;
        }
    }
    if (maxDirectOut) *maxDirectOut = maxDirect;
    return true;
}

inline uint32_t ext_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    return (uint32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full) * 0x0101010101010101ull) >> 56);
#endif
}

// Per-shard adaptive unresolved index set for external adjudication:
// - Single disk read per shard in Pass A (in-RAM popcount picks exact mode per shard)
// - Sparse shard: exact pre-allocated uint32_t local offsets (4 B/item, or uint64_t if shard > 2^32)
// - Dense shard:  bitmap (0.125 B/slot) + 512-bit (8-word) superblock prefix rank (~0.0156 B/slot) -> O(1) find!
// - Zero random `select(u)` needed: working queues store `gi`, sequential/parallel scans iterate shards directly.
struct ShardedUnresolvedSet {
    enum class Mode : uint8_t { Empty = 0, Sparse32 = 1, Sparse64 = 2, Dense = 3 };

    struct Slice {
        Mode mode = Mode::Empty;
        uint64_t start = 0;
        uint64_t len = 0;
        size_t baseU = 0;
        size_t cnt = 0;
        std::vector<uint32_t> off32;
        std::vector<uint64_t> off64;
        unsigned blkShift = 12;
        std::vector<size_t> blkOff;
        std::vector<uint64_t> words;
        std::vector<uint64_t> superRank;

        size_t mem_bytes() const {
            return off32.size() * sizeof(uint32_t)
                 + off64.size() * sizeof(uint64_t)
                 + blkOff.size() * sizeof(size_t)
                 + words.size() * sizeof(uint64_t)
                 + superRank.size() * sizeof(uint64_t);
        }
    };

    uint64_t totalCount = 0;
    uint64_t shardEntries = 1;
    size_t totalUnres = 0;
    uint32_t denseShards = 0;
    uint32_t sparseShards = 0;
    std::vector<Slice> slices;

    void init(uint64_t totalCnt, uint64_t shEntries, uint32_t numShards) {
        totalCount = totalCnt;
        shardEntries = std::max<uint64_t>(1, shEntries);
        totalUnres = 0;
        denseShards = 0;
        sparseShards = 0;
        slices.assign(numShards, Slice{});
    }

    // Build slice `m` from ALREADY-LOADED shard planes vBuf/wBuf/lBuf (single disk read!).
    void load_shard_from_planes(uint32_t m, uint64_t shStart, uint64_t shLen, size_t bmBytes,
                                const uint8_t* vBuf, const uint8_t* wBuf, const uint8_t* lBuf) {
        Slice& sl = slices[m];
        sl.start = shStart;
        sl.len = shLen;
        sl.baseU = totalUnres;
        if (shLen == 0) { sl.mode = Mode::Empty; sl.cnt = 0; return; }

        const uint64_t nWords = (shLen + 63) / 64;
        const unsigned remBits = (unsigned)(shLen & 63u);
        const uint64_t tailMask = remBits ? ((1ull << remBits) - 1ull) : ~0ull;

        uint64_t cnt = 0;
        for (uint64_t w = 0; w < nWords; ++w) {
            uint64_t vw = 0, ww = 0, lw = 0;
            const size_t boff = (size_t)(w * 8);
            const size_t rem = std::min<size_t>(8, bmBytes - boff);
            std::memcpy(&vw, vBuf + boff, rem);
            if (!vw) continue;
            std::memcpy(&ww, wBuf + boff, rem);
            std::memcpy(&lw, lBuf + boff, rem);
            uint64_t mask = vw & ~(ww | lw);
            if (w + 1 == nWords) mask &= tailMask;
            if (mask) cnt += ext_popcnt64(mask);
        }

        sl.cnt = (size_t)cnt;
        totalUnres += (size_t)cnt;
        if (cnt == 0) { sl.mode = Mode::Empty; return; }

        const bool fits32 = (shLen <= (uint64_t)UINT32_MAX + 1ull);
        const uint64_t denseBytes = nWords * sizeof(uint64_t) + (((nWords + 7) >> 3) + 1) * sizeof(uint64_t);
        const uint64_t sparseBytes = cnt * (fits32 ? sizeof(uint32_t) : sizeof(uint64_t));

        if (denseBytes <= sparseBytes) {
            sl.mode = Mode::Dense;
            ++denseShards;
            sl.words.assign((size_t)nWords, 0ull);
            const size_t nSuper = (size_t)((nWords + 7) >> 3);
            sl.superRank.assign(nSuper + 1, 0ull);
            uint64_t acc = 0;
            for (uint64_t w = 0; w < nWords; ++w) {
                if ((w & 7ull) == 0) sl.superRank[(size_t)(w >> 3)] = acc;
                uint64_t vw = 0, ww = 0, lw = 0;
                const size_t boff = (size_t)(w * 8);
                const size_t rem = std::min<size_t>(8, bmBytes - boff);
                std::memcpy(&vw, vBuf + boff, rem);
                if (!vw) continue;
                std::memcpy(&ww, wBuf + boff, rem);
                std::memcpy(&lw, lBuf + boff, rem);
                uint64_t mask = vw & ~(ww | lw);
                if (w + 1 == nWords) mask &= tailMask;
                if (mask) {
                    sl.words[(size_t)w] = mask;
                    acc += ext_popcnt64(mask);
                }
            }
            sl.superRank[nSuper] = acc;
        } else {
            ++sparseShards;
            const uint64_t maxBlocks = std::min<uint64_t>(1ull << 18, std::max<uint64_t>(256ull, cnt / 8));
            unsigned sh = 12;
            while (shLen > 1 && ((shLen - 1) >> sh) >= maxBlocks) ++sh;
            sl.blkShift = sh;
            const size_t nBlk = (size_t)(((shLen - 1) >> sh) + 1);
            sl.blkOff.assign(nBlk + 1, 0);

            if (fits32) {
                sl.mode = Mode::Sparse32;
                sl.off32.reserve((size_t)cnt);
                for (uint64_t w = 0; w < nWords; ++w) {
                    uint64_t vw = 0, ww = 0, lw = 0;
                    const size_t boff = (size_t)(w * 8);
                    const size_t rem = std::min<size_t>(8, bmBytes - boff);
                    std::memcpy(&vw, vBuf + boff, rem);
                    if (!vw) continue;
                    std::memcpy(&ww, wBuf + boff, rem);
                    std::memcpy(&lw, lBuf + boff, rem);
                    uint64_t mask = vw & ~(ww | lw);
                    if (w + 1 == nWords) mask &= tailMask;
                    const uint64_t base = w * 64;
                    while (mask) {
                        const unsigned bit = ctz64(mask);
                        mask &= mask - 1;
                        const uint32_t li = (uint32_t)(base + bit);
                        sl.off32.push_back(li);
                        ++sl.blkOff[(size_t)(li >> sh) + 1];
                    }
                }
            } else {
                sl.mode = Mode::Sparse64;
                sl.off64.reserve((size_t)cnt);
                for (uint64_t w = 0; w < nWords; ++w) {
                    uint64_t vw = 0, ww = 0, lw = 0;
                    const size_t boff = (size_t)(w * 8);
                    const size_t rem = std::min<size_t>(8, bmBytes - boff);
                    std::memcpy(&vw, vBuf + boff, rem);
                    if (!vw) continue;
                    std::memcpy(&ww, wBuf + boff, rem);
                    std::memcpy(&lw, lBuf + boff, rem);
                    uint64_t mask = vw & ~(ww | lw);
                    if (w + 1 == nWords) mask &= tailMask;
                    const uint64_t base = w * 64;
                    while (mask) {
                        const unsigned bit = ctz64(mask);
                        mask &= mask - 1;
                        const uint64_t li = base + bit;
                        sl.off64.push_back(li);
                        ++sl.blkOff[(size_t)(li >> sh) + 1];
                    }
                }
            }
            for (size_t b = 0; b < nBlk; ++b) sl.blkOff[b + 1] += sl.blkOff[b];
        }
    }

    inline size_t size() const { return totalUnres; }

    size_t index_mem_bytes() const {
        size_t total = 0;
        for (const auto& sl : slices) total += sl.mem_bytes();
        return total;
    }

    // O(1) on Dense shards, narrow block binary search on Sparse32/64 shards!
    inline int64_t find(uint64_t gi) const {
        if (totalUnres == 0 || gi >= totalCount) return -1;
        const uint32_t m = (uint32_t)(gi / shardEntries);
        if (m >= slices.size()) return -1;
        const Slice& sl = slices[m];
        if (sl.mode == Mode::Empty) return -1;
        const uint64_t li = gi - sl.start;
        if (li >= sl.len) return -1;
        if (sl.mode == Mode::Dense) {
            const size_t w = (size_t)(li >> 6);
            const unsigned b = (unsigned)(li & 63u);
            const uint64_t word = sl.words[w];
            if (!((word >> b) & 1ull)) return -1;
            const size_t blk = w >> 3;
            uint64_t r = sl.superRank[blk];
            const size_t wBase = blk << 3;
            for (size_t j = wBase; j < w; ++j) r += ext_popcnt64(sl.words[j]);
            const uint64_t mask = (1ull << b) - 1ull;
            r += ext_popcnt64(word & mask);
            return (int64_t)(sl.baseU + (size_t)r);
        }
        const size_t b = (size_t)(li >> sl.blkShift);
        size_t l = sl.blkOff[b], r = sl.blkOff[b + 1];
        if (l == r) return -1;
        if (sl.mode == Mode::Sparse32) {
            const uint32_t key = (uint32_t)li;
            const uint32_t* base = sl.off32.data();
            while (l < r) {
                const size_t mid = (l + r) >> 1;
                if (base[mid] < key) l = mid + 1;
                else r = mid;
            }
            return (l < sl.blkOff[b + 1] && base[l] == key) ? (int64_t)(sl.baseU + l) : -1;
        }
        const uint64_t* base = sl.off64.data();
        while (l < r) {
            const size_t mid = (l + r) >> 1;
            if (base[mid] < li) l = mid + 1;
            else r = mid;
        }
        return (l < sl.blkOff[b + 1] && base[l] == li) ? (int64_t)(sl.baseU + l) : -1;
    }

    template<class Fn>
    void for_each_in_shard(uint32_t m, Fn&& fn) const {
        const Slice& sl = slices[m];
        if (sl.mode == Mode::Empty) return;
        if (sl.mode == Mode::Dense) {
            size_t u = sl.baseU;
            const size_t nw = sl.words.size();
            for (size_t w = 0; w < nw; ++w) {
                uint64_t mask = sl.words[w];
                const uint64_t base = uint64_t(w) * 64;
                while (mask) {
                    const unsigned bit = ctz64(mask);
                    mask &= mask - 1;
                    fn(base + bit, u++);
                }
            }
        } else if (sl.mode == Mode::Sparse32) {
            const size_t n = sl.off32.size();
            for (size_t k = 0; k < n; ++k) fn((uint64_t)sl.off32[k], sl.baseU + k);
        } else {
            const size_t n = sl.off64.size();
            for (size_t k = 0; k < n; ++k) fn(sl.off64[k], sl.baseU + k);
        }
    }

    template<class Fn>
    void for_each_parallel(int threads, Fn&& fn) const {
        if (totalUnres == 0) return;
        struct Task { uint32_t m; size_t lo; size_t hi; };
        std::vector<Task> tasks;
        for (uint32_t m = 0; m < (uint32_t)slices.size(); ++m) {
            const Slice& sl = slices[m];
            if (sl.mode == Mode::Empty) continue;
            if (sl.mode == Mode::Dense) {
                const size_t nSuper = sl.superRank.size() - 1;
                constexpr size_t kSuperChunk = 16; // 16 * 512 = 8192 slots per task
                for (size_t s0 = 0; s0 < nSuper; s0 += kSuperChunk) {
                    const size_t s1 = std::min(nSuper, s0 + kSuperChunk);
                    if (sl.superRank[s1] > sl.superRank[s0]) tasks.push_back({m, s0, s1});
                }
            } else {
                constexpr size_t kSparseChunk = 512;
                for (size_t k0 = 0; k0 < sl.cnt; k0 += kSparseChunk)
                    tasks.push_back({m, k0, std::min(sl.cnt, k0 + kSparseChunk)});
            }
        }
        if (tasks.empty()) return;
        std::atomic<size_t> next{0};
        const size_t nTasks = tasks.size();
        const int w = (nTasks > 1) ? std::min(threads, (int)nTasks) : 1;
        parallel_workers(w, [&](int tid) {
            for (size_t ti; (ti = next.fetch_add(1, std::memory_order_relaxed)) < nTasks;) {
                const Task& tk = tasks[ti];
                const Slice& sl = slices[tk.m];
                if (sl.mode == Mode::Dense) {
                    size_t u = sl.baseU + (size_t)sl.superRank[tk.lo];
                    const size_t wLo = tk.lo << 3;
                    const size_t wHi = std::min(sl.words.size(), tk.hi << 3);
                    for (size_t wi = wLo; wi < wHi; ++wi) {
                        uint64_t mask = sl.words[wi];
                        const uint64_t base = sl.start + uint64_t(wi) * 64;
                        while (mask) {
                            const unsigned bit = ctz64(mask);
                            mask &= mask - 1;
                            fn(tid, base + bit, u++);
                        }
                    }
                } else if (sl.mode == Mode::Sparse32) {
                    for (size_t k = tk.lo; k < tk.hi; ++k)
                        fn(tid, sl.start + (uint64_t)sl.off32[k], sl.baseU + k);
                } else {
                    for (size_t k = tk.lo; k < tk.hi; ++k)
                        fn(tid, sl.start + sl.off64[k], sl.baseU + k);
                }
            }
        });
    }
};

// Compact block-indexed sorted sparse set over global indices (O(log(block)) lookup,
// zero hash-table overhead, ~8 B per element in the sparse set only).
struct SortedSparseSet {
    std::vector<uint64_t> idx;
    unsigned blkShift = 12;
    std::vector<size_t> blkOff;

    void clear() {
        idx.clear(); idx.shrink_to_fit();
        blkOff.clear(); blkOff.shrink_to_fit();
    }

    void build_index(uint64_t totalCount) {
        blkShift = 12;
        while (totalCount > 1 && ((totalCount - 1) >> blkShift) >= (1ull << 20)) ++blkShift;
        const size_t nBlk = (size_t)(((totalCount > 0 ? totalCount - 1 : 0) >> blkShift) + 1);
        blkOff.assign(nBlk + 1, 0);
        for (uint64_t v : idx) ++blkOff[(size_t)(v >> blkShift) + 1];
        for (size_t b = 0; b < nBlk; ++b) blkOff[b + 1] += blkOff[b];
    }

    inline int64_t find(uint64_t gi) const {
        if (idx.empty()) return -1;
        const size_t b = (size_t)(gi >> blkShift);
        if (b + 1 >= blkOff.size()) return -1;
        size_t l = blkOff[b], r = blkOff[b + 1];
        if (l == r) return -1;
        const uint64_t* base = idx.data();
        while (l < r) {
            const size_t mid = (l + r) >> 1;
            if (base[mid] < gi) l = mid + 1;
            else r = mid;
        }
        return (l < blkOff[b + 1] && base[l] == gi) ? (int64_t)l : -1;
    }

    inline bool contains(uint64_t gi) const { return find(gi) >= 0; }
};

// ---------------------------------------------------------------------------
// Route A: Sparse Unresolved-Subgraph Cycle Adjudication for External Backend
// Extracts ONLY unresolved positions U = (valid & ~(win | loss)) from disk shards,
// resolves their 1-ply direct-win boundary in 1 sequential shard scan, runs exact
// 18.2 Mode 0/1/2/3 cycle pruning + BFS propagation purely on sparse U in RAM,
// emits sharded delta layers, and commits newly settled wins/losses back to shards.
// ---------------------------------------------------------------------------
template<bool SingleStream>
bool external_sparse_adjudicate_dtc(const RetroLayout& layout,
                                    const std::string& name,
                                    const CaptureTarget capTargets[16], DepStore& deps,
                                    const std::string& dir, int threads,
                                    std::vector<ShardFile>& shards, uint64_t shardEntries,
                                    uint32_t& maxDirectDtc,
                                    std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> (&dtcDeltas)[2],
                                    uint8_t& dtcLoopOut, bool& dtcExpand127Out,
                                    std::string& errOut) {
    constexpr int kStreams = SingleStream ? 1 : 2;
    const bool sym = SingleStream;
    const uint64_t count = layout.count;
    const uint32_t numShards = (uint32_t)shards.size();
    dtcLoopOut = 0;
    dtcExpand127Out = false;

    auto shard_of = [&](uint64_t gi) -> uint32_t { return (uint32_t)(gi / shardEntries); };
    auto get_child = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t m) -> uint64_t {
        return SingleStream ? layout.quiet_child_sym(p, m) : layout.quiet_child(idx, p, m);
    };
    auto get_child_dual = [&](uint64_t idx, const RetroLayout::Position& p, uint32_t m, uint64_t out[2]) -> int {
        return SingleStream ? layout.quiet_child_sym_dual(p, m, out) : layout.quiet_child_dual(idx, p, m, out);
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

    // ---- Pass A: Extract per-shard adaptive unresolved index U (single disk read per shard!) ----
    ShardedUnresolvedSet unres[kStreams];
    for (int s = 0; s < kStreams; ++s) unres[s].init(count, shardEntries, numShards);
    {
        const size_t maxBmBytes = shards[0].bmBytes;
        std::vector<uint8_t> vBuf(maxBmBytes), wBuf(maxBmBytes), lBuf(maxBmBytes);
        for (uint32_t m = 0; m < numShards; ++m) {
            const ShardFile& sh = shards[m];
            for (int s = 0; s < kStreams; ++s) {
                if (!sh.read_plane(s, 0, vBuf.data()) ||
                    !sh.read_plane(s, 1, wBuf.data()) ||
                    !sh.read_plane(s, 2, lBuf.data())) {
                    errOut = "ext sparse adj read shard planes failed";
                    return false;
                }
                unres[s].load_shard_from_planes(m, sh.start, sh.len, sh.bmBytes,
                                                vBuf.data(), wBuf.data(), lBuf.data());
            }
        }
    }
    uint64_t totalUnres = 0;
    size_t totalIdxBytes = 0;
    uint32_t totalDenseShards = 0, totalSparseShards = 0;
    for (int s = 0; s < kStreams; ++s) {
        totalUnres += unres[s].size();
        totalIdxBytes += unres[s].index_mem_bytes();
        totalDenseShards += unres[s].denseShards;
        totalSparseShards += unres[s].sparseShards;
    }
    if (prof_enabled()) {
        const double pct = 100.0 * double(totalUnres) / double(count * uint64_t(kStreams));
        const double idxMb = double(totalIdxBytes) / (1024.0 * 1024.0);
        const double stateMb = double(totalUnres) * 2.0 / (1024.0 * 1024.0);
        std::fprintf(stderr, "[prof] ext-sparse-adj %s: unresolved=%llu / %llu (%.2f%%, dense=%u sparse=%u, idx=%.2f MB + state=%.2f MB)\n",
                     name.c_str(), (unsigned long long)totalUnres,
                     (unsigned long long)(count * uint64_t(kStreams)), pct,
                     totalDenseShards, totalSparseShards, idxMb, stateMb);
        std::fflush(stderr);
    }
    if (totalUnres == 0) return true;

    std::vector<uint8_t> flags[kStreams];
    // aux bits: 0x01 = blocked (draw capture), 0x02 = resolvedWin (loop>=1), 0x04 = resolvedLoss (loop>=1)
    std::vector<uint8_t> aux[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        flags[s].assign(unres[s].size(), 0);
        aux[s].assign(unres[s].size(), 0);
    }

    // ---- Pass B: Mark draw-capture `blocked`, initial Mode 5 candidates, and collect 1-ply direct-win queries ----
    std::vector<SeqBucketFile<uint64_t>> dwQuery[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        dwQuery[s].resize(numShards);
        for (uint32_t m = 0; m < numShards; ++m)
            dwQuery[s][m].init(dir + "/adj_dwq_" + char('0' + s) + "_" + std::to_string(m) + ".bkt");
    }

    bool anyMarked = false;
    for (int side = 0; side < kStreams; ++side) {
        const int opp = SingleStream ? 0 : (side ^ 1);
        const size_t nU = unres[side].size();
        if (nU == 0) continue;
        std::vector<std::vector<uint64_t>> markChase(threads), markCheck(threads);
        std::vector<std::vector<std::vector<uint64_t>>> perThreadDwQ(threads);
        for (int t = 0; t < threads; ++t) perThreadDwQ[t].resize(numShards);
        std::mutex qMtx;
        unres[side].for_each_parallel(threads, [&](int tid, uint64_t gi, size_t u) {
            auto& outC = markChase[tid];
            auto& outK = markCheck[tid];
            auto& locDwQ = perThreadDwQ[tid];
            RetroLayout::Position p;
            layout.decode<true>(gi, p);
            const Board& b = p.board;
            uint32_t moves[256];
            const int nmAll = b.gen_pseudo(side, moves, 256);
            bool isBlocked = false;
            for (int k = 0; k < nmAll; ++k) {
                const uint32_t mv = moves[k];
                const int from = move_from(mv), to = move_to(mv);
                const uint8_t cap = b.sq[to];
                Squares after = p.occupied;
                after.toggle(from);
                if (!cap) after.toggle(to);
                const int king = (piece_type(b.sq[from]) == QK) ? to : b.kingPos[side];
                if (layout.in_check(p, after, side, king, cap ? to : -1)) continue;
                if (cap) {
                    if (!isBlocked) {
                        const uint16_t code = fast_capture(cap, side ^ 1, p, from, to);
                        if (code == 0 || code == kBlocked) isBlocked = true;
                    }
                } else {
                    const uint64_t ch = get_child(gi, p, mv);
                    if (ch < count && unres[opp].find(ch) < 0) {
                        const uint32_t pm = shard_of(ch);
                        locDwQ[pm].push_back(ch);
                        if (locDwQ[pm].size() >= 65536) {
                            SeqBucketFile<uint64_t>::EncodedChunk enc;
                            SeqBucketFile<uint64_t>::encode_chunk(locDwQ[pm], enc, /*dedupInt=*/true);
                            locDwQ[pm].clear();
                            std::lock_guard<std::mutex> lk(qMtx);
                            dwQuery[opp][pm].push_encoded(enc);
                        }
                    }
                }
            }
            if (isBlocked) aux[side][u] |= 0x01u;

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
                            uint64_t ch[2];
                            const int nc = get_child_dual(gi, p, moves[k], ch);
                            for (int q = 0; q < nc; ++q) {
                                const int64_t cu = unres[opp].find(ch[q]);
                                if (cu >= 0) { outC.push_back((uint64_t)cu); ms = true; }
                            }
                        }
                        if (ms) flags[side][u] |= 0x18u; // pers 0x0400 + work 0x0200
                    }
                }
            } else {
                const int nm = b.gen_legal(side, moves, 256);
                bool ms = false;
                for (int k = 0; k < nm; ++k) {
                    if (b.sq[move_to(moves[k])]) continue;
                    uint64_t ch[2];
                    const int nc = get_child_dual(gi, p, moves[k], ch);
                    for (int q = 0; q < nc; ++q) {
                        const int64_t cu = unres[opp].find(ch[q]);
                        if (cu >= 0) { outK.push_back((uint64_t)cu); ms = true; }
                    }
                }
                if (ms) flags[side][u] |= 0x22u; // pers 0x0800 + work 0x0080
            }
        });
        for (int t = 0; t < threads; ++t) {
            for (uint32_t pm = 0; pm < numShards; ++pm) {
                if (!perThreadDwQ[t][pm].empty())
                    dwQuery[opp][pm].push_many(perThreadDwQ[t][pm].data(), perThreadDwQ[t][pm].size());
            }
            if (!markChase[t].empty() || !markCheck[t].empty()) anyMarked = true;
            for (uint64_t cu : markChase[t]) flags[opp][(size_t)cu] |= 0x44u; // pers 0x1000 + work 0x0100
            for (uint64_t cu : markCheck[t]) flags[opp][(size_t)cu] |= 0x81u; // pers 0x2000 + work 0x0040
        }
    }

    if (!anyMarked) return true;

    // ---- Pass C: Resolve 1-ply direct-win boundary `adjDirectWin` in 1 sequential shard scan ----
    SortedSparseSet adjDirectWin[kStreams];
    {
        std::vector<uint8_t> wBuf(shards[0].bmBytes);
        for (uint32_t cm = 0; cm < numShards; ++cm) {
            const ShardFile& sh = shards[cm];
            for (int s = 0; s < kStreams; ++s) {
                if (dwQuery[s][cm].empty()) continue;
                if (!sh.read_plane(s, 1, wBuf.data())) {
                    errOut = "ext sparse adj read direct-win shard failed";
                    return false;
                }
                std::vector<uint64_t> hits;
                dwQuery[s][cm].consume([&](uint64_t gi) {
                    if (bm_get(wBuf.data(), gi - sh.start)) hits.push_back(gi);
                });
                if (!hits.empty()) {
                    std::sort(hits.begin(), hits.end());
                    hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
                    adjDirectWin[s].idx.insert(adjDirectWin[s].idx.end(), hits.begin(), hits.end());
                }
            }
        }
    }
    uint64_t totalAdjWin = 0;
    for (int s = 0; s < kStreams; ++s) {
        adjDirectWin[s].build_index(count);
        totalAdjWin += adjDirectWin[s].idx.size();
    }
    if (prof_enabled()) {
        std::fprintf(stderr, "[prof] ext-sparse-adj %s: adjDirectWin=%llu (~%.1f MB)\n",
                     name.c_str(), (unsigned long long)totalAdjWin,
                     double(totalAdjWin) * 8.0 / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    // Helper queries on sparse unresolved subgraph U + 1-ply direct-win boundary
    auto is_unres_u = [&](int s, size_t u) -> bool {
        return (aux[s][u] & 0x06u) == 0;
    };
    auto expand_word_u = [&](int s, size_t u) -> uint16_t {
        const uint8_t f = flags[s][u];
        uint16_t w = (uint16_t)((uint16_t(f & 0x0Fu) << 6) | (uint16_t(f >> 4) << 10));
        if (aux[s][u] & 0x01u) w |= 0x4000u;
        return w;
    };
    auto store_work_u = [&](int s, size_t u, uint16_t w) {
        flags[s][u] = (uint8_t)((flags[s][u] & 0xF0u) | ((w >> 6) & 0x0Fu));
    };
    auto is_known_win_gi = [&](int s, uint64_t gi) -> bool {
        const int64_t u = unres[s].find(gi);
        if (u >= 0) return (aux[s][(size_t)u] & 0x02u) != 0;
        return adjDirectWin[s].contains(gi);
    };
    auto lookup_child2 = [&](const Board& b1, uint32_t m, int destSide, uint64_t& giOut) -> bool {
        Board b2 = b1;
        b2.make(m);
        if (sym && destSide == 1) b2.flip_material();
        return rank_config_board_to_index(layout.cfg, b2, giOut);
    };

    auto prune_att = [&](int side, uint64_t idx, uint16_t& w, int mode) -> bool {
        const int opp = SingleStream ? 0 : (side ^ 1);
        const int oppColor = side ^ 1;
        if (w & 0x4000u) {
            bool cleared = false;
            if ((w & 0x0040u) && !(w & 0x0080u)) { w &= ~0x0040u; cleared = true; }
            if ((w & 0x0100u) && !(w & 0x0200u)) { w &= ~0x0100u; cleared = true; }
            if (cleared) return true;
        }
        RetroLayout::Position p; layout.decode<false>(idx, p);
        const Board& b = p.board; uint32_t moves[256];
        const int nm = b.gen_legal(side, moves, 256);
        const bool bothCheck = (w & 0x00C0u) == 0x00C0u;
        const bool bothChase = (w & 0x0300u) == 0x0300u;
        if (bothCheck) {
            bool hasMutual = false, hasNonEv = false, hasChkOnly = false; int evCnt = 0;
            for (int k = 0; k < nm; ++k) {
                if (b.sq[move_to(moves[k])]) continue;
                const uint64_t c = get_child(idx, p, moves[k]);
                if (c >= count) continue;
                const int64_t cu = unres[opp].find(c);
                const bool un = (cu >= 0) && is_unres_u(opp, (size_t)cu);
                const uint16_t cw = un ? expand_word_u(opp, (size_t)cu) : 0u;
                const bool knownW = (cu >= 0) ? ((aux[opp][(size_t)cu] & 0x02u) != 0) : adjDirectWin[opp].contains(c);
                if (!knownW) {
                    if (!un || !(cw & 0x0080u)) {
                        hasNonEv = true;
                        if (mode == 2 && !hasChkOnly && un && (cw & 0x0040u)) hasChkOnly = true;
                    } else ++evCnt;
                }
                if (!hasMutual && un && (cw & 0x00C0u) == 0x00C0u) hasMutual = true;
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
                const int nr = b1.gen_legal(oppColor, rep, 256);
                bool found = false;
                for (int r = 0; r < nr; ++r) {
                    if (b1.sq[move_to(rep[r])]) continue;
                    uint64_t c2 = 0;
                    if (!lookup_child2(b1, rep[r], side, c2)) continue;
                    const int64_t cu2 = unres[side].find(c2);
                    if (cu2 >= 0 && is_unres_u(side, (size_t)cu2) &&
                        (expand_word_u(side, (size_t)cu2) & 0x0100u) &&
                        !gives_check(b1, rep[r]) && escaped_chase_targets(b1, rep[r])) {
                        found = true; break;
                    }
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
                if (c >= count) continue;
                const int64_t cu = unres[opp].find(c);
                const bool un = (cu >= 0) && is_unres_u(opp, (size_t)cu);
                const uint16_t cw = un ? expand_word_u(opp, (size_t)cu) : 0u;
                const bool nw = !((cu >= 0) ? ((aux[opp][(size_t)cu] & 0x02u) != 0) : adjDirectWin[opp].contains(c));
                if (chkAct && nw && (!un || !(cw & 0x0080u))) { chkAct = false; chg = true; w &= ~0x0040u; }
                if (nw) {
                    if (!un || !(cw & 0x0200u)) {
                        hasNonEsc = true;
                        if (mode == 2 && !hasCNE && un && (cw & 0x0100u) && !(cw & 0x0080u) && escaped_chase_targets(b, m)) hasCNE = true;
                    } else cm[cc++] = m;
                }
                if (!hasMut && un && (cw & 0x0300u) == 0x0300u && escaped_chase_targets(b, m) && new_chase_targets(b, m)) hasMut = true;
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
            if (c >= count) continue;
            const int64_t cu = unres[opp].find(c);
            const bool un = (cu >= 0) && is_unres_u(opp, (size_t)cu);
            const uint16_t cw = un ? expand_word_u(opp, (size_t)cu) : 0u;
            const bool nw = !((cu >= 0) ? ((aux[opp][(size_t)cu] & 0x02u) != 0) : adjDirectWin[opp].contains(c));
            if (chkAct && nw) { if (!un || !(cw & 0x0080u)) { chkAct = false; chg = true; w &= ~0x0040u; } else ++evCnt; }
            if (chsAct && nw) { if (!un || !(cw & 0x0200u)) { chsAct = false; chg = true; w &= ~0x0100u; } else cm[cc++] = m; }
            if (!chkAct && !chsAct) return chg;
        }
        if (!chsAct) { if (!chkAct || evCnt > 0) return chg; if (w & 0x4000u) { w &= ~0x00C0u; return true; } return chg; }
        if (!chkAct) return check_cm(cm, cc, chg);
        return chg;
    };

    auto prune_def = [&](int side, uint64_t idx, uint16_t& w, int mode) -> bool {
        const int opp = SingleStream ? 0 : (side ^ 1);
        const int oppColor = side ^ 1;
        RetroLayout::Position p; layout.decode<false>(idx, p);
        const Board& b = p.board; uint32_t moves[256];
        const int nm = b.gen_legal(side, moves, 256);
        if (w & 0x0080u) {
            for (int k = 0; k < nm; ++k) {
                if (b.sq[move_to(moves[k])]) continue;
                const uint64_t c = get_child(idx, p, moves[k]);
                if (c >= count) continue;
                const int64_t cu = unres[opp].find(c);
                if (cu >= 0 && is_unres_u(opp, (size_t)cu) && (expand_word_u(opp, (size_t)cu) & 0x0040u)) return false;
            }
            w &= ~0x0080u; return true;
        }
        if ((w & 0x0300u) == 0x0300u) {
            bool hasNonEscOrDraw = (w & 0x4000u) != 0;
            struct Cand { uint32_t m; size_t cu; ChaseTargets esc; };
            Cand cands[256]; int nCand = 0;
            for (int k = 0; k < nm; ++k) {
                const uint32_t m = moves[k]; if (b.sq[move_to(m)]) continue;
                const uint64_t c = get_child(idx, p, m);
                if (c >= count) continue;
                const int64_t cu = unres[opp].find(c);
                const bool un = (cu >= 0) && is_unres_u(opp, (size_t)cu);
                const uint16_t cw = un ? expand_word_u(opp, (size_t)cu) : 0u;
                if (un && (cw & 0x0100u)) {
                    const ChaseTargets esc = escaped_chase_targets(b, m);
                    if (esc) { if (mode == 0) return false; cands[nCand++] = {m, (size_t)cu, esc}; }
                }
                const bool nw = !((cu >= 0) ? ((aux[opp][(size_t)cu] & 0x02u) != 0) : adjDirectWin[opp].contains(c));
                if (!hasNonEscOrDraw && (!un || !(cw & 0x0200u)) && nw) hasNonEscOrDraw = true;
            }
            if (nCand > 0) {
                const bool checkDC = (!hasNonEscOrDraw || mode > 1);
                for (int ci = 0; ci < nCand; ++ci) {
                    const auto& cd = cands[ci];
                    const bool isCnt = checkDC && is_unres_u(opp, cd.cu) && (expand_word_u(opp, cd.cu) & 0x0200u) && (bool)new_chase_targets(b, cd.m);
                    Board b1 = b; b1.make(cd.m); uint32_t rep[256];
                    const int nr = b1.gen_legal(oppColor, rep, 256);
                    bool hasDC = false, allNLE = true, hasNEC = false;
                    uint32_t escR[256]; int nE = 0; uint32_t dcR[256]; int nD = 0;
                    for (int r = 0; r < nr; ++r) {
                        const uint32_t rm = rep[r]; if (b1.sq[move_to(rm)]) continue;
                        uint64_t c2 = 0;
                        if (!lookup_child2(b1, rm, side, c2)) continue;
                        const int64_t cu2 = unres[side].find(c2);
                        const bool un2 = (cu2 >= 0) && is_unres_u(side, (size_t)cu2);
                        const uint16_t cw2 = un2 ? expand_word_u(side, (size_t)cu2) : 0u;
                        const bool nw2 = !((cu2 >= 0) ? ((aux[side][(size_t)cu2] & 0x02u) != 0) : adjDirectWin[side].contains(c2));
                        if (nw2) {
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
            if (c >= count) continue;
            const int64_t cu = unres[opp].find(c);
            if (cu < 0 || !is_unres_u(opp, (size_t)cu) || !(expand_word_u(opp, (size_t)cu) & 0x0100u)) continue;
            const ChaseTargets esc = escaped_chase_targets(b, m);
            if (!esc) continue;
            if (mode == 0) return false;
            Board b1 = b; b1.make(m); uint32_t rep[256];
            const int nr = b1.gen_legal(oppColor, rep, 256);
            bool ok = true; int nE = 0; ChaseTargets common = esc;
            for (int r = 0; r < nr; ++r) {
                const uint32_t rm = rep[r]; if (b1.sq[move_to(rm)]) continue;
                uint64_t c2 = 0; if (!lookup_child2(b1, rm, side, c2)) continue;
                const int64_t cu2 = unres[side].find(c2);
                const bool un2 = (cu2 >= 0) && is_unres_u(side, (size_t)cu2);
                const bool nw2 = !((cu2 >= 0) ? ((aux[side][(size_t)cu2] & 0x02u) != 0) : adjDirectWin[side].contains(c2));
                if (nw2) {
                    if (!un2 || !(expand_word_u(side, (size_t)cu2) & 0x0200u)) { ok = false; break; }
                    common.intersect(new_chase_targets(b1, rm)); ++nE;
                }
            }
            if (ok && nE > 0 && common) return false;
        }
        w &= ~0x0200u; return true;
    };

    // Helper: split sorted global indices `settledGi` by shard and emit ExtDeltaLayers
    uint64_t adjLayerSeq = 0;
    auto emit_sharded_deltas = [&](int s, uint16_t outCode, const std::vector<uint64_t>& settledGi) -> bool {
        if (settledGi.empty()) return true;
        size_t pos = 0;
        const size_t total = settledGi.size();
        std::vector<uint64_t> localBuf;
        while (pos < total) {
            const uint32_t m = shard_of(settledGi[pos]);
            const uint64_t shStart = shards[m].start;
            const uint64_t shEnd = shStart + shards[m].len;
            localBuf.clear();
            while (pos < total) {
                const uint64_t gi = settledGi[pos];
                if (gi >= shEnd) break;
                localBuf.push_back(gi - shStart);
                ++pos;
            }
            auto dl = std::make_unique<ExtDeltaLayer>();
            const std::string p = dir + "/dtc_adj_" + char('0' + s) + "_" + std::to_string(m) + "_" + std::to_string(++adjLayerSeq) + ".dlt";
            if (!dl->write_from_sorted_local(p, outCode, localBuf.data(), localBuf.size())) {
                errOut = "ext sparse adj write delta failed";
                return false;
            }
            if (dl->count > 0) dtcDeltas[s][m].push_back(std::move(dl));
        }
        return true;
    };

    bool done[2] = {false, false};
    std::vector<uint64_t> activeList[kStreams];
    LargeBuf<std::atomic<uint8_t>> seenBm[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        const size_t sb = (unres[s].size() + 7) / 8;
        if (sb > 0 && !seenBm[s].allocate(sb, true)) { errOut = "OOM ext sparse seenBm"; return false; }
    }

    int loop = 1;
    bool expand127 = false;
    for (;;) {
        for (int s = 0; s < kStreams; ++s) {
            activeList[s].clear();
            if (unres[s].size() == 0) continue;
            std::vector<std::vector<uint64_t>> locAct(threads);
            unres[s].for_each_parallel(threads, [&](int tid, uint64_t gi, size_t u) {
                if (!is_unres_u(s, u)) return;
                const uint8_t f = flags[s][u];
                if ((f & 0xF0u) == 0) return;
                uint16_t w = expand_word_u(s, u);
                w = (w & 0xFC3Fu);
                if (f & 0x20u) w |= 0x0080u;
                if (f & 0x10u) w |= 0x0200u;
                if (f & 0x80u) w |= 0x0040u;
                if (f & 0x40u) w |= 0x0100u;
                if (w & 0x4000u) {
                    if ((w & 0x00C0u) == 0x0040u) w &= ~0x0040u;
                    if ((w & 0x0300u) == 0x0100u) w &= ~0x0100u;
                }
                store_work_u(s, u, w);
                if (w & 0x03C0u) locAct[tid].push_back(gi);
            });
            for (int t = 0; t < threads; ++t)
                activeList[s].insert(activeList[s].end(), locAct[t].begin(), locAct[t].end());
            std::sort(activeList[s].begin(), activeList[s].end());
        }

        auto run_prune = [&](int step, int mode) -> bool {
            bool anyChg = false;
            for (int side = 0; side < kStreams; ++side) {
                auto& act = activeList[side];
                if (act.empty()) continue;
                struct Up { size_t u; uint16_t w; };
                std::vector<std::vector<Up>> ups(threads);
                std::atomic<size_t> next{0};
                const size_t an = act.size();
                parallel_workers(threads, [&](int tid) {
                    auto& up = ups[tid];
                    for (size_t start; (start = next.fetch_add(256, std::memory_order_relaxed)) < an;) {
                        const size_t stop = std::min(an, start + 256);
                        for (size_t k = start; k < stop; ++k) {
                            const uint64_t gi = act[k];
                            const int64_t u64 = unres[side].find(gi);
                            if (u64 < 0) continue;
                            const size_t u = (size_t)u64;
                            if (!is_unres_u(side, u)) continue;
                            uint16_t w = expand_word_u(side, u);
                            uint16_t nw = w;
                            if (mode == 3) {
                                if ((nw & 0x00C0u) == 0x00C0u) nw &= ~0x00C0u;
                                if ((nw & 0x0300u) == 0x0300u) nw &= ~0x0300u;
                                if (nw != w) up.push_back({u, nw});
                            } else {
                                const uint16_t mask = (step & 1) ? 0x0140u : 0x0280u;
                                if ((w & mask) == 0) continue;
                                const bool ch = (step & 1) ? prune_att(side, gi, nw, mode) : prune_def(side, gi, nw, mode);
                                if (ch) up.push_back({u, nw});
                            }
                        }
                    }
                });
                bool sc = false;
                for (int t = 0; t < threads; ++t)
                    for (const auto& up : ups[t]) { store_work_u(side, up.u, up.w); sc = true; }
                if (sc) {
                    anyChg = true;
                    if (mode != 3)
                        act.erase(std::remove_if(act.begin(), act.end(), [&](uint64_t gi) {
                            const int64_t u64 = unres[side].find(gi);
                            return u64 < 0 || !is_unres_u(side, (size_t)u64) || (flags[side][(size_t)u64] & 0x0Fu) == 0;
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
            const int loser = SingleStream ? 0 : (winner ^ 1);
            std::vector<uint64_t> fLoss;
            for (uint64_t gi : activeList[loser]) {
                const int64_t u64 = unres[loser].find(gi);
                if (u64 < 0) continue;
                const size_t u = (size_t)u64;
                if (!is_unres_u(loser, u)) continue;
                const uint16_t w = expand_word_u(loser, u);
                if (w & 0x4000u) continue;
                bool pv = false;
                if (w & 0x00C0u) { if ((w & 0x00C0u) == 0x0040u) pv = true; }
                else if (w & 0x0300u) { if ((w & 0x0300u) == 0x0100u) pv = true; }
                if (pv) { aux[loser][u] |= 0x04u; fLoss.push_back(gi); }
            }
            if (fLoss.empty()) { done[winner] = true; continue; }
            std::sort(fLoss.begin(), fLoss.end());
            if (!emit_sharded_deltas(loser, encode_dtc(loop, 1, expand127), fLoss)) return false;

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
                                const uint64_t gi = fLoss[k];
                                auto em = [&](uint64_t pred) {
                                    const int64_t pu = unres[winner].find(pred);
                                    if (pu >= 0 && is_unres_u(winner, (size_t)pu) &&
                                        bm_atomic_set(seenBm[winner].data(), (uint64_t)pu))
                                        out.push_back(pred);
                                };
                                if (SingleStream) layout.predecessors_sym(gi, em);
                                else layout.predecessors(gi, winner, em);
                            }
                        }
                    });
                    fWin.clear();
                    for (int t = 0; t < w; ++t) fWin.insert(fWin.end(), locWin[t].begin(), locWin[t].end());
                    if (fWin.empty()) break;
                    std::sort(fWin.begin(), fWin.end());
                    for (uint64_t pgi : fWin) {
                        const size_t pu = (size_t)unres[winner].find(pgi);
                        seenBm[winner][pu >> 3].store(0, std::memory_order_relaxed);
                        aux[winner][pu] |= 0x02u;
                    }
                    if (!emit_sharded_deltas(winner, encode_dtc(loop, d + 1, expand127), fWin)) return false;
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
                                const uint64_t gi = fWin[k];
                                auto em = [&](uint64_t pred) {
                                    const int64_t pu = unres[loser].find(pred);
                                    if (pu >= 0 && is_unres_u(loser, (size_t)pu) &&
                                        !(aux[loser][(size_t)pu] & 0x01u) &&
                                        bm_atomic_set(seenBm[loser].data(), (uint64_t)pu))
                                        out.push_back(pred);
                                };
                                if (SingleStream) layout.predecessors_sym(gi, em);
                                else layout.predecessors(gi, loser, em);
                            }
                        }
                    });
                    std::vector<uint64_t> cand;
                    for (int t = 0; t < w; ++t) cand.insert(cand.end(), locCand[t].begin(), locCand[t].end());
                    for (uint64_t pgi : cand) {
                        const size_t pu = (size_t)unres[loser].find(pgi);
                        seenBm[loser][pu >> 3].store(0, std::memory_order_relaxed);
                    }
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
                                const uint64_t gi = cand[k];
                                RetroLayout::Position p; layout.decode<false>(gi, p);
                                const Board& b = p.board; uint32_t moves[256];
                                const int nm = b.gen_legal(loser, moves, 256);
                                bool allLose = true;
                                for (int j = 0; j < nm; ++j) {
                                    if (b.sq[move_to(moves[j])]) continue;
                                    const uint64_t c = get_child(gi, p, moves[j]);
                                    if (c >= count) continue;
                                    if (!is_known_win_gi(winner, c)) { allLose = false; break; }
                                }
                                if (allLose) out.push_back(gi);
                            }
                        }
                    });
                    fLoss.clear();
                    for (int t = 0; t < w2; ++t) fLoss.insert(fLoss.end(), locLoss[t].begin(), locLoss[t].end());
                    if (fLoss.empty()) break;
                    std::sort(fLoss.begin(), fLoss.end());
                    for (uint64_t pgi : fLoss) {
                        const size_t pu = (size_t)unres[loser].find(pgi);
                        aux[loser][pu] |= 0x04u;
                    }
                    if (!emit_sharded_deltas(loser, encode_dtc(loop, d + 1, expand127), fLoss)) return false;
                    if (d + 1 > maxCov) maxCov = d + 1;
                }
            }
            if (!expand127 && maxCov > maxDirectDtc) maxDirectDtc = maxCov;
        }
        bool allDone = true;
        for (int s = 0; s < kStreams; ++s) if (!done[s]) allDone = false;
        if (allDone) break;
        ++loop;
        if (loop > 0x3f && !expand127 && maxDirectDtc < 0x1fe) expand127 = true;
    }

    dtcLoopOut = (uint8_t)loop;
    dtcExpand127Out = expand127;

    // ---- Pass D: Commit loop >= 1 newly settled wins & losses back to disk shards ----
    {
        std::vector<uint8_t> wBuf(shards[0].bmBytes), lBuf(shards[0].bmBytes);
        for (uint32_t m = 0; m < numShards; ++m) {
            const ShardFile& sh = shards[m];
            for (int s = 0; s < kStreams; ++s) {
                const auto& sl = unres[s].slices[m];
                if (sl.cnt == 0) continue;
                bool anyNew = false;
                const size_t uEnd = sl.baseU + sl.cnt;
                for (size_t u = sl.baseU; u < uEnd; ++u) {
                    if (aux[s][u] & 0x06u) { anyNew = true; break; }
                }
                if (!anyNew) continue;
                if (!sh.read_plane(s, 1, wBuf.data()) || !sh.read_plane(s, 2, lBuf.data())) {
                    errOut = "ext sparse adj read shard commit failed";
                    return false;
                }
                unres[s].for_each_in_shard(m, [&](uint64_t li, size_t u) {
                    const uint8_t a = aux[s][u];
                    if (a & 0x02u) bm_set(wBuf.data(), li);
                    else if (a & 0x04u) bm_set(lBuf.data(), li);
                });
                if (!sh.write_plane(s, 1, wBuf.data()) || !sh.write_plane(s, 2, lBuf.data())) {
                    errOut = "ext sparse adj write shard commit failed";
                    return false;
                }
            }
        }
    }
    return true;
}

// Multi-shard streaming merger: reads consecutive global windows [base, base+n)
// seamlessly across shard boundaries (0 -> 1 -> ... -> M-1) with ZERO transpose!
class ShardedDeltaMerger {
    const std::vector<ShardFile>& shards_;
    const std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>>& shardDeltas_;
    uint32_t curShard_ = UINT32_MAX;
    std::vector<ExtDeltaLayer::Reader> readers_;
    std::vector<uint16_t> codes_;

    void open_shard(uint32_t m) {
        if (m == curShard_) return;
        readers_.clear();
        codes_.clear();
        curShard_ = m;
        if (m >= shards_.size()) return;
        const auto& layers = shardDeltas_[m];
        readers_.reserve(layers.size());
        codes_.reserve(layers.size());
        for (const auto& l : layers) {
            if (!l || l->count == 0) continue;
            readers_.emplace_back();
            readers_.back().open(*l);
            codes_.push_back(l->code);
        }
    }

public:
    ShardedDeltaMerger(const std::vector<ShardFile>& shards,
                       const std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>>& deltas)
        : shards_(shards), shardDeltas_(deltas) {}

    void fill_window(uint64_t globalBase, uint16_t* dst, size_t nEntries) {
        std::memset(dst, 0, nEntries * sizeof(uint16_t));
        uint64_t cur = globalBase;
        size_t outOff = 0;
        size_t rem = nEntries;
        while (rem > 0) {
            // Find shard covering `cur`
            uint32_t m = (curShard_ == UINT32_MAX) ? 0u : curShard_;
            while (m < shards_.size() && cur >= shards_[m].start + shards_[m].len) ++m;
            if (m >= shards_.size()) break;
            open_shard(m);
            const ShardFile& sh = shards_[m];
            const uint64_t localLo = cur - sh.start;
            const size_t take = (size_t)std::min<uint64_t>(sh.len - localLo, rem);
            const uint64_t localHi = localLo + take;
            for (size_t k = 0; k < readers_.size(); ++k) {
                auto& r = readers_[k];
                const uint16_t c = codes_[k];
                while (r.curLocalIdx < localHi) {
                    if (r.curLocalIdx >= localLo) dst[outOff + (size_t)(r.curLocalIdx - localLo)] = c;
                    r.advance();
                }
            }
            cur += take;
            outOff += take;
            rem -= take;
        }
    }
};

bool stream_write_sharded(const RetroLayout& layout,
                          const MaterialSignature& sig,
                          const std::vector<ShardFile>& shards,
                          uint64_t shardEntries, uint64_t symBudgetBytes,
                          const std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> (&deltas)[2],
                          bool isDtc, bool repRules, uint8_t dtcLoop, bool dtcExpand127,
                          bool saveFile, const std::string& filePath, uint32_t magic,
                          const std::string& infoPath,
                          bool emitLzw, const std::string& lzwPath,
                          bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                          bool packInvalidDist,
                          const std::string& dir, int threads,
                          uint64_t compMemBudgetBytes, std::string& errOut,
                          bool lzwFast = false) {
    const uint64_t count = layout.count;
    const bool sym = layout.symmetric;
    const unsigned streamCount = sym ? 1u : 2u;
    const uint32_t auxKey = material_aux(sig);
    const uint16_t distMask = dtcExpand127 ? 0x1FFu : (repRules ? 0x3FFu : 0x7FFu);
    constexpr size_t kBlockEnt = 0x100000 / sizeof(uint16_t);
    const uint32_t nBlocks = (uint32_t)((count + kBlockEnt - 1) / kBlockEnt);

    StatBlock st;
    bool streamEmpty[2] = {true, true};

    std::vector<uint64_t> maxDIndices0; // for exact symmetric stream-1 maxIdx derivation
    uint16_t rawMaxD0 = 0;

    LzwStreamWriter lzwWriter;
    if (emitLzw) {
        const std::vector<size_t> wdlStrides = compute_wdl_byte_strides(layout.cfg);
        if (!lzwWriter.init(lzwPath, count, streamCount, auxKey, threads, &wdlStrides, lzwFast)) {
            errOut = "ext init .lzw writer failed"; return false;
        }
        if (keepWdl) {
            const size_t wdlBytes = (size_t)((count + 3) / 4);
            for (unsigned s = 0; s < streamCount; ++s) { wdlOut[s].clear(); wdlOut[s].reserve(wdlBytes); }
            if (sym) wdlOut[1].clear();
        }
    }

    std::vector<uint8_t> shardValidBuf(shards[0].bmBytes);
    for (unsigned s = 0; s < streamCount; ++s) {
        ShardedDeltaMerger merger(shards, deltas[s]);
        std::vector<uint16_t> winBuf(kBlockEnt);
        if (emitLzw && !lzwWriter.begin_stream(s)) {
            errOut = "ext begin .lzw stream failed"; return false;
        }
        std::vector<uint8_t> wdlChunk;
        wdlChunk.reserve(kBlockEnt / 4 + 4);
        uint32_t loadedShard = UINT32_MAX;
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
                uint32_t sm = (loadedShard == UINT32_MAX) ? 0u : loadedShard;
                while (sm < shards.size() && gi >= shards[sm].start + shards[sm].len) ++sm;
                if (sm != loadedShard) {
                    loadedShard = sm;
                    shards[sm].read_plane((int)s, 0, shardValidBuf.data());
                }
                const uint64_t li = gi - shards[loadedShard].start;
                const uint16_t val = winBuf[k];
                if (val) streamEmpty[s] = false;
                uint8_t w2 = 0;
                if (!bm_get(shardValidBuf.data(), li)) {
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
                    if (val == 0) ++st.zeroCount[s];
                    else {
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
                        errOut = "ext stream .lzw failed"; return false;
                    }
                    if (keepWdl) {
                        for (uint8_t by : wdlChunk) wdlOut[s].push_back(strip_wdl_dontcare(by));
                    }
                }
            }
        }
        if (emitLzw && !lzwWriter.end_stream(s, wdl_constant_from_stats(st, s))) {
            errOut = "ext end .lzw stream failed"; return false;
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

    // Gap 1 fix: derive exact stream-1 `.info` stats for symmetric tables via flip_index
    // using bounded-RAM shard-group loading (1 pass when 0.375 B/idx fits in symBudgetBytes).
    if (sym) {
        std::sort(maxDIndices0.begin(), maxDIndices0.end());
        const uint32_t numShards = (uint32_t)shards.size();
        const uint64_t bytesPerShard = std::max<uint64_t>(1, uint64_t(shards[0].bmBytes) * 3ull);
        const uint32_t groupSize = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(numShards, symBudgetBytes / bytesPerShard));

        uint64_t maxIdx1 = UINT64_MAX;
        for (uint32_t gLo = 0; gLo < numShards; gLo += groupSize) {
            const uint32_t gHi = std::min(numShards, gLo + groupSize);
            const uint32_t gCnt = gHi - gLo;
            std::vector<std::vector<uint8_t>> gv(gCnt), gw(gCnt), gl(gCnt);
            for (uint32_t k = 0; k < gCnt; ++k) {
                const ShardFile& sh = shards[gLo + k];
                gv[k].resize(sh.bmBytes);
                gw[k].resize(sh.bmBytes);
                gl[k].resize(sh.bmBytes);
                sh.read_plane(0, 0, gv[k].data());
                sh.read_plane(0, 1, gw[k].data());
                sh.read_plane(0, 2, gl[k].data());
            }
            const uint64_t idxLo = shards[gLo].start;
            const uint64_t idxHi = shards[gHi - 1].start + shards[gHi - 1].len;

            struct Part { uint64_t lw = 0, norm = 0, zero = 0, inv = 0; uint64_t minMaxIdx = UINT64_MAX; };
            std::vector<Part> parts(threads);
            const uint64_t nChunks = (count + 4095) / 4096;
            std::atomic<uint64_t> next{0};
            parallel_workers(threads, [&](int tid) {
                auto& P = parts[tid];
                for (uint64_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < nChunks;) {
                    const uint64_t lo = c * 4096;
                    const uint64_t hi = std::min(count, lo + 4096);
                    for (uint64_t i = lo; i < hi; ++i) {
                        const uint64_t src = layout.flip_index(i);
                        if (src < idxLo || src >= idxHi) continue;
                        const uint32_t sm = (uint32_t)(src / shardEntries);
                        const uint32_t lk = sm - gLo;
                        const uint64_t li = src - shards[sm].start;
                        if (!bm_get(gv[lk].data(), li)) { ++P.inv; continue; }
                        if (bm_get(gw[lk].data(), li)) {
                            ++P.lw;
                            if (P.minMaxIdx == UINT64_MAX && rawMaxD0 > 0 &&
                                std::binary_search(maxDIndices0.begin(), maxDIndices0.end(), src)) {
                                P.minMaxIdx = i;
                            }
                        } else if (bm_get(gl[lk].data(), li)) {
                            ++P.norm;
                        } else {
                            ++P.zero;
                        }
                    }
                }
            });
            for (const auto& P : parts) {
                st.longwinCount[1] += P.lw;
                st.normalCount[1] += P.norm;
                st.zeroCount[1] += P.zero;
                st.invalidCount[1] += P.inv;
                if (P.minMaxIdx < maxIdx1) maxIdx1 = P.minMaxIdx;
            }
        }
        st.maxDistance[1] = rawMaxD0;
        st.maxIdx[1] = (maxIdx1 == UINT64_MAX) ? 0ull : maxIdx1;
        if (rawMaxD0 && !isDtc && maxIdx1 != UINT64_MAX) {
            RetroLayout::Position p;
            layout.decode<false>(maxIdx1, p);
            st.text[1] = format_info_board_text(p.board, 1);
        }
    }
    if (isDtc) st.sideFlag[0] = st.sideFlag[1] = dtcLoop;

    if (emitLzw) {
        if (!lzwWriter.finish()) { errOut = "ext write .lzw failed"; return false; }
    }

    if (saveFile) {
        std::unique_ptr<ShardedDeltaMerger> mergers[2];
        for (unsigned s = 0; s < streamCount; ++s)
            mergers[s].reset(new ShardedDeltaMerger(shards, deltas[s]));
        std::mutex mMtx;
        uint32_t nextExp[2] = {0, 0};
        std::map<uint64_t, std::vector<uint8_t>> staged;
        const std::vector<size_t> u16Strides = packInvalidDist ? compute_u16_strides(layout.cfg) : std::vector<size_t>{};
        ValidBitsProducer validProd = nullptr;
        if (packInvalidDist) {
            validProd = [&](unsigned s, uint32_t b, uint8_t* validDst, size_t nEntries) {
                const uint64_t baseIdx = uint64_t(b) * kBlockEnt;
                const size_t outBytes = (nEntries + 7) / 8;
                std::memset(validDst, 0, outBytes);
                uint64_t cur = baseIdx;
                size_t outBit = 0;
                size_t rem = nEntries;
                while (rem > 0) {
                    const uint32_t sm = (uint32_t)(cur / shardEntries);
                    if (sm >= shards.size()) break;
                    const ShardFile& sh = shards[sm];
                    const uint64_t localLo = cur - sh.start;
                    const size_t take = (size_t)std::min<uint64_t>(sh.len - localLo, rem);
                    if ((localLo & 7ull) == 0 && (outBit & 7u) == 0) {
                        const size_t takeBytes = (take + 7) / 8;
                        FILE* vf = std::fopen(sh.path.c_str(), "rb");
                        if (vf) {
                            xq_fseek64(vf, (int64_t)(sh.plane_offset((int)s, 0) + (localLo >> 3)), SEEK_SET);
                            std::fread(validDst + (outBit >> 3), 1, takeBytes, vf);
                            std::fclose(vf);
                        }
                    } else {
                        std::vector<uint8_t> tmp(sh.bmBytes);
                        sh.read_plane((int)s, 0, tmp.data());
                        for (size_t k = 0; k < take; ++k) {
                            if (bm_get(tmp.data(), localLo + k))
                                bm_set(validDst, outBit + k);
                        }
                    }
                    cur += take;
                    outBit += take;
                    rem -= take;
                }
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
        if (!ok || !write_file_simple(infoPath, build_stat_block(st))) {
            errOut = "ext write lzdt failed"; return false;
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public Backend C entry point (External-Memory Sharded Wu-Beal + Buckets)
// ---------------------------------------------------------------------------
bool run_backend_external(const MaterialSignature& sig, const RankConfig& cfg,
                          const GenConfig& genCfg, DepStore& deps, int parentRefs,
                          bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                          std::string& errOut) {
    const uint64_t count = cfg.logicalEntryCount;
    const bool sym = (sig.red == sig.black);
    const int kStreams = sym ? 1 : 2;
    const std::string name = material_name(sig);
    const bool repRules = has_repetition_rules_sig(sig);
    const bool needDtm = genCfg.want_dtm() || (parentRefs > 0);
    const uint64_t solveBudget = genCfg.selectedSolveBudget ? genCfg.selectedSolveBudget
        : calc_table_solve_budget(genCfg, calc_direct_deps_ram_bytes(sig));
    const uint64_t repDtmBytes = calc_rep_dtm_route_bytes(count, sym, genCfg.repDtmPackedBytes);
    if (repRules && needDtm && repDtmBytes > solveBudget) {
        const double needMiB = double(repDtmBytes) / (1024.0 * 1024.0);
        const uint64_t minHashMB = calc_min_hash_mb_for_solve(repDtmBytes);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "external backend requires ~%.1f MiB RAM for exact repetition-rule DTM on %s "
            "(exceeds solve budget %llu MiB); increase -m / Hash >= %llu MiB, or pass --no-dtm (SaveDTM=0) for WDL+DTC only",
            needMiB, name.c_str(), (unsigned long long)(solveBudget >> 20), (unsigned long long)minHashMB);
        errOut = buf;
        return false;
    }
    const int threads = (int)std::min<uint64_t>(std::max(1, genCfg.threads), (count + 1023) / 1024);

    // Choose shard size (aligned to 4096) so 1 shard's working bitmaps (~1.5 B/idx asym, ~0.75 B/idx sym)
    // stay comfortably within dynamic solve budget (scales cleanly on 256 GiB+ servers!).
    // When `--mode external` is explicitly requested on small test tables without `--shard-mb`,
    // split into 4 shards so cross-shard bucketing is exercised.
    uint64_t shardEntries = count;
    if (genCfg.shardMB > 0) {
        const uint64_t bytes = genCfg.shardMB * (1024ull * 1024ull);
        shardEntries = std::max<uint64_t>(4096, (bytes * 2 / 3) & ~uint64_t(4095));
    } else if (genCfg.mode == SolverMode::External && count <= (10ull << 20)) {
        shardEntries = std::max<uint64_t>(64, ((count + 3) / 4 + 63) & ~uint64_t(63));
    } else {
        const uint64_t budgetBytes = (solveBudget * 55ull) / 100ull;
        shardEntries = std::max<uint64_t>(524288, (budgetBytes / uint64_t(kStreams)) & ~uint64_t(524287));
    }
    if (shardEntries >= count && genCfg.mode == SolverMode::External && count >= 256) {
        shardEntries = ((count / 4) + 63) & ~uint64_t(63);
    }

    const uint32_t numShards = (uint32_t)((count + shardEntries - 1) / shardEntries);
    const std::string dir = genCfg.tmpDir + "/ext_" + name;
    _mkdir(genCfg.tmpDir.c_str());
    _mkdir(dir.c_str());

    if (prof_enabled()) {
        std::fprintf(stderr, "[prof] external-backend %s (%llu/side, %u shards x %llu, ~%.1f MB/shard RAM%s)\n",
                     name.c_str(), (unsigned long long)count, numShards,
                     (unsigned long long)shardEntries,
                     double(shardEntries) * (sym ? 0.75 : 1.5) / (1024.0 * 1024.0),
                     repRules ? (needDtm ? ", rep-routeA+DTM" : ", rep-routeA WDL+DTC") : "");
    }

    RetroLayout layout(cfg, sym);
    CaptureTarget capTargets[16];
    build_capture_targets(sig, deps, threads, capTargets);

    // Gap 2: Check for an existing valid checkpoint from an interrupted run.
    ExtCheckpoint cp;
    bool hasCp = genCfg.skipExisting && read_checkpoint(dir, cp) &&
                 cp.numShards == numShards && cp.shardEntries == shardEntries;
    const std::string lzwPath = "sjk/" + name + ".lzw";
    const std::string dtcPath = "cjk/" + name + ".lzdtc";
    const std::string dtcInfoPath = "cjk/" + name + ".info";
    const std::string dtmPath = "dtm/" + name + ".lzdtm";
    const std::string dtmInfoPath = "dtm/" + name + ".info";

    std::vector<ShardFile> shards(numShards);
    bool shardsOpened = false;
    if (hasCp) {
        shardsOpened = true;
        for (uint32_t m = 0; m < numShards; ++m) {
            const uint64_t lo = uint64_t(m) * shardEntries;
            const uint64_t len = std::min(shardEntries, count - lo);
            if (!shards[m].open_existing(dir + "/shard_" + std::to_string(m) + ".bm", lo, len, kStreams)) {
                shardsOpened = false;
                break;
            }
        }
        if (!shardsOpened) hasCp = false;
    }
    if (!shardsOpened) {
        for (uint32_t m = 0; m < numShards; ++m) {
            const uint64_t lo = uint64_t(m) * shardEntries;
            const uint64_t len = std::min(shardEntries, count - lo);
            if (!shards[m].create_zero(dir + "/shard_" + std::to_string(m) + ".bm", lo, len, kStreams)) {
                errOut = "create external shard file failed"; return false;
            }
        }
    }

    const uint64_t symBudgetBytes = std::max<uint64_t>(
        256ull << 20, (genCfg.hashMB * (1024ull * 1024ull)) / 2);

    const bool skipDtc = hasCp && cp.metric == 1 && !keepWdl &&
                         ext_file_exists(lzwPath) &&
                         (!genCfg.saveDtc || (ext_file_exists(dtcPath) && ext_file_exists(dtcInfoPath)));

    // ---- Phase C1: External DTC (+ Route A Sparse Cycle Adjudication if repRules) ----
    if (!skipDtc) {
        const bool resumeDtc = hasCp && cp.metric == 0;
        const uint32_t dtcStartD = resumeDtc ? (cp.completedD + 1u) : 1u;
        uint32_t maxDirectDtc = 0;
        uint8_t dtcLoop = 0;
        bool dtcExpand127 = false;
        std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> dtcDeltas[2];
        const bool dtcOk = sym
            ? external_wu_beal_pass<true>(layout, capTargets, deps, dir, "dtc", false, repRules, threads,
                                          shards, shardEntries, true, resumeDtc, dtcStartD, dtcDeltas,
                                          &maxDirectDtc, errOut)
            : external_wu_beal_pass<false>(layout, capTargets, deps, dir, "dtc", false, repRules, threads,
                                           shards, shardEntries, true, resumeDtc, dtcStartD, dtcDeltas,
                                           &maxDirectDtc, errOut);
        if (!dtcOk) return false;
        prof_mark("ext:dtc");

        if (repRules) {
            // Remove metric=0 checkpoint before sparse adjudication mutates shard win/loss planes
            std::remove((dir + "/checkpoint.meta").c_str());
            const bool adjOk = sym
                ? external_sparse_adjudicate_dtc<true>(layout, name, capTargets, deps, dir, threads,
                                                       shards, shardEntries, maxDirectDtc, dtcDeltas,
                                                       dtcLoop, dtcExpand127, errOut)
                : external_sparse_adjudicate_dtc<false>(layout, name, capTargets, deps, dir, threads,
                                                        shards, shardEntries, maxDirectDtc, dtcDeltas,
                                                        dtcLoop, dtcExpand127, errOut);
            if (!adjOk) return false;
            prof_mark("ext:dtc-adj");
        }

        const uint64_t totalHashBytes = genCfg.hashMB * (1024ull * 1024ull);
        const uint64_t dtcLiveBytes = deps.ram_used_bytes() + shards[0].bmBytes;
        const uint64_t dtcCompBudget = calc_compress_mem_budget(totalHashBytes, dtcLiveBytes);
        if (!stream_write_sharded(
                layout, sig, shards, shardEntries, symBudgetBytes, dtcDeltas, true,
                repRules, dtcLoop, dtcExpand127,
                genCfg.saveDtc, dtcPath, 0xB19122DEu, dtcInfoPath,
                true, lzwPath, keepWdl, wdlOut, genCfg.packInvalidDist, dir, threads,
                dtcCompBudget, errOut, genCfg.lzwFast)) {
            return false;
        }
        dtcDeltas[0].clear(); dtcDeltas[1].clear();
        std::remove((dir + "/deltas_dtc.manifest").c_str());
        std::remove((dir + "/seeds_dtc.manifest").c_str());
        prof_mark("ext:dtc-write");

        if (repRules && needDtm) {
            write_checkpoint(dir, 1, 0, numShards, shardEntries);
        }
    } else if (prof_enabled()) {
        std::fprintf(stderr, "[prof] external-backend %s skipped completed DTC (resuming DTM at d=%u)\n",
                     name.c_str(), cp.completedD + 1u);
    }

    if (!needDtm) {
        for (auto& sh : shards) sh.remove_file();
        std::remove((dir + "/checkpoint.meta").c_str());
        return true;
    }

    // ---- Phase C2: DTM ----
    if (repRules) {
        // Load post-adjudication valid/win/loss bitmaps from disk shards (0.75 B/idx, or 0.375 B/idx sym)
        const size_t bmBytes = (size_t)((count + 7) / 8);
        LargeBuf<uint8_t> gValid[2], gWin[2], gLoss[2];
        for (int s = 0; s < kStreams; ++s) {
            if (!gValid[s].allocate(bmBytes, true) ||
                !gWin[s].allocate(bmBytes, true) ||
                !gLoss[s].allocate(bmBytes, true)) {
                errOut = "OOM external rep DTM bitmaps"; return false;
            }
        }
        {
            std::vector<uint8_t> vTmp(shards[0].bmBytes), wTmp(shards[0].bmBytes), lTmp(shards[0].bmBytes);
            for (uint32_t m = 0; m < numShards; ++m) {
                const ShardFile& sh = shards[m];
                for (int s = 0; s < kStreams; ++s) {
                    if (!sh.read_plane(s, 0, vTmp.data()) ||
                        !sh.read_plane(s, 1, wTmp.data()) ||
                        !sh.read_plane(s, 2, lTmp.data())) {
                        errOut = "external rep DTM read shard planes failed"; return false;
                    }
                    if ((sh.start & 7ull) == 0) {
                        const size_t dstOff = (size_t)(sh.start >> 3);
                        std::memcpy(gValid[s].data() + dstOff, vTmp.data(), sh.bmBytes);
                        std::memcpy(gWin[s].data() + dstOff, wTmp.data(), sh.bmBytes);
                        std::memcpy(gLoss[s].data() + dstOff, lTmp.data(), sh.bmBytes);
                    } else {
                        for (uint64_t li = 0; li < sh.len; ++li) {
                            const uint64_t gi = sh.start + li;
                            if (bm_get(vTmp.data(), li)) bm_set(gValid[s].data(), gi);
                            if (bm_get(wTmp.data(), li)) bm_set(gWin[s].data(), gi);
                            if (bm_get(lTmp.data(), li)) bm_set(gLoss[s].data(), gi);
                        }
                    }
                }
            }
        }
        for (auto& sh : shards) sh.remove_file();

        auto fastCap = [&](uint8_t piece, int childStream,
                           const RetroLayout::Position& pos, int from, int to) -> uint16_t {
            const auto& ct = capTargets[piece];
            if (ct.isKing) return 1;
            if (!ct.dep) return 0xFFFFu;
            return deps.probe_capture(*ct.dep, childStream, ct.flipped, layout, pos, from, to);
        };
        auto isValidFn = [&](int s, uint64_t i) -> bool {
            return bm_get(gValid[s].data(), i);
        };
        auto wdlClassFn = [&](int s, uint64_t i) -> uint8_t {
            if (bm_get(gWin[s].data(), i)) return 2u;
            if (bm_get(gLoss[s].data(), i)) return 1u;
            return 0u;
        };
        const bool ok = finish_repetition_dtm(layout, sig, genCfg, deps, parentRefs, solveBudget, threads,
            isValidFn, wdlClassFn, fastCap, [&] {
                for (auto& plane : gValid) plane.reset();
                for (auto& plane : gWin) plane.reset();
                for (auto& plane : gLoss) plane.reset();
            }, errOut);
        if (ok) std::remove((dir + "/checkpoint.meta").c_str());
        return ok;
    }

    // ---- Phase C2 (Non-Rep External Sharded DTM) ----
    const bool resumeDtm = skipDtc;
    const uint32_t dtmStartD = resumeDtm ? (cp.completedD + 1u) : 1u;
    std::vector<std::vector<std::unique_ptr<ExtDeltaLayer>>> dtmDeltas[2];
    const bool dtmOk = sym
        ? external_wu_beal_pass<true>(layout, capTargets, deps, dir, "dtm", true, false, threads,
                                      shards, shardEntries, false, resumeDtm, dtmStartD, dtmDeltas,
                                      nullptr, errOut)
        : external_wu_beal_pass<false>(layout, capTargets, deps, dir, "dtm", true, false, threads,
                                       shards, shardEntries, false, resumeDtm, dtmStartD, dtmDeltas,
                                       nullptr, errOut);
    if (!dtmOk) return false;
    prof_mark("ext:dtm");

    const uint64_t totalHashBytes = genCfg.hashMB * (1024ull * 1024ull);
    const uint64_t dtmLiveBytes = deps.ram_used_bytes() + shards[0].bmBytes;
    const uint64_t dtmCompBudget = calc_compress_mem_budget(totalHashBytes, dtmLiveBytes);
    if (!stream_write_sharded(
            layout, sig, shards, shardEntries, symBudgetBytes, dtmDeltas, false,
            false, 0, false,
            true, dtmPath, 0xC7B382A6u, dtmInfoPath,
            false, "", false, wdlOut, genCfg.packInvalidDist, dir, threads,
            dtmCompBudget, errOut)) {
        return false;
    }
    dtmDeltas[0].clear(); dtmDeltas[1].clear();
    for (auto& sh : shards) sh.remove_file();
    std::remove((dir + "/deltas_dtm.manifest").c_str());
    std::remove((dir + "/seeds_dtm.manifest").c_str());
    std::remove((dir + "/checkpoint.meta").c_str());

    deps.store_from_lzdtm_file(sig, sym, cfg, dtmPath, parentRefs, threads);
    return true;
}

} // namespace xq
