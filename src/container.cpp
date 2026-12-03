// container.cpp - see container.h
#include "container.h"
#include "invalid_pack.h"
#include "lz4.h"
#include "lzma_ref.h"
#include "thread_pool.h"
#include "xxhash.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>

#ifdef _WIN32
#include <io.h>
#define xq_fseek64 _fseeki64
#define xq_ftell64 _ftelli64
#else
#define xq_fseek64 fseeko
#define xq_ftell64 ftello
#endif

namespace xq {

namespace {

void append_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back((uint8_t)(x & 0xFF));
    v.push_back((uint8_t)(x >> 8));
}
void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back((uint8_t)(x >> (8 * i)));
}
void append_u64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t)(x >> (8 * i)));
}
void pad64(std::vector<uint8_t>& v) {
    while (v.size() % 64) v.push_back(0);
}

uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
uint64_t rd_u64(const uint8_t* p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= (uint64_t)p[i] << (8 * i);
    return x;
}

bool is_all_zero(const uint8_t* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        if (v != 0) return false;
    }
    for (; i < n; ++i) if (p[i] != 0) return false;
    return true;
}

bool fwrite_all(FILE* f, const void* data, size_t bytes) {
    if (bytes == 0) return true;
    return std::fwrite(data, 1, bytes, f) == bytes;
}

bool fread_all(FILE* f, void* data, size_t bytes) {
    if (bytes == 0) return true;
    return std::fread(data, 1, bytes, f) == bytes;
}

// Compute XXH64 over file [0, endOffset) in 1 MiB sequential chunks.
bool hash_file_prefix(FILE* f, uint64_t endOffset, uint64_t& hashOut) {
    if (xq_fseek64(f, 0, SEEK_SET) != 0) return false;
    Xxh64Stream h;
    std::vector<uint8_t> buf(1u << 20);
    uint64_t rem = endOffset;
    while (rem > 0) {
        const size_t chunk = (size_t)std::min<uint64_t>(rem, buf.size());
        if (!fread_all(f, buf.data(), chunk)) return false;
        h.update(buf.data(), chunk);
        rem -= chunk;
    }
    hashOut = h.digest();
    return true;
}

constexpr uint32_t kLzwMinDictBlocks = 32;

// Train a <= 32 KiB LZ4 preset dictionary from smoothed sample blocks using
// FastCover-style cross-block k-mer scoring, then validate out-of-sample byte
// savings on hold-out blocks before enabling. Fully deterministic across threads.
void train_lzw_dict(const std::vector<std::vector<uint8_t>>& trainBlocks,
                    const std::vector<std::vector<uint8_t>>& valBlocks,
                    uint32_t totalNumBlocks,
                    int threads,
                    Lz4HcDict& dictOut) {
    dictOut.clear();
    if (trainBlocks.empty() || valBlocks.empty() || totalNumBlocks < kLzwMinDictBlocks) return;

    constexpr size_t kMaxDictBytes = 32768;
    constexpr size_t kSegLen = 256;
    constexpr int kHashBits = 19;
    constexpr uint32_t kHashSize = 1u << kHashBits;

    auto is_const8 = [](uint64_t v) -> bool {
        const uint64_t b = v & 0xFFu;
        return v == (b * 0x0101010101010101ULL);
    };
    auto hash8 = [](uint64_t v) -> uint32_t {
        return (uint32_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - kHashBits));
    };

    // 1. Cross-block document frequency of non-constant 8-byte k-mers.
    std::vector<uint16_t> freq(kHashSize, 0);
    std::vector<uint16_t> seen(kHashSize, 0);
    for (size_t bi = 0; bi < trainBlocks.size(); ++bi) {
        const auto& blk = trainBlocks[bi];
        if (blk.size() < 8) continue;
        const uint16_t stamp = (uint16_t)(bi + 1);
        const uint8_t* p = blk.data();
        const size_t limit = blk.size() - 8;
        for (size_t i = 0; i <= limit; ++i) {
            uint64_t v;
            std::memcpy(&v, p + i, 8);
            if (is_const8(v)) continue;
            const uint32_t h = hash8(v);
            if (seen[h] != stamp) {
                seen[h] = stamp;
                if (freq[h] < 0xFFFFu) ++freq[h];
            }
        }
    }
    for (uint32_t h = 0; h < kHashSize; ++h) {
        if (freq[h] < 2) freq[h] = 0;
    }

    // 2. Epoch-based greedy segment selection with per-window k-mer deduplication.
    struct PickedSeg {
        size_t blockIdx;
        size_t offset;
        size_t len;
        uint64_t score;
    };
    size_t totalCorpus = 0;
    for (const auto& blk : trainBlocks) {
        if (blk.size() >= kSegLen) totalCorpus += blk.size();
    }
    if (totalCorpus < kSegLen * 4) return;

    std::vector<PickedSeg> picked;
    picked.reserve(512);
    size_t pickedBytes = 0;
    constexpr size_t kTargetEpochs = kMaxDictBytes / kSegLen; // 128
    const size_t epochLen = std::max<size_t>(kSegLen * 2, totalCorpus / kTargetEpochs);
    // Reuse `seen` storage as per-window active k-mer reference count.
    std::fill(seen.begin(), seen.end(), uint16_t(0));

    for (int pass = 0; pass < 3 && pickedBytes < kMaxDictBytes; ++pass) {
        size_t addedThisPass = 0;
        for (size_t bi = 0; bi < trainBlocks.size(); ++bi) {
            const auto& blk = trainBlocks[bi];
            if (blk.size() < kSegLen) continue;
            const uint8_t* p = blk.data();
            const size_t n = blk.size();
            const size_t nEpochsInBlk = std::max<size_t>(1, (n + epochLen - 1) / epochLen);
            const size_t step = (n + nEpochsInBlk - 1) / nEpochsInBlk;

            for (size_t e = 0; e < nEpochsInBlk; ++e) {
                const size_t lo = e * step;
                const size_t hi = std::min(n, lo + step);
                if (hi - lo < kSegLen) continue;

                const size_t kmerSpan = kSegLen - 7;
                uint64_t curScore = 0;
                uint64_t bestScore = 0;
                size_t bestStart = lo;
                const size_t lastKmer = hi - 8;

                for (size_t i = lo; i <= lastKmer; ++i) {
                    uint64_t v;
                    std::memcpy(&v, p + i, 8);
                    if (!is_const8(v)) {
                        const uint32_t h = hash8(v);
                        if (seen[h]++ == 0) curScore += freq[h];
                    }
                    if (i >= lo + kmerSpan) {
                        uint64_t vOld;
                        std::memcpy(&vOld, p + (i - kmerSpan), 8);
                        if (!is_const8(vOld)) {
                            const uint32_t hOld = hash8(vOld);
                            if (--seen[hOld] == 0) curScore -= freq[hOld];
                        }
                    }
                    if (i + 1 >= lo + kmerSpan) {
                        const size_t winStart = i + 1 - kmerSpan;
                        if (curScore > bestScore) {
                            bestScore = curScore;
                            bestStart = winStart;
                        }
                    }
                }
                const size_t remLo = (lastKmer + 1 > lo + kmerSpan) ? (lastKmer + 1 - kmerSpan) : lo;
                for (size_t i = remLo; i <= lastKmer; ++i) {
                    uint64_t v;
                    std::memcpy(&v, p + i, 8);
                    if (!is_const8(v)) seen[hash8(v)] = 0;
                }
                if (bestScore == 0) continue;

                // Zero covered k-mers so later epochs choose distinct motifs.
                for (size_t i = bestStart; i + 8 <= bestStart + kSegLen; ++i) {
                    uint64_t v;
                    std::memcpy(&v, p + i, 8);
                    if (!is_const8(v)) freq[hash8(v)] = 0;
                }

                // Trim excessive leading/trailing constant runs (keep up to 4 context bytes).
                size_t segLo = bestStart;
                size_t segHi = bestStart + kSegLen;
                {
                    size_t lead = 0;
                    const uint8_t b0 = p[segLo];
                    while (segLo + lead < segHi && p[segLo + lead] == b0) ++lead;
                    if (lead > 4) segLo += (lead - 4);
                    size_t trail = 0;
                    const uint8_t b1 = p[segHi - 1];
                    while (segHi - trail > segLo && p[segHi - 1 - trail] == b1) ++trail;
                    if (trail > 4) segHi -= (trail - 4);
                }
                const size_t segLen = segHi - segLo;
                if (segLen < 16) continue;

                picked.push_back({bi, segLo, segLen, bestScore});
                pickedBytes += segLen;
                ++addedThisPass;
            }
        }
        if (addedThisPass == 0) break;
    }

    if (pickedBytes < 256) return;

    // 3. Place highest-scoring segments at the TAIL of the 32 KiB dictionary
    // (best reachability inside LZ4's 64 KiB sliding window).
    std::stable_sort(picked.begin(), picked.end(), [](const PickedSeg& a, const PickedSeg& b) {
        return a.score < b.score;
    });

    size_t startIdx = picked.size();
    size_t totalKeep = 0;
    while (startIdx > 0 && totalKeep + picked[startIdx - 1].len <= kMaxDictBytes) {
        --startIdx;
        totalKeep += picked[startIdx].len;
    }
    if (totalKeep < 256) return;

    std::vector<uint8_t> dictBytes;
    dictBytes.reserve(kMaxDictBytes);
    for (size_t idx = startIdx; idx < picked.size(); ++idx) {
        const auto& seg = picked[idx];
        const uint8_t* src = trainBlocks[seg.blockIdx].data() + seg.offset;
        dictBytes.insert(dictBytes.end(), src, src + seg.len);
    }
    if (dictBytes.size() & 1u) dictBytes.erase(dictBytes.begin());
    if (dictBytes.size() < 256) return;

    // 4. Load candidate dictionary and verify out-of-sample net savings on hold-out blocks.
    if (!dictOut.load(dictBytes.data(), dictBytes.size())) return;

    const size_t nVal = valBlocks.size();
    std::vector<uint64_t> noDictLens(nVal, 0);
    std::vector<uint64_t> withDictLens(nVal, 0);
    const int valWorkers = (int)std::min<size_t>(nVal, (size_t)std::max(1, threads));
    std::atomic<size_t> next{0};
    parallel_workers(valWorkers, [&](int) {
        Lz4HcEncoder enc;
        std::vector<uint8_t> tmp;
        for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < nVal;) {
            const auto& blk = valBlocks[k];
            if (blk.empty()) continue;
            enc.compress_block(blk.data(), blk.size(), tmp, nullptr, 10);
            noDictLens[k] = tmp.size();
            enc.compress_block(blk.data(), blk.size(), tmp, &dictOut, 10);
            withDictLens[k] = tmp.size();
        }
    });

    uint64_t sumNo = 0, sumWith = 0;
    for (size_t k = 0; k < nVal; ++k) {
        sumNo += noDictLens[k];
        sumWith += withDictLens[k];
    }
    if (sumWith >= sumNo) {
        dictOut.clear();
        return;
    }
    const double estPayloadSave = double(sumNo - sumWith) * (double(totalNumBlocks) / double(nVal));
    if (estPayloadSave <= double(dictBytes.size()) + 4096.0) {
        dictOut.clear();
    }
}

} // namespace

bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write((const char*)data.data(), (std::streamsize)data.size());
    return f.good();
}

bool write_file_simple(const std::string& path, const std::vector<uint8_t>& data) {
    return write_file(path, data);
}

std::vector<uint8_t> build_stat_block(const StatBlock& st) {
    std::vector<uint8_t> b(0x148, 0);
    auto put64 = [&](size_t off, uint64_t x) {
        for (int i = 0; i < 8; ++i) b[off + i] = (uint8_t)(x >> (8 * i));
    };
    put64(0x00, st.longwinCount[0]);  put64(0x08, st.longwinCount[1]);
    put64(0x10, st.normalCount[0]);   put64(0x18, st.normalCount[1]);
    put64(0x20, st.zeroCount[0]);     put64(0x28, st.zeroCount[1]);
    put64(0x30, st.invalidCount[0]);  put64(0x38, st.invalidCount[1]);
    b[0x40] = (uint8_t)(st.maxDistance[0] & 0xFF);
    b[0x41] = (uint8_t)(st.maxDistance[0] >> 8);
    b[0x42] = (uint8_t)(st.maxDistance[1] & 0xFF);
    b[0x43] = (uint8_t)(st.maxDistance[1] >> 8);
    for (unsigned s = 0; s < 2; ++s) {
        const std::string& t = st.text[s];
        const size_t n = t.size() < 0x77 ? t.size() : 0x77;
        for (size_t i = 0; i < n; ++i) b[0x44 + 0x78 * (size_t)s + i] = (uint8_t)t[i];
    }
    b[0x134] = st.sideFlag[0];
    b[0x135] = st.sideFlag[1];
    put64(0x138, st.maxIdx[0]);
    put64(0x140, st.maxIdx[1]);
    return b;
}

// ---------------------------------------------------------------------------
// .lzw (streaming, parallel LZ4 HC with per-thread reusable encoder)
// ---------------------------------------------------------------------------
bool write_lzw_stream(const std::string& path,
                      uint64_t totalPositions, unsigned mirrorCount,
                      const bool streamEmpty[2], const BlockProducer& producer,
                      uint32_t aux, int threads,
                      const int8_t streamConst[2],
                      const std::vector<size_t>* byteStrides,
                      bool fastMode) {
    constexpr uint32_t kBlockBytes = 0x10000; // 64 KiB
    const uint64_t totalBytes = (totalPositions + 3) / 4;

    struct StreamPlan {
        bool empty = true;
        int8_t constVal = 0;              // 0, 1, or 2 when empty (0x80 constant stream); -1 otherwise
        uint32_t numBlocks = 0;
        uint16_t tailRem = 0;
        uint64_t totalSize = 0;
        uint8_t width = 4;
        std::vector<uint8_t> dict;
        std::vector<uint32_t> chunkLen;
        std::vector<uint8_t> chunks;      // used when totalBytes <= 64 MiB
        std::string tmpPath;              // used when totalBytes > 64 MiB
    };
    StreamPlan plan[2];

    // Pre-compress a full 64 KiB all-zero block once for exact dedup.
    std::vector<uint8_t> zeroFullComp;
    {
        std::vector<uint8_t> zeros(kBlockBytes, 0);
        Lz4HcEncoder enc;
        enc.compress_block(zeros.data(), zeros.size(), zeroFullComp);
    }

    const bool useTempFile = totalBytes > (64ull << 20);
    const int nThreads = std::max(1, threads);
    const bool useStride = byteStrides && !byteStrides->empty();

    for (unsigned s = 0; s < mirrorCount; ++s) {
        StreamPlan& pl = plan[s];
        if (totalBytes == 0) {
            pl.constVal = 0;
        } else if (streamConst) {
            pl.constVal = streamConst[s];
        } else {
            pl.constVal = streamEmpty[s] ? 0 : -1;
        }
        pl.empty = (pl.constVal >= 0);
        if (pl.empty) continue;
        pl.numBlocks = (uint32_t)((totalBytes + kBlockBytes - 1) / kBlockBytes);
        pl.tailRem = (uint16_t)(pl.numBlocks > 1
                                    ? (totalBytes - uint64_t(pl.numBlocks - 1) * kBlockBytes)
                                    : totalBytes);
        pl.chunkLen.resize(pl.numBlocks);

        FILE* tmpF = nullptr;
        if (useTempFile) {
            pl.tmpPath = path + ".s" + char('0' + s) + ".tmp";
            tmpF = std::fopen(pl.tmpPath.c_str(), "wb");
            if (!tmpF) return false;
        } else {
            pl.chunks.reserve((size_t)(totalBytes / 4 + 1024));
        }

        const uint32_t batchCap = (uint32_t)std::min<int>(std::max(nThreads * 4, 32), 128);
        const int maxWorkers = (int)std::min<uint32_t>(pl.numBlocks, (uint32_t)nThreads);

        // Train per-stream <= 32 KiB LZ4 preset dictionary on large streams (skipped in fastMode).
        Lz4HcDict streamDict;
        if (!fastMode && pl.numBlocks >= kLzwMinDictBlocks) {
            const uint32_t sampleCount = std::min<uint32_t>(pl.numBlocks, 128u);
            std::vector<uint32_t> sampleIdx(sampleCount);
            for (uint32_t i = 0; i < sampleCount; ++i) {
                uint32_t b = (uint32_t)(((uint64_t)(2u * i + 1u) * pl.numBlocks) / (2u * sampleCount));
                if (b >= pl.numBlocks) b = pl.numBlocks - 1;
                sampleIdx[i] = b;
            }
            std::vector<std::vector<uint8_t>> smoothed(sampleCount);
            const int sWorkers = (int)std::min<uint32_t>(sampleCount, (uint32_t)nThreads);
            std::atomic<uint32_t> sNext{0};
            parallel_workers(sWorkers, [&](int) {
                std::vector<uint8_t> rawTmp(kBlockBytes);
                for (uint32_t i; (i = sNext.fetch_add(1, std::memory_order_relaxed)) < sampleCount;) {
                    const uint32_t b = sampleIdx[i];
                    const size_t inLen = (b + 1 == pl.numBlocks)
                                             ? (size_t)(totalBytes - uint64_t(b) * kBlockBytes)
                                             : (size_t)kBlockBytes;
                    producer(s, b, rawTmp.data(), inLen);
                    smoothed[i].resize(inLen);
                    smooth_wdl_block_byte_aligned(rawTmp.data(), inLen, smoothed[i].data());
                }
            });
            std::vector<std::vector<uint8_t>> trainBlocks, valBlocks;
            trainBlocks.reserve(sampleCount);
            valBlocks.reserve(sampleCount / 4 + 1);
            for (uint32_t i = 0; i < sampleCount; ++i) {
                if ((i & 3u) == 3u) valBlocks.push_back(std::move(smoothed[i]));
                else trainBlocks.push_back(std::move(smoothed[i]));
            }
            train_lzw_dict(trainBlocks, valBlocks, pl.numBlocks, nThreads, streamDict);
            if (!streamDict.empty()) pl.dict = streamDict.bytes();
        }
        const Lz4HcDict* dictPtr = streamDict.empty() ? nullptr : &streamDict;

        static const std::vector<size_t> kEmptyStrides;
        const std::vector<size_t>& baseStrides = useStride ? *byteStrides : kEmptyStrides;
        std::vector<std::unique_ptr<Lz4HcEncoder>> encoders(maxWorkers);
        std::vector<std::vector<uint8_t>> rawBufs(maxWorkers);
        std::vector<std::vector<uint8_t>> outABufs(maxWorkers);
        std::vector<std::vector<uint8_t>> outZBufs(maxWorkers);
        std::vector<std::vector<uint8_t>> outCBufs(maxWorkers);
        std::vector<std::vector<uint8_t>> outBBufs(maxWorkers);
        std::vector<std::vector<uint8_t>> lmBufs(maxWorkers);
        std::vector<std::vector<uint8_t>> compAltBufs(maxWorkers);
        std::vector<std::vector<size_t>> mergedStrideBufs(maxWorkers);
        for (int tid = 0; tid < maxWorkers; ++tid) {
            encoders[tid].reset(new Lz4HcEncoder());
            rawBufs[tid].resize(kBlockBytes);
            outABufs[tid].resize(kBlockBytes);
            if (!fastMode) {
                outZBufs[tid].resize(kBlockBytes);
                outCBufs[tid].resize(kBlockBytes);
                outBBufs[tid].resize(kBlockBytes);
                lmBufs[tid].resize(kBlockBytes);
                mergedStrideBufs[tid].reserve(16);
            }
        }
        std::vector<std::vector<uint8_t>> batchOut(batchCap);

        for (uint32_t base = 0; base < pl.numBlocks; base += batchCap) {
            const uint32_t cnt = std::min(batchCap, pl.numBlocks - base);
            const int workers = (int)std::min<uint32_t>(cnt, (uint32_t)maxWorkers);
            std::atomic<uint32_t> next{0};
            parallel_workers(workers, [&](int tid) {
                auto& enc = *encoders[tid];
                auto& raw = rawBufs[tid];
                auto& outA = outABufs[tid];
                auto& outZ = outZBufs[tid];
                auto& outC = outCBufs[tid];
                auto& outB = outBBufs[tid];
                auto& lmScratch = lmBufs[tid];
                auto& compAlt = compAltBufs[tid];
                auto& mergedStrides = mergedStrideBufs[tid];
                constexpr int kFastLevel = 6;   // Fast LZ4HC hash-chain pass (single-fill --lzw-fast)
                constexpr int kFinalLevel = 12; // LZ4HC_CLEVEL_MAX (exact 18.2 optimal parser)
                constexpr int kRankLevel = 10;  // LZ4HC_CLEVEL_OPT_MIN (~25x faster opt parser for ranking)
                auto compress_or_zero = [&](const uint8_t* src, size_t len,
                                            std::vector<uint8_t>& dst, int lvl) {
                    if (len == kBlockBytes && is_all_zero(src, len)) dst = zeroFullComp;
                    else enc.compress_block(src, len, dst, dictPtr, lvl);
                };
                for (uint32_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                    const uint32_t b = base + k;
                    const size_t inLen = (b + 1 == pl.numBlocks)
                                             ? (size_t)(totalBytes - uint64_t(b) * kBlockBytes)
                                             : (size_t)kBlockBytes;
                    producer(s, b, raw.data(), inLen);
                    const bool hasDc = smooth_wdl_block_byte_aligned(raw.data(), inLen, outA.data());
                    if (fastMode) {
                        compress_or_zero(outA.data(), inLen, batchOut[k], kFastLevel);
                        continue;
                    }
                    const uint8_t* bestFinal = outA.data();
                    if (hasDc) {
                        compress_or_zero(outA.data(), inLen, batchOut[k], kRankLevel);
                        const uint8_t* bestBase = outA.data();
                        smooth_wdl_block_zero_fill(raw.data(), inLen, outZ.data());
                        if (std::memcmp(bestBase, outZ.data(), inLen) != 0) {
                            compress_or_zero(outZ.data(), inLen, compAlt, kRankLevel);
                            if (compAlt.size() < batchOut[k].size()) {
                                batchOut[k].swap(compAlt);
                                bestBase = outZ.data();
                            }
                        }
                        smooth_wdl_block_carry_forward(raw.data(), inLen, outC.data());
                        if (std::memcmp(outA.data(), outC.data(), inLen) != 0 &&
                            std::memcmp(outZ.data(), outC.data(), inLen) != 0) {
                            compress_or_zero(outC.data(), inLen, compAlt, kRankLevel);
                            if (compAlt.size() < batchOut[k].size()) {
                                batchOut[k].swap(compAlt);
                                bestBase = outC.data();
                            }
                        }
                        bestFinal = bestBase;
                        extract_merged_lz4_strides(batchOut[k].data(), batchOut[k].size(),
                                                   baseStrides, mergedStrides);
                        if (!mergedStrides.empty()) {
                            smooth_wdl_block_stride_lz(raw.data(), bestBase, inLen,
                                                       mergedStrides, outB.data(), lmScratch.data());
                            if (std::memcmp(bestBase, outB.data(), inLen) != 0) {
                                compress_or_zero(outB.data(), inLen, compAlt, kRankLevel);
                                if (compAlt.size() < batchOut[k].size())
                                    bestFinal = outB.data();
                            }
                        }
                    }
                    compress_or_zero(bestFinal, inLen, batchOut[k], kFinalLevel);
                }
            });
            for (uint32_t k = 0; k < cnt; ++k) {
                const auto& comp = batchOut[k];
                pl.chunkLen[base + k] = (uint32_t)comp.size();
                pl.totalSize += comp.size();
                if (tmpF) {
                    if (!fwrite_all(tmpF, comp.data(), comp.size())) {
                        std::fclose(tmpF);
                        std::remove(pl.tmpPath.c_str());
                        return false;
                    }
                } else {
                    pl.chunks.insert(pl.chunks.end(), comp.begin(), comp.end());
                }
            }
        }
        if (tmpF) std::fclose(tmpF);
        pl.width = (pl.totalSize > 0xFFFFFFFFull) ? 6 : 4;
    }

    // Build header + dictionaries + directories (small compared to payload).
    std::vector<uint8_t> hdr;
    append_u32(hdr, 0x7550918FU);
    append_u32(hdr, (uint32_t)((aux << 2) | (mirrorCount & 3u)));
    for (unsigned s = 0; s < mirrorCount; ++s) {
        if (plan[s].empty) { hdr.push_back(0x80); hdr.push_back((uint8_t)plan[s].constVal); continue; }
        const StreamPlan& pl = plan[s];
        hdr.push_back(0x00);
        hdr.push_back(pl.width);
        append_u16(hdr, pl.tailRem);
        append_u32(hdr, kBlockBytes);
        append_u32(hdr, pl.numBlocks);
        append_u64(hdr, pl.totalSize);
    }
    for (unsigned s = 0; s < mirrorCount; ++s) {
        if (plan[s].empty) continue;
        const uint16_t db = (uint16_t)plan[s].dict.size();
        append_u16(hdr, db);
        if (db > 0) {
            hdr.insert(hdr.end(), plan[s].dict.begin(), plan[s].dict.end());
            if (db & 1u) hdr.push_back(0);
        }
    }
    for (unsigned s = 0; s < mirrorCount; ++s) {
        if (plan[s].empty) continue;
        const StreamPlan& pl = plan[s];
        uint64_t cum = 0;
        for (uint32_t b = 0; b < pl.numBlocks; ++b) {
            append_u16(hdr, (uint16_t)(pl.chunkLen[b] & 0xFFFF));
            append_u32(hdr, (uint32_t)cum);
            if (pl.width == 6) append_u16(hdr, (uint16_t)(cum >> 32));
            cum += pl.chunkLen[b];
        }
    }
    pad64(hdr);

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        for (unsigned s = 0; s < mirrorCount; ++s)
            if (!plan[s].tmpPath.empty()) std::remove(plan[s].tmpPath.c_str());
        return false;
    }

    Xxh64Stream hasher;
    auto emit = [&](const uint8_t* p, size_t n) -> bool {
        hasher.update(p, n);
        return fwrite_all(f, p, n);
    };

    bool ok = emit(hdr.data(), hdr.size());
    uint64_t filePos = hdr.size();
    static const uint8_t kZeros64[64] = {};
    std::vector<uint8_t> copyBuf;
    for (unsigned s = 0; s < mirrorCount && ok; ++s) {
        if (plan[s].empty) continue;
        if (!plan[s].tmpPath.empty()) {
            FILE* tf = std::fopen(plan[s].tmpPath.c_str(), "rb");
            if (!tf) { ok = false; break; }
            if (copyBuf.empty()) copyBuf.resize(1u << 20);
            uint64_t rem = plan[s].totalSize;
            while (rem > 0 && ok) {
                const size_t n = (size_t)std::min<uint64_t>(rem, copyBuf.size());
                if (!fread_all(tf, copyBuf.data(), n) || !emit(copyBuf.data(), n)) ok = false;
                rem -= n;
                filePos += n;
            }
            std::fclose(tf);
            std::remove(plan[s].tmpPath.c_str());
        } else {
            ok = emit(plan[s].chunks.data(), plan[s].chunks.size());
            filePos += plan[s].chunks.size();
        }
        const size_t pad = (size_t)((64 - (filePos % 64)) % 64);
        if (ok && pad) { ok = emit(kZeros64, pad); filePos += pad; }
    }
    if (ok) {
        const uint64_t h = hasher.digest();
        uint8_t hb[8];
        for (int i = 0; i < 8; ++i) hb[i] = (uint8_t)(h >> (8 * i));
        ok = fwrite_all(f, hb, 8);
    }
    std::fclose(f);
    for (unsigned s = 0; s < mirrorCount; ++s)
        if (!plan[s].tmpPath.empty()) std::remove(plan[s].tmpPath.c_str());
    return ok;
}

// ---------------------------------------------------------------------------
// Push-based streaming `.lzw` writer (zero raw WDL temp files on disk!)
// ---------------------------------------------------------------------------
struct LzwStreamWriter::Impl {
    static constexpr uint32_t kBlockBytes = 0x10000; // 64 KiB
    struct StreamPlan {
        bool empty = true;
        int8_t constVal = 0;
        uint32_t numBlocks = 0;
        uint16_t tailRem = 0;
        uint64_t totalSize = 0;
        uint8_t width = 4;
        std::vector<uint8_t> dict;
        std::vector<uint32_t> chunkLen;
        std::vector<uint8_t> chunks;
        std::string tmpPath;
        FILE* tmpF = nullptr;
    };

    std::string path;
    uint64_t totalPositions = 0;
    uint64_t totalBytes = 0;
    unsigned mirrorCount = 0;
    uint32_t aux = 0;
    int nThreads = 1;
    bool useTempFile = false;
    bool useStride = false;
    bool fastMode = false;
    std::vector<size_t> strides;
    std::vector<uint8_t> zeroFullComp;
    StreamPlan plan[2];

    // Active stream staging batch (bounded to ~2-4 MiB RAM!)
    uint32_t batchCap = 32;
    std::vector<std::vector<uint8_t>> batchRaw;
    std::vector<size_t> batchLen;
    size_t batchCount = 0;
    std::vector<uint8_t> curBlock;

    // Active stream dictionary (trained once on the first batch for large streams).
    Lz4HcDict streamDict;
    bool dictTried = false;

    // Reusable per-worker LZ4 HC encoders & scratch buffers across flush_batch calls.
    std::vector<std::unique_ptr<Lz4HcEncoder>> encoders;
    std::vector<std::vector<uint8_t>> outABufs;
    std::vector<std::vector<uint8_t>> outZBufs;
    std::vector<std::vector<uint8_t>> outCBufs;
    std::vector<std::vector<uint8_t>> outBBufs;
    std::vector<std::vector<uint8_t>> lmBufs;
    std::vector<std::vector<uint8_t>> compAltBufs;
    std::vector<std::vector<size_t>> mergedStrideBufs;
    std::vector<std::vector<uint8_t>> batchOut;

    void release_workers() {
        streamDict.clear();
        dictTried = false;
        encoders.clear();
        outABufs.clear();
        outZBufs.clear();
        outCBufs.clear();
        outBBufs.clear();
        lmBufs.clear();
        compAltBufs.clear();
        mergedStrideBufs.clear();
        batchOut.clear();
    }

    void cleanup() {
        for (int s = 0; s < 2; ++s) {
            if (plan[s].tmpF) { std::fclose(plan[s].tmpF); plan[s].tmpF = nullptr; }
            if (!plan[s].tmpPath.empty()) { std::remove(plan[s].tmpPath.c_str()); plan[s].tmpPath.clear(); }
        }
        release_workers();
    }
    ~Impl() { cleanup(); }

    bool flush_batch(unsigned s) {
        if (batchCount == 0) return true;
        StreamPlan& pl = plan[s];
        const size_t cnt = batchCount;
        if (!dictTried) {
            dictTried = true;
            if (!fastMode && pl.numBlocks >= kLzwMinDictBlocks && cnt >= kLzwMinDictBlocks) {
                constexpr size_t kSampleN = kLzwMinDictBlocks; // fixed 32 for thread-count determinism
                std::vector<std::vector<uint8_t>> smoothed(kSampleN);
                const int sWorkers = (int)std::min<size_t>(kSampleN, (size_t)nThreads);
                std::atomic<size_t> sNext{0};
                parallel_workers(sWorkers, [&](int) {
                    for (size_t i; (i = sNext.fetch_add(1, std::memory_order_relaxed)) < kSampleN;) {
                        const size_t inLen = batchLen[i];
                        smoothed[i].resize(inLen);
                        smooth_wdl_block_byte_aligned(batchRaw[i].data(), inLen, smoothed[i].data());
                    }
                });
                std::vector<std::vector<uint8_t>> trainBlocks, valBlocks;
                trainBlocks.reserve(kSampleN);
                valBlocks.reserve(kSampleN / 4 + 1);
                for (size_t i = 0; i < kSampleN; ++i) {
                    if ((i & 3u) == 3u) valBlocks.push_back(std::move(smoothed[i]));
                    else trainBlocks.push_back(std::move(smoothed[i]));
                }
                train_lzw_dict(trainBlocks, valBlocks, pl.numBlocks, nThreads, streamDict);
                if (!streamDict.empty()) pl.dict = streamDict.bytes();
            }
        }
        const Lz4HcDict* dictPtr = streamDict.empty() ? nullptr : &streamDict;
        const int workers = (int)std::min<size_t>(cnt, (size_t)nThreads);
        if ((int)encoders.size() < workers) {
            const int oldN = (int)encoders.size();
            encoders.resize(workers);
            outABufs.resize(workers);
            outZBufs.resize(workers);
            outCBufs.resize(workers);
            outBBufs.resize(workers);
            lmBufs.resize(workers);
            compAltBufs.resize(workers);
            mergedStrideBufs.resize(workers);
            for (int tid = oldN; tid < workers; ++tid) {
                encoders[tid].reset(new Lz4HcEncoder());
                outABufs[tid].resize(kBlockBytes);
                if (!fastMode) {
                    outZBufs[tid].resize(kBlockBytes);
                    outCBufs[tid].resize(kBlockBytes);
                    outBBufs[tid].resize(kBlockBytes);
                    lmBufs[tid].resize(kBlockBytes);
                    mergedStrideBufs[tid].reserve(16);
                }
            }
        }
        if (batchOut.size() < cnt) batchOut.resize(cnt);
        std::atomic<size_t> next{0};
        parallel_workers(workers, [&](int tid) {
            auto& enc = *encoders[tid];
            auto& outA = outABufs[tid];
            auto& outZ = outZBufs[tid];
            auto& outC = outCBufs[tid];
            auto& outB = outBBufs[tid];
            auto& lmScratch = lmBufs[tid];
            auto& compAlt = compAltBufs[tid];
            auto& mergedStrides = mergedStrideBufs[tid];
            constexpr int kFastLevel = 6;   // Fast LZ4HC hash-chain pass (--lzw-fast)
            constexpr int kFinalLevel = 12; // LZ4HC_CLEVEL_MAX
            constexpr int kRankLevel = 10;  // LZ4HC_CLEVEL_OPT_MIN
            auto compress_or_zero = [&](const uint8_t* src, size_t len,
                                        std::vector<uint8_t>& dst, int lvl) {
                if (len == kBlockBytes && is_all_zero(src, len)) dst = zeroFullComp;
                else enc.compress_block(src, len, dst, dictPtr, lvl);
            };
            for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                const uint8_t* raw = batchRaw[k].data();
                const size_t inLen = batchLen[k];
                const bool hasDc = smooth_wdl_block_byte_aligned(raw, inLen, outA.data());
                if (fastMode) {
                    compress_or_zero(outA.data(), inLen, batchOut[k], kFastLevel);
                    continue;
                }
                const uint8_t* bestFinal = outA.data();
                if (hasDc) {
                    compress_or_zero(outA.data(), inLen, batchOut[k], kRankLevel);
                    const uint8_t* bestBase = outA.data();
                    smooth_wdl_block_zero_fill(raw, inLen, outZ.data());
                    if (std::memcmp(bestBase, outZ.data(), inLen) != 0) {
                        compress_or_zero(outZ.data(), inLen, compAlt, kRankLevel);
                        if (compAlt.size() < batchOut[k].size()) {
                            batchOut[k].swap(compAlt);
                            bestBase = outZ.data();
                        }
                    }
                    smooth_wdl_block_carry_forward(raw, inLen, outC.data());
                    if (std::memcmp(outA.data(), outC.data(), inLen) != 0 &&
                        std::memcmp(outZ.data(), outC.data(), inLen) != 0) {
                        compress_or_zero(outC.data(), inLen, compAlt, kRankLevel);
                        if (compAlt.size() < batchOut[k].size()) {
                            batchOut[k].swap(compAlt);
                            bestBase = outC.data();
                        }
                    }
                    bestFinal = bestBase;
                    extract_merged_lz4_strides(batchOut[k].data(), batchOut[k].size(),
                                               strides, mergedStrides);
                    if (!mergedStrides.empty()) {
                        smooth_wdl_block_stride_lz(raw, bestBase, inLen,
                                                   mergedStrides, outB.data(), lmScratch.data());
                        if (std::memcmp(bestBase, outB.data(), inLen) != 0) {
                            compress_or_zero(outB.data(), inLen, compAlt, kRankLevel);
                            if (compAlt.size() < batchOut[k].size())
                                bestFinal = outB.data();
                        }
                    }
                }
                compress_or_zero(bestFinal, inLen, batchOut[k], kFinalLevel);
            }
        });
        for (size_t k = 0; k < cnt; ++k) {
            const auto& comp = batchOut[k];
            pl.chunkLen.push_back((uint32_t)comp.size());
            pl.totalSize += comp.size();
            if (pl.tmpF) {
                if (!fwrite_all(pl.tmpF, comp.data(), comp.size())) {
                    batchCount = 0;
                    return false;
                }
            } else {
                pl.chunks.insert(pl.chunks.end(), comp.begin(), comp.end());
            }
        }
        batchCount = 0;
        return true;
    }
};

LzwStreamWriter::LzwStreamWriter() : impl_(new Impl()) {}
LzwStreamWriter::~LzwStreamWriter() = default;

bool LzwStreamWriter::init(const std::string& path, uint64_t totalPositions, unsigned mirrorCount,
                           uint32_t aux, int threads, const std::vector<size_t>* byteStrides,
                           bool fastMode) {
    auto& I = *impl_;
    I.cleanup();
    I.path = path;
    I.totalPositions = totalPositions;
    I.totalBytes = (totalPositions + 3) / 4;
    I.mirrorCount = mirrorCount;
    I.aux = aux;
    I.nThreads = std::max(1, threads);
    I.useTempFile = I.totalBytes > (64ull << 20);
    I.strides = byteStrides ? *byteStrides : std::vector<size_t>{};
    I.useStride = !I.strides.empty();
    I.fastMode = fastMode;
    I.batchCap = (uint32_t)std::max(I.nThreads * 4, 32);
    I.batchRaw.resize(I.batchCap);
    for (auto& v : I.batchRaw) v.resize(Impl::kBlockBytes);
    I.batchLen.assign(I.batchCap, 0);
    I.batchCount = 0;
    I.curBlock.clear();
    I.curBlock.reserve(Impl::kBlockBytes);

    std::vector<uint8_t> zeros(Impl::kBlockBytes, 0);
    Lz4HcEncoder enc;
    enc.compress_block(zeros.data(), zeros.size(), I.zeroFullComp);
    return true;
}

bool LzwStreamWriter::begin_stream(unsigned s) {
    auto& I = *impl_;
    if (s >= I.mirrorCount) return false;
    auto& pl = I.plan[s];
    pl = {};
    I.streamDict.clear();
    I.dictTried = false;
    I.batchCount = 0;
    I.curBlock.clear();
    if (I.totalBytes == 0) { pl.empty = true; pl.constVal = 0; return true; }
    pl.empty = false;
    pl.constVal = -1;
    pl.numBlocks = (uint32_t)((I.totalBytes + Impl::kBlockBytes - 1) / Impl::kBlockBytes);
    pl.tailRem = (uint16_t)(pl.numBlocks > 1
                                ? (I.totalBytes - uint64_t(pl.numBlocks - 1) * Impl::kBlockBytes)
                                : I.totalBytes);
    pl.chunkLen.reserve(pl.numBlocks);
    if (I.useTempFile) {
        pl.tmpPath = I.path + ".s" + char('0' + s) + ".ctmp";
        pl.tmpF = std::fopen(pl.tmpPath.c_str(), "wb");
        if (!pl.tmpF) { pl.tmpPath.clear(); return false; }
    } else {
        pl.chunks.reserve((size_t)(I.totalBytes / 4 + 1024));
    }
    return true;
}

bool LzwStreamWriter::push_bytes(unsigned s, const uint8_t* data, size_t len) {
    auto& I = *impl_;
    if (I.totalBytes == 0 || len == 0) return true;
    size_t pos = 0;
    while (pos < len) {
        const size_t space = Impl::kBlockBytes - I.curBlock.size();
        const size_t take = std::min(space, len - pos);
        I.curBlock.insert(I.curBlock.end(), data + pos, data + pos + take);
        pos += take;
        if (I.curBlock.size() == Impl::kBlockBytes) {
            std::memcpy(I.batchRaw[I.batchCount].data(), I.curBlock.data(), Impl::kBlockBytes);
            I.batchLen[I.batchCount] = Impl::kBlockBytes;
            ++I.batchCount;
            I.curBlock.clear();
            if (I.batchCount == I.batchCap) {
                if (!I.flush_batch(s)) return false;
            }
        }
    }
    return true;
}

bool LzwStreamWriter::end_stream(unsigned s, int8_t constVal) {
    auto& I = *impl_;
    if (s >= I.mirrorCount) return false;
    auto& pl = I.plan[s];
    if (I.totalBytes == 0 || constVal >= 0) {
        I.batchCount = 0;
        I.curBlock.clear();
        if (pl.tmpF) { std::fclose(pl.tmpF); pl.tmpF = nullptr; }
        if (!pl.tmpPath.empty()) { std::remove(pl.tmpPath.c_str()); pl.tmpPath.clear(); }
        pl.chunks.clear();
        pl.chunks.shrink_to_fit();
        pl.chunkLen.clear();
        pl.dict.clear();
        pl.dict.shrink_to_fit();
        pl.totalSize = 0;
        pl.empty = true;
        pl.constVal = (I.totalBytes == 0) ? 0 : constVal;
        I.streamDict.clear();
        I.dictTried = false;
        return true;
    }
    if (!I.curBlock.empty()) {
        std::memcpy(I.batchRaw[I.batchCount].data(), I.curBlock.data(), I.curBlock.size());
        I.batchLen[I.batchCount] = I.curBlock.size();
        ++I.batchCount;
        I.curBlock.clear();
    }
    if (!I.flush_batch(s)) return false;
    I.streamDict.clear();
    I.dictTried = false;
    if (pl.tmpF) { std::fclose(pl.tmpF); pl.tmpF = nullptr; }
    pl.numBlocks = (uint32_t)pl.chunkLen.size();
    pl.width = (pl.totalSize > 0xFFFFFFFFull) ? 6 : 4;
    return true;
}

bool LzwStreamWriter::finish() {
    auto& I = *impl_;
    // Release staging batch buffers and encoders before assembling final file
    I.batchRaw.clear();
    I.batchRaw.shrink_to_fit();
    I.curBlock.clear();
    I.curBlock.shrink_to_fit();
    I.release_workers();

    std::vector<uint8_t> hdr;
    append_u32(hdr, 0x7550918FU);
    append_u32(hdr, (uint32_t)((I.aux << 2) | (I.mirrorCount & 3u)));
    for (unsigned s = 0; s < I.mirrorCount; ++s) {
        if (I.plan[s].empty) { hdr.push_back(0x80); hdr.push_back((uint8_t)I.plan[s].constVal); continue; }
        const auto& pl = I.plan[s];
        hdr.push_back(0x00);
        hdr.push_back(pl.width);
        append_u16(hdr, pl.tailRem);
        append_u32(hdr, Impl::kBlockBytes);
        append_u32(hdr, pl.numBlocks);
        append_u64(hdr, pl.totalSize);
    }
    for (unsigned s = 0; s < I.mirrorCount; ++s) {
        if (I.plan[s].empty) continue;
        const uint16_t db = (uint16_t)I.plan[s].dict.size();
        append_u16(hdr, db);
        if (db > 0) {
            hdr.insert(hdr.end(), I.plan[s].dict.begin(), I.plan[s].dict.end());
            if (db & 1u) hdr.push_back(0);
        }
    }
    for (unsigned s = 0; s < I.mirrorCount; ++s) {
        if (I.plan[s].empty) continue;
        const auto& pl = I.plan[s];
        uint64_t cum = 0;
        for (uint32_t b = 0; b < pl.numBlocks; ++b) {
            append_u16(hdr, (uint16_t)(pl.chunkLen[b] & 0xFFFF));
            append_u32(hdr, (uint32_t)cum);
            if (pl.width == 6) append_u16(hdr, (uint16_t)(cum >> 32));
            cum += pl.chunkLen[b];
        }
    }
    pad64(hdr);

    FILE* f = std::fopen(I.path.c_str(), "wb");
    if (!f) { I.cleanup(); return false; }

    Xxh64Stream hasher;
    auto emit = [&](const uint8_t* p, size_t n) -> bool {
        hasher.update(p, n);
        return fwrite_all(f, p, n);
    };

    bool ok = emit(hdr.data(), hdr.size());
    uint64_t filePos = hdr.size();
    static const uint8_t kZeros64[64] = {};
    std::vector<uint8_t> copyBuf;
    for (unsigned s = 0; s < I.mirrorCount && ok; ++s) {
        if (I.plan[s].empty) continue;
        if (!I.plan[s].tmpPath.empty()) {
            FILE* tf = std::fopen(I.plan[s].tmpPath.c_str(), "rb");
            if (!tf) { ok = false; break; }
            if (copyBuf.empty()) copyBuf.resize(1u << 20);
            uint64_t rem = I.plan[s].totalSize;
            while (rem > 0 && ok) {
                const size_t n = (size_t)std::min<uint64_t>(rem, copyBuf.size());
                if (!fread_all(tf, copyBuf.data(), n) || !emit(copyBuf.data(), n)) ok = false;
                rem -= n;
                filePos += n;
            }
            std::fclose(tf);
            std::remove(I.plan[s].tmpPath.c_str());
            I.plan[s].tmpPath.clear();
        } else {
            ok = emit(I.plan[s].chunks.data(), I.plan[s].chunks.size());
            filePos += I.plan[s].chunks.size();
        }
        const size_t pad = (size_t)((64 - (filePos % 64)) % 64);
        if (ok && pad) { ok = emit(kZeros64, pad); filePos += pad; }
    }
    if (ok) {
        const uint64_t h = hasher.digest();
        uint8_t hb[8];
        for (int i = 0; i < 8; ++i) hb[i] = (uint8_t)(h >> (8 * i));
        ok = fwrite_all(f, hb, 8);
    }
    std::fclose(f);
    I.cleanup();
    return ok;
}

bool write_lzw(const std::string& path,
               const LzwStream& streamW, const LzwStream& streamB,
               unsigned mirrorCount, uint64_t totalPositions, uint32_t aux,
               int threads) {
    const LzwStream* streams[2] = {&streamW, &streamB};
    bool empty[2] = {true, true};
    for (unsigned s = 0; s < mirrorCount; ++s) {
        empty[s] = is_all_zero(streams[s]->wdlPacked.data(), streams[s]->wdlPacked.size());
    }
    constexpr size_t kBlockBytes = 0x10000;
    return write_lzw_stream(
        path, totalPositions, mirrorCount, empty,
        [&](unsigned s, uint32_t blockIdx, uint8_t* dst, size_t bytes) {
            const size_t off = (size_t)blockIdx * kBlockBytes;
            std::memcpy(dst, streams[s]->wdlPacked.data() + off, bytes);
        },
        aux, threads);
}

// ---------------------------------------------------------------------------
// .lzdtc / .lzdtm (streaming, per-thread reusable LZMA encoder, zero-block dedup)
// ---------------------------------------------------------------------------
namespace {
// Process-wide lazy cache for a compressed full 1 MiB all-zero LZMA block
// (fixed kLzdtProps => 100% deterministic and thread-safe; avoids re-allocating a
// 10.5 MiB LzmaRefEncoder and compressing 1 MiB of zeros on every small table).
const std::vector<uint8_t>& cached_lzdt_zero_full_blob() {
    static std::once_flag once;
    static std::vector<uint8_t> blob;
    std::call_once(once, []() {
        constexpr size_t kBlockSize = 0x100000;
        std::vector<uint8_t> zeros(kBlockSize, 0);
        std::vector<uint8_t> comp(kBlockSize + kBlockSize / 8 + 4096);
        LzmaRefEncoder enc;
        const size_t n = enc.encode(zeros.data(), kBlockSize, comp.data(), comp.size());
        if (n > 0 && n + sizeof(kLzdtProps) < 0xFFFFF) {
            blob.assign(comp.begin(), comp.begin() + n);
            blob.insert(blob.end(), std::begin(kLzdtProps), std::end(kLzdtProps));
        }
    });
    return blob;
}
} // namespace

bool write_lzdt_stream(const std::string& path, uint32_t magic,
                       uint64_t entriesPerStream, unsigned mirrorCount,
                       const bool streamEmpty[2], const BlockProducer& producer,
                       uint32_t aux, int threads, uint8_t wideFlag,
                       const ValidBitsProducer& validProducer,
                       const std::vector<size_t>* u16Strides,
                       uint64_t memBudgetBytes) {
    constexpr size_t kBlockSize = 0x100000; // 1 MiB
    const uint64_t totalBytes = entriesPerStream * sizeof(uint16_t);

    struct StreamPlan {
        bool empty = true;
        uint32_t numBlocks = 0;
        uint32_t tailRem = 0;
        uint64_t totalSize = 0;
        std::vector<uint64_t> packed;
    };
    StreamPlan plan[2];

    for (unsigned s = 0; s < mirrorCount; ++s) {
        plan[s].empty = streamEmpty[s] || totalBytes == 0;
        if (plan[s].empty) continue;
        plan[s].numBlocks = (uint32_t)((totalBytes + kBlockSize - 1) / kBlockSize);
        plan[s].tailRem = (uint32_t)(totalBytes - uint64_t(plan[s].numBlocks - 1) * kBlockSize);
        plan[s].packed.resize(plan[s].numBlocks);
    }

    // Header + directory size is fixed and known before compression.
    size_t hdrSize = 8;
    for (unsigned s = 0; s < mirrorCount; ++s)
        hdrSize += plan[s].empty ? 2 : 22;
    for (unsigned s = 0; s < mirrorCount; ++s)
        if (!plan[s].empty) hdrSize += size_t(plan[s].numBlocks) * 8;
    const size_t paddedHdrSize = (hdrSize + 63) & ~size_t(63);

    // Lazily fetch the cached all-zero full 1 MiB LZMA block ONLY if at least one
    // active stream actually has a full 1 MiB block (saves ~30 ms per small table).
    bool hasFullBlock = false;
    for (unsigned s = 0; s < mirrorCount; ++s) {
        if (!plan[s].empty && (plan[s].numBlocks > 1 || plan[s].tailRem == kBlockSize)) {
            hasFullBlock = true;
            break;
        }
    }
    const std::vector<uint8_t>* zeroFullBlobPtr = hasFullBlock ? &cached_lzdt_zero_full_blob() : nullptr;

    FILE* f = std::fopen(path.c_str(), "w+b");
    if (!f) return false;

    // Write placeholder header/directory so payloads stream directly to final offsets.
    {
        std::vector<uint8_t> zeros(paddedHdrSize, 0);
        if (!fwrite_all(f, zeros.data(), zeros.size())) { std::fclose(f); return false; }
    }

    static const uint8_t kZeros64[64] = {};
    uint64_t filePos = paddedHdrSize;
    const bool packInv = (bool)validProducer;
    int nThreads = std::max(1, threads);
    // Cap concurrent LZMA workers to fit compression memory budget:
    // Each 1 MiB-dict bt4 LzmaRefEncoder uses ~10.5 MiB + raw/comp (~2.2 MiB, or +2.2 MiB with packInv)
    // + ~1-2 MiB batchOut slot => ~15 MiB/worker (base) or ~18 MiB/worker (packInv).
    if (memBudgetBytes > 0) {
        const uint64_t perWorkerBytes = packInv ? (18ull << 20) : (15ull << 20);
        const int budgetWorkers = (int)std::max<uint64_t>(1ull, memBudgetBytes / perWorkerBytes);
        nThreads = std::min(nThreads, budgetWorkers);
    }

    struct Job { unsigned s; uint32_t b; size_t len; };
    const uint64_t numJobs = uint64_t(plan[0].numBlocks) + (mirrorCount > 1 ? plan[1].numBlocks : 0);
    auto job_at = [&](uint64_t index) -> Job {
        const unsigned stream = index < plan[0].numBlocks ? 0u : 1u;
        const uint32_t block = uint32_t(stream == 0 ? index : index - plan[0].numBlocks);
        const auto& p = plan[stream];
        return {stream, block, block + 1 == p.numBlocks ? size_t(p.tailRem) : kBlockSize};
    };
    const int workers = int(std::min<uint64_t>(numJobs, nThreads));
    const size_t window = size_t(std::min<uint64_t>(numJobs, std::max(1, 2 * workers)));

    std::vector<std::unique_ptr<LzmaRefEncoder>> encoders(workers);
    std::vector<std::vector<uint8_t>> rawBufs(workers);
    std::vector<std::vector<uint8_t>> compBufs(workers);
    if (workers > 0) {
        parallel_workers(workers, [&](int tid) {
            encoders[tid].reset(new LzmaRefEncoder());
            rawBufs[tid].resize(kBlockSize);
            compBufs[tid].resize(kBlockSize + kBlockSize / 8 + 4096);
        });
    }

    unsigned prevStream = 0;
    bool startedPayload = false;

    static const std::vector<size_t> kEmptyStrides;
    const std::vector<size_t>& packStrides = u16Strides ? *u16Strides : kEmptyStrides;
    std::vector<std::vector<uint8_t>> validBufs(packInv ? workers : 0);
    std::vector<std::vector<uint8_t>> packedBufs(packInv ? workers : 0);
    std::vector<std::vector<uint8_t>> compAltBufs(packInv ? workers : 0);
    if (packInv) {
        for (int tid = 0; tid < workers; ++tid) {
            validBufs[tid].resize((kBlockSize / 2 + 7) / 8);
            packedBufs[tid].resize(kBlockSize);
            compAltBufs[tid].resize(kBlockSize + kBlockSize / 8 + 4096);
        }
    }
    // Adaptive per-stream gate for `--pack-invalid`: test the first kPackProbeBlocks
    // blocks of each stream; if average size reduction is < 0.5%, skip the 2nd LZMA
    // pass on the rest of that stream (nearly 2x faster write with negligible size impact).
    // Set XQ_PACK_INVALID_ALL=1 to disable adaptive skipping and try every block.
    constexpr uint32_t kPackProbeBlocks = 6;
    const bool adaptivePackInv = packInv && (std::getenv("XQ_PACK_INVALID_ALL") == nullptr);
    std::atomic<uint32_t> packProbed[2];
    std::atomic<uint64_t> packBaseBytes[2];
    std::atomic<uint64_t> packSavedBytes[2];
    std::atomic<bool> packSkipStream[2];
    for (int s = 0; s < 2; ++s) {
        packProbed[s].store(0, std::memory_order_relaxed);
        packBaseBytes[s].store(0, std::memory_order_relaxed);
        packSavedBytes[s].store(0, std::memory_order_relaxed);
        packSkipStream[s].store(false, std::memory_order_relaxed);
    }

    auto encode = [&](int tid, const Job& j, std::vector<uint8_t>& blob) {
        auto& enc = *encoders[tid];
        auto& raw = rawBufs[tid];
        auto& comp = compBufs[tid];
        producer(j.s, j.b, raw.data(), j.len);
        if (j.len == kBlockSize && zeroFullBlobPtr && !zeroFullBlobPtr->empty() &&
            is_all_zero(raw.data(), j.len)) {
            blob = *zeroFullBlobPtr;
            return true;
        }
        const size_t n0 = enc.encode(raw.data(), j.len, comp.data(), comp.size());
        if (!n0 || n0 + sizeof(kLzdtProps) >= 0xFFFFF) {
            return false;
        }
        const uint8_t* bestPtr = comp.data();
        size_t bestLen = n0;
        const bool tryPack = packInv &&
            (!adaptivePackInv || j.b < kPackProbeBlocks ||
             !packSkipStream[j.s].load(std::memory_order_acquire));
        if (tryPack) {
            const size_t nWords = j.len / sizeof(uint16_t);
            validProducer(j.s, j.b, validBufs[tid].data(), nWords);
            auto& pk = packedBufs[tid];
            std::memcpy(pk.data(), raw.data(), j.len);
            size_t saved = 0;
            if (pack_u16_block_invalid(reinterpret_cast<uint16_t*>(pk.data()),
                                       nWords, validBufs[tid].data(), packStrides)) {
                auto& alt = compAltBufs[tid];
                const size_t n1 = enc.encode(pk.data(), j.len, alt.data(), alt.size());
                if (n1 > 0 && n1 < bestLen) {
                    saved = bestLen - n1;
                    bestPtr = alt.data();
                    bestLen = n1;
                }
            }
            if (adaptivePackInv && j.b < kPackProbeBlocks && plan[j.s].numBlocks > kPackProbeBlocks) {
                packBaseBytes[j.s].fetch_add(n0, std::memory_order_relaxed);
                packSavedBytes[j.s].fetch_add(saved, std::memory_order_relaxed);
                const uint32_t done = packProbed[j.s].fetch_add(1, std::memory_order_acq_rel) + 1;
                if (done == kPackProbeBlocks) {
                    const uint64_t bSum = packBaseBytes[j.s].load(std::memory_order_relaxed);
                    const uint64_t sSum = packSavedBytes[j.s].load(std::memory_order_relaxed);
                    // Require >= 0.5% average byte savings to justify a 2nd LZMA pass
                    if (sSum * 200ull < bSum) {
                        packSkipStream[j.s].store(true, std::memory_order_release);
                    }
                }
            }
        }
        blob.assign(bestPtr, bestPtr + bestLen);
        blob.insert(blob.end(), std::begin(kLzdtProps), std::end(kLzdtProps));
        return true;
    };
    auto emit = [&](const Job& j, const std::vector<uint8_t>& blob) {
        if (startedPayload && j.s != prevStream) {
            const size_t pad = (size_t)((64 - (filePos % 64)) % 64);
            if (pad) {
                if (!fwrite_all(f, kZeros64, pad)) return false;
                filePos += pad;
            }
        }
        startedPayload = true;
        prevStream = j.s;
        StreamPlan& pl = plan[j.s];
        if (blob.empty()) return false;
        pl.packed[j.b] = (pl.totalSize << 20) | blob.size();
        pl.totalSize += blob.size();
        if (!fwrite_all(f, blob.data(), blob.size())) return false;
        filePos += blob.size();
        return true;
    };

    bool failed = false;
    if (workers == 1) {
        std::vector<uint8_t> blob;
        for (uint64_t i = 0; i < numJobs; ++i) {
            const Job j = job_at(i);
            if (!encode(0, j, blob) || !emit(j, blob)) { failed = true; break; }
        }
    } else if (workers > 1 && numJobs <= window) {
        std::vector<std::vector<uint8_t>> results(size_t(numJobs), std::vector<uint8_t>{});
        std::atomic<uint64_t> next{0};
        std::atomic<bool> encodeFailure{false};
        parallel_workers(workers, [&](int tid) {
            for (uint64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < numJobs;) {
                try {
                    if (encode(tid, job_at(i), results[size_t(i)])) continue;
                } catch (...) {
                    // Report an allocation or producer error after the workers have joined.
                }
                encodeFailure.store(true, std::memory_order_relaxed);
                return;
            }
        });
        failed = encodeFailure.load(std::memory_order_relaxed);
        for (uint64_t i = 0; !failed && i < numJobs; ++i)
            failed = !emit(job_at(i), results[size_t(i)]);
    } else if (workers > 1) {
        struct Result { std::vector<uint8_t> blob; bool ready = false; };
        std::vector<Result> ring(window);
        std::mutex mutex;
        std::condition_variable available;
        uint64_t assigned = 0, written = 0;
        auto fail = [&] {
            std::lock_guard<std::mutex> lock(mutex);
            failed = true;
            available.notify_all();
        };
        std::thread writer([&] {
            for (uint64_t i = 0; i < numJobs; ++i) {
                auto& result = ring[i % window];
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    available.wait(lock, [&] { return failed || result.ready; });
                    if (failed) return;
                }
                if (!emit(job_at(i), result.blob)) { fail(); return; }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    result.ready = false;
                    ++written;
                }
                available.notify_all();
            }
        });
        parallel_workers(workers, [&](int tid) {
            for (;;) {
                uint64_t i;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    available.wait(lock, [&] {
                        return failed || assigned == numJobs || assigned - written < window;
                    });
                    if (failed || assigned == numJobs) return;
                    i = assigned++;
                }
                auto& result = ring[i % window];
                try {
                    if (!encode(tid, job_at(i), result.blob)) { fail(); return; }
                } catch (...) {
                    fail();
                    return;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    result.ready = true;
                }
                available.notify_all();
            }
        });
        writer.join();
    }

    // Free encoders immediately before checksum pass.
    encoders.clear();
    rawBufs.clear();
    compBufs.clear();

    if (failed) {
        std::fclose(f);
        return false;
    }

    if (startedPayload) {
        const size_t pad = (size_t)((64 - (filePos % 64)) % 64);
        if (pad) {
            if (!fwrite_all(f, kZeros64, pad)) { std::fclose(f); return false; }
            filePos += pad;
        }
    }

    // Assemble final header + directory and backpatch offset 0.
    std::vector<uint8_t> hdr;
    hdr.reserve(paddedHdrSize);
    append_u32(hdr, magic);
    append_u32(hdr, (uint32_t)((aux << 2) | (mirrorCount & 3u)));
    for (unsigned s = 0; s < mirrorCount; ++s) {
        if (plan[s].empty) { hdr.push_back(0x80); hdr.push_back(0x00); continue; }
        const StreamPlan& pl = plan[s];
        hdr.push_back(0x00);
        hdr.push_back(wideFlag);
        append_u32(hdr, pl.tailRem);
        append_u32(hdr, (uint32_t)kBlockSize);
        append_u32(hdr, pl.numBlocks);
        append_u64(hdr, pl.totalSize);
    }
    for (unsigned s = 0; s < mirrorCount; ++s) {
        if (plan[s].empty) continue;
        for (uint32_t b = 0; b < plan[s].numBlocks; ++b)
            append_u64(hdr, plan[s].packed[b]);
    }
    pad64(hdr);

    if (xq_fseek64(f, 0, SEEK_SET) != 0 || !fwrite_all(f, hdr.data(), hdr.size())) {
        std::fclose(f);
        return false;
    }
    std::fflush(f);

    uint64_t h = 0;
    if (!hash_file_prefix(f, filePos, h)) {
        std::fclose(f);
        return false;
    }
    if (xq_fseek64(f, (int64_t)filePos, SEEK_SET) != 0) {
        std::fclose(f);
        return false;
    }
    uint8_t hb[8];
    for (int i = 0; i < 8; ++i) hb[i] = (uint8_t)(h >> (8 * i));
    const bool ok = fwrite_all(f, hb, 8);
    std::fclose(f);
    return ok;
}

bool write_lzdt(const std::string& path, uint32_t magic,
                const std::vector<uint16_t>& valuesW,
                const std::vector<uint16_t>& valuesB,
                unsigned mirrorCount, const StatBlock&, uint32_t aux,
                int threads, uint8_t wideFlag) {
    const std::vector<uint16_t>* streams[2] = {&valuesW, &valuesB};
    bool empty[2] = {true, true};
    for (unsigned s = 0; s < mirrorCount; ++s) {
        const auto& vals = *streams[s];
        empty[s] = is_all_zero(reinterpret_cast<const uint8_t*>(vals.data()),
                               vals.size() * sizeof(uint16_t));
    }
    constexpr size_t kBlockSize = 0x100000;
    return write_lzdt_stream(
        path, magic, valuesW.size(), mirrorCount, empty,
        [&](unsigned s, uint32_t blockIdx, uint8_t* dst, size_t bytes) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(streams[s]->data());
            std::memcpy(dst, base + uint64_t(blockIdx) * kBlockSize, bytes);
        },
        aux, threads, wideFlag);
}

// ---------------------------------------------------------------------------
// .lzdtc / .lzdtm reader (used to reload existing dependency tables from disk)
// ---------------------------------------------------------------------------
bool read_lzdt_meta(const std::string& path, LzdtFileMeta& meta) {
    meta = {};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr8[8];
    if (!fread_all(f, hdr8, 8)) { std::fclose(f); return false; }
    meta.magic = rd_u32(hdr8);
    const uint32_t w1 = rd_u32(hdr8 + 4);
    meta.mirrorCount = w1 & 3u;
    meta.aux = w1 >> 2;
    if (meta.mirrorCount < 1 || meta.mirrorCount > 2) { std::fclose(f); return false; }

    for (unsigned s = 0; s < meta.mirrorCount; ++s) {
        uint8_t tag[2];
        if (!fread_all(f, tag, 2)) { std::fclose(f); return false; }
        if (tag[0] == 0x80) {
            meta.stream[s].active = false;
            continue;
        }
        if (tag[0] != 0x00) { std::fclose(f); return false; }
        meta.stream[s].active = true;
        meta.stream[s].wideFlag = tag[1];
        uint8_t sh[20];
        if (!fread_all(f, sh, 20)) { std::fclose(f); return false; }
        meta.stream[s].tailRem = rd_u32(sh + 0);
        meta.stream[s].blockBytes = rd_u32(sh + 4);
        meta.stream[s].numBlocks = rd_u32(sh + 8);
        meta.stream[s].totalSize = rd_u64(sh + 12);
    }
    for (unsigned s = 0; s < meta.mirrorCount; ++s) {
        if (!meta.stream[s].active) continue;
        const size_t n = meta.stream[s].numBlocks;
        meta.stream[s].packed.resize(n);
        std::vector<uint8_t> raw(n * 8);
        if (!fread_all(f, raw.data(), raw.size())) { std::fclose(f); return false; }
        for (size_t i = 0; i < n; ++i) meta.stream[s].packed[i] = rd_u64(raw.data() + i * 8);
    }
    int64_t pos = xq_ftell64(f);
    if (pos < 0) { std::fclose(f); return false; }
    uint64_t cur = ((uint64_t)pos + 63) & ~uint64_t(63);
    for (unsigned s = 0; s < meta.mirrorCount; ++s) {
        if (!meta.stream[s].active) continue;
        meta.stream[s].payloadOffset = cur;
        cur += meta.stream[s].totalSize;
        cur = (cur + 63) & ~uint64_t(63);
    }
    std::fclose(f);
    return true;
}

bool verify_info_file(const std::string& path, std::string* reasonOut) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (reasonOut) *reasonOut = "missing or unreadable .info";
        return false;
    }
    if (xq_fseek64(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        if (reasonOut) *reasonOut = "seek failed on .info";
        return false;
    }
    const int64_t sz = xq_ftell64(f);
    std::fclose(f);
    if (sz != 0x148) {
        if (reasonOut) *reasonOut = "invalid .info size (" + std::to_string(sz) + ", expected 328)";
        return false;
    }
    return true;
}

bool verify_lzw_file(const std::string& path, uint64_t logicalEntries,
                     unsigned expectedMirrorCount, uint32_t expectedAux,
                     bool verifyChecksum, std::string* reasonOut) {
    auto fail = [&](const std::string& msg) {
        if (reasonOut) *reasonOut = msg;
        return false;
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open .lzw");
    if (xq_fseek64(f, 0, SEEK_END) != 0) { std::fclose(f); return fail("seek failed"); }
    const int64_t rawSz = xq_ftell64(f);
    if (rawSz < 16) { std::fclose(f); return fail("truncated .lzw"); }
    const uint64_t fileSize = (uint64_t)rawSz;
    const uint64_t payloadEnd = fileSize - 8;
    if (xq_fseek64(f, 0, SEEK_SET) != 0) { std::fclose(f); return fail("rewind failed"); }

    uint8_t hdr8[8];
    if (!fread_all(f, hdr8, 8)) { std::fclose(f); return fail("truncated header"); }
    const uint32_t magic = rd_u32(hdr8);
    if (magic != 0x7550918Fu) { std::fclose(f); return fail("bad .lzw magic"); }
    const uint32_t w1 = rd_u32(hdr8 + 4);
    const unsigned mc = w1 & 3u;
    const uint32_t aux = w1 >> 2;
    if (mc != expectedMirrorCount) { std::fclose(f); return fail("mirrorCount mismatch"); }
    if (aux != expectedAux) { std::fclose(f); return fail("material aux key mismatch"); }

    const uint64_t expectedBytes = (logicalEntries + 3) / 4;
    struct LzwStreamCheck {
        bool active = false;
        uint8_t width = 4;
        uint32_t tailRem = 0;
        uint32_t blockBytes = 0;
        uint32_t numBlocks = 0;
        uint64_t totalSize = 0;
    };
    LzwStreamCheck st[2];
    for (unsigned s = 0; s < mc; ++s) {
        uint8_t tag[2];
        if (!fread_all(f, tag, 2)) { std::fclose(f); return fail("truncated stream header"); }
        if (tag[0] == 0x80) {
            if (tag[1] > 2) { std::fclose(f); return fail("invalid constant WDL value"); }
            st[s].active = false;
            continue;
        }
        if (tag[0] != 0x00) { std::fclose(f); return fail("unexpected .lzw stream tag"); }
        st[s].active = true;
        st[s].width = tag[1];
        if (st[s].width != 4 && st[s].width != 6) {
            std::fclose(f);
            return fail("invalid .lzw offset width");
        }
        uint8_t sh[18];
        if (!fread_all(f, sh, 18)) { std::fclose(f); return fail("truncated stream descriptor"); }
        st[s].tailRem = rd_u16(sh + 0);
        st[s].blockBytes = rd_u32(sh + 2);
        st[s].numBlocks = rd_u32(sh + 6);
        st[s].totalSize = rd_u64(sh + 10);
        const uint32_t effTail = st[s].tailRem ? st[s].tailRem : st[s].blockBytes;
        if (st[s].blockBytes == 0 || st[s].numBlocks == 0 ||
            effTail > st[s].blockBytes || effTail > expectedBytes ||
            (expectedBytes - effTail) % st[s].blockBytes != 0 ||
            (expectedBytes - effTail) / st[s].blockBytes != st[s].numBlocks - 1) {
            std::fclose(f);
            return fail("uncompressed .lzw length mismatch");
        }
    }

    // Dictionary sections (per active stream: u16 dictBytes + padded payload).
    for (unsigned s = 0; s < mc; ++s) {
        if (!st[s].active) continue;
        uint8_t dbRaw[2];
        if (!fread_all(f, dbRaw, 2)) { std::fclose(f); return fail("truncated dictionary header"); }
        const uint32_t db = rd_u16(dbRaw);
        const uint64_t skip = uint64_t(db) + (db & 1u);
        if (skip > 0 && xq_fseek64(f, (int64_t)skip, SEEK_CUR) != 0) {
            std::fclose(f);
            return fail("truncated dictionary payload");
        }
    }

    // Skip/check compact directories.
    for (unsigned s = 0; s < mc; ++s) {
        if (!st[s].active) continue;
        const uint64_t entSize = (st[s].width == 6) ? 8ull : 6ull;
        const uint64_t dirBytes = uint64_t(st[s].numBlocks) * entSize;
        const int64_t curPos = xq_ftell64(f);
        if (curPos < 0 || (uint64_t)curPos > payloadEnd || dirBytes > payloadEnd - (uint64_t)curPos) {
            std::fclose(f);
            return fail("directory exceeds file size");
        }
        if (xq_fseek64(f, (int64_t)dirBytes, SEEK_CUR) != 0) {
            std::fclose(f);
            return fail("directory seek failed");
        }
    }

    const int64_t afterDir = xq_ftell64(f);
    if (afterDir < 0) { std::fclose(f); return fail("ftell failed"); }
    uint64_t cur = ((uint64_t)afterDir + 63ull) & ~63ull;
    for (unsigned s = 0; s < mc; ++s) {
        if (!st[s].active) continue;
        if (cur > payloadEnd || st[s].totalSize > payloadEnd - cur) {
            std::fclose(f);
            return fail("payload exceeds file size");
        }
        cur += st[s].totalSize;
        cur = (cur + 63ull) & ~63ull;
    }
    if (cur != payloadEnd) {
        std::fclose(f);
        return fail("container end offset mismatch");
    }

    if (verifyChecksum) {
        uint8_t tail[8];
        if (xq_fseek64(f, (int64_t)payloadEnd, SEEK_SET) != 0 || !fread_all(f, tail, 8)) {
            std::fclose(f);
            return fail("cannot read XXH64 tail");
        }
        const uint64_t storedHash = rd_u64(tail);
        uint64_t calcHash = 0;
        if (!hash_file_prefix(f, payloadEnd, calcHash)) {
            std::fclose(f);
            return fail("XXH64 read failed");
        }
        if (calcHash != storedHash) {
            std::fclose(f);
            return fail("XXH64 checksum mismatch");
        }
    }
    std::fclose(f);
    return true;
}

bool verify_lzdt_file(const std::string& path, uint32_t expectedMagic,
                      uint64_t logicalEntries, unsigned expectedMirrorCount,
                      uint32_t expectedAux, bool verifyChecksum,
                      std::string* reasonOut) {
    auto fail = [&](const std::string& msg) {
        if (reasonOut) *reasonOut = msg;
        return false;
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open distance file");
    if (xq_fseek64(f, 0, SEEK_END) != 0) { std::fclose(f); return fail("seek failed"); }
    const int64_t rawSz = xq_ftell64(f);
    if (rawSz < 16) { std::fclose(f); return fail("truncated distance file"); }
    const uint64_t fileSize = (uint64_t)rawSz;
    const uint64_t payloadEnd = fileSize - 8;
    if (xq_fseek64(f, 0, SEEK_SET) != 0) { std::fclose(f); return fail("rewind failed"); }

    uint8_t hdr8[8];
    if (!fread_all(f, hdr8, 8)) { std::fclose(f); return fail("truncated header"); }
    const uint32_t magic = rd_u32(hdr8);
    if (magic != expectedMagic) { std::fclose(f); return fail("magic mismatch"); }
    const uint32_t w1 = rd_u32(hdr8 + 4);
    const unsigned mc = w1 & 3u;
    const uint32_t aux = w1 >> 2;
    if (mc != expectedMirrorCount) { std::fclose(f); return fail("mirrorCount mismatch"); }
    if (aux != expectedAux) { std::fclose(f); return fail("material aux key mismatch"); }

    const uint64_t expectedBytes = logicalEntries * sizeof(uint16_t);
    LzdtStreamMeta sm[2];
    for (unsigned s = 0; s < mc; ++s) {
        uint8_t tag[2];
        if (!fread_all(f, tag, 2)) { std::fclose(f); return fail("truncated stream header"); }
        if (tag[0] == 0x80) {
            if (tag[1] != 0) { std::fclose(f); return fail("unexpected absent stream flag"); }
            sm[s].active = false;
            continue;
        }
        if (tag[0] != 0x00) { std::fclose(f); return fail("unexpected stream tag"); }
        if (tag[1] > 1 || (expectedMagic == 0xC7B382A6u && tag[1] != 0)) {
            std::fclose(f);
            return fail("invalid wideFlag for distance stream");
        }
        sm[s].active = true;
        sm[s].wideFlag = tag[1];
        uint8_t sh[20];
        if (!fread_all(f, sh, 20)) { std::fclose(f); return fail("truncated stream descriptor"); }
        sm[s].tailRem = rd_u32(sh + 0);
        sm[s].blockBytes = rd_u32(sh + 4);
        sm[s].numBlocks = rd_u32(sh + 8);
        sm[s].totalSize = rd_u64(sh + 12);
        const uint32_t effTail = sm[s].tailRem ? sm[s].tailRem : sm[s].blockBytes;
        if (sm[s].blockBytes == 0 || sm[s].numBlocks == 0 ||
            effTail > sm[s].blockBytes || effTail > expectedBytes ||
            (expectedBytes - effTail) % sm[s].blockBytes != 0 ||
            (expectedBytes - effTail) / sm[s].blockBytes != sm[s].numBlocks - 1) {
            std::fclose(f);
            return fail("uncompressed distance length mismatch");
        }
    }

    // Validate block directories (contiguous offsets and valid LZMA block lengths).
    for (unsigned s = 0; s < mc; ++s) {
        if (!sm[s].active) continue;
        const uint64_t dirBytes = uint64_t(sm[s].numBlocks) * 8ull;
        const int64_t curPos = xq_ftell64(f);
        if (curPos < 0 || (uint64_t)curPos > payloadEnd || dirBytes > payloadEnd - (uint64_t)curPos) {
            std::fclose(f);
            return fail("directory exceeds file size");
        }
        uint64_t nextOff = 0;
        std::vector<uint8_t> raw(std::min<uint64_t>(dirBytes, 1u << 20));
        uint32_t remBlocks = sm[s].numBlocks;
        while (remBlocks > 0) {
            const uint32_t chunkBlocks = (uint32_t)std::min<uint64_t>(remBlocks, raw.size() / 8);
            if (!fread_all(f, raw.data(), size_t(chunkBlocks) * 8)) {
                std::fclose(f);
                return fail("directory read failed");
            }
            for (uint32_t b = 0; b < chunkBlocks; ++b) {
                const uint64_t pk = rd_u64(raw.data() + size_t(b) * 8);
                const uint64_t off = pk >> 20;
                const uint64_t clen = pk & 0xFFFFFu;
                if (off != nextOff || clen <= 5 || off > sm[s].totalSize || clen > sm[s].totalSize - off) {
                    std::fclose(f);
                    return fail("corrupt block directory entry");
                }
                nextOff = off + clen;
            }
            remBlocks -= chunkBlocks;
        }
        if (nextOff != sm[s].totalSize) {
            std::fclose(f);
            return fail("stream payload totalSize mismatch");
        }
    }

    const int64_t afterDir = xq_ftell64(f);
    if (afterDir < 0) { std::fclose(f); return fail("ftell failed"); }
    uint64_t cur = ((uint64_t)afterDir + 63ull) & ~63ull;
    for (unsigned s = 0; s < mc; ++s) {
        if (!sm[s].active) continue;
        if (cur > payloadEnd || sm[s].totalSize > payloadEnd - cur) {
            std::fclose(f);
            return fail("payload exceeds file size");
        }
        cur += sm[s].totalSize;
        cur = (cur + 63ull) & ~63ull;
    }
    if (cur != payloadEnd) {
        std::fclose(f);
        return fail("container end offset mismatch");
    }

    if (verifyChecksum) {
        uint8_t tail[8];
        if (xq_fseek64(f, (int64_t)payloadEnd, SEEK_SET) != 0 || !fread_all(f, tail, 8)) {
            std::fclose(f);
            return fail("cannot read XXH64 tail");
        }
        const uint64_t storedHash = rd_u64(tail);
        uint64_t calcHash = 0;
        if (!hash_file_prefix(f, payloadEnd, calcHash)) {
            std::fclose(f);
            return fail("XXH64 read failed");
        }
        if (calcHash != storedHash) {
            std::fclose(f);
            return fail("XXH64 checksum mismatch");
        }
    }
    std::fclose(f);
    return true;
}

bool read_lzdt_block(const std::string& path, const LzdtFileMeta& meta,
                     unsigned stream, uint32_t blockIdx, std::vector<uint8_t>& out) {
    if (stream >= meta.mirrorCount) return false;
    const auto& sm = meta.stream[stream];
    if (!sm.active || blockIdx >= sm.numBlocks) return false;
    const uint64_t pk = sm.packed[blockIdx];
    const uint64_t off = sm.payloadOffset + (pk >> 20);
    const size_t clen = (size_t)(pk & 0xFFFFFu);
    if (clen <= 5) return false;
    const uint32_t effTail = sm.tailRem ? sm.tailRem : sm.blockBytes;
    const size_t outLen = (blockIdx + 1 == sm.numBlocks) ? (size_t)effTail : (size_t)sm.blockBytes;

    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> comp(clen);
    const bool rdOk = (xq_fseek64(f, (int64_t)off, SEEK_SET) == 0) && fread_all(f, comp.data(), clen);
    std::fclose(f);
    if (!rdOk) return false;

    out.resize(outLen);
    const uint8_t* props = comp.data() + (clen - 5);
    return lzma_ref_decode(props, comp.data(), clen - 5, out.data(), outLen);
}

bool read_lzdt_stream(const std::string& path, int threads,
                      const std::function<void(unsigned stream, uint32_t blockIdx,
                                               const uint8_t* data, size_t bytes)>& onBlock,
                      LzdtFileMeta* metaOut) {
    LzdtFileMeta meta;
    if (!read_lzdt_meta(path, meta)) return false;
    if (metaOut) *metaOut = meta;

    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;

    const int nThreads = std::max(1, threads);
    const uint32_t batchCap = (uint32_t)std::max(nThreads * 2, 16);

    for (unsigned s = 0; s < meta.mirrorCount; ++s) {
        const auto& sm = meta.stream[s];
        if (!sm.active || sm.numBlocks == 0) continue;
        std::vector<std::vector<uint8_t>> compBatch(batchCap);
        std::vector<std::vector<uint8_t>> rawBatch(batchCap);
        std::vector<size_t> outLens(batchCap);

        for (uint32_t base = 0; base < sm.numBlocks; base += batchCap) {
            const uint32_t cnt = std::min(batchCap, sm.numBlocks - base);
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t b = base + k;
                const uint64_t pk = sm.packed[b];
                const uint64_t off = sm.payloadOffset + (pk >> 20);
                const size_t len = (size_t)(pk & 0xFFFFFu);
                if (len < 5) { std::fclose(f); return false; }
                compBatch[k].resize(len);
                if (xq_fseek64(f, (int64_t)off, SEEK_SET) != 0 ||
                    !fread_all(f, compBatch[k].data(), len)) {
                    std::fclose(f);
                    return false;
                }
                outLens[k] = (b + 1 == sm.numBlocks) ? (size_t)sm.tailRem : (size_t)sm.blockBytes;
                rawBatch[k].resize(outLens[k]);
            }
            std::atomic<bool> ok{true};
            std::atomic<uint32_t> next{0};
            const int workers = (int)std::min<uint32_t>(cnt, (uint32_t)nThreads);
            parallel_workers(workers, [&](int) {
                for (uint32_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < cnt;) {
                    const auto& c = compBatch[k];
                    const uint8_t* props = c.data() + (c.size() - 5);
                    if (!lzma_ref_decode(props, c.data(), c.size() - 5,
                                         rawBatch[k].data(), outLens[k])) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            if (!ok.load(std::memory_order_relaxed)) { std::fclose(f); return false; }
            for (uint32_t k = 0; k < cnt; ++k) {
                onBlock(s, base + k, rawBatch[k].data(), outLens[k]);
            }
        }
    }
    std::fclose(f);
    return true;
}

bool read_lzdt_to_arrays(const std::string& path, uint64_t entriesPerStream,
                         uint16_t* out[2], unsigned& mirrorCountOut,
                         int threads) {
    LzdtFileMeta meta;
    if (!read_lzdt_meta(path, meta)) return false;
    mirrorCountOut = meta.mirrorCount;
    for (unsigned s = 0; s < meta.mirrorCount; ++s) {
        if (!out[s]) return false;
        if (!meta.stream[s].active) {
            std::memset(out[s], 0, (size_t)(entriesPerStream * sizeof(uint16_t)));
        }
    }
    return read_lzdt_stream(
        path, threads,
        [&](unsigned s, uint32_t blockIdx, const uint8_t* data, size_t bytes) {
            const uint64_t off = uint64_t(blockIdx) * meta.stream[s].blockBytes;
            std::memcpy(reinterpret_cast<uint8_t*>(out[s]) + off, data, bytes);
        });
}

} // namespace xq
