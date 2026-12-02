// container.h - Output containers, byte-compatible with GenNewTb 18.2:
//   .lzw   magic 0x7550918F - 2-bit WDL streams, LZ4 raw blocks (64 KiB),
//          per-stream dictionary section, compact directory, XXH64 tail
//   .lzdtc magic 0xB19122DE - DTC u16 streams, LZMA1 blocks (1 MiB, 5-byte
//          props appended per block), u64 packed directory, XXH64 tail
//   .lzdtm magic 0xC7B382A6 - same layout as .lzdtc for DTM
//   .info  0x148-byte statistics block
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xq {

struct LzwStream {
    std::vector<uint8_t> wdlPacked;   // 2-bit values, low bits first, ceil(count/4) bytes
};

// Streaming block producer: fills dst[0..bytes) for (stream, blockIdx).
using BlockProducer = std::function<void(unsigned stream, uint32_t blockIdx,
                                         uint8_t* dst, size_t bytes)>;

// Optional validity-bitmap producer for P2 `--pack-invalid`: fills
// validBits[0..ceil(nEntries/8)) where bit k = 1 iff entry k in block is legal.
using ValidBitsProducer = std::function<void(unsigned stream, uint32_t blockIdx,
                                             uint8_t* validBits, size_t nEntries)>;

// Write `<name>.lzw`.  The header word is (aux << 2) | mirrorCount, exactly like
// the reference (aux = material key, mirrorCount = number of streams).
// Returns false on I/O failure.
bool write_lzw(const std::string& path,
               const LzwStream& streamW, const LzwStream& streamB,
               unsigned mirrorCount, uint64_t totalPositions, uint32_t aux = 0,
               int threads = 1);

// Streaming `.lzw` writer (does not require holding the whole WDL plane in RAM).
// - `streamConst`: optional per-stream constant WDL value (0/1/2 => 2-byte 0x80
//   constant stream; -1 => compressed stream). When null, falls back to streamEmpty.
// - `byteStrides`: optional mixed-radix byte strides for P1 stride-aware LZ packing
//   when producer marks illegal/padding 2-bit slots with reserved code 0b11.
// - `fastMode`: when true, skips dictionary training and multi-candidate ranking,
//   applying a single deterministic illegal-slot fill and single fast LZ4HC pass.
bool write_lzw_stream(const std::string& path,
                      uint64_t totalPositions, unsigned mirrorCount,
                      const bool streamEmpty[2], const BlockProducer& producer,
                      uint32_t aux = 0, int threads = 1,
                      const int8_t streamConst[2] = nullptr,
                      const std::vector<size_t>* byteStrides = nullptr,
                      bool fastMode = false);

// Push-based streaming `.lzw` writer: compresses 64 KiB WDL blocks in parallel
// on the fly as bytes are pushed during the DTC/stat scan, eliminating raw
// uncompressed WDL temp files (`wdl0/1`) from disk completely!
// Produces output 100% byte-identical to `write_lzw_stream` (with P0+P1).
class LzwStreamWriter {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    LzwStreamWriter();
    ~LzwStreamWriter();
    bool init(const std::string& path, uint64_t totalPositions, unsigned mirrorCount,
              uint32_t aux, int threads, const std::vector<size_t>* byteStrides = nullptr,
              bool fastMode = false);
    bool begin_stream(unsigned s);
    bool push_bytes(unsigned s, const uint8_t* data, size_t len);
    // Call after all bytes of stream `s` have been pushed.
    // Pass `constVal` in {0, 1, 2} to fold into a 2-byte 0x80 constant stream, or -1 otherwise.
    bool end_stream(unsigned s, int8_t constVal);
    bool finish();
};

struct StatBlock {
    uint64_t longwinCount[2] = {0, 0};
    uint64_t normalCount[2] = {0, 0};
    uint64_t zeroCount[2] = {0, 0};
    uint64_t invalidCount[2] = {0, 0};
    uint16_t maxDistance[2] = {0, 0};      // maxDTM or maxChase
    uint8_t sideFlag[2] = {0, 0};
    uint64_t maxIdx[2] = {0, 0};
    // Board text of the maxIdx position ("9/9/4k4/.../5K3 w"), stored at
    // 0x44 + 0x78*s.  Empty when the stream has no win.
    std::string text[2];
};

// Serialize the 0x148-byte statistics block.
std::vector<uint8_t> build_stat_block(const StatBlock& st);

// Write a raw byte file (used for .info outputs).
bool write_file_simple(const std::string& path, const std::vector<uint8_t>& data);

// Write `<name>.lzdtc` / `<name>.lzdtm` from per-stream u16 value arrays.
// distanceBits: 11 for DTM (bit11 = win flag), 9/10 for DTC (odd/even loss/win).
bool write_lzdt(const std::string& path, uint32_t magic,
                const std::vector<uint16_t>& valuesW,
                const std::vector<uint16_t>& valuesB,
                unsigned mirrorCount, const StatBlock& st, uint32_t aux = 0,
                int threads = 1, uint8_t wideFlag = 0);

// Compute an independent memory budget for `.lzdtc`/`.lzdtm` LZMA compression
// from total Hash budget and currently live RAM (bounds peak on both low-RAM PCs
// and high-core-count servers).
inline uint64_t calc_compress_mem_budget(uint64_t hashBytes, uint64_t liveBytes) {
    const uint64_t headroom = (hashBytes > liveBytes) ? (hashBytes - liveBytes) : 0ull;
    const uint64_t floorBytes = std::min<uint64_t>(64ull << 20, std::max<uint64_t>(18ull << 20, hashBytes / 4ull));
    const uint64_t capBytes = 512ull << 20;
    return std::min(capBytes, std::max(floorBytes, headroom / 2ull));
}

// Streaming `.lzdtc` / `.lzdtm` writer (processes 1 MiB blocks in bounded batches
// with per-thread reusable LZMA encoders and streaming XXH64).
// When `validProducer` is provided (P2 `--pack-invalid`), illegal u16 entries in
// each 1 MiB block are filled via stride/forward continuation before LZMA encoding.
// `memBudgetBytes` (0 = default cap) caps concurrent LZMA worker count & batch RAM.
bool write_lzdt_stream(const std::string& path, uint32_t magic,
                       uint64_t entriesPerStream, unsigned mirrorCount,
                       const bool streamEmpty[2], const BlockProducer& producer,
                       uint32_t aux = 0, int threads = 1, uint8_t wideFlag = 0,
                       const ValidBitsProducer& validProducer = nullptr,
                       const std::vector<size_t>* u16Strides = nullptr,
                       uint64_t memBudgetBytes = 0);

// Metadata for reading an existing `.lzdtc` / `.lzdtm` file.
struct LzdtStreamMeta {
    bool active = false;
    uint8_t wideFlag = 0;
    uint32_t tailRem = 0;
    uint32_t blockBytes = 0;
    uint32_t numBlocks = 0;
    uint64_t totalSize = 0;
    uint64_t payloadOffset = 0;
    std::vector<uint64_t> packed;
};

struct LzdtFileMeta {
    uint32_t magic = 0;
    uint32_t aux = 0;
    unsigned mirrorCount = 0;
    LzdtStreamMeta stream[2];
};

bool read_lzdt_meta(const std::string& path, LzdtFileMeta& meta);

// Structural & optional XXH64 verification of existing containers on disk.
bool verify_info_file(const std::string& path, std::string* reasonOut = nullptr);
bool verify_lzw_file(const std::string& path, uint64_t logicalEntries,
                     unsigned expectedMirrorCount, uint32_t expectedAux,
                     bool verifyChecksum = true, std::string* reasonOut = nullptr);
bool verify_lzdt_file(const std::string& path, uint32_t expectedMagic,
                      uint64_t logicalEntries, unsigned expectedMirrorCount,
                      uint32_t expectedAux, bool verifyChecksum = true,
                      std::string* reasonOut = nullptr);

// Decode a single 1 MiB block from an `.lzdtc`/`.lzdtm` file (for fast L3 semantic sampling).
bool read_lzdt_block(const std::string& path, const LzdtFileMeta& meta,
                     unsigned stream, uint32_t blockIdx, std::vector<uint8_t>& out);

// Decode `.lzdtm` / `.lzdtc` streams directly into u16 buffers (parallel).
// If mirrorCount == 1 (symmetric), only out[0] is populated.
bool read_lzdt_to_arrays(const std::string& path, uint64_t entriesPerStream,
                         uint16_t* out[2], unsigned& mirrorCountOut,
                         int threads = 1);

// Stream-decode `.lzdtm` one 1 MiB block at a time via callback(stream, blockIdx, data, bytes).
bool read_lzdt_stream(const std::string& path, int threads,
                      const std::function<void(unsigned stream, uint32_t blockIdx,
                                               const uint8_t* data, size_t bytes)>& onBlock,
                      LzdtFileMeta* metaOut = nullptr);

} // namespace xq
