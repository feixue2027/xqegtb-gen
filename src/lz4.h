// lz4.h - LZ4 raw block compress/decompress with optional external dictionary.
// Format compatible with the LZ4 block format consumed by Pikafish's
// lz4_decompress_raw (token / literal / 16-bit offset / match extension,
// 64 KiB window, dictionary tail participates in back-references).
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace xq {

// Decompress one raw LZ4 block. `dict` is the external dictionary (may be
// empty); only its tail participates. Returns false on any format violation.
bool lz4_decompress_raw(const uint8_t* src, size_t srcBytes,
                        const uint8_t* dict, size_t dictBytes,
                        uint8_t* dst, size_t dstBytes);

// Compress into a raw LZ4 block. `dict` (optional) is treated as history that
// precedes the input; matches may reference it. Returns the compressed size.
// The output is always a valid LZ4 block decoding to exactly srcBytes bytes.
size_t lz4_compress_raw(const uint8_t* src, size_t srcBytes,
                        const uint8_t* dict, size_t dictBytes,
                        uint8_t* dst, size_t dstCapacity);

// Convenience: compress with dictionary into a grown buffer.
void lz4_compress_with_dict(const std::vector<uint8_t>& src,
                            const std::vector<uint8_t>& dict,
                            std::vector<uint8_t>& out);

// Pre-indexed read-only LZ4 HC dictionary (thread-safe across workers via
// LZ4_attach_HC_dictionary). Keeps the backing dictionary bytes alive.
class Lz4HcDict {
    std::vector<uint8_t> bytes_;
    void* stream_ = nullptr;
public:
    Lz4HcDict() = default;
    ~Lz4HcDict();
    Lz4HcDict(const Lz4HcDict&) = delete;
    Lz4HcDict& operator=(const Lz4HcDict&) = delete;

    // Build/load dictionary bytes (up to 64 KiB, typically <= 32 KiB).
    bool load(const uint8_t* dict, size_t dictBytes);
    void clear();
    bool empty() const { return bytes_.empty(); }
    const std::vector<uint8_t>& bytes() const { return bytes_; }
    const void* raw_stream() const { return bytes_.empty() ? nullptr : stream_; }
};

// Reusable per-thread LZ4 HC encoder (avoids per-block LZ4_createStreamHC).
class Lz4HcEncoder {
    void* stream_ = nullptr;
public:
    Lz4HcEncoder();
    ~Lz4HcEncoder();
    Lz4HcEncoder(const Lz4HcEncoder&) = delete;
    Lz4HcEncoder& operator=(const Lz4HcEncoder&) = delete;

    // Compress src[0..srcBytes) with optional pre-indexed dictionary into out.
    // level <= 0 defaults to LZ4HC_CLEVEL_MAX (12); lower levels (e.g. 6, 11) trade
    // minimal ratio for much higher throughput.
    void compress_block(const uint8_t* src, size_t srcBytes, std::vector<uint8_t>& out,
                        const Lz4HcDict* dict = nullptr, int level = 0);
};

// Fast (non-HC) LZ4 block compress/decompress for internal temp caches & deltas.
size_t lz4_fast_compress_bound(size_t srcBytes);
size_t lz4_fast_compress(const uint8_t* src, size_t srcBytes,
                         uint8_t* dst, size_t dstCapacity);
bool lz4_fast_decompress(const uint8_t* src, size_t srcBytes,
                         uint8_t* dst, size_t dstBytes);

} // namespace xq
