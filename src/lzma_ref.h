// lzma_ref.h - wrapper over the reference LZMA SDK (21.07) so that
// .lzdtc/.lzdtm blocks are bit-identical to GenNewTb 18.2 output.
//
// Parameters proven byte-exact against the reference tables:
//   level 5 (algo 1 / fb 32 / BT4 / 4 hash bytes), dictSize 1 MiB,
//   lc=3 lp=0 pb=2, no end-of-payload marker.
#pragma once
#include <cstdint>
#include <cstddef>

namespace xq {

// Encode one block. dst must hold at least srcLen + srcLen/8 + 128 bytes.
// Returns the number of bytes written, or 0 on failure.
size_t lzma_ref_encode(const uint8_t* src, size_t srcLen,
                       uint8_t* dst, size_t dstCapacity);

// Reusable per-thread LZMA encoder (avoids per-block BT4 match-finder
// malloc/VirtualAlloc + page faults; output is byte-identical to lzma_ref_encode).
class LzmaRefEncoder {
    void* handle_ = nullptr;
public:
    LzmaRefEncoder();
    ~LzmaRefEncoder();
    LzmaRefEncoder(const LzmaRefEncoder&) = delete;
    LzmaRefEncoder& operator=(const LzmaRefEncoder&) = delete;

    size_t encode(const uint8_t* src, size_t srcLen,
                  uint8_t* dst, size_t dstCapacity);
};

// Decode a raw LZMA1 stream. `props` points at the 5-byte properties
// descriptor (lc/lp/pb packed byte + 32-bit dictionary size).
bool lzma_ref_decode(const uint8_t* props,
                     const uint8_t* src, size_t srcLen,
                     uint8_t* dst, size_t dstLen);

// The 5-byte props suffix stored after every block by the reference tool.
extern const uint8_t kLzdtProps[5];

} // namespace xq
