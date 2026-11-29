// lzma_lite.h - Self-contained LZMA1 support.
//
//  * Decoder: full LZMA1 raw-stream decoder (match model included), so
//    dependency tables produced by the original GenNewTb (7-Zip LZMA SDK,
//    lc=3 lp=0 pb=2) can be consumed.
//  * Encoder: full LZMA1 raw-stream encoder with greedy hash-table match
//    finder (lc=3 lp=0 pb=0, props byte 27). Output is a valid LZMA1 raw
//    stream for the exact declared unpacked length; no end-marker.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace xq {

// Decode a raw LZMA1 stream. props is the standard 1-byte property
// ((lp*5+lc)*9+pb). Returns false on malformed input.
bool lzma1_decode(const uint8_t* props,
                  const uint8_t* src, size_t srcLen,
                  uint8_t* dst, size_t dstLen);

// Full LZMA1 encode (lc=3 lp=0 pb=2, props byte 93 - the 7-Zip default used by
// the original GenNewTb). dst must have room of at least
// srcLen + srcLen/8 + 64; returns bytes written.
size_t lzma1_encode(const uint8_t* src, size_t srcLen,
                    uint8_t* dst, size_t dstCapacity);

// Literal-only LZMA1 encode (same properties). Faster but larger output;
// kept as a fallback when the matcher is not worthwhile.
size_t lzma1_encode_literal(const uint8_t* src, size_t srcLen,
                            uint8_t* dst, size_t dstCapacity);

// props = (pb * 5 + lp) * 9 + lc  ->  (2 * 5 + 0) * 9 + 3 = 93
constexpr uint8_t kLzmaProps = 93;
constexpr uint32_t kLzmaLc = 3;
constexpr uint32_t kLzmaLp = 0;
constexpr uint32_t kLzmaPb = 2;

} // namespace xq
