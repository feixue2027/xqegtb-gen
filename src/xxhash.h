// xxhash.h - XXH64 (standard algorithm), seed compatible with GenNewTb 18.2
// The generator uses seed 0x0000F0F0F0F0F0F0 for all container checksums.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>

namespace xq {

constexpr uint64_t kXxhSeed = 0x0000F0F0F0F0F0F0ULL;

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

inline uint64_t xxh64_round(uint64_t acc, uint64_t input) {
    acc += input * 0xC2B2AE3D27D4EB4FULL;
    acc = rotl64(acc, 31);
    acc *= 0x9E3779B185EBCA87ULL;
    return acc;
}

inline uint64_t xxh64_merge(uint64_t acc, uint64_t val) {
    val = xxh64_round(0, val);
    acc ^= val;
    return acc * 0x9E3779B185EBCA87ULL + 0x85EBCA77C2B2AE63ULL;
}

inline uint64_t xxh64(const uint8_t* data, size_t length, uint64_t seed = kXxhSeed) {
    const uint8_t* p    = data;
    const uint8_t* bend = data + length;
    uint64_t h;

    if (length >= 32) {
        uint64_t v1 = seed + 0x9E3779B185EBCA87ULL + 0xC2B2AE3D27D4EB4FULL;
        uint64_t v2 = seed + 0xC2B2AE3D27D4EB4FULL;
        uint64_t v3 = seed + 0;
        uint64_t v4 = seed - 0x9E3779B185EBCA87ULL;
        const uint8_t* limit = bend - 32;
        do {
            uint64_t x; memcpy(&x, p, 8); v1 = xxh64_round(v1, x); p += 8;
            memcpy(&x, p, 8); v2 = xxh64_round(v2, x); p += 8;
            memcpy(&x, p, 8); v3 = xxh64_round(v3, x); p += 8;
            memcpy(&x, p, 8); v4 = xxh64_round(v4, x); p += 8;
        } while (p <= limit);
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = xxh64_merge(h, v1); h = xxh64_merge(h, v2);
        h = xxh64_merge(h, v3); h = xxh64_merge(h, v4);
    } else {
        h = seed + 0x27D4EB2F165667C5ULL;
    }

    h += (uint64_t)length;

    while (p + 8 <= bend) {
        uint64_t x; memcpy(&x, p, 8);
        h ^= xxh64_round(0, x);
        h = rotl64(h, 27) * 0x9E3779B185EBCA87ULL + 0x85EBCA77C2B2AE63ULL;
        p += 8;
    }
    if (p + 4 <= bend) {
        uint32_t x; memcpy(&x, p, 4);
        h ^= (uint64_t)x * 0x9E3779B185EBCA87ULL;
        h = rotl64(h, 23) * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
        p += 4;
    }
    while (p < bend) {
        h ^= (uint64_t)(*p) * 0x27D4EB2F165667C5ULL;
        h = rotl64(h, 11) * 0x9E3779B185EBCA87ULL;
        ++p;
    }

    h ^= h >> 33; h *= 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 29; h *= 0x165667B19E3779F9ULL;
    h ^= h >> 32;
    return h;
}

// Streaming XXH64 producing bit-identical digests to xxh64() without buffering
// the entire payload in memory.
class Xxh64Stream {
    uint64_t seed_ = kXxhSeed;
    uint64_t totalLen_ = 0;
    uint64_t v1_ = 0, v2_ = 0, v3_ = 0, v4_ = 0;
    uint8_t mem_[32] = {};
    size_t memSize_ = 0;

public:
    explicit Xxh64Stream(uint64_t seed = kXxhSeed) { reset(seed); }

    void reset(uint64_t seed = kXxhSeed) {
        seed_ = seed;
        totalLen_ = 0;
        v1_ = seed + 0x9E3779B185EBCA87ULL + 0xC2B2AE3D27D4EB4FULL;
        v2_ = seed + 0xC2B2AE3D27D4EB4FULL;
        v3_ = seed;
        v4_ = seed - 0x9E3779B185EBCA87ULL;
        memSize_ = 0;
    }

    void update(const uint8_t* data, size_t length) {
        if (length == 0) return;
        totalLen_ += length;
        const uint8_t* p = data;
        const uint8_t* bend = data + length;

        if (memSize_ + length < 32) {
            std::memcpy(mem_ + memSize_, data, length);
            memSize_ += length;
            return;
        }
        if (memSize_ > 0) {
            const size_t fill = 32 - memSize_;
            std::memcpy(mem_ + memSize_, data, fill);
            uint64_t x;
            std::memcpy(&x, mem_ + 0, 8);  v1_ = xxh64_round(v1_, x);
            std::memcpy(&x, mem_ + 8, 8);  v2_ = xxh64_round(v2_, x);
            std::memcpy(&x, mem_ + 16, 8); v3_ = xxh64_round(v3_, x);
            std::memcpy(&x, mem_ + 24, 8); v4_ = xxh64_round(v4_, x);
            p += fill;
            memSize_ = 0;
        }
        if (p + 32 <= bend) {
            const uint8_t* limit = bend - 32;
            uint64_t v1 = v1_, v2 = v2_, v3 = v3_, v4 = v4_;
            do {
                uint64_t x;
                std::memcpy(&x, p, 8); v1 = xxh64_round(v1, x); p += 8;
                std::memcpy(&x, p, 8); v2 = xxh64_round(v2, x); p += 8;
                std::memcpy(&x, p, 8); v3 = xxh64_round(v3, x); p += 8;
                std::memcpy(&x, p, 8); v4 = xxh64_round(v4, x); p += 8;
            } while (p <= limit);
            v1_ = v1; v2_ = v2; v3_ = v3; v4_ = v4;
        }
        if (p < bend) {
            memSize_ = (size_t)(bend - p);
            std::memcpy(mem_, p, memSize_);
        }
    }

    uint64_t digest() const {
        uint64_t h;
        if (totalLen_ >= 32) {
            h = rotl64(v1_, 1) + rotl64(v2_, 7) + rotl64(v3_, 12) + rotl64(v4_, 18);
            h = xxh64_merge(h, v1_);
            h = xxh64_merge(h, v2_);
            h = xxh64_merge(h, v3_);
            h = xxh64_merge(h, v4_);
        } else {
            h = seed_ + 0x27D4EB2F165667C5ULL;
        }
        h += totalLen_;
        const uint8_t* p = mem_;
        const uint8_t* bend = mem_ + memSize_;
        while (p + 8 <= bend) {
            uint64_t x; std::memcpy(&x, p, 8);
            h ^= xxh64_round(0, x);
            h = rotl64(h, 27) * 0x9E3779B185EBCA87ULL + 0x85EBCA77C2B2AE63ULL;
            p += 8;
        }
        if (p + 4 <= bend) {
            uint32_t x; std::memcpy(&x, p, 4);
            h ^= (uint64_t)x * 0x9E3779B185EBCA87ULL;
            h = rotl64(h, 23) * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
            p += 4;
        }
        while (p < bend) {
            h ^= (uint64_t)(*p) * 0x27D4EB2F165667C5ULL;
            h = rotl64(h, 11) * 0x9E3779B185EBCA87ULL;
            ++p;
        }
        h ^= h >> 33; h *= 0xC2B2AE3D27D4EB4FULL;
        h ^= h >> 29; h *= 0x165667B19E3779F9ULL;
        h ^= h >> 32;
        return h;
    }
};

} // namespace xq
