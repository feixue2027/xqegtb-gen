#pragma once
#include "thread_pool.h"

namespace xq {

// One cache line holds the bits and its global prefix. Indices exposed to
// move generation and file writers remain in the canonical on-disk order.
class PositionRank {
    struct alignas(64) Block { uint64_t prefix; uint64_t bits[7]; };
    static_assert(sizeof(Block) == 64, "rank block must fit a cache line");
    LargeBuf<Block> blocks_;
    uint64_t size_ = 0;

public:
    static uint64_t storage_bytes(uint64_t count) { return (count / 448 + (count % 448 != 0)) * sizeof(Block); }
    bool allocate(uint64_t count) {
        reset();
        return blocks_.allocate(size_t(storage_bytes(count) / sizeof(Block)), true);
    }
    // Only the ordered loader writes individual bits.
    void include(uint64_t i) {
        const unsigned offset = unsigned(i % 448);
        blocks_[i / 448].bits[offset / 64] |= uint64_t(1) << (offset % 64);
    }
    void finalize() {
        size_ = 0;
        for (size_t i = 0; i < blocks_.size(); ++i) {
            auto& row = blocks_[i];
            row.prefix = size_;
            for (auto word : row.bits) size_ += popcnt64(word);
        }
    }
    template<class Included>
    bool build(uint64_t count, int threads, Included included) {
        const uint64_t blocks = (count + 447) / 448;
        if (!blocks_.allocate(size_t(blocks), false)) return false;
        fast_parallel_for(0, blocks, 128, threads, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t b = lo; b < hi; ++b) {
                auto& row = blocks_[b];
                row = {};
                const uint64_t base = b * 448;
                const uint64_t end = std::min<uint64_t>(448, count - base);
                for (uint64_t j = 0; j < end; ++j) {
                    if (!included(base + j)) continue;
                    row.bits[j / 64] |= uint64_t(1) << (j % 64);
                    ++row.prefix;
                }
            }
        });
        size_ = 0;
        for (uint64_t b = 0; b < blocks; ++b) {
            auto& prefix = blocks_[b].prefix;
            const uint64_t local = prefix;
            prefix = size_;
            size_ += local;
        }
        return true;
    }
    void reset() { blocks_.reset(); size_ = 0; }
    uint64_t size() const { return size_; }
    uint64_t bytes() const { return blocks_.size() * sizeof(Block); }
    uint64_t block_prefix(uint64_t blockIdx) const { return blocks_[blockIdx].prefix; }
    uint64_t slot(uint64_t index) const {
        const auto& row = blocks_[index / 448];
        const unsigned offset = unsigned(index % 448);
        const unsigned word = offset / 64;
        const uint64_t bit = uint64_t(1) << (offset % 64);
        if (!(row.bits[word] & bit)) return UINT64_MAX;
        uint64_t rank = row.prefix + popcnt64(row.bits[word] & (bit - 1));
        for (unsigned i = 0; i < word; ++i) rank += popcnt64(row.bits[i]);
        return rank;
    }
};

} // namespace xq
