// lzma_lite.cpp - see lzma_lite.h
#include "lzma_lite.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace xq {

static const uint32_t kNumBitModelTotalBits = 11;
static const uint32_t kNumMoveBits = 5;

// ---------------------------------------------------------------------------
// Full LZMA1 decoder (match model included)
// ---------------------------------------------------------------------------
namespace {

struct RangeDec {
    uint32_t range = 0;
    uint32_t code = 0;
    const uint8_t* src = nullptr;
    size_t len = 0;
    size_t pos = 0;
    bool overrun = false;

    bool init(const uint8_t* s, size_t l) {
        src = s; len = l; pos = 0; overrun = false;
        if (len < 5) return false;
        ++pos;                                   // first header byte (0)
        code = 0;
        for (int i = 0; i < 4; ++i)
            code = (code << 8) | (pos < len ? src[pos++] : 0);
        range = 0xFFFFFFFFu;
        return true;
    }

    inline uint8_t next_byte() {
        if (pos >= len) { overrun = true; return 0; }
        return src[pos++];
    }

    inline uint32_t decode_bit(uint16_t& prob) {
        const uint32_t bound = (range >> kNumBitModelTotalBits) * prob;
        uint32_t bit;
        if (code < bound) {
            range = bound;
            prob += (2048 - prob) >> kNumMoveBits;
            bit = 0;
        } else {
            code -= bound;
            range -= bound;
            prob -= prob >> kNumMoveBits;
            bit = 1;
        }
        if (range < (1u << 24)) {
            range <<= 8;
            code = (code << 8) | next_byte();
        }
        return bit;
    }

    inline uint32_t decode_direct(uint32_t numBits) {
        uint32_t res = 0;
        for (uint32_t i = numBits; i != 0; --i) {
            if (range < (1u << 24)) {
                range <<= 8;
                code = (code << 8) | next_byte();
            }
            range >>= 1;
            code -= range;
            const uint32_t t = 0 - (code >> 31);
            code += range & t;
            res = (res << 1) + (t + 1);
        }
        return res;
    }

    // Reverse bit-tree: symbol accumulates bits LSB-first.
    inline uint32_t reverse_tree(uint16_t* probs, uint32_t numBits) {
        uint32_t m = 1, symbol = 0;
        for (uint32_t i = 0; i < numBits; ++i) {
            const uint32_t bit = decode_bit(probs[m]);
            m = (m << 1) + bit;
            symbol |= bit << i;
        }
        return symbol;
    }

    // Forward bit-tree: returns the symbol (0 .. (1<<numBits)-1).
    inline uint32_t forward_tree(uint16_t* probs, uint32_t numBits) {
        uint32_t m = 1;
        for (uint32_t i = 0; i < numBits; ++i)
            m = (m << 1) + decode_bit(probs[m]);
        return m - (1u << numBits);
    }
};

struct LzmaDec {
    static const uint32_t kNumStates = 12;
    static const uint32_t kNumAlignBits = 4;
    static const uint32_t kEndPosModelIndex = 14;

    RangeDec rc;
    uint32_t lc = 3, lp = 0, pb = 2;

    uint16_t isMatch[kNumStates][16];
    uint16_t isRep[kNumStates], isRepG0[kNumStates], isRepG1[kNumStates], isRepG2[kNumStates];
    uint16_t isRep0Long[kNumStates][16];
    std::vector<uint16_t> literal;               // numLitCtx * 0x300
    uint16_t posSlotDecoder[64][64];
    uint16_t alignDecoder[16];
    uint16_t posDecoders[115];
    uint16_t lenChoice, lenChoice2, lenLow[16][8], lenMid[16][8], lenHigh[256];
    uint16_t repLenChoice, repLenChoice2, repLenLow[16][8], repLenMid[16][8], repLenHigh[256];

    uint32_t state = 0;
    uint32_t reps[4] = {0, 0, 0, 0};
    uint32_t pos = 0;
    uint32_t prevByte = 0;

    void reset_probs(uint32_t numLitCtx) {
        for (uint32_t i = 0; i < kNumStates; ++i) {
            for (uint32_t j = 0; j < 16; ++j) { isMatch[i][j] = 1024; isRep0Long[i][j] = 1024; }
            isRep[i] = isRepG0[i] = isRepG1[i] = isRepG2[i] = 1024;
        }
        literal.assign(numLitCtx * 0x300, 1024);
        for (uint32_t i = 0; i < 64; ++i)
            for (uint32_t j = 0; j < 64; ++j) posSlotDecoder[i][j] = 1024;
        for (uint32_t i = 0; i < 16; ++i) alignDecoder[i] = 1024;
        for (uint32_t i = 0; i < 115; ++i) posDecoders[i] = 1024;
        lenChoice = lenChoice2 = repLenChoice = repLenChoice2 = 128;
        for (uint32_t i = 0; i < 16; ++i)
            for (uint32_t j = 0; j < 8; ++j) {
                lenLow[i][j] = 128; lenMid[i][j] = 128;
                repLenLow[i][j] = 128; repLenMid[i][j] = 128;
            }
        for (uint32_t i = 0; i < 256; ++i) { lenHigh[i] = 128; repLenHigh[i] = 128; }
        state = 0; reps[0] = reps[1] = reps[2] = reps[3] = 0;
        pos = 0; prevByte = 0;
    }

    uint32_t lit_state() const {
        return ((pos & ((1u << lp) - 1)) << lc) + (prevByte >> (8 - lc));
    }

    uint32_t decode_len(bool rep) {
        const uint32_t ps = pos & ((1u << pb) - 1);
        uint16_t& choice  = rep ? repLenChoice  : lenChoice;
        uint16_t& choice2 = rep ? repLenChoice2 : lenChoice2;
        if (rc.decode_bit(choice) == 0)
            return 2 + rc.forward_tree(rep ? repLenLow[ps] : lenLow[ps], 3);
        if (rc.decode_bit(choice2) == 0)
            return 10 + rc.forward_tree(rep ? repLenMid[ps] : lenMid[ps], 3);
        return 18 + rc.forward_tree(rep ? repLenHigh : lenHigh, 8);
    }

    uint32_t decode_distance(uint32_t len) {
        const uint32_t lenToPosState = len < 4 ? len : 3;
        const uint32_t posSlot = rc.forward_tree(posSlotDecoder[lenToPosState], 6);
        if (posSlot < 4) return posSlot;
        const uint32_t numDirect = (posSlot >> 1) - 1;
        uint32_t dist = (2u | (posSlot & 1u)) << numDirect;
        if (posSlot < kEndPosModelIndex)
            dist += rc.reverse_tree(posDecoders + (dist - posSlot), numDirect);
        else {
            dist += rc.decode_direct(numDirect - kNumAlignBits) << kNumAlignBits;
            dist += rc.reverse_tree(alignDecoder, kNumAlignBits);
        }
        return dist;
    }

    void decode_literal(uint8_t* dst) {
        uint16_t* probs = literal.data() + lit_state() * 0x300;
        if (state >= 7) {
            // matched literal (rep0's leading byte steers the context)
            uint32_t matchByte = (reps[0] <= pos) ? dst[pos - reps[0]] : 0;
            uint32_t symbol = 1;
            do {
                const uint32_t matchBit = (matchByte >> 7) & 1;
                matchByte <<= 1;
                const uint32_t bit = rc.decode_bit(probs[((1 + matchBit) << 8) + symbol]);
                symbol = (symbol << 1) | bit;
                if (bit != matchBit) {
                    while (symbol < 0x100)
                        symbol = (symbol << 1) | rc.decode_bit(probs[symbol]);
                    break;
                }
            } while (symbol < 0x100);
            dst[pos] = (uint8_t)(symbol & 0xFF);
        } else {
            uint32_t symbol = 1;
            do {
                symbol = (symbol << 1) + rc.decode_bit(probs[symbol]);
            } while (symbol < 0x100);
            dst[pos] = (uint8_t)(symbol & 0xFF);
        }
        state = (state < 4) ? 0 : (state < 10) ? state - 3 : state - 6;
        prevByte = dst[pos];
        ++pos;
    }
};

} // namespace

bool lzma1_decode(const uint8_t* props,
                  const uint8_t* src, size_t srcLen,
                  uint8_t* dst, size_t dstLen) {
#ifdef LZMA_DEBUG
    printf("[lzma] enter srcLen=%zu dstLen=%zu props=%u\n", srcLen, dstLen, *props);
#endif
    if (dstLen == 0) return true;
    if (srcLen < 1) {
#ifdef LZMA_DEBUG
        printf("[lzma] srcLen<1\n");
#endif
        return false;
    }

    const uint32_t d  = *props % 9;            // lc
    const uint32_t lp = (*props / 9) % 5;
    const uint32_t pb = *props / 45;

    LzmaDec st;
    st.lc = d; st.lp = lp; st.pb = pb;
    const uint32_t numLitCtx = 1u << (lp + d);
    if (numLitCtx > 16) {
#ifdef LZMA_DEBUG
        printf("[lzma] numLitCtx=%u too large\n", numLitCtx);
#endif
        return false;
    }
    st.reset_probs(numLitCtx);

    if (!st.rc.init(src, srcLen)) {
#ifdef LZMA_DEBUG
        printf("[lzma] init failed srcLen=%zu\n", srcLen);
#endif
        return false;
    }

    while (st.pos < dstLen) {
        const uint32_t ps = st.pos & ((1u << st.pb) - 1);
#ifdef LZMA_DEBUG
        {
            static int dbgCount = 0;
            if (dbgCount < 12) {
                printf("[lzma] iter pos=%u ps=%u state=%u code=%08X range=%08X\n",
                       st.pos, ps, st.state, st.rc.code, st.rc.range);
                ++dbgCount;
            }
        }
#endif
        if (st.rc.decode_bit(st.isMatch[st.state][ps]) == 0) {
            st.decode_literal(dst);
            if (st.rc.overrun) return false;
            continue;
        }
        uint32_t len = 0;
        if (st.rc.decode_bit(st.isRep[st.state]) != 0) {
            if (st.pos == 0) return false;
            if (st.rc.decode_bit(st.isRepG0[st.state]) == 0) {
                if (st.rc.decode_bit(st.isRep0Long[st.state][ps]) == 0) {
                    if (st.reps[0] == 0 || st.reps[0] > st.pos) return false;
                    dst[st.pos] = dst[st.pos - st.reps[0]];
                    st.prevByte = dst[st.pos]; ++st.pos;
                    st.state = (st.state < 7) ? 9 : 11;
                    continue;
                }
            } else {
                uint32_t dist;
                if (st.rc.decode_bit(st.isRepG1[st.state]) == 0) {
                    dist = st.reps[1];
                } else {
                    if (st.rc.decode_bit(st.isRepG2[st.state]) == 0) {
                        dist = st.reps[2];
                    } else {
                        dist = st.reps[3];
                        st.reps[3] = st.reps[2];
                    }
                    st.reps[2] = st.reps[1];
                }
                st.reps[1] = st.reps[0];
                st.reps[0] = dist;
            }
            len = st.decode_len(true);
            st.state = (st.state < 7) ? 8 : 11;
        } else {
            st.reps[3] = st.reps[2]; st.reps[2] = st.reps[1]; st.reps[1] = st.reps[0];
            len = st.decode_len(false);
            const uint32_t dist = st.decode_distance(len);
            if (dist > st.pos) {
#ifdef LZMA_DEBUG
                printf("[lzma] dist>pos dist=%u pos=%u len=%u state=%u\n",
                       dist, st.pos, len, st.state);
#endif
                return false;
            }
            st.reps[0] = dist + 1;
            st.state = (st.state < 7) ? 7 : 10;
        }
        if (st.reps[0] == 0 || st.reps[0] > st.pos) {
#ifdef LZMA_DEBUG
            printf("[lzma] bad dist=%u pos=%u\n", st.reps[0], st.pos);
#endif
            return false;
        }
        if (len > dstLen - st.pos) {
#ifdef LZMA_DEBUG
            printf("[lzma] len overflow len=%u pos=%u dst=%zu\n", len, st.pos, dstLen);
#endif
            return false;
        }
        for (uint32_t i = 0; i < len; ++i) {
            dst[st.pos] = dst[st.pos - st.reps[0]];
            st.prevByte = dst[st.pos];
            ++st.pos;
        }
        if (st.rc.overrun) {
#ifdef LZMA_DEBUG
            printf("[lzma] overrun pos=%u dst=%zu\n", st.pos, dstLen);
#endif
            return false;
        }
    }
#ifdef LZMA_DEBUG
    printf("[lzma] ok pos=%u dst=%zu\n", st.pos, dstLen);
#endif
    return true;
}

// ---------------------------------------------------------------------------
// Literal-only encoder (lc=3 lp=0 pb=0)
// ---------------------------------------------------------------------------
size_t lzma1_encode_literal(const uint8_t* src, size_t srcLen,
                            uint8_t* dst, size_t dstCapacity) {
    std::vector<uint8_t> out;
    out.reserve(srcLen + 64);

    struct RangeEnc {
        std::vector<uint8_t>& out;
        uint64_t low = 0;
        uint32_t range = 0xFFFFFFFFu;
        uint8_t cache = 0;
        int64_t cacheSize = 1;

        explicit RangeEnc(std::vector<uint8_t>& o) : out(o) {}

        inline void shift_low() {
            if ((uint32_t)low < 0xFF000000u || (low >> 32) != 0) {
                const uint8_t carry = (uint8_t)(low >> 32);
                do {
                    out.push_back((uint8_t)(cache + carry));
                    cache = 0xFF;
                } while (--cacheSize);
                cache = (uint8_t)(low >> 24);
            }
            ++cacheSize;
            low = (low << 8) & 0xFFFFFFFFu;
        }

        inline void encode_bit(uint16_t& prob, uint32_t bit) {
            const uint32_t bound = (range >> kNumBitModelTotalBits) * prob;
            if (bit == 0) {
                range = bound;
                prob += (2048 - prob) >> kNumMoveBits;
            } else {
                low += bound;
                range -= bound;
                prob -= prob >> kNumMoveBits;
            }
            while (range < (1u << 24)) {
                range <<= 8;
                shift_low();
            }
        }

        void flush() {
            for (int i = 0; i < 5; ++i) shift_low();
        }
    } rc{out};

    std::vector<uint16_t> probs(8 * 0x300, 1024);   // lc=3 -> 8 contexts
    uint16_t isMatchPs[4] = {1024, 1024, 1024, 1024};   // state 0, 4 posStates (pb=2)

    uint32_t prevByte = 0;
    for (size_t i = 0; i < srcLen; ++i) {
        rc.encode_bit(isMatchPs[i & 3], 0);          // always the literal branch
        uint16_t* lp2 = probs.data() + (prevByte >> 5) * 0x300;
        const uint8_t b = src[i];
        uint32_t m = 1;
        for (int k = 7; k >= 0; --k) {
            const uint32_t bit = (b >> k) & 1;
            rc.encode_bit(lp2[m], bit);
            m = (m << 1) | bit;
        }
        prevByte = b;
        if (out.size() > dstCapacity) return 0;
    }
    rc.flush();
    if (out.size() > dstCapacity) return 0;
    memcpy(dst, out.data(), out.size());
    return out.size();
}

// ---------------------------------------------------------------------------
// Full LZMA1 encoder with greedy hash-table match finder
// ---------------------------------------------------------------------------
namespace {

struct RangeEnc {
    std::vector<uint8_t>& out;
    uint64_t low = 0;
    uint32_t range = 0xFFFFFFFFu;
    uint8_t cache = 0;
    int64_t cacheSize = 1;

    explicit RangeEnc(std::vector<uint8_t>& o) : out(o) {}

    inline void shift_low() {
        if ((uint32_t)low < 0xFF000000u || (low >> 32) != 0) {
            const uint8_t carry = (uint8_t)(low >> 32);
            do {
                out.push_back((uint8_t)(cache + carry));
                cache = 0xFF;
            } while (--cacheSize);
            cache = (uint8_t)(low >> 24);
        }
        ++cacheSize;
        low = (low << 8) & 0xFFFFFFFFu;
    }

    inline void encode_bit(uint16_t* prob, uint32_t bit) {
        const uint32_t bound = (range >> kNumBitModelTotalBits) * (*prob);
        if (bit == 0) {
            range = bound;
            *prob += (2048 - *prob) >> kNumMoveBits;
        } else {
            low += bound;
            range -= bound;
            *prob -= *prob >> kNumMoveBits;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            shift_low();
        }
    }

    void flush() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

// Probability arrays for the full LZMA model (lc=3 lp=0 pb=0)
struct EncProbs {
    static const uint32_t kNumStates = 12;
    static const uint32_t kNumAlignBits = 4;
    static const uint32_t kEndPosModelIndex = 14;

    uint16_t isMatch[kNumStates][16];
    uint16_t isRep[kNumStates], isRepG0[kNumStates], isRepG1[kNumStates], isRepG2[kNumStates];
    uint16_t isRep0Long[kNumStates][16];
    std::vector<uint16_t> literal;               // 8 * 0x300
    uint16_t posSlot[64][64];
    uint16_t align[16];
    uint16_t posDec[115];
    uint16_t lenChoice, lenChoice2, lenLow[16][8], lenMid[16][8], lenHigh[256];

    EncProbs() {
        for (uint32_t i = 0; i < kNumStates; ++i) {
            for (uint32_t j = 0; j < 16; ++j) { isMatch[i][j] = 1024; isRep0Long[i][j] = 1024; }
            isRep[i] = isRepG0[i] = isRepG1[i] = isRepG2[i] = 1024;
        }
        literal.assign(8 * 0x300, 1024);
        for (uint32_t i = 0; i < 64; ++i)
            for (uint32_t j = 0; j < 64; ++j) posSlot[i][j] = 1024;
        for (uint32_t i = 0; i < 16; ++i) align[i] = 1024;
        for (uint32_t i = 0; i < 115; ++i) posDec[i] = 1024;
        lenChoice = lenChoice2 = 128;
        for (uint32_t i = 0; i < 16; ++i)
            for (uint32_t j = 0; j < 8; ++j) { lenLow[i][j] = 128; lenMid[i][j] = 128; }
        for (uint32_t i = 0; i < 256; ++i) lenHigh[i] = 128;
    }

    uint32_t lit_state(uint32_t pos, uint32_t prevByte) const {
        return prevByte >> 5;   // lc=3, lp=0
    }

    void encode_literal(RangeEnc& rc, uint8_t byte, uint32_t state,
                        uint32_t pos, uint32_t prevByte, uint32_t rep0,
                        const uint8_t* dst) {
        const uint32_t ps = pos & 3;   // pb=2 -> 4 posStates
        rc.encode_bit(&isMatch[state][ps], 0);
        uint16_t* probs = literal.data() + lit_state(pos, prevByte) * 0x300;
        if (state >= 7) {
            // matched literal
            uint32_t matchByte = (rep0 > 0 && rep0 <= pos) ? dst[pos - rep0] : 0;
            uint32_t symbol = 1;
            int k = 7;
            do {
                const uint32_t matchBit = (matchByte >> 7) & 1;
                matchByte <<= 1;
                const uint32_t bit = (byte >> k) & 1;
                --k;
                rc.encode_bit(&probs[((1 + matchBit) << 8) + symbol], bit);
                symbol = (symbol << 1) | bit;
                if (bit != matchBit) {
                    while (symbol < 0x100) {
                        const uint32_t b2 = (byte >> k) & 1;
                        --k;
                        rc.encode_bit(&probs[symbol], b2);
                        symbol = (symbol << 1) | b2;
                    }
                    break;
                }
            } while (symbol < 0x100);
        } else {
            uint32_t symbol = 1;
            for (int k = 7; k >= 0; --k) {
                const uint32_t bit = (byte >> k) & 1;
                rc.encode_bit(&probs[symbol], bit);
                symbol = (symbol << 1) | bit;
            }
        }
    }

    void encode_len(RangeEnc& rc, uint32_t len, uint32_t pos) {
        const uint32_t ps = pos & 3;   // pb=2
        // len is the actual match length (2..273), encode as len-2
        uint32_t lc = len - 2;
        if (lc < 8) {
            rc.encode_bit(&lenChoice, 0);
            // 3-bit forward tree for low[ps]
            uint32_t m = 1;
            for (int k = 2; k >= 0; --k) {
                const uint32_t bit = (lc >> k) & 1;
                rc.encode_bit(&lenLow[ps][m], bit);
                m = (m << 1) | bit;
            }
        } else if (lc < 16) {
            rc.encode_bit(&lenChoice, 1);
            rc.encode_bit(&lenChoice2, 0);
            uint32_t m = 1;
            const uint32_t v = lc - 8;
            for (int k = 2; k >= 0; --k) {
                const uint32_t bit = (v >> k) & 1;
                rc.encode_bit(&lenMid[ps][m], bit);
                m = (m << 1) | bit;
            }
        } else {
            rc.encode_bit(&lenChoice, 1);
            rc.encode_bit(&lenChoice2, 1);
            uint32_t m = 1;
            const uint32_t v = lc - 16;
            for (int k = 7; k >= 0; --k) {
                const uint32_t bit = (v >> k) & 1;
                rc.encode_bit(&lenHigh[m], bit);
                m = (m << 1) | bit;
            }
        }
    }

    void encode_distance(RangeEnc& rc, uint32_t dist, uint32_t len) {
        // dist is 0-based (actual distance - 1)
        const uint32_t lenToPosState = len < 4 ? len : 3;
        uint32_t slot = 0;
        if (dist < 4) slot = dist;
        else {
            uint32_t bits = 0;
            uint32_t tmp = dist;
            while (tmp > 1) { tmp >>= 1; ++bits; }
            slot = (bits << 1) | ((dist >> (bits - 1)) & 1);
        }
        uint32_t m = 1;
        for (int k = 5; k >= 0; --k) {
            const uint32_t bit = (slot >> k) & 1;
            rc.encode_bit(&posSlot[lenToPosState][m], bit);
            m = (m << 1) | bit;
        }
        if (slot >= 4) {
            const uint32_t numDirect = (slot >> 1) - 1;
            const uint32_t header = (2u | (slot & 1u)) << numDirect;
            const uint32_t offset = dist - header;
            if (slot < kEndPosModelIndex) {
                const uint32_t base = header - slot;   // matches decoder: posDecoders + (header - posSlot)
                m = 1;
                for (uint32_t i = 0; i < numDirect; ++i) {
                    const uint32_t bit = (offset >> i) & 1;
                    rc.encode_bit(&posDec[base + m], bit);
                    m = (m << 1) | bit;
                }
            } else {
                const uint32_t directBits = numDirect - kNumAlignBits;
                for (uint32_t i = directBits; i > 0; --i) {
                    rc.range >>= 1;
                    if ((offset >> (i + kNumAlignBits - 1)) & 1)
                        rc.low += rc.range;
                    while (rc.range < (1u << 24)) {
                        rc.range <<= 8;
                        rc.shift_low();
                    }
                }
                m = 1;
                for (uint32_t i = 0; i < kNumAlignBits; ++i) {
                    const uint32_t bit = (offset >> i) & 1;
                    rc.encode_bit(&align[m], bit);
                    m = (m << 1) | bit;
                }
            }
        }
    }
};

// Encode direct bits (no probability model) - needs raw range manipulation
void encode_direct_bits(RangeEnc& rc, uint32_t value, uint32_t numBits) {
    for (uint32_t i = numBits; i > 0; --i) {
        rc.range >>= 1;
        const uint32_t bit = (value >> (i - 1)) & 1;
        if (bit) rc.low += rc.range;
        while (rc.range < (1u << 24)) {
            rc.range <<= 8;
            rc.shift_low();
        }
    }
}

} // namespace

size_t lzma1_encode(const uint8_t* src, size_t srcLen,
                    uint8_t* dst, size_t dstCapacity) {
    if (srcLen == 0) return 0;
    std::vector<uint8_t> out;
    out.reserve(srcLen + srcLen / 8 + 64);
    RangeEnc rc{out};
    EncProbs pb;

    // match finder: hash table on 4-byte sequences
    static const uint32_t HASH_LOG = 17;
    static const uint32_t HASH_SIZE = 1 << HASH_LOG;
    std::vector<int32_t> table(HASH_SIZE, -1);
    auto hash4 = [&](const uint8_t* p) -> uint32_t {
        uint32_t v; memcpy(&v, p, 4);
        return (v * 2654435761U) >> (32 - HASH_LOG);
    };

    uint32_t state = 0;
    uint32_t reps[4] = {0, 0, 0, 0};
    uint32_t prevByte = 0;
    size_t pos = 0;

    size_t litStart = 0;  // start of pending literal run

    auto flush_literals = [&](size_t end) {
        for (size_t i = litStart; i < end; ++i) {
            // encode_literal emits the isMatch=0 bit itself
            pb.encode_literal(rc, src[i], state, (uint32_t)i, prevByte, reps[0], src);
            state = (state < 4) ? 0 : (state < 10) ? state - 3 : state - 6;
            prevByte = src[i];
        }
        litStart = end;
    };

    while (pos < srcLen) {
        // find match
        size_t matchLen = 0, matchDist = 0;
        if (pos + 4 <= srcLen) {
            const uint32_t h = hash4(src + pos);
            const int32_t cand = table[h];
            table[h] = (int32_t)pos;
            if (cand >= 0 && (size_t)cand < pos) {
                const size_t dist = pos - (size_t)cand;
                if (dist <= 0x800000) {   // LZMA max distance ~8MB
                    size_t n = 0;
                    const size_t maxLen = std::min(srcLen - pos, (size_t)273);
                    while (n < maxLen && src[cand + n] == src[pos + n]) ++n;
                    if (n >= 4) { matchLen = n; matchDist = dist; }
                }
            }
        }

        if (matchLen >= 4) {
            flush_literals(pos);
            // encode match
            const uint32_t ps = (uint32_t)pos & 3;   // pb=2
            rc.encode_bit(&pb.isMatch[state][ps], 1);
            rc.encode_bit(&pb.isRep[state], 0);    // normal match (not rep)
            pb.encode_len(rc, (uint32_t)matchLen, (uint32_t)pos);
            pb.encode_distance(rc, (uint32_t)(matchDist - 1), (uint32_t)matchLen);
            // update state
            state = (state < 7) ? 7 : 10;
            // update reps
            reps[3] = reps[2]; reps[2] = reps[1]; reps[1] = reps[0];
            reps[0] = (uint32_t)(matchDist);
            // advance
            for (size_t q = pos + 1; q + 4 <= pos + matchLen && q + 4 <= srcLen; ++q) {
                const uint32_t hh = hash4(src + q);
                if (table[hh] < 0) table[hh] = (int32_t)q;
            }
            prevByte = src[pos + matchLen - 1];
            pos += matchLen;
            litStart = pos;
        } else {
            ++pos;
        }
    }
    flush_literals(srcLen);
    rc.flush();
    if (out.size() > dstCapacity) return 0;
    memcpy(dst, out.data(), out.size());
    return out.size();
}

} // namespace xq
