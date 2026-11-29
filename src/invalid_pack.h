// invalid_pack.h - Don't-care (illegal position & tail-padding) compression
// packing for .lzw (P0 constant stream + byte-aligned smoothing, P1 stride-aware
// LZ match continuation + block-level best-of-2) and optional .lzdtc/.lzdtm
// (P2 --pack-invalid u16 stride + forward continuation).
#pragma once
#include "container.h"
#include "rank.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace xq {

// ---------------------------------------------------------------------------
// P0: Constant-stream detection for .lzw from pre-fill StatBlock
// Returns 0 (all draw / no legal), 1 (all loss), 2 (all win), or -1 (mixed).
// ---------------------------------------------------------------------------
inline int8_t wdl_constant_from_stats(const StatBlock& st, unsigned s) {
    const uint64_t lw = st.longwinCount[s];
    const uint64_t nm = st.normalCount[s];
    const uint64_t zr = st.zeroCount[s];
    if (lw == 0 && nm == 0) return 0;
    if (lw > 0 && nm == 0 && zr == 0) return 2;
    if (nm > 0 && lw == 0 && zr == 0) return 1;
    return -1;
}

// Lookup table: given a 4-bit validity nibble (bit k = 1 iff slot k is legal),
// returns the OR mask setting illegal 2-bit lanes to 3 (0b11 = don't-care).
inline uint8_t wdl_invalid_or_mask(uint8_t validNibble4) {
    static constexpr uint8_t kLut[16] = {
        0xFF, 0xFC, 0xF3, 0xF0, 0xCF, 0xCC, 0xC3, 0xC0,
        0x3F, 0x3C, 0x33, 0x30, 0x0F, 0x0C, 0x03, 0x00
    };
    return kLut[validNibble4 & 0xFu];
}

// Strip reserved 0b11 don't-care lanes back to 0b00 (used for --dump-wdl).
inline uint8_t strip_wdl_dontcare(uint8_t b) {
    const uint8_t is3 = (uint8_t)((b & 0x55u) & ((b >> 1) & 0x55u));
    const uint8_t mask = (uint8_t)(is3 | (is3 << 1));
    return (uint8_t)(b & ~mask);
}

// Apply validity bitmap bits to a 2-bit packed WDL block `dst[0..bytes)` covering
// positions `[basePos, basePos + bytes*4)` (clamped to `totalPositions`).
// Sets every illegal slot and every tail-padding slot (>= totalPositions) to 0b11.
inline void mark_wdl_block_dontcare(uint8_t* dst, size_t bytes,
                                    const uint8_t* validBm,
                                    uint64_t basePos, uint64_t totalPositions) {
    // basePos is always a multiple of 65536*4 = 262144 (multiple of 8 bits!)
    const uint64_t baseVByte = basePos >> 3;
    for (size_t j = 0; j < bytes; ++j) {
        const uint8_t vb = validBm[baseVByte + (j >> 1)];
        const uint8_t nib = (j & 1u) ? (uint8_t)(vb >> 4) : (uint8_t)(vb & 0xFu);
        dst[j] |= wdl_invalid_or_mask(nib);
    }
    const uint64_t blockEnd = basePos + uint64_t(bytes) * 4ull;
    if (blockEnd > totalPositions && bytes > 0) {
        const uint64_t remSlots = totalPositions - (basePos + uint64_t(bytes - 1) * 4ull);
        if (remSlots < 4) {
            const uint8_t validTail = (uint8_t)((1u << remSlots) - 1u);
            dst[bytes - 1] |= wdl_invalid_or_mask(validTail);
        }
    }
}

// Compute natural mixed-radix byte strides for .lzw (4 slots = 1 byte, max 64 KiB block).
inline std::vector<size_t> compute_wdl_byte_strides(const RankConfig& cfg) {
    std::vector<size_t> out;
    auto add = [&](uint64_t d) {
        if (d >= 2 && d < 0x10000ull) out.push_back((size_t)d);
    };
    auto gcd64 = [](uint64_t a, uint64_t b) {
        while (b) { uint64_t t = a % b; a = b; b = t; }
        return a;
    };
    // Lowest active group rank-shift period (9 squares/rank for single R/N/C/P)
    if (cfg.activeGroupCount > 0) {
        const uint8_t g0 = cfg.activeGroups[0];
        if (cfg.desc[g0] && cfg.desc[g0]->pieceCount == 1 &&
            (cfg.desc[g0]->validCount == 90 || cfg.desc[g0]->validCount == 55)) {
            add(9); // lcm(9, 4) / 4 = 9 bytes (36 slots = 4 ranks)
        }
    }
    for (uint8_t k = 1; k < cfg.activeGroupCount; ++k) {
        const uint8_t g = cfg.activeGroups[k];
        const uint64_t s = cfg.stride[g];
        if (s <= 1) continue;
        // Exact byte-aligned period = lcm(s, 4) / 4
        const uint64_t d = (s / gcd64(s, 4ull));
        add(d);
        if ((s & 3ull) != 0) add(d * 2ull);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.size() > 8) out.resize(8);
    return out;
}

// Compute natural mixed-radix u16-slot strides for .lzdtc/.lzdtm (max 524,288 words/block).
inline std::vector<size_t> compute_u16_strides(const RankConfig& cfg) {
    std::vector<size_t> out;
    auto add = [&](uint64_t d) {
        if (d >= 2 && d < 0x80000ull) out.push_back((size_t)d);
    };
    if (cfg.activeGroupCount > 0) {
        const uint8_t g0 = cfg.activeGroups[0];
        if (cfg.desc[g0] && cfg.desc[g0]->pieceCount == 1 &&
            (cfg.desc[g0]->validCount == 90 || cfg.desc[g0]->validCount == 55)) {
            add(9);
        }
    }
    for (uint8_t k = 1; k < cfg.activeGroupCount; ++k) {
        const uint8_t g = cfg.activeGroups[k];
        add(cfg.stride[g]);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.size() > 8) out.resize(8);
    return out;
}

// ---------------------------------------------------------------------------
// P0: Byte-aligned local smoothing for a 2-bit packed WDL block (`in` has 0b11
// on every illegal / padding slot). Writes clean packed bytes to `outA`.
// Returns true if the block contained at least one don't-care slot.
// ---------------------------------------------------------------------------
inline bool smooth_wdl_block_byte_aligned(const uint8_t* in, size_t len, uint8_t* outA) {
    bool anyDc = false;
    for (size_t j = 0; j < len; ++j) {
        const uint8_t b = in[j];
        if ((b & 0x55u) & ((b >> 1) & 0x55u)) { anyDc = true; break; }
    }
    if (!anyDc) {
        std::memcpy(outA, in, len);
        return false;
    }

    const size_t nSlots = len * 4;
    auto get_slot = [&](size_t s) -> uint8_t {
        return (uint8_t)((in[s >> 2] >> ((s & 3u) * 2u)) & 3u);
    };
    std::memcpy(outA, in, len);
    auto set_slot = [&](size_t s, uint8_t v) {
        const unsigned sh = (unsigned)((s & 3u) * 2u);
        outA[s >> 2] = (uint8_t)((outA[s >> 2] & ~(3u << sh)) | (v << sh));
    };

    // Find first legal slot in block
    size_t firstLegal = 0;
    while (firstLegal < nSlots && get_slot(firstLegal) == 3u) ++firstLegal;
    if (firstLegal == nSlots) {
        std::memset(outA, 0, len);
        return true;
    }

    // Fill leading illegal run [0, firstLegal) with first legal value
    const uint8_t firstVal = get_slot(firstLegal);
    for (size_t s = 0; s < firstLegal; ++s) set_slot(s, firstVal);

    // Fill every subsequent illegal run [a, b]
    size_t pos = firstLegal;
    while (pos < nSlots) {
        while (pos < nSlots && get_slot(pos) != 3u) ++pos;
        if (pos >= nSlots) break;
        const size_t a = pos;
        const uint8_t leftVal = get_slot(a - 1);
        while (pos < nSlots && get_slot(pos) == 3u) ++pos;
        const size_t bEnd = pos; // exclusive

        if (bEnd >= nSlots) {
            for (size_t s = a; s < bEnd; ++s) set_slot(s, leftVal);
            break;
        }
        const uint8_t rightVal = get_slot(bEnd);
        if (leftVal == rightVal) {
            for (size_t s = a; s < bEnd; ++s) set_slot(s, leftVal);
        } else if (rightVal == 0u) {
            // Transitioning from non-zero (1/2) into draw (0): prefer filling the gap
            // with 0 instead of smearing rare win/loss islands across long illegal runs.
            // Join at byte boundary cUp = (a + 3) & ~3 (or a if inside one byte).
            const size_t cUp = (a + 3u) & ~size_t(3u);
            size_t split = a;
            if (cUp <= bEnd) {
                // Only finish the partial byte with leftVal if it has >= 2 leftVal slots
                const size_t byteIdx = a >> 2;
                int cntL = 0;
                for (size_t k = 0; k < 4; ++k)
                    if (get_slot(byteIdx * 4 + k) == leftVal) ++cntL;
                split = (cntL >= 2) ? cUp : a;
            }
            for (size_t s = a; s < split; ++s) set_slot(s, leftVal);
            for (size_t s = split; s < bEnd; ++s) set_slot(s, 0u);
        } else {
            // Byte-aligned split point `c` in [a, bEnd] to avoid mixed-color bytes.
            // Prefer cDown = bEnd & ~3 (keeps 0 runs intact when leftVal == 0, and
            // avoids smearing sparse rightVal islands backwards).
            const size_t cDown = bEnd & ~size_t(3u);
            size_t split = bEnd;
            if (cDown >= a) {
                split = cDown;
            } else {
                const size_t byteIdx = a >> 2;
                int cntL = 0, cntR = 0;
                for (size_t k = 0; k < 4; ++k) {
                    const uint8_t v = get_slot(byteIdx * 4 + k);
                    if (v == leftVal) ++cntL;
                    else if (v == rightVal) ++cntR;
                }
                split = (cntR > cntL) ? a : bEnd;
            }
            for (size_t s = a; s < split; ++s) set_slot(s, leftVal);
            for (size_t s = split; s < bEnd; ++s) set_slot(s, rightVal);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// P0z: Pure zero-fill baseline: replace every 0b11 don't-care slot with 0b00.
// Optimal on draw-dominated sparse tables where bridging non-zero islands hurts.
// ---------------------------------------------------------------------------
inline void smooth_wdl_block_zero_fill(const uint8_t* in, size_t len, uint8_t* outZ) {
    for (size_t j = 0; j < len; ++j) {
        const uint8_t b = in[j];
        const uint8_t dc = (uint8_t)((b & 0x55u) & ((b >> 1) & 0x55u));
        outZ[j] = (uint8_t)(b & ~(dc * 3u));
    }
}

// ---------------------------------------------------------------------------
// P0b: Pure carry-forward smoothing (18.2-style baseline): every illegal slot
// copies the immediately preceding legal slot (leading illegal slots copy the
// first legal slot). Used as a zero-regression block candidate alongside P0/P1.
// ---------------------------------------------------------------------------
inline void smooth_wdl_block_carry_forward(const uint8_t* in, size_t len, uint8_t* outC) {
    const size_t nSlots = len * 4;
    auto get_slot = [&](size_t s) -> uint8_t {
        return (uint8_t)((in[s >> 2] >> ((s & 3u) * 2u)) & 3u);
    };
    size_t firstLegal = 0;
    while (firstLegal < nSlots && get_slot(firstLegal) == 3u) ++firstLegal;
    if (firstLegal == nSlots) {
        std::memset(outC, 0, len);
        return;
    }
    uint8_t cur = get_slot(firstLegal);
    for (size_t j = 0; j < len; ++j) {
        const uint8_t b = in[j];
        if (((b & 0x55u) & ((b >> 1) & 0x55u)) == 0) {
            outC[j] = b;
            cur = (uint8_t)((b >> 6) & 3u);
            continue;
        }
        uint8_t res = 0;
        for (unsigned lane = 0; lane < 4; ++lane) {
            const uint8_t v = (uint8_t)((b >> (lane * 2u)) & 3u);
            if (v != 3u) cur = v;
            res |= (uint8_t)(cur << (lane * 2u));
        }
        outC[j] = res;
    }
}

// ---------------------------------------------------------------------------
// Extract top frequent LZ4 match offsets (weighted by matched bytes) from a
// compressed raw LZ4 block and merge them with static table strides.
// Discovers real 2D/composite board periods (e.g., 81, 405, 945, 9162) that
// static group strides miss, in ~5-10 microseconds per 64 KiB block.
// ---------------------------------------------------------------------------
inline void extract_merged_lz4_strides(const uint8_t* comp, size_t compLen,
                                       const std::vector<size_t>& baseStrides,
                                       std::vector<size_t>& mergedOut) {
    struct OffWeight { uint16_t off; uint32_t bytes; };
    // Small stack-friendly array for top offsets (avoid heap allocs on hot path).
    std::vector<OffWeight> counts;
    counts.reserve(128);
    size_t i = 0;
    size_t outPos = 0;
    while (i < compLen) {
        const uint8_t tok = comp[i++];
        size_t lit = tok >> 4;
        if (lit == 15) {
            while (i < compLen) {
                const uint8_t b = comp[i++];
                lit += b;
                if (b != 255) break;
            }
        }
        i += lit;
        outPos += lit;
        if (i + 2 > compLen) break;
        const uint16_t off = (uint16_t)(comp[i] | (uint16_t(comp[i + 1]) << 8));
        i += 2;
        size_t mlen = (tok & 15u) + 4u;
        if ((tok & 15u) == 15u) {
            while (i < compLen) {
                const uint8_t b = comp[i++];
                mlen += b;
                if (b != 255) break;
            }
        }
        // Only record intra-block stride offsets (skip external-dict back-refs where off > outPos).
        if (off >= 2 && off <= outPos) {
            bool found = false;
            for (auto& ow : counts) {
                if (ow.off == off) { ow.bytes += (uint32_t)mlen; found = true; break; }
            }
            if (!found && counts.size() < 256) {
                counts.push_back({off, (uint32_t)mlen});
            }
        }
        outPos += mlen;
    }
    std::sort(counts.begin(), counts.end(), [](const OffWeight& a, const OffWeight& b) {
        if (a.bytes != b.bytes) return a.bytes > b.bytes;
        return a.off < b.off;
    });

    mergedOut.clear();
    const size_t take = std::min<size_t>(counts.size(), 8);
    for (size_t k = 0; k < take; ++k) mergedOut.push_back(counts[k].off);
    for (size_t d : baseStrides) {
        if (mergedOut.size() >= 12) break;
        if (std::find(mergedOut.begin(), mergedOut.end(), d) == mergedOut.end())
            mergedOut.push_back(d);
    }
}

// ---------------------------------------------------------------------------
// P1: Stride-aware LZ match continuation for a 2-bit packed WDL block.
// Uses `in` (0b11 = don't-care), `fallback` (best base candidate), and `strides`
// (merged block-discovered LZ4 offsets + table strides) to produce `outB` where
// don't-care slots actively extend LZ4 matches across illegal holes.
// ---------------------------------------------------------------------------
inline void smooth_wdl_block_stride_lz(const uint8_t* in, const uint8_t* fallback,
                                       size_t len, const std::vector<size_t>& strides,
                                       uint8_t* outB, uint8_t* legalMaskScratch) {
    for (size_t j = 0; j < len; ++j) {
        const uint8_t b = in[j];
        const uint8_t is3 = (uint8_t)((b & 0x55u) & ((b >> 1) & 0x55u));
        legalMaskScratch[j] = (uint8_t)~(is3 | (is3 << 1));
    }

    size_t activeOff = 0;
    for (size_t j = 0; j < len; ++j) {
        const uint8_t lm = legalMaskScratch[j];
        if (lm == 0xFFu) {
            const uint8_t v = in[j];
            outB[j] = v;
            if (activeOff > 0 && (j < activeOff || outB[j - activeOff] != v))
                activeOff = 0;
            if (activeOff == 0 && j > 0) {
                if (outB[j - 1] == v) {
                    activeOff = 1;
                } else {
                    for (size_t d : strides) {
                        if (j >= d + 1 && outB[j - d] == v && outB[j - 1 - d] == outB[j - 1]) {
                            activeOff = d;
                            break;
                        }
                    }
                }
            }
            continue;
        }

        const uint8_t v = in[j];
        // Priority 1: continue an active multi-byte stride LZ match (offset > 1)
        if (activeOff > 1 && j >= activeOff && (((outB[j - activeOff] ^ v) & lm) == 0)) {
            outB[j] = outB[j - activeOff];
            continue;
        }
        // Priority 2: continue RLE (offset=1) when it extends into next byte too
        if (j > 0 && (((outB[j - 1] ^ v) & lm) == 0)) {
            const bool rleNextOk = (j + 1 < len) && (((outB[j - 1] ^ in[j + 1]) & legalMaskScratch[j + 1]) == 0);
            if (rleNextOk || strides.empty()) {
                outB[j] = outB[j - 1];
                activeOff = 1;
                continue;
            }
        }
        // Priority 3: search discovered + table strides maximizing forward compatible run (up to 16 bytes)
        size_t bestD = 0;
        int bestRun = 2; // require >= 3 compatible bytes (near LZ4 minmatch=4)
        for (size_t d : strides) {
            if (j < d) continue;
            if (((outB[j - d] ^ v) & lm) != 0) continue;
            const size_t maxLook = std::min<size_t>({size_t(16), d, len - j});
            int run = 1;
            while ((size_t)run < maxLook &&
                   (((outB[j + (size_t)run - d] ^ in[j + (size_t)run]) & legalMaskScratch[j + (size_t)run]) == 0)) {
                ++run;
            }
            if (run > bestRun) { bestRun = run; bestD = d; }
        }
        if (bestD > 0) {
            outB[j] = outB[j - bestD];
            activeOff = bestD;
            continue;
        }
        // Priority 2b: fallback to offset=1 if compatible
        if (j > 0 && (((outB[j - 1] ^ v) & lm) == 0)) {
            outB[j] = outB[j - 1];
            activeOff = 1;
            continue;
        }
        // Priority 4: best base candidate fallback
        outB[j] = fallback[j];
        activeOff = 0;
    }
}

// ---------------------------------------------------------------------------
// P2: Optional don't-care packing for a 1 MiB .lzdtc/.lzdtm block (uint16_t).
// `validBits` has bit `i` = 1 iff word `i` is legal (size ceil(nWords/8)).
// Modifies ONLY illegal words in-place; legal words are untouched.
// Uses conservative bridge + verified-stride copy (never smears arbitrary
// non-zero values into unmatched illegal runs, keeping 0 where unmatched)
// and is paired with block-level best-of-2 selection against 0-fill in LZMA.
// Returns true if at least one illegal word was changed to a non-zero value.
// ---------------------------------------------------------------------------
inline bool pack_u16_block_invalid(uint16_t* w, size_t nWords,
                                   const uint8_t* validBits,
                                   const std::vector<size_t>& strides) {
    auto is_valid = [&](size_t i) -> bool {
        return ((validBits[i >> 3] >> (i & 7u)) & 1u) != 0;
    };

    bool changed = false;
    size_t i = 0;
    while (i < nWords) {
        while (i < nWords && is_valid(i)) ++i;
        if (i >= nWords) break;
        const size_t a = i;
        while (i < nWords && !is_valid(i)) ++i;
        const size_t bEnd = i; // exclusive, illegal run is [a, bEnd)

        const bool hasL = (a > 0);
        const bool hasR = (bEnd < nWords);
        const uint16_t leftVal = hasL ? w[a - 1] : 0u;
        const uint16_t rightVal = hasR ? w[bEnd] : 0u;

        // 1) Verified stride match: prefer copying w[k - d] if stride `d` matches
        //    adjacent legal words on left and/or right of the illegal hole.
        size_t bestD = 0;
        int bestScore = 0;
        for (size_t d : strides) {
            if (a < d) continue;
            int score = 0;
            if (hasL && a >= d + 1 && w[a - 1] == w[a - 1 - d]) {
                ++score;
                if (a >= d + 2 && is_valid(a - 2) && w[a - 2] == w[a - 2 - d]) ++score;
            }
            if (hasR && w[bEnd] == w[bEnd - d]) {
                ++score;
                if (bEnd + 1 < nWords && is_valid(bEnd + 1) && w[bEnd + 1] == w[bEnd + 1 - d]) ++score;
            }
            if (score > bestScore) { bestScore = score; bestD = d; }
        }

        if (bestD > 0 && bestScore >= 2) {
            for (size_t k = a; k < bEnd; ++k) {
                const uint16_t v = w[k - bestD];
                if (v != w[k]) { w[k] = v; changed = true; }
            }
            continue;
        }

        // 2) Exact uniform bridge (leftVal == rightVal): extends RLE cleanly!
        if (hasL && hasR && leftVal == rightVal) {
            if (leftVal != 0) {
                for (size_t k = a; k < bEnd; ++k) w[k] = leftVal;
                changed = true;
            }
            continue;
        }

        // 3) Single-side verified stride match (score == 1) when short hole (<= 4 words)
        if (bestD > 0 && (bEnd - a) <= 4) {
            for (size_t k = a; k < bEnd; ++k) {
                const uint16_t v = w[k - bestD];
                if (v != w[k]) { w[k] = v; changed = true; }
            }
            continue;
        }
        // 4) Otherwise keep 0 (optimal for LZMA high-probability zero model)
    }
    return changed;
}

} // namespace xq
