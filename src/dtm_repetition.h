#pragma once

#include "chase.h"
#include <algorithm>
#include <functional>

namespace xq {

struct TableCtx;

// Provisional DTM words include a fixed WDL bit and four orthogonal
// repetition flags. These flags must survive pruning before refinement.
constexpr uint16_t kDtmPly = 0x07ff;
constexpr uint16_t kDtmWin = 0x0800;
constexpr uint16_t kDtmChasing = 0x1000;
constexpr uint16_t kDtmEscaping = 0x2000;
constexpr uint16_t kDtmChecking = 0x4000;
constexpr uint16_t kDtmEvadingCheck = 0x8000;

struct DtmReply {
    uint32_t move;
    uint16_t word;
};

using DtmQuietLookup = std::function<uint16_t(const Board&, int side)>;
using DtmCaptureLookup = std::function<uint16_t(uint8_t captured, int side, const Board&)>;

// Apply the final ply rules to the longest (loss) / shortest (win) quiet
// continuations. Capture caps and monotone updates are applied by the driver.
unsigned dtm_loss_candidate(const Board&, uint16_t parent, const DtmReply*, unsigned count);
unsigned dtm_win_candidate(const Board&, int side, uint16_t parent, const DtmReply*,
                           unsigned count, bool thinkDoubleChase, bool hasWinningCapture,
                           const DtmQuietLookup&);

// Fast loss candidate helper when the caller already computed `longest` and
// collected all tied-longest quiet replies (`(word & kDtmPly) == longest`).
inline unsigned dtm_loss_candidate_ties(const Board& b, uint16_t parent, unsigned longest,
                                        const uint32_t* tieMoves, const uint64_t* tieWords,
                                        unsigned tieCount) {
    if (!longest || longest + 1 <= (parent & kDtmPly)) return longest;
    if (!(parent & (kDtmChecking | kDtmChasing))) return longest + 1;
    bool hasCheck = false, hasChase = false;
    ChaseTargets common;
    for (unsigned i = 0; i < tieCount; ++i) {
        const uint16_t child = (uint16_t)tieWords[i];
        if ((parent & kDtmChecking) && (child & kDtmEvadingCheck)) {
            if (hasChase) return longest + 1;
            hasCheck = true;
        } else {
            if (hasCheck || !((parent & kDtmChasing) && (child & kDtmEscaping))) return longest + 1;
            const auto target = new_chase_targets(b, tieMoves[i]);
            if (!hasChase) common = target;
            else common.intersect(target);
            if (!common) return longest + 1;
            hasChase = true;
        }
    }
    return longest;
}

// Templated zero-overhead win candidate helper with lazy hasNonCounter computation
// and caller-supplied incremental double-chase continuation check.
template<class DoubleChaseFn>
inline unsigned dtm_win_candidate_fast(const Board& b, uint16_t parent, const DtmReply* moves,
                                       unsigned n, bool thinkDoubleChase, bool hasWinningCapture,
                                       DoubleChaseFn&& doubleChaseContinues) {
    if (!n) return 0;
    unsigned shortest = kDtmPly + 1;
    for (unsigned i = 0; i < n; ++i) shortest = std::min(shortest, unsigned(moves[i].word & kDtmPly));
    if (shortest + 1 <= (parent & kDtmPly)) return shortest;
    if (!(parent & (kDtmEvadingCheck | kDtmEscaping))) return shortest + 1;
    bool hasNonCounter = hasWinningCapture;
    bool computedNonCounter = hasWinningCapture;
    auto check_non_counter = [&]() -> bool {
        if (!computedNonCounter) {
            computedNonCounter = true;
            for (unsigned j = 0; j < n; ++j) {
                if (!(moves[j].word & kDtmEscaping) || !new_chase_targets(b, moves[j].move)) {
                    hasNonCounter = true;
                    break;
                }
            }
        }
        return hasNonCounter;
    };
    for (unsigned i = 0; i < n; ++i) {
        const auto child = moves[i].word;
        if ((child & kDtmPly) != shortest) continue;
        if ((parent & kDtmEvadingCheck) && (child & kDtmChecking)) return shortest;
        if (!(parent & kDtmEscaping) || !(child & kDtmChasing) || !escaped_chase_targets(b, moves[i].move)) continue;
        if (!thinkDoubleChase || !(parent & kDtmChasing) || !(child & kDtmEscaping) || !check_non_counter())
            return shortest;
        const auto chased = new_chase_targets(b, moves[i].move);
        if (!chased || !doubleChaseContinues(moves[i].move, chased)) return shortest;
    }
    return shortest + 1;
}

// Refine provisional DTM in place, without recomputing WDL or chase marks.
// tc.dtm keeps repetition flags so callers can verify the phase independently.
// The capture lookup reads *smaller* DTM tables only.
bool refine_repetition_dtm(TableCtx&, bool thinkDoubleChase, const DtmCaptureLookup&);

} // namespace xq
