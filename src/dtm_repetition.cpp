#include "dtm_repetition.h"
#include <algorithm>

namespace xq {
namespace {

bool decisive(uint16_t word) {
    return word < 0xfffe && (word & kDtmPly) != 0;
}

bool paired(uint16_t parent, uint16_t child, uint16_t from, uint16_t to) {
    return (parent & from) && (child & to);
}

// Keep all boards in the original orientation for the whole move sequence.
// The lookup may reflect the board to index it, but square masks never do.
// For each longest paired counter-chase, the best next replies must all be
// double-chase positions and each must chase a piece that just escaped.
bool double_chase_continues(const Board& b, int side, uint32_t escape,
                            const DtmQuietLookup& lookup,
                            const ChaseTargets chased) {
    Board loss = b;
    loss.make(escape);
    uint32_t moves[256];
    DtmReply counters[256];
    unsigned longest = 0, count = 0;
    const int n = loss.gen_legal(side ^ 1, moves, 256);
    for (int i = 0; i < n; ++i) {
        if (loss.sq[move_to(moves[i])]) continue;
        loss.make(moves[i]);
        const auto word = lookup(loss, side);
        loss.unmake(moves[i], 0);
        if (!decisive(word) || !(word & kDtmWin)) continue;
        const auto d = unsigned(word & kDtmPly);
        if (d > longest) { longest = d; count = 0; }
        const auto both = kDtmChasing | kDtmEscaping;
        if (d == longest && (word & both) == both) counters[count++] = {moves[i], word};
    }
    for (unsigned i = 0; i < count; ++i) {
        const auto reply = counters[i].move;
        const auto escaped = escaped_chase_targets(loss, reply);
        if (!chased.overlaps(escaped)) continue;
        Board win = loss;
        win.make(reply);
        unsigned shortest = kDtmPly + 1, matches = 0, ties = 0;
        const int m = win.gen_legal(side, moves, 256);
        for (int j = 0; j < m; ++j) {
            if (win.sq[move_to(moves[j])]) continue;
            win.make(moves[j]);
            const auto word = lookup(win, side ^ 1);
            win.unmake(moves[j], 0);
            if (!decisive(word) || (word & kDtmWin)) continue;
            const auto d = unsigned(word & kDtmPly);
            if (d > shortest) continue;
            if (d < shortest) { shortest = d; matches = ties = 0; }
            ++ties;
            const auto both = kDtmChasing | kDtmEscaping;
            if ((word & both) == both && escaped.overlaps(new_chase_targets(win, moves[j]))) ++matches;
        }
        if (shortest <= longest && ties && ties == matches) return true;
    }
    return false;
}

} // namespace

unsigned dtm_loss_candidate(const Board& b, uint16_t parent, const DtmReply* moves, unsigned n) {
    unsigned longest = 0;
    for (unsigned i = 0; i < n; ++i) longest = std::max(longest, unsigned(moves[i].word & kDtmPly));
    if (!longest || longest + 1 <= (parent & kDtmPly)) return longest;
    bool hasCheck = false, hasChase = false;
    ChaseTargets common;
    for (unsigned i = 0; i < n; ++i) {
        const auto child = moves[i].word;
        if ((child & kDtmPly) != longest) continue;
        if (paired(parent, child, kDtmChecking, kDtmEvadingCheck)) {
            if (hasChase) return longest + 1;
            hasCheck = true;
        } else {
            if (hasCheck || !paired(parent, child, kDtmChasing, kDtmEscaping)) return longest + 1;
            const auto target = new_chase_targets(b, moves[i].move);
            if (!hasChase) common = target;
            else common.intersect(target);
            if (!common) return longest + 1;
            hasChase = true;
        }
    }
    return longest;
}

unsigned dtm_win_candidate(const Board& b, int side, uint16_t parent, const DtmReply* moves,
                           unsigned n, bool thinkDoubleChase, bool hasWinningCapture,
                           const DtmQuietLookup& lookup) {
    unsigned shortest = kDtmPly + 1;
    for (unsigned i = 0; i < n; ++i) shortest = std::min(shortest, unsigned(moves[i].word & kDtmPly));
    if (!n) return 0;
    if (shortest + 1 <= (parent & kDtmPly)) return shortest;
    bool hasNonCounter = hasWinningCapture;
    if (thinkDoubleChase && (parent & kDtmChasing) && !hasNonCounter) {
        for (unsigned i = 0; i < n && !hasNonCounter; ++i)
            hasNonCounter = !(moves[i].word & kDtmEscaping) || !new_chase_targets(b, moves[i].move);
    }
    for (unsigned i = 0; i < n; ++i) {
        const auto child = moves[i].word;
        if ((child & kDtmPly) != shortest) continue;
        if (paired(parent, child, kDtmEvadingCheck, kDtmChecking)) return shortest;
        if (!paired(parent, child, kDtmEscaping, kDtmChasing) || !escaped_chase_targets(b, moves[i].move)) continue;
        if (!thinkDoubleChase || !hasNonCounter || !(parent & kDtmChasing) || !(child & kDtmEscaping))
            return shortest;
        const auto chased = new_chase_targets(b, moves[i].move);
        if (!chased || !double_chase_continues(b, side, moves[i].move, lookup, chased)) return shortest;
    }
    // A shortest escape which can only continue the double chase doesn't
    // waive the ply when a non-counter-chase alternative exists.
    return shortest + 1;
}

} // namespace xq
