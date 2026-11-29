#pragma once

#include "chess.h"

namespace xq {

// Board-square mask (not a piece-type mask). Both operands of an intersection
// must use the same board orientation and the same moment in the move pair.
struct ChaseTargets {
    uint64_t lo = 0, hi = 0;
    explicit operator bool() const { return (lo | hi) != 0; }
    void add(int sq) {
        if (sq < 64) lo |= uint64_t(1) << sq;
        else hi |= uint64_t(1) << (sq - 64);
    }
    bool contains(int sq) const {
        return sq < 64 ? (lo >> sq) & 1 : (hi >> (sq - 64)) & 1;
    }
    void intersect(ChaseTargets rhs) { lo &= rhs.lo; hi &= rhs.hi; }
    bool overlaps(ChaseTargets rhs) const { return ((lo & rhs.lo) | (hi & rhs.hi)) != 0; }
    ChaseTargets mirrored() const;
};

// A quiet move by the threatening side: squares of newly chased victims.
// A quiet move by the threatened side: squares of escaped victims *after*
// the move (the destination if the victim moved). Pass the board before move.
ChaseTargets new_chase_targets(const Board& before, uint32_t quiet);
ChaseTargets escaped_chase_targets(const Board& before, uint32_t quiet);

// Generate legal quiet moves of `side` (when not in check) that stop at least
// one opponent chase threat (matching 18.2's FUN_140037c30 + FUN_1400395c0).
int gen_chase_escape_candidates(const Board& before, int side, uint32_t* out, int cap);

// Fast helpers when caller already extracted opponent capture pairs (from, to)
// and legal quiet moves of `side` directly from RetroLayout::Position.
bool has_chase_capture_on(const Board& before, int attackerSq, int victimSq);
int gen_chase_escape_candidates_fast(const Board& before,
                                     const uint32_t* oppChaseCaps, int nOppChase,
                                     const uint32_t* legalQuiet, int nQuiet,
                                     uint32_t* out, int cap);

// True if playing `move` on `before` leaves the opponent's general in check.
bool gives_check(const Board& before, uint32_t move);

} // namespace xq
