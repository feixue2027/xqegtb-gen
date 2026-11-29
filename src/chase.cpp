#include "chase.h"
#include "thread_pool.h"
#include <cstdlib>
#include <cstring>

namespace xq {
namespace {

struct RevKnightTable {
    struct Entry { uint8_t from, leg; };
    Entry e[90][8];
    uint8_t cnt[90];

    RevKnightTable() {
        static const int kND[8][2] = {
            {-2,-1},{-2,1},{2,-1},{2,1},{-1,-2},{1,-2},{-1,2},{1,2}};
        for (int sq = 0; sq < 90; ++sq) {
            const int r = rank_of(sq), f = file_of(sq);
            uint8_t n = 0;
            for (const auto& dd : kND) {
                const int xr = r + dd[0], xf = f + dd[1];
                if (xr < 0 || xr > 9 || xf < 0 || xf > 8) continue;
                const int lr = xr + (dd[0] == -2 ? 1 : dd[0] == 2 ? -1 : 0);
                const int lf = xf + (dd[1] == -2 ? 1 : dd[1] == 2 ? -1 : 0);
                e[sq][n].from = (uint8_t)(xr * 9 + xf);
                e[sq][n].leg = (uint8_t)(lr * 9 + lf);
                ++n;
            }
            cnt[sq] = n;
        }
    }
};

inline const RevKnightTable& rev_knight() {
    static const RevKnightTable t;
    return t;
}

inline bool aligned(int from, int to) {
    return rank_of(from) == rank_of(to) || file_of(from) == file_of(to);
}

inline bool same_axis(int a, int b, int c, int d) {
    if (rank_of(a) == rank_of(b)) return rank_of(c) == rank_of(d);
    return file_of(a) == file_of(b) && file_of(c) == file_of(d);
}

inline int blockers(const Board& b, int from, int to) {
    if (!aligned(from, to) || from == to) return -1;
    const int stride = rank_of(from) == rank_of(to) ? 1 : 9;
    const int step = from < to ? stride : -stride;
    int n = 0;
    for (int i = from + step; i != to; i += step) n += b.sq[i] != 0;
    return n;
}

inline bool attacks(const Board& b, int from, int to) {
    const uint8_t pc = b.sq[from];
    if (!pc || from == to) return false;
    const int side = side_of(pc);
    const auto& g = geo();
    const int dr = std::abs(rank_of(from) - rank_of(to));
    const int df = std::abs(file_of(from) - file_of(to));
    switch (piece_type(pc)) {
    case PT_K:
        if (dr + df == 1 && g.inPalace[side][to]) return true;
        return b.sq[to] == make_piece(side ^ 1, PT_K) && file_of(from) == file_of(to) && blockers(b, from, to) == 0;
    case PT_R: return blockers(b, from, to) == 0;
    case PT_C: return blockers(b, from, to) == 1;
    case PT_N:
        for (int i = 0; i < g.knightCount[from]; ++i)
            if (g.knight[from][i].to == to) return !b.sq[g.knight[from][i].leg];
        return false;
    case PT_A: return dr == 1 && df == 1 && g.inPalace[side][to];
    case PT_B:
        return dr == 2 && df == 2 && g.bishopTargetOk[side][to] && !b.sq[(from + to) / 2];
    case PT_P:
        return g.pawnFwd[side][from] == to || (dr == 0 && df == 1 && g.pawnCrossed[side][from]);
    default: return false;
    }
}

// Fast king-check test (only rays for R/C/flying-K, reverse knights, and pawns;
// skips advisors/bishops/adjacent-king that can never check an enemy general).
inline bool is_in_check_fast(const Board& b, int side) {
    const int king = b.kingPos[side];
    if (king < 0) return false;
    const int bySide = side ^ 1;
    const Geo& g = geo();
    const uint8_t* sq = b.sq;

    // 1. Sliding rays: Rook / Flying-King (vertical) / Cannon behind screen.
    const uint8_t rookPc = make_piece(bySide, PT_R);
    const uint8_t cannonPc = make_piece(bySide, PT_C);
    const uint8_t kingPc = make_piece(bySide, PT_K);
    for (int d = 0; d < 4; ++d) {
        const int len = g.rayLen[king][d];
        const int* ray = g.ray[king][d];
        bool screen = false;
        for (int k = 0; k < len; ++k) {
            const uint8_t cap = sq[ray[k]];
            if (!cap) continue;
            if (!screen) {
                if (cap == rookPc) return true;
                if ((d & 1) == 0 && cap == kingPc) return true;
                screen = true;
            } else {
                if (cap == cannonPc) return true;
                break;
            }
        }
    }

    // 2. Reverse knights.
    const uint8_t knightPc = make_piece(bySide, PT_N);
    const auto& rk = rev_knight();
    const uint8_t kc = rk.cnt[king];
    for (uint8_t i = 0; i < kc; ++i) {
        if (sq[rk.e[king][i].from] == knightPc && !sq[rk.e[king][i].leg]) return true;
    }

    // 3. Pawns.
    const uint8_t pawnPc = make_piece(bySide, PT_P);
    if (bySide == kRed) {
        if (king >= 9 && sq[king - 9] == pawnPc) return true;
    } else {
        if (king + 9 < 90 && sq[king + 9] == pawnPc) return true;
    }
    const int f = file_of(king);
    if (f > 0 && sq[king - 1] == pawnPc && g.pawnCrossed[bySide][king - 1]) return true;
    if (f < 8 && sq[king + 1] == pawnPc && g.pawnCrossed[bySide][king + 1]) return true;
    return false;
}

// Enumerate all enemy pieces checking `king` in `b` (rays + reverse knights + pawns).
// Stops early if callback returns false.
template<class Fn>
inline bool for_each_check_attacker(const Board& b, int king, int bySide, Fn&& fn) {
    const Geo& g = geo();
    const uint8_t* sq = b.sq;

    const uint8_t rookPc = make_piece(bySide, PT_R);
    const uint8_t cannonPc = make_piece(bySide, PT_C);
    const uint8_t kingPc = make_piece(bySide, PT_K);
    for (int d = 0; d < 4; ++d) {
        const int len = g.rayLen[king][d];
        const int* ray = g.ray[king][d];
        bool screen = false;
        for (int k = 0; k < len; ++k) {
            const int s = ray[k];
            const uint8_t cap = sq[s];
            if (!cap) continue;
            if (!screen) {
                if (cap == rookPc || ((d & 1) == 0 && cap == kingPc)) {
                    if (!fn(s)) return false;
                }
                screen = true;
            } else {
                if (cap == cannonPc) {
                    if (!fn(s)) return false;
                }
                break;
            }
        }
    }

    const uint8_t knightPc = make_piece(bySide, PT_N);
    const auto& rk = rev_knight();
    const uint8_t kc = rk.cnt[king];
    for (uint8_t i = 0; i < kc; ++i) {
        const int s = rk.e[king][i].from;
        if (sq[s] == knightPc && !sq[rk.e[king][i].leg]) {
            if (!fn(s)) return false;
        }
    }

    const uint8_t pawnPc = make_piece(bySide, PT_P);
    if (bySide == kRed) {
        if (king >= 9 && sq[king - 9] == pawnPc && !fn(king - 9)) return false;
    } else {
        if (king + 9 < 90 && sq[king + 9] == pawnPc && !fn(king + 9)) return false;
    }
    const int f = file_of(king);
    if (f > 0 && sq[king - 1] == pawnPc && g.pawnCrossed[bySide][king - 1] && !fn(king - 1)) return false;
    if (f < 8 && sq[king + 1] == pawnPc && g.pawnCrossed[bySide][king + 1] && !fn(king + 1)) return false;
    return true;
}

// Enumerate all pieces of `bySide` that attack non-king square `target` in `b`.
// Stops early if callback returns false.
template<class Fn>
inline bool for_each_defender(const Board& b, int target, int bySide, Fn&& fn) {
    const Geo& g = geo();
    const uint8_t* sq = b.sq;

    // 1. Sliding rays: Rook (first) / Cannon (second).
    const uint8_t rookPc = make_piece(bySide, PT_R);
    const uint8_t cannonPc = make_piece(bySide, PT_C);
    for (int d = 0; d < 4; ++d) {
        const int len = g.rayLen[target][d];
        const int* ray = g.ray[target][d];
        bool screen = false;
        for (int k = 0; k < len; ++k) {
            const int s = ray[k];
            const uint8_t cap = sq[s];
            if (!cap) continue;
            if (!screen) {
                if (cap == rookPc && !fn(s)) return false;
                screen = true;
            } else {
                if (cap == cannonPc && !fn(s)) return false;
                break;
            }
        }
    }

    // 2. Reverse knights.
    const uint8_t knightPc = make_piece(bySide, PT_N);
    const auto& rk = rev_knight();
    const uint8_t kc = rk.cnt[target];
    for (uint8_t i = 0; i < kc; ++i) {
        const int s = rk.e[target][i].from;
        if (sq[s] == knightPc && !sq[rk.e[target][i].leg]) {
            if (!fn(s)) return false;
        }
    }

    // 3. Pawns.
    const uint8_t pawnPc = make_piece(bySide, PT_P);
    if (bySide == kRed) {
        if (target >= 9 && sq[target - 9] == pawnPc && !fn(target - 9)) return false;
    } else {
        if (target + 9 < 90 && sq[target + 9] == pawnPc && !fn(target + 9)) return false;
    }
    const int f = file_of(target);
    if (f > 0 && sq[target - 1] == pawnPc && g.pawnCrossed[bySide][target - 1] && !fn(target - 1)) return false;
    if (f < 8 && sq[target + 1] == pawnPc && g.pawnCrossed[bySide][target + 1] && !fn(target + 1)) return false;

    // 4. King & Advisors (only possible if target lies in bySide's palace).
    if (g.inPalace[bySide][target]) {
        const uint8_t kingPc = make_piece(bySide, PT_K);
        for (int i = 0; i < g.kingAdjCount[target]; ++i) {
            const int s = g.kingAdj[target][i];
            if (sq[s] == kingPc && !fn(s)) return false;
        }
        const uint8_t advisorPc = make_piece(bySide, PT_A);
        for (int i = 0; i < g.advisorAdjCount[target]; ++i) {
            const int s = g.advisorAdj[target][i];
            if (sq[s] == advisorPc && !fn(s)) return false;
        }
    }

    // 5. Bishops (only possible if target is a legal bishop square for bySide).
    if (g.bishopTargetOk[bySide][target]) {
        const uint8_t bishopPc = make_piece(bySide, PT_B);
        for (int i = 0; i < g.bishopCount[target]; ++i) {
            const int s = g.bishop[target][i].to;
            if (sq[s] == bishopPc && !sq[g.bishop[target][i].eye]) {
                if (!fn(s)) return false;
            }
        }
    }
    return true;
}

// A threat is pin-safe, even if its owner is not to move. When already in
// check a non-king hypothetical capture may leave the existing check in
// place, but must not uncover a new one. King captures and recaptures are
// fully legal moves instead.
bool pin_safe_capture(const Board& before, int from, int to, bool full) {
    const uint8_t pc = before.sq[from];
    const int side = side_of(pc);
    const int king = before.kingPos[side];

    // Fast geometric filter for non-king hypothetical captures (full == false):
    // Since `to` is already occupied and stays occupied, emptying `from` can
    // uncover a new check ONLY if `from` shares a rank/file with `king` or sits
    // on a diagonal knight-leg square (|dr|==1 && |df|==1) next to `king`.
    if (!full && piece_type(pc) != PT_K && before.sq[to] != 0 && king >= 0) {
        const int dr = std::abs(rank_of(from) - rank_of(king));
        const int df = std::abs(file_of(from) - file_of(king));
        if (dr != 0 && df != 0 && !(dr == 1 && df == 1)) return true;
    }

    Board after = before;
    after.make(make_move(from, to));
    if (full || piece_type(pc) == PT_K) return !is_in_check_fast(after, side);

    // Check only enemy pieces that actually attack `king` in `after` (zero 90-square scan!).
    return for_each_check_attacker(after, king, side ^ 1, [&](int sq) -> bool {
        return attacks(before, sq, king);
    });
}

// Chase-capture test when caller already knows `attacks(b, from, to)` is true.
bool chase_capture_known_attack(const Board& b, int from, int to) {
    const auto pc = b.sq[from], victim = b.sq[to];
    if (!pc || !victim || side_of(pc) == side_of(victim)) return false;
    const auto a = piece_type(pc), v = piece_type(victim);
    if (a == PT_K || a == PT_P || v == PT_K) return false;
    if (v == PT_P && !geo().pawnCrossed[side_of(victim)][to]) return false;
    if (!pin_safe_capture(b, from, to, false)) return false;
    // Taking a rook with a non-rook qualifies even if the rook is protected.
    // Otherwise test same-type mutual capture and legal defence.
    if (v == PT_R && a != PT_R) return true;
    if (v == a && (v == PT_R || v == PT_N || v == PT_C) &&
        attacks(b, to, from) && pin_safe_capture(b, to, from, false)) return false;
    Board taken = b;
    taken.make(make_move(from, to));
    const int defender = side_of(victim);
    return for_each_defender(taken, to, defender, [&](int sq) -> bool {
        return !pin_safe_capture(taken, sq, to, true);
    });
}

inline bool chase_capture(const Board& b, int from, int to) {
    const auto pc = b.sq[from], victim = b.sq[to];
    if (!pc || !victim || side_of(pc) == side_of(victim)) return false;
    const auto a = piece_type(pc), v = piece_type(victim);
    if (a == PT_K || a == PT_P || v == PT_K) return false;
    if (v == PT_P && !geo().pawnCrossed[side_of(victim)][to]) return false;
    if (!attacks(b, from, to)) return false;
    return chase_capture_known_attack(b, from, to);
}

// Fast SWAR occupied-square scanner: visits only the 2..7 non-empty squares on
// `b`, filters to non-king/non-pawn pieces of `side`, and emits ONLY captures
// of non-king enemy pieces (zero quiet moves generated, zero 90-square scan!).
template<class Emit>
inline void for_each_chase_candidate_capture(const Board& b, int side, Emit&& emit) {
    const Geo& g = geo();
    const uint8_t* sq = b.sq;

    auto process_piece = [&](int from, uint8_t pc) {
        if (side_of(pc) != side) return;
        const uint8_t t = piece_type(pc);
        switch (t) {
        case PT_R: {
            for (int d = 0; d < 4; ++d) {
                const int len = g.rayLen[from][d];
                const int* ray = g.ray[from][d];
                for (int k = 0; k < len; ++k) {
                    const int to = ray[k];
                    const uint8_t cap = sq[to];
                    if (!cap) continue;
                    if (side_of(cap) != side && piece_type(cap) != PT_K) emit(from, to);
                    break;
                }
            }
            break;
        }
        case PT_C: {
            for (int d = 0; d < 4; ++d) {
                const int len = g.rayLen[from][d];
                const int* ray = g.ray[from][d];
                bool jumped = false;
                for (int k = 0; k < len; ++k) {
                    const int to = ray[k];
                    const uint8_t cap = sq[to];
                    if (!cap) continue;
                    if (!jumped) {
                        jumped = true;
                    } else {
                        if (side_of(cap) != side && piece_type(cap) != PT_K) emit(from, to);
                        break;
                    }
                }
            }
            break;
        }
        case PT_N: {
            const int cnt = g.knightCount[from];
            const auto* ks = g.knight[from];
            for (int i = 0; i < cnt; ++i) {
                if (sq[ks[i].leg]) continue;
                const int to = ks[i].to;
                const uint8_t cap = sq[to];
                if (cap && side_of(cap) != side && piece_type(cap) != PT_K) emit(from, to);
            }
            break;
        }
        case PT_B: {
            const int cnt = g.bishopCount[from];
            const auto* bs = g.bishop[from];
            for (int i = 0; i < cnt; ++i) {
                const int to = bs[i].to;
                if (!g.bishopTargetOk[side][to] || sq[bs[i].eye]) continue;
                const uint8_t cap = sq[to];
                if (cap && side_of(cap) != side && piece_type(cap) != PT_K) emit(from, to);
            }
            break;
        }
        case PT_A: {
            const int cnt = g.advisorAdjCount[from];
            const int* adj = g.advisorAdj[from];
            for (int i = 0; i < cnt; ++i) {
                const int to = adj[i];
                const uint8_t cap = sq[to];
                if (cap && side_of(cap) != side && piece_type(cap) != PT_K) emit(from, to);
            }
            break;
        }
        default: break; // PT_K and PT_P can never chase
        }
    };

    for (int base = 0; base < 88; base += 8) {
        uint64_t w;
        std::memcpy(&w, sq + base, 8);
        if (!w) continue;
        while (w) {
            const unsigned bit = ctz64(w);
            const int s = base + (int)(bit >> 3);
            w &= ~(uint64_t(0xFFu) << (bit & ~7u));
            process_piece(s, sq[s]);
        }
    }
    if (sq[88]) process_piece(88, sq[88]);
    if (sq[89]) process_piece(89, sq[89]);
}

inline bool between(int pos, int from, int to) {
    return aligned(from, to) && same_axis(from, to, from, pos) &&
           ((from < pos && pos < to) || (to < pos && pos < from));
}

// A move that changes the capture path is a new threat, even when there
// was another capture of that victim on the old path (e.g. a cannon screen).
bool changes_path(uint32_t move, int attacker, int victim, int type) {
    const int from = move_from(move), to = move_to(move);
    if (aligned(attacker, victim)) {
        const bool oldOn = between(from, attacker, victim), newOn = between(to, attacker, victim);
        if (oldOn != newOn || (!same_axis(attacker, victim, from, to) && (oldOn || newOn))) return true;
    }
    if (type == PT_N) {
        const auto& g = geo();
        for (int k = 0; k < g.knightCount[attacker]; ++k) {
            const auto step = g.knight[attacker][k];
            if (step.to == victim && step.leg == from) return true;
        }
    }
    return type == PT_B && (attacker + victim) / 2 == from;
}

} // namespace

ChaseTargets ChaseTargets::mirrored() const {
    ChaseTargets r;
    uint64_t x = lo;
    while (x) {
        const unsigned s = ctz64(x);
        x &= x - 1;
        r.add(mirror_lr((int)s));
    }
    x = hi;
    while (x) {
        const unsigned s = ctz64(x);
        x &= x - 1;
        r.add(mirror_lr((int)(s + 64)));
    }
    return r;
}

ChaseTargets new_chase_targets(const Board& before, uint32_t quiet) {
    const int from = move_from(quiet), to = move_to(quiet);
    ChaseTargets result;
    if (from >= 90 || to >= 90 || !before.sq[from] || before.sq[to]) return result;
    Board after = before;
    after.make(quiet);
    const int side = side_of(before.sq[from]);
    for_each_chase_candidate_capture(after, side, [&](int a, int v) {
        if (!chase_capture_known_attack(after, a, v)) return;
        if (a == to) {
            if (!same_axis(from, to, a, v)) result.add(v);
        } else if (changes_path(quiet, a, v, piece_type(after.sq[a])) || !chase_capture(before, a, v)) {
            result.add(v);
        }
    });
    return result;
}

ChaseTargets escaped_chase_targets(const Board& before, uint32_t quiet) {
    const int from = move_from(quiet), to = move_to(quiet);
    ChaseTargets result;
    if (from >= 90 || to >= 90 || !before.sq[from] || before.sq[to]) return result;
    Board after = before;
    after.make(quiet);
    const int opp = side_of(before.sq[from]) ^ 1;
    for_each_chase_candidate_capture(before, opp, [&](int a, int v) {
        if (!chase_capture_known_attack(before, a, v)) return;
        if (v == from) {
            if (!same_axis(a, v, from, to)) result.add(to);
        } else if (!chase_capture(after, a, v)) {
            result.add(v);
        }
    });
    return result;
}

int gen_chase_escape_candidates(const Board& before, int side, uint32_t* out, int cap) {
    uint32_t oppChase[64];
    int nOppChase = 0;
    for_each_chase_candidate_capture(before, side ^ 1, [&](int a, int v) {
        if (chase_capture_known_attack(before, a, v) && nOppChase < 64)
            oppChase[nOppChase++] = make_move(a, v);
    });
    if (nOppChase == 0) return 0;

    uint32_t all[256];
    const int nAll = before.gen_pseudo(side, all, 256);
    uint32_t quietMoves[256];
    int nQuiet = 0;
    Board after = before;
    for (int j = 0; j < nAll; ++j) {
        if (before.sq[move_to(all[j])]) continue;
        after.make(all[j]);
        if (!is_in_check_fast(after, side)) quietMoves[nQuiet++] = all[j];
        after.unmake(all[j], 0);
    }
    return gen_chase_escape_candidates_fast(before, oppChase, nOppChase, quietMoves, nQuiet, out, cap);
}

bool has_chase_capture_on(const Board& before, int attackerSq, int victimSq) {
    return before.sq[victimSq] != 0 && chase_capture_known_attack(before, attackerSq, victimSq);
}

int gen_chase_escape_candidates_fast(const Board& before,
                                     const uint32_t* oppChaseCaps, int nOppChase,
                                     const uint32_t* legalQuiet, int nQuiet,
                                     uint32_t* out, int cap) {
    bool added[256] = {};
    int outCount = 0;
    Board after = before;
    for (int k = 0; k < nOppChase; ++k) {
        const int a = move_from(oppChaseCaps[k]), v = move_to(oppChaseCaps[k]);
        for (int j = 0; j < nQuiet; ++j) {
            if (added[j]) continue;
            const int from = move_from(legalQuiet[j]), to = move_to(legalQuiet[j]);
            bool escapes = false;
            if (from == v) {
                if (!same_axis(a, v, from, to)) {
                    escapes = true;
                } else {
                    after.make(legalQuiet[j]);
                    escapes = !chase_capture(after, a, to);
                    after.unmake(legalQuiet[j], 0);
                }
            } else {
                after.make(legalQuiet[j]);
                escapes = !chase_capture(after, a, v);
                after.unmake(legalQuiet[j], 0);
            }
            if (escapes) {
                added[j] = true;
                if (outCount < cap) out[outCount++] = legalQuiet[j];
            }
        }
    }
    return outCount;
}

bool gives_check(const Board& before, uint32_t move) {
    const int from = move_from(move);
    if (from >= 90 || !before.sq[from]) return false;
    const int opp = side_of(before.sq[from]) ^ 1;
    Board after = before;
    after.make(move);
    return is_in_check_fast(after, opp);
}

} // namespace xq
