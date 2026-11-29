// chess.cpp - see chess.h
#include "chess.h"
#include <cstring>

namespace xq {

void Board::clear() {
    memset(sq, 0, sizeof(sq));
    kingPos[0] = kingPos[1] = -1;
}

void Board::put(int square, uint8_t piece) {
    sq[square] = piece;
    if (piece_type(piece) == PT_K)
        kingPos[side_of(piece)] = (int8_t)square;
}

void Board::flip_material() {
    Board src = *this;
    clear();
    for (int s = 0; s < 90; ++s) {
        const uint8_t pc = src.sq[s];
        if (!pc) continue;
        const uint8_t np = pc >= 9 ? (uint8_t)(pc - 8) : (uint8_t)(pc + 8);
        put(mirror_tb(s), np);
    }
}

// ---------------------------------------------------------------------------
// Precomputed geometry
// ---------------------------------------------------------------------------
const Geo& geo() {
    static const Geo g;
    return g;
}

Geo::Geo() {
        memset(ray, -1, sizeof(ray));
        memset(rayLen, 0, sizeof(rayLen));
        memset(knight, -1, sizeof(knight));
        memset(bishop, -1, sizeof(bishop));
        memset(kingAdj, -1, sizeof(kingAdj));
        memset(advisorAdj, -1, sizeof(advisorAdj));
        memset(pawnFwd, -1, sizeof(pawnFwd));
        memset(inPalace, 0, sizeof(inPalace));
        memset(bishopTargetOk, 0, sizeof(bishopTargetOk));

        auto on_board = [](int r, int f) { return r >= 0 && r < 10 && f >= 0 && f < 9; };

        // Pass 1: square-classification tables.  These are read by the move
        // tables built below, so they must be complete for every square first.
        for (int s = 0; s < 90; ++s) {
            const int r = rank_of(s), f = file_of(s);
            inPalace[kRed][s] = (r >= 0 && r <= 2 && f >= 3 && f <= 5);
            inPalace[kBlack][s] = (r >= 7 && r <= 9 && f >= 3 && f <= 5);
            pawnCrossed[kRed][s] = (r >= 5);
            pawnCrossed[kBlack][s] = (r <= 4);
            bishopTargetOk[kRed][s] = (r <= 4);
            bishopTargetOk[kBlack][s] = (r >= 5);
        }

        for (int s = 0; s < 90; ++s) {
            const int r = rank_of(s), f = file_of(s);
            // rays
            for (int d = 0; d < 4; ++d) {
                int cr = r, cf = f, n = 0;
                for (;;) {
                    if (d == 0) --cr; else if (d == 1) ++cf;
                    else if (d == 2) ++cr; else --cf;
                    if (!on_board(cr, cf)) break;
                    ray[s][d][n++] = cr * 9 + cf;
                }
                rayLen[s][d] = n;
            }
            // knight: 8 destinations grouped by 4 primary directions
            static const int kND[8][2] = {
                {-2,-1},{-2,1},{2,-1},{2,1},{-1,-2},{1,-2},{-1,2},{1,2}};
            int kc = 0;
            for (auto& dd : kND) {
                const int tr = r + dd[0], tf = f + dd[1];
                if (!on_board(tr, tf)) continue;
                // leg: one step from (r,f) along the long axis
                const int lr = r + (dd[0] == -2 ? -1 : dd[0] == 2 ? 1 : 0);
                const int lf = f + (dd[1] == -2 ? -1 : dd[1] == 2 ? 1 : 0);
                knight[s][kc].to = tr * 9 + tf;
                knight[s][kc].leg = lr * 9 + lf;
                ++kc;
            }
            knightCount[s] = kc;
            // bishop: 4 diagonal-2 destinations with the eye
            static const int kBD[4][2] = {{-2,-2},{-2,2},{2,-2},{2,2}};
            int bc = 0;
            for (auto& dd : kBD) {
                const int tr = r + dd[0], tf = f + dd[1];
                if (!on_board(tr, tf)) continue;
                bishop[s][bc].to = tr * 9 + tf;
                bishop[s][bc].eye = (r + dd[0] / 2) * 9 + (f + dd[1] / 2);
                ++bc;
            }
            bishopCount[s] = bc;
            // palace
            const bool redPal = r >= 0 && r <= 2 && f >= 3 && f <= 5;
            const bool blackPal = r >= 7 && r <= 9 && f >= 3 && f <= 5;
            inPalace[kRed][s] = redPal;
            inPalace[kBlack][s] = blackPal;
            // king orthogonal neighbours inside palace
            int n2 = 0;
            static const int kOD[4][2] = {{-1,0},{0,1},{1,0},{0,-1}};
            for (auto& dd : kOD) {
                const int tr = r + dd[0], tf = f + dd[1];
                if (!on_board(tr, tf)) continue;
                const int ts = tr * 9 + tf;
                if (inPalace[kRed][ts] || inPalace[kBlack][ts]) kingAdj[s][n2++] = ts;
            }
            kingAdjCount[s] = n2;
            // advisor diagonal neighbours inside palace
            int n3 = 0;
            static const int kAD[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
            for (auto& dd : kAD) {
                const int tr = r + dd[0], tf = f + dd[1];
                if (!on_board(tr, tf)) continue;
                const int ts = tr * 9 + tf;
                if (inPalace[kRed][ts] || inPalace[kBlack][ts]) advisorAdj[s][n3++] = ts;
            }
            advisorAdjCount[s] = n3;
            // pawns: rank 0 = red's back rank, red pawns advance rank+1,
            // black pawns advance rank-1. River crossing at rank 4/5 boundary.
            pawnFwd[kRed][s] = (r + 1 <= 9) ? (r + 1) * 9 + f : -1;
            pawnFwd[kBlack][s] = (r - 1 >= 0) ? (r - 1) * 9 + f : -1;
        }
    }

// ---------------------------------------------------------------------------
// Move generation
// ---------------------------------------------------------------------------
int Board::gen_pseudo(int side, uint32_t* out, int cap) const {
    int n = 0;
    auto add = [&](uint32_t m) { if (n < cap) out[n++] = m; };
    const Geo& g = geo();
    for (int from = 0; from < 90; ++from) {
        const uint8_t pc = sq[from];
        if (pc == 0 || side_of(pc) != side) continue;
        const uint8_t t = piece_type(pc);

        switch (t) {
        case PT_K: {
            for (int i = 0; i < g.kingAdjCount[from]; ++i) {
                const int to = g.kingAdj[from][i];
                const uint8_t cap = sq[to];
                if (cap == 0 || side_of(cap) != side) add(make_move(from, to));
            }
            break;
        }
        case PT_A: {
            for (int i = 0; i < g.advisorAdjCount[from]; ++i) {
                const int to = g.advisorAdj[from][i];
                const uint8_t cap = sq[to];
                if (cap == 0 || side_of(cap) != side) add(make_move(from, to));
            }
            break;
        }
        case PT_B: {
            for (int i = 0; i < g.bishopCount[from]; ++i) {
                const int to = g.bishop[from][i].to;
                if (!g.bishopTargetOk[side][to]) continue;      // cannot cross river
                if (sq[g.bishop[from][i].eye] != 0) continue;   // blocked eye
                const uint8_t cap = sq[to];
                if (cap == 0 || side_of(cap) != side) add(make_move(from, to));
            }
            break;
        }
        case PT_N: {
            for (int i = 0; i < g.knightCount[from]; ++i) {
                const int to = g.knight[from][i].to;
                if (sq[g.knight[from][i].leg] != 0) continue;   // hobbled leg
                const uint8_t cap = sq[to];
                if (cap == 0 || side_of(cap) != side) add(make_move(from, to));
            }
            break;
        }
        case PT_R: {
            for (int d = 0; d < 4; ++d) {
                for (int k = 0; k < g.rayLen[from][d]; ++k) {
                    const int to = g.ray[from][d][k];
                    const uint8_t cap = sq[to];
                    if (cap == 0) { add(make_move(from, to)); continue; }
                    if (side_of(cap) != side) add(make_move(from, to));
                    break;                                       // blocked
                }
            }
            break;
        }
        case PT_C: {
            for (int d = 0; d < 4; ++d) {
                bool jumped = false;
                for (int k = 0; k < g.rayLen[from][d]; ++k) {
                    const int to = g.ray[from][d][k];
                    const uint8_t cap = sq[to];
                    if (!jumped) {
                        if (cap == 0) { add(make_move(from, to)); continue; }
                        jumped = true;                           // screen found
                    } else if (cap != 0) {
                        if (side_of(cap) != side) add(make_move(from, to));
                        break;                                   // second piece
                    }
                }
            }
            break;
        }
        case PT_P: {
            const int fwd = g.pawnFwd[side][from];
            if (fwd >= 0) {
                const uint8_t cap = sq[fwd];
                if (cap == 0 || side_of(cap) != side) add(make_move(from, fwd));
            }
            if (g.pawnCrossed[side][from]) {
                const int fl = file_of(from) - 1 >= 0 ? from - 1 : -1;
                const int fr = file_of(from) + 1 < 9 ? from + 1 : -1;
                for (int to : {fl, fr}) {
                    if (to < 0) continue;
                    const uint8_t cap = sq[to];
                    if (cap == 0 || side_of(cap) != side) add(make_move(from, to));
                }
            }
            break;
        }
        default: break;
        }
    }
    return n;
}

void Board::gen_pseudo(int side, std::vector<uint32_t>& moves) const {
    uint32_t buf[256];
    const int n = gen_pseudo(side, buf, 256);
    moves.insert(moves.end(), buf, buf + n);
}


uint8_t Board::make(uint32_t m) {
    const int from = (int)move_from(m), to = (int)move_to(m);
    const uint8_t captured = sq[to];
    const uint8_t pc = sq[from];
    sq[to] = pc;
    sq[from] = 0;
    if (piece_type(pc) == PT_K) kingPos[side_of(pc)] = (int8_t)to;
    return captured;
}

void Board::unmake(uint32_t m, uint8_t captured) {
    const int from = (int)move_from(m), to = (int)move_to(m);
    const uint8_t pc = sq[to];
    sq[from] = pc;
    sq[to] = captured;
    if (piece_type(pc) == PT_K) kingPos[side_of(pc)] = (int8_t)from;
}

bool Board::attacked(int square, int bySide) const {
    const Geo& g = geo();

    // Pawns: a red pawn attacks from sq-9 (its forward step is rank+1 toward
    // the black side, so the attacker sits one rank closer to red) or
    // horizontally from sq±1 when it has crossed the river.
    if (bySide == kRed) {
        const int fwd = square - 9;               // red pawn sits one rank below
        if (fwd >= 0 && sq[fwd] == make_piece(kRed, PT_P)) return true;
        for (int d : {-1, 1}) {
            const int from = square + d;
            if (from >= 0 && from < 90 && file_of(from) == file_of(square) + d &&
                sq[from] == make_piece(kRed, PT_P) && g.pawnCrossed[kRed][from])
                return true;
        }
    } else {
        const int fwd = square + 9;               // black pawn sits one rank above
        if (fwd < 90 && sq[fwd] == make_piece(kBlack, PT_P)) return true;
        for (int d : {-1, 1}) {
            const int from = square + d;
            if (from >= 0 && from < 90 && file_of(from) == file_of(square) + d &&
                sq[from] == make_piece(kBlack, PT_P) && g.pawnCrossed[kBlack][from])
                return true;
        }
    }

    // Knights: 8 reverse knight positions with the leg relative to `square`.
    static const int kND[8][2] = {
        {-2,-1},{-2,1},{2,-1},{2,1},{-1,-2},{1,-2},{-1,2},{1,2}};
    const uint8_t knightPc = make_piece(bySide, PT_N);
    for (auto& dd : kND) {
        const int xr = rank_of(square) + dd[0], xf = file_of(square) + dd[1];
        if (xr < 0 || xr > 9 || xf < 0 || xf > 8) continue;
        const int xs = xr * 9 + xf;
        if (sq[xs] != knightPc) continue;
        // leg: between xs and square, one step from xs along the long axis
        const int lr = xr + (dd[0] == -2 ? 1 : dd[0] == 2 ? -1 : 0);
        const int lf = xf + (dd[1] == -2 ? 1 : dd[1] == 2 ? -1 : 0);
        if (sq[lr * 9 + lf] == 0) return true;
    }

    // Sliding rays: first piece = rook, or cannon behind a screen.
    const uint8_t rookPc = make_piece(bySide, PT_R);
    const uint8_t cannonPc = make_piece(bySide, PT_C);
    for (int d = 0; d < 4; ++d) {
        bool screen = false;
        for (int k = 0; k < g.rayLen[square][d]; ++k) {
            const int to = g.ray[square][d][k];
            const uint8_t cap = sq[to];
            if (cap == 0) continue;
            if (!screen) {
                if (cap == rookPc) return true;
                screen = true;
            } else {
                if (cap == cannonPc) return true;
                break;
            }
        }
    }

    // King: orthogonal palace neighbour, plus flying general along the file
    // (only meaningful when `square` holds the opposing king; harmless
    // otherwise because a king cannot stand outside its palace).
    const uint8_t kingPc = make_piece(bySide, PT_K);
    for (int i = 0; i < g.kingAdjCount[square]; ++i)
        if (sq[g.kingAdj[square][i]] == kingPc) return true;
    // flying general: along the file, first piece is the enemy king
    const int r = rank_of(square), f = file_of(square);
    for (int dir = 0; dir < 2; ++dir) {           // rank increasing / decreasing
        for (int rr = dir == 0 ? r + 1 : r - 1; rr >= 0 && rr <= 9; dir == 0 ? ++rr : --rr) {
            const uint8_t cap = sq[rr * 9 + f];
            if (cap == 0) continue;
            if (cap == kingPc) return true;
            break;
        }
    }

    // Advisors: square must be inside the attacker's palace.
    if (g.inPalace[bySide][square]) {
        const uint8_t advisorPc = make_piece(bySide, PT_A);
        for (int i = 0; i < g.advisorAdjCount[square]; ++i)
            if (sq[g.advisorAdj[square][i]] == advisorPc) return true;
    }

    // Bishops: square must be a legal bishop target for `bySide`.
    if (g.bishopTargetOk[bySide][square]) {
        const uint8_t bishopPc = make_piece(bySide, PT_B);
        for (int i = 0; i < g.bishopCount[square]; ++i) {
            const int xs = g.bishop[square][i].to;
            if (sq[xs] != bishopPc) continue;
            // the bishop must be allowed to stand on xs (its own river rule)
            if (!g.bishopTargetOk[bySide][xs]) continue;
            if (sq[g.bishop[square][i].eye] == 0) return true;
        }
    }
    return false;
}

bool Board::kings_facing() const {
    if (kingPos[0] < 0 || kingPos[1] < 0) return false;
    if (file_of(kingPos[0]) != file_of(kingPos[1])) return false;
    const int f = file_of(kingPos[0]);
    const int lo = std::min(rank_of(kingPos[0]), rank_of(kingPos[1]));
    const int hi = std::max(rank_of(kingPos[0]), rank_of(kingPos[1]));
    for (int r = lo + 1; r < hi; ++r)
        if (sq[r * 9 + f] != 0) return false;
    return true;
}

bool Board::in_check(int side) const {
    const int kp = kingPos[side];
    if (kp < 0) return true;                       // missing king: treated as loss
    if (attacked(kp, side ^ 1)) return true;
    if (kings_facing()) return true;
    return false;
}

int Board::gen_legal(int side, uint32_t* out, int cap) const {
    uint32_t pseudo[256];
    const int np = gen_pseudo(side, pseudo, 256);
    Board tmp = *this;
    int n = 0;
    for (int i = 0; i < np; ++i) {
        const uint32_t m = pseudo[i];
        const uint8_t cap2 = tmp.make(m);
        const bool ok = !tmp.in_check(side);
        tmp.unmake(m, cap2);
        if (ok && n < cap) out[n++] = m;
    }
    return n;
}

void Board::gen_legal(int side, std::vector<uint32_t>& moves) const {
    uint32_t buf[256];
    const int n = gen_legal(side, buf, 256);
    moves.insert(moves.end(), buf, buf + n);
}

bool Board::no_legal_moves(int side) const {
    std::vector<uint32_t> pseudo;
    gen_pseudo(side, pseudo);
    Board tmp = *this;
    for (uint32_t m : pseudo) {
        const uint8_t cap = tmp.make(m);
        const bool ok = !tmp.in_check(side);
        tmp.unmake(m, cap);
        if (ok) return false;
    }
    return true;
}

} // namespace xq
