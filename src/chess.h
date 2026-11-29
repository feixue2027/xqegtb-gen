// chess.h - Xiangqi rules: board, move generation, check detection,
// checkmate/stalemate. Square convention matches Pikafish and the generator:
//   square = rank * 9 + file, rank 0 = Red's back rank, file 0 = left.
// Piece type codes are the library type codes (red 1..7, black = red + 8):
//   K=1 R=2 N=3 C=4 A=5 B=6 P=7 (red), +8 for black. 0 = empty.
#pragma once
#include <cstdint>
#include <vector>

namespace xq {

constexpr int kSquares = 90;
constexpr int kRed = 0;
constexpr int kBlack = 1;

constexpr uint8_t PT_K = 1, PT_R = 2, PT_N = 3, PT_C = 4, PT_A = 5, PT_B = 6, PT_P = 7;

inline bool is_red_piece(uint8_t pc) { return pc >= 1 && pc <= 7; }
inline bool is_black_piece(uint8_t pc) { return pc >= 9 && pc <= 15; }
inline int side_of(uint8_t pc) { return pc >= 9 ? kBlack : kRed; }
inline uint8_t piece_type(uint8_t pc) { return pc >= 9 ? (uint8_t)(pc - 8) : pc; }
inline uint8_t make_piece(int side, uint8_t type) { return side == kRed ? type : (uint8_t)(type + 8); }

inline int rank_of(int sq) { return sq / 9; }
inline int file_of(int sq) { return sq % 9; }
inline int mirror_lr(int sq) { return rank_of(sq) * 9 + (8 - file_of(sq)); }
inline int mirror_tb(int sq) { return (9 - rank_of(sq)) * 9 + file_of(sq); }

// A move is encoded as from * 90 + to.
constexpr uint32_t make_move(int from, int to) { return (uint32_t)from * 90 + (uint32_t)to; }
constexpr uint32_t move_from(uint32_t m) { return m / 90; }
constexpr uint32_t move_to(uint32_t m) { return m % 90; }

struct Board {
    uint8_t sq[90];        // piece codes, 0 = empty
    int8_t kingPos[2];     // [kRed], [kBlack]; -1 = missing

    void clear();
    void put(int square, uint8_t piece);
    uint8_t get(int square) const { return sq[square]; }

    // Generate pseudo-legal moves for `side` (king capture excluded; king
    // safety is applied by the caller through legal_moves).
    void gen_pseudo(int side, std::vector<uint32_t>& moves) const;
    // Allocation-free variants: write at most `cap` moves, return the count.
    int gen_pseudo(int side, uint32_t* out, int cap) const;
    int gen_legal(int side, uint32_t* out, int cap) const;

    // True if `square` is attacked by any piece of `bySide` (regular attacks;
    // flying-general is handled separately by kings_facing).
    bool attacked(int square, int bySide) const;

    // True if the two kings face each other on the same file with no blocker.
    bool kings_facing() const;

    // True if `side`'s king is in check (regular attacks or flying general).
    bool in_check(int side) const;

    // Make/unmake helpers for legality filtering.
    uint8_t make(uint32_t m);                     // returns captured piece
    void unmake(uint32_t m, uint8_t captured);

    // Fully legal moves for `side` (king safety applied).
    void gen_legal(int side, std::vector<uint32_t>& moves) const;

    // side has no legal moves.
    bool no_legal_moves(int side) const;

    // Material flip used by the reference's "one table serves both
    // orientations" rule: exchange red<->black and mirror every square
    // top-bottom (mirror_tb).  The result is the same position seen from the
    // other side, which is exactly how a flipped signature is probed.
    void flip_material();

    bool in_checkmate(int side) const { return in_check(side) && no_legal_moves(side); }
    bool in_stalemate(int side) const { return !in_check(side) && no_legal_moves(side); }
};

// Precomputed geometry shared with the retrograde engine.
struct Geo {
    int ray[90][4][9];
    int rayLen[90][4];
    struct KnightStep { int to, leg; };
    KnightStep knight[90][8];
    int knightCount[90];
    struct BishopStep { int to, eye; };
    BishopStep bishop[90][4];
    int bishopCount[90];
    int kingAdj[90][4];
    int kingAdjCount[90];
    int advisorAdj[90][4];
    int advisorAdjCount[90];
    int pawnFwd[2][90];
    bool pawnCrossed[2][90];
    bool inPalace[2][90];
    bool bishopTargetOk[2][90];

    Geo();
};

const Geo& geo();

} // namespace xq
