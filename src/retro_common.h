// retro_common.h - Shared high-speed geometry, flattened RetroLayout,
// reciprocal-division decode, symmetric single-stream mapping, and direct
// capture-indexing helpers shared by all solver backends (A/B/C & Pawn Slicer).
#pragma once
#include "chess.h"
#include "rank.h"
#include "thread_pool.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace xq {

// Compact signature key (packs all 12 piece counts into 36 bits).
inline uint64_t pack_material_key(const MaterialSignature& s) {
    auto put = [](uint64_t k, const SideMaterial& m, int shift) {
        uint64_t v = 0;
        v |= (uint64_t)m.advisor << 0;  v |= (uint64_t)m.bishop << 3;
        v |= (uint64_t)m.knight << 6;   v |= (uint64_t)m.rook << 9;
        v |= (uint64_t)m.cannon << 12;  v |= (uint64_t)m.pawn << 15;
        return k | (v << shift);
    };
    uint64_t k = 0;
    k = put(k, s.red, 0);
    k = put(k, s.black, 18);
    return k;
}

inline bool is_black_restricted(uint8_t redType) {
    return redType == QK || redType == QA || redType == QB || redType == QP;
}

inline MaterialSignature material_after_capture(MaterialSignature sig, uint8_t piece) {
    auto& side = side_of(piece) == kRed ? sig.red : sig.black;
    switch (piece_type(piece)) {
    case QA: --side.advisor; break;
    case QB: --side.bishop; break;
    case QN: --side.knight; break;
    case QR: --side.rook; break;
    case QC: --side.cannon; break;
    case QP: --side.pawn; break;
    }
    return sig;
}

inline bool has_repetition_rules_sig(const MaterialSignature& sig) {
    const auto canonical = canonical_material(sig, nullptr);
    const auto& b = canonical.black;
    return b.rook || b.knight || b.cannon || b.pawn;
}

constexpr uint32_t kNoRank = 0xFFFFFFFFu;
constexpr uint32_t kWin = 0x800u, kDistance = 0x7FFu;
constexpr uint32_t kPending = 0x1000u, kInvalid = 0xFFFEu, kBlocked = 0xFFFFu;
constexpr uint32_t kOneMove = 1u << 16;

// 90-bit board occupancy bitset.
struct Squares {
    uint64_t lo = 0, hi = 0;
    inline void toggle(int sq) {
        if (sq < 64) lo ^= uint64_t{1} << sq;
        else hi ^= uint64_t{1} << (sq - 64);
    }
    inline bool intersects(Squares o) const { return (lo & o.lo) || (hi & o.hi); }
    inline bool one_on(Squares o) const {
        const uint64_t a = lo & o.lo, b = hi & o.hi;
        return a ? !b && !(a & (a - 1)) : b && !(b & (b - 1));
    }
};

struct RetroGeometry {
    enum : uint8_t { File = 1, Line = 2, Knight = 4, RedPawn = 8, BlackPawn = 16 };
    struct Route { Squares between; uint8_t flags = 0; };
    Route routes[90][90];

    RetroGeometry() {
        const Geo& g = geo();
        for (int from = 0; from < 90; ++from) {
            for (int d = 0; d < 4; ++d) {
                Squares between;
                for (int k = 0; k < g.rayLen[from][d]; ++k) {
                    const int to = g.ray[from][d][k];
                    routes[from][to] = {between, uint8_t(Line | (d % 2 ? 0 : File))};
                    between.toggle(to);
                }
            }
            for (int k = 0; k < g.knightCount[from]; ++k) {
                const auto step = g.knight[from][k];
                routes[from][step.to].flags |= Knight;
                routes[from][step.to].between.toggle(step.leg);
            }
            for (int side = 0; side < 2; ++side) {
                const int fwd = g.pawnFwd[side][from];
                const uint8_t flag = side == kRed ? RedPawn : BlackPawn;
                if (fwd >= 0) routes[from][fwd].flags |= flag;
                if (g.pawnCrossed[side][from]) {
                    if (file_of(from) > 0) routes[from][from - 1].flags |= flag;
                    if (file_of(from) < 8) routes[from][from + 1].flags |= flag;
                }
            }
        }
    }
};

inline const RetroGeometry& retro_geo() {
    static const RetroGeometry g;
    return g;
}

// Fast board-to-index using a pre-extracted piece list (no 90-square scan!).
inline bool rank_config_from_pieces(const RankConfig& cfg,
                                    const uint8_t byPieceSq[16][12],
                                    const uint8_t byPieceN[16],
                                    uint64_t& indexOut) {
    const CompactLut& lut = CompactLut::instance();
    uint32_t pairOf[10] = {};
    for (uint8_t idx = 0; idx < cfg.activeGroupCount; ++idx) {
        const uint8_t g = cfg.activeGroups[idx];
        const GroupDesc* d = cfg.desc[g];
        const bool isBlack = (g >= 5);
        uint32_t rawKey = 0;
        uint8_t runType = 0, runTaken = 0;
        for (uint8_t i = 0; i < d->pieceCount; ++i) {
            const uint8_t pt = d->pieceType[i];
            const uint8_t rt = pt >= 9 ? (uint8_t)(pt - 8) : pt;
            if (pt != runType) { runType = pt; runTaken = 0; }
            if (runTaken >= byPieceN[pt]) return false;
            const int sq = byPieceSq[pt][runTaken++];
            const int cid = (isBlack && is_black_restricted(rt))
                                ? lut.table[1][rt][sq]
                                : lut.table[0][rt][sq];
            if (cid < 0) return false;
            rawKey += (uint32_t)cid * d->multiplier[i];
        }
        if (rawKey >= d->lookup.size()) return false;
        const uint32_t pair = d->lookup[rawKey];
        if (pair == kNoRank) return false;
        pairOf[g] = pair;
    }
    const uint32_t pivotPair = pairOf[cfg.pivotGroup];
    const auto* pd = cfg.desc[cfg.pivotGroup];
    if (!pd) return false;
    const bool useMirror = (uint16_t)pivotPair >= pd->canonicalCount;
    uint64_t result = 0;
    for (uint8_t idx = 0; idx < cfg.activeGroupCount; ++idx) {
        const uint8_t g = cfg.activeGroups[idx];
        const uint32_t pair = pairOf[g];
        const uint32_t rank = useMirror ? (pair >> 16) : (pair & 0xFFFFu);
        result += (uint64_t)rank * cfg.stride[g];
    }
    indexOut = result;
    return true;
}

// Fast board-to-index from a Board (still faster than scanning 90 squares when
// caller doesn't have a piece list).
inline bool rank_config_board_to_index(const RankConfig& cfg, const Board& b,
                                       uint64_t& indexOut) {
    uint8_t byPieceSq[16][12];
    uint8_t byPieceN[16] = {};
    for (int sq = 0; sq < 90; ++sq) {
        const uint8_t pc = b.sq[sq];
        if (pc && byPieceN[pc] < 12) byPieceSq[pc][byPieceN[pc]++] = (uint8_t)sq;
    }
    return rank_config_from_pieces(cfg, byPieceSq, byPieceN, indexOut);
}

// ---------------------------------------------------------------------------
// Flattened RetroLayout:
//   * contiguous sqFlat[rank][6] instead of 3-level vector<vector<vector>>
//   * FastDiv reciprocal dividers in decode() (no hardware division!)
//   * optional symmetric flipPair[g][rank] for single-stream symmetric tables
// ---------------------------------------------------------------------------
struct RetroLayout {
    struct Step { uint32_t pair; uint8_t from, to; int8_t blocker; };
    struct Row {
        uint32_t begin = 0, end = 0;
        uint16_t mirror = 0;
    };
    struct RankSquares {
        uint8_t sq[6];
    };
    struct Group {
        uint8_t pieceCount = 0;
        uint8_t side = 0;
        uint8_t pieceType[6] = {};
        uint32_t radix = 0;
        uint64_t stride = 0;
        FastDiv radixDiv;
        std::vector<RankSquares> sqs;    // [rank] -> up to 6 squares (contiguous!)
        std::vector<Row> rows;           // [rank]
        std::vector<Step> reverse;       // flattened reverse moves
        std::vector<uint32_t> moves;     // [rank * pieceCount + slot] * 90 + to
        std::vector<uint32_t> flipPair;  // symmetric tables only: rank -> pair in twin group
    };
    struct Position {
        Board board;
        Squares occupied;
        uint16_t rank[10];
        uint8_t attackers[2][16];
        uint8_t attackCount[2] = {};
    };

    RankConfig cfg;
    uint64_t count = 0;
    bool symmetric = false;
    uint8_t activeCount = 0;
    uint8_t activeGroups[10] = {};
    uint8_t sideGroupCount[2] = {};
    uint8_t sideGroups[2][5] = {};
    uint8_t chaseGroupCount[2] = {};
    uint8_t chaseGroups[2][5] = {};
    bool canSideChase[2] = {false, false};
    bool sideHasChaseableVictim[2] = {false, false};
    uint8_t pivotGroup = 0;
    uint16_t pivotCanonical = 0;
    Group group[10];

    RetroLayout() = default;
    RetroLayout(const RankConfig& rankCfg, bool isSym, bool buildMoves = true) {
        init(rankCfg, isSym, buildMoves);
    }

    void init(const RankConfig& rankCfg, bool isSym, bool buildMoves = true) {
        cfg = rankCfg;
        count = cfg.logicalEntryCount;
        symmetric = isSym;
        activeCount = cfg.activeGroupCount;
        pivotGroup = cfg.pivotGroup;
        pivotCanonical = cfg.desc[pivotGroup] ? cfg.desc[pivotGroup]->canonicalCount : 0;
        sideGroupCount[0] = sideGroupCount[1] = 0;
        chaseGroupCount[0] = chaseGroupCount[1] = 0;
        canSideChase[0] = canSideChase[1] = false;
        sideHasChaseableVictim[0] = sideHasChaseableVictim[1] = false;
        for (uint8_t i = 0; i < activeCount; ++i) {
            const uint8_t id = cfg.activeGroups[i];
            activeGroups[i] = id;
            const uint8_t sd = (id >= 5) ? kBlack : kRed;
            sideGroups[sd][sideGroupCount[sd]++] = id;
            const GroupDesc& d0 = *cfg.desc[id];
            bool grpCanChase = false;
            for (int k = 0; k < d0.pieceCount; ++k) {
                const uint8_t pt = piece_type(d0.pieceType[k]);
                if (pt != PT_K) sideHasChaseableVictim[sd] = true;
                if (pt != PT_K && pt != PT_P) grpCanChase = true;
            }
            if (grpCanChase) {
                chaseGroups[sd][chaseGroupCount[sd]++] = id;
                canSideChase[sd] = true;
            }
        }

        const auto& lut = CompactLut::instance();
        const Geo& g = geo();
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            Group& gr = group[id];
            const GroupDesc& desc = *cfg.desc[id];
            const uint8_t side = (id >= 5) ? kBlack : kRed;
            const uint8_t n = desc.pieceCount;
            const uint32_t radix = (id == pivotGroup) ? desc.canonicalCount : desc.validCount;
            const uint32_t tableRadix = (symmetric && id == pivotGroup) ? desc.validCount : radix;
            gr.pieceCount = n;
            gr.side = side;
            gr.radix = radix;
            gr.stride = cfg.stride[id];
            gr.radixDiv.init(radix);
            for (int k = 0; k < n; ++k) gr.pieceType[k] = desc.pieceType[k];

            gr.sqs.resize(tableRadix);
            for (const Combo& c : desc.combos) {
                if (c.normalRank >= tableRadix) continue;
                for (size_t k = 0; k < c.squares.size() && k < 6; ++k)
                    gr.sqs[c.normalRank].sq[k] = c.squares[k];
            }

            if (buildMoves) {
                gr.rows.resize(tableRadix);
                gr.moves.assign(size_t(tableRadix) * n * 90, kNoRank);
                for (uint32_t r = 0; r < tableRadix; ++r) {
                    const uint8_t* squares = gr.sqs[r].sq;
                    auto& row = gr.rows[r];
                    auto key = [&](int slot, int sq) -> uint32_t {
                        uint8_t sorted[6];
                        for (int k = 0; k < n; ++k) sorted[k] = squares[k];
                        if (slot >= 0) {
                            sorted[slot] = (uint8_t)sq;
                            int a = slot, b = slot + 1;
                            while (a && desc.pieceType[a - 1] == desc.pieceType[slot]) --a;
                            while (b < n && desc.pieceType[b] == desc.pieceType[slot]) ++b;
                            std::sort(sorted + a, sorted + b);
                            for (int k = a + 1; k < b; ++k)
                                if (sorted[k] == sorted[k - 1]) return kNoRank;
                        }
                        uint32_t raw = 0;
                        for (int k = 0; k < n; ++k) {
                            const uint8_t t = piece_type(desc.pieceType[k]);
                            const int cid = lut.table[side && is_black_restricted(t)][t][sorted[k]];
                            if (cid < 0) return kNoRank;
                            raw += (uint32_t)cid * desc.multiplier[k];
                        }
                        return raw < desc.lookup.size() ? desc.lookup[raw] : kNoRank;
                    };
                    row.mirror = (uint16_t)(key(-1, 0) >> 16);
                    row.begin = (uint32_t)gr.reverse.size();
                    for (int k = 0; k < n; ++k) {
                        const int to = squares[k];
                        const uint8_t type = piece_type(desc.pieceType[k]);
                        auto step = [&](int from, int blocker = -1) {
                            const uint32_t pair = gr.moves[(size_t(r) * n + k) * 90 + from];
                            if (pair != kNoRank)
                                gr.reverse.push_back({pair, (uint8_t)from, (uint8_t)to, (int8_t)blocker});
                        };
                        for (int sq = 0; sq < 90; ++sq) {
                            bool dup = false;
                            for (int z = 0; z < n; ++z) if (squares[z] == sq) { dup = true; break; }
                            if (!dup) gr.moves[(size_t(r) * n + k) * 90 + sq] = key(k, sq);
                        }
                        switch (type) {
                        case QK:
                            for (int j = 0; j < g.kingAdjCount[to]; ++j) step(g.kingAdj[to][j]);
                            break;
                        case QA:
                            for (int j = 0; j < g.advisorAdjCount[to]; ++j) step(g.advisorAdj[to][j]);
                            break;
                        case QB:
                            for (int j = 0; j < g.bishopCount[to]; ++j) {
                                const auto v = g.bishop[to][j];
                                step(v.to, v.eye);
                            }
                            break;
                        case QN:
                            for (int j = 0; j < g.knightCount[to]; ++j) {
                                const int from = g.knight[to][j].to;
                                const int leg = from + ((rank_of(to) - rank_of(from)) / 2) * 9
                                                     + (file_of(to) - file_of(from)) / 2;
                                step(from, leg);
                            }
                            break;
                        case QR: case QC:
                            for (int d = 0; d < 4; ++d) {
                                const size_t rayStart = gr.reverse.size();
                                for (int j = 0; j < g.rayLen[to][d]; ++j) {
                                    const int from = g.ray[to][d][j];
                                    bool selfHit = false;
                                    for (int z = 0; z < n; ++z)
                                        if (squares[z] == from) { selfHit = true; break; }
                                    if (selfHit) break;
                                    step(from, -2);
                                }
                                const size_t rayEnd = gr.reverse.size();
                                for (size_t ri = rayStart; ri < rayEnd; ++ri)
                                    gr.reverse[ri].blocker = (int8_t)(-2 - int(rayEnd - 1 - ri));
                            }
                            break;
                        case QP: {
                            const int from = to + (side == kRed ? -9 : 9);
                            if (from >= 0 && from < 90) step(from);
                            if (g.pawnCrossed[side][to]) {
                                if (file_of(to) > 0) step(to - 1);
                                if (file_of(to) < 8) step(to + 1);
                            }
                            break;
                        }
                        }
                    }
                    row.end = (uint32_t)gr.reverse.size();
                }
            }

            // Build color-flip + mirror_tb rank mapping for symmetric materials.
            // Note: we populate up to desc.validCount so flip_index works even on
            // non-canonical intermediate ranks (e.g., inside quiet_child_sym).
            if (symmetric) {
                const uint8_t twin = (id < 5) ? (uint8_t)(id + 5) : (uint8_t)(id - 5);
                const GroupDesc& tdesc = *cfg.desc[twin];
                const uint8_t tside = (twin >= 5) ? kBlack : kRed;
                gr.flipPair.assign(desc.validCount, kNoRank);
                for (const Combo& c : desc.combos) {
                    uint8_t flipped[6];
                    for (int k = 0; k < n; ++k) flipped[k] = (uint8_t)mirror_tb(c.squares[k]);
                    // Sort each indistinguishable run in ascending board-square order.
                    for (int a = 0; a < n;) {
                        int b = a + 1;
                        while (b < n && tdesc.pieceType[b] == tdesc.pieceType[a]) ++b;
                        std::sort(flipped + a, flipped + b);
                        a = b;
                    }
                    uint32_t raw = 0;
                    for (int k = 0; k < n; ++k) {
                        const uint8_t t = piece_type(tdesc.pieceType[k]);
                        const int cid = lut.table[tside && is_black_restricted(t)][t][flipped[k]];
                        raw += (uint32_t)cid * tdesc.multiplier[k];
                    }
                    gr.flipPair[c.normalRank] = tdesc.lookup[raw];
                }
            }
        }
    }

    template<bool WithAttackers, class Index>
    inline bool decode(Index index, Position& p) const {
        p.board.clear();
        p.occupied = {};
        if (WithAttackers) p.attackCount[0] = p.attackCount[1] = 0;
        uint64_t cur = (uint64_t)index;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const Group& gr = group[id];
            uint64_t rem = 0;
            cur = gr.radixDiv.divmod(cur, rem);
            const uint16_t r = (uint16_t)rem;
            p.rank[id] = r;
            const uint8_t* squares = gr.sqs[r].sq;
            const uint8_t* codes = gr.pieceType;
            const uint8_t n = gr.pieceCount;
            for (uint8_t k = 0; k < n; ++k) {
                const uint8_t sq = squares[k], code = codes[k];
                if (WithAttackers && p.board.sq[sq]) return false;
                p.board.sq[sq] = code;
                p.occupied.toggle(sq);
                const uint8_t t = piece_type(code);
                const int side = side_of(code);
                if (t == QK) p.board.kingPos[side] = (int8_t)sq;
                else if (WithAttackers && (t <= QC || t == QP))
                    p.attackers[side][p.attackCount[side]++] = sq;
            }
        }
        return true;
    }

    // Decode only outer groups activeGroups[1..activeCount-1] for odometer-style
    // sequential scanning (activeGroups[0] is stepped incrementally in-place).
    template<bool WithAttackers>
    inline bool decode_outer(uint64_t outerIdx, Position& p) const {
        p.board.clear();
        p.occupied = {};
        if (WithAttackers) p.attackCount[0] = p.attackCount[1] = 0;
        uint64_t cur = outerIdx;
        for (uint8_t idx = 1; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const Group& gr = group[id];
            uint64_t rem = 0;
            cur = gr.radixDiv.divmod(cur, rem);
            const uint16_t r = (uint16_t)rem;
            p.rank[id] = r;
            const uint8_t* squares = gr.sqs[r].sq;
            const uint8_t* codes = gr.pieceType;
            const uint8_t n = gr.pieceCount;
            for (uint8_t k = 0; k < n; ++k) {
                const uint8_t sq = squares[k], code = codes[k];
                if (WithAttackers && p.board.sq[sq]) return false;
                p.board.sq[sq] = code;
                p.occupied.toggle(sq);
                const uint8_t t = piece_type(code);
                const int side = side_of(code);
                if (t == QK) p.board.kingPos[side] = (int8_t)sq;
                else if (WithAttackers && (t <= QC || t == QP))
                    p.attackers[side][p.attackCount[side]++] = sq;
            }
        }
        return true;
    }

    inline void fill_attackers(Position& p, int attackerSide) const {
        uint8_t ac = 0;
        const uint8_t gc = sideGroupCount[attackerSide];
        for (uint8_t gi = 0; gi < gc; ++gi) {
            const uint8_t grp = sideGroups[attackerSide][gi];
            const Group& gr = group[grp];
            const uint8_t* sqs = gr.sqs[p.rank[grp]].sq;
            const uint8_t* codes = gr.pieceType;
            const uint8_t n = gr.pieceCount;
            for (uint8_t slot = 0; slot < n; ++slot) {
                const uint8_t t = piece_type(codes[slot]);
                if (t <= QC || t == QP) p.attackers[attackerSide][ac++] = sqs[slot];
            }
        }
        p.attackCount[attackerSide] = ac;
    }

    // Fast active-piece pseudo-legal move generation directly from Position ranks
    // (visits only 1..5 active pieces of `side` instead of scanning all 90 squares!).
    // Filter: 0 = all moves, 1 = quiet only, 2 = captures only.
    // If `emit` returns `bool`, returning `false` immediately stops enumeration.
    template<int Filter = 0, class Emit>
    inline bool for_each_pseudo_pos(const Position& p, int side, Emit&& emit) const {
        constexpr bool QuietOnly = (Filter == 1);
        constexpr bool CapOnly = (Filter == 2);
        constexpr bool EarlyStop = std::is_same_v<
            decltype(emit(uint8_t{}, uint8_t{}, 0, 0, uint8_t{}, uint8_t{})), bool>;
        auto call_emit = [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t cap, uint8_t t) -> bool {
            if constexpr (EarlyStop) return emit(grp, slot, from, to, cap, t);
            else { emit(grp, slot, from, to, cap, t); return true; }
        };
        const Geo& g = geo();
        const uint8_t* sqArr = p.board.sq;
        const uint8_t gc = sideGroupCount[side];
        for (uint8_t gi = 0; gi < gc; ++gi) {
            const uint8_t grp = sideGroups[side][gi];
            const Group& gr = group[grp];
            const uint8_t* sqs = gr.sqs[p.rank[grp]].sq;
            const uint8_t n = gr.pieceCount;
            for (uint8_t slot = 0; slot < n; ++slot) {
                const int from = sqs[slot];
                const uint8_t t = piece_type(gr.pieceType[slot]);
                switch (t) {
                case PT_K: {
                    const int cnt = g.kingAdjCount[from];
                    const int* adj = g.kingAdj[from];
                    for (int i = 0; i < cnt; ++i) {
                        const int to = adj[i];
                        const uint8_t cap = sqArr[to];
                        if constexpr (QuietOnly) {
                            if (cap == 0 && !call_emit(grp, slot, from, to, 0, t)) return false;
                        } else if constexpr (CapOnly) {
                            if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                        } else {
                            if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, to, cap, t)) return false;
                        }
                    }
                    break;
                }
                case PT_A: {
                    const int cnt = g.advisorAdjCount[from];
                    const int* adj = g.advisorAdj[from];
                    for (int i = 0; i < cnt; ++i) {
                        const int to = adj[i];
                        const uint8_t cap = sqArr[to];
                        if constexpr (QuietOnly) {
                            if (cap == 0 && !call_emit(grp, slot, from, to, 0, t)) return false;
                        } else if constexpr (CapOnly) {
                            if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                        } else {
                            if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, to, cap, t)) return false;
                        }
                    }
                    break;
                }
                case PT_B: {
                    const int cnt = g.bishopCount[from];
                    const auto* bs = g.bishop[from];
                    for (int i = 0; i < cnt; ++i) {
                        const int to = bs[i].to;
                        if (!g.bishopTargetOk[side][to]) continue;
                        if (sqArr[bs[i].eye] != 0) continue;
                        const uint8_t cap = sqArr[to];
                        if constexpr (QuietOnly) {
                            if (cap == 0 && !call_emit(grp, slot, from, to, 0, t)) return false;
                        } else if constexpr (CapOnly) {
                            if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                        } else {
                            if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, to, cap, t)) return false;
                        }
                    }
                    break;
                }
                case PT_N: {
                    const int cnt = g.knightCount[from];
                    const auto* ks = g.knight[from];
                    for (int i = 0; i < cnt; ++i) {
                        if (sqArr[ks[i].leg] != 0) continue;
                        const int to = ks[i].to;
                        const uint8_t cap = sqArr[to];
                        if constexpr (QuietOnly) {
                            if (cap == 0 && !call_emit(grp, slot, from, to, 0, t)) return false;
                        } else if constexpr (CapOnly) {
                            if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                        } else {
                            if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, to, cap, t)) return false;
                        }
                    }
                    break;
                }
                case PT_R: {
                    for (int d = 0; d < 4; ++d) {
                        const int len = g.rayLen[from][d];
                        const int* ray = g.ray[from][d];
                        for (int k = 0; k < len; ++k) {
                            const int to = ray[k];
                            const uint8_t cap = sqArr[to];
                            if (cap == 0) {
                                if constexpr (!CapOnly) {
                                    if (!call_emit(grp, slot, from, to, 0, t)) return false;
                                }
                                continue;
                            }
                            if constexpr (!QuietOnly) {
                                if (side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                            }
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
                            const uint8_t cap = sqArr[to];
                            if (!jumped) {
                                if (cap == 0) {
                                    if constexpr (!CapOnly) {
                                        if (!call_emit(grp, slot, from, to, 0, t)) return false;
                                    }
                                    continue;
                                }
                                if constexpr (QuietOnly) break;
                                jumped = true;
                            } else if (cap != 0) {
                                if (side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                                break;
                            }
                        }
                    }
                    break;
                }
                case PT_P: {
                    const int fwd = g.pawnFwd[side][from];
                    if (fwd >= 0) {
                        const uint8_t cap = sqArr[fwd];
                        if constexpr (QuietOnly) {
                            if (cap == 0 && !call_emit(grp, slot, from, fwd, 0, t)) return false;
                        } else if constexpr (CapOnly) {
                            if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, fwd, cap, t)) return false;
                        } else {
                            if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, fwd, cap, t)) return false;
                        }
                    }
                    if (g.pawnCrossed[side][from]) {
                        const int f = file_of(from);
                        if (f > 0) {
                            const int to = from - 1;
                            const uint8_t cap = sqArr[to];
                            if constexpr (QuietOnly) {
                                if (cap == 0 && !call_emit(grp, slot, from, to, 0, t)) return false;
                            } else if constexpr (CapOnly) {
                                if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                            } else {
                                if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, to, cap, t)) return false;
                            }
                        }
                        if (f < 8) {
                            const int to = from + 1;
                            const uint8_t cap = sqArr[to];
                            if constexpr (QuietOnly) {
                                if (cap == 0 && !call_emit(grp, slot, from, to, 0, t)) return false;
                            } else if constexpr (CapOnly) {
                                if (cap != 0 && side_of(cap) != side && !call_emit(grp, slot, from, to, cap, t)) return false;
                            } else {
                                if ((cap == 0 || side_of(cap) != side) && !call_emit(grp, slot, from, to, cap, t)) return false;
                            }
                        }
                    }
                    break;
                }
                default: break;
                }
            }
        }
        return true;
    }

    // Quiet-only pseudo-legal enumerator (skips all captures and post-screen cannon rays;
    // supports bool-returning callbacks for immediate early-exit).
    template<class Emit>
    inline bool for_each_pseudo_quiet_pos(const Position& p, int side, Emit&& emit) const {
        constexpr bool EarlyStop = std::is_same_v<
            decltype(emit(uint8_t{}, uint8_t{}, 0, 0)), bool>;
        if constexpr (EarlyStop) {
            return for_each_pseudo_pos<1>(p, side, [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t, uint8_t) -> bool {
                return emit(grp, slot, from, to);
            });
        } else {
            return for_each_pseudo_pos<1>(p, side, [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t, uint8_t) {
                emit(grp, slot, from, to);
            });
        }
    }

    // Capture-only pseudo-legal enumerator (skips all empty squares;
    // supports bool-returning callbacks for immediate early-exit).
    template<class Emit>
    inline bool for_each_pseudo_cap_pos(const Position& p, int side, Emit&& emit) const {
        constexpr bool EarlyStop = std::is_same_v<
            decltype(emit(0, 0, uint8_t{}, uint8_t{})), bool>;
        if constexpr (EarlyStop) {
            return for_each_pseudo_pos<2>(p, side, [&](uint8_t, uint8_t, int from, int to, uint8_t cap, uint8_t t) -> bool {
                return emit(from, to, cap, t);
            });
        } else {
            return for_each_pseudo_pos<2>(p, side, [&](uint8_t, uint8_t, int from, int to, uint8_t cap, uint8_t t) {
                emit(from, to, cap, t);
            });
        }
    }

    inline int gen_pseudo_pos(const Position& p, int side, uint32_t* out, int cap) const {
        int n = 0;
        for_each_pseudo_pos(p, side, [&](uint8_t, uint8_t, int from, int to, uint8_t, uint8_t) {
            if (n < cap) out[n++] = make_move(from, to);
        });
        return n;
    }

    // Fast chase-capture-only enumerator directly from decoded Position `p`:
    // visits ONLY active non-King/non-Pawn groups of `side`, generates ZERO quiet
    // moves, skips King victims and uncrossed Pawn victims, and emits (from, to)
    // ready for `has_chase_capture_on(p.board, from, to)`.
    template<class Emit>
    inline void for_each_chase_cap_pos(const Position& p, int side, Emit&& emit) const {
        if (!canSideChase[side]) return;
        const Geo& g = geo();
        const uint8_t* sqArr = p.board.sq;
        const int enemy = side ^ 1;
        const uint8_t gc = chaseGroupCount[side];
        auto try_emit = [&](int from, int to, uint8_t cap) {
            if (side_of(cap) != enemy) return;
            const uint8_t vt = piece_type(cap);
            if (vt == PT_K) return;
            if (vt == PT_P && !g.pawnCrossed[enemy][to]) return;
            emit(from, to);
        };
        for (uint8_t gi = 0; gi < gc; ++gi) {
            const uint8_t grp = chaseGroups[side][gi];
            const Group& gr = group[grp];
            const uint8_t* sqs = gr.sqs[p.rank[grp]].sq;
            const uint8_t n = gr.pieceCount;
            for (uint8_t slot = 0; slot < n; ++slot) {
                const uint8_t t = piece_type(gr.pieceType[slot]);
                if (t == PT_K || t == PT_P) continue;
                const int from = sqs[slot];
                switch (t) {
                case PT_R: {
                    for (int d = 0; d < 4; ++d) {
                        const int len = g.rayLen[from][d];
                        const int* ray = g.ray[from][d];
                        for (int k = 0; k < len; ++k) {
                            const int to = ray[k];
                            const uint8_t cap = sqArr[to];
                            if (!cap) continue;
                            try_emit(from, to, cap);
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
                            const uint8_t cap = sqArr[to];
                            if (!cap) continue;
                            if (!jumped) {
                                jumped = true;
                            } else {
                                try_emit(from, to, cap);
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
                        if (sqArr[ks[i].leg]) continue;
                        const int to = ks[i].to;
                        const uint8_t cap = sqArr[to];
                        if (cap) try_emit(from, to, cap);
                    }
                    break;
                }
                case PT_B: {
                    const int cnt = g.bishopCount[from];
                    const auto* bs = g.bishop[from];
                    for (int i = 0; i < cnt; ++i) {
                        const int to = bs[i].to;
                        if (!g.bishopTargetOk[side][to] || sqArr[bs[i].eye]) continue;
                        const uint8_t cap = sqArr[to];
                        if (cap) try_emit(from, to, cap);
                    }
                    break;
                }
                case PT_A: {
                    const int cnt = g.advisorAdjCount[from];
                    const int* adj = g.advisorAdj[from];
                    for (int i = 0; i < cnt; ++i) {
                        const int to = adj[i];
                        const uint8_t cap = sqArr[to];
                        if (cap) try_emit(from, to, cap);
                    }
                    break;
                }
                default: break;
                }
            }
        }
    }

    // Legal move enumerator directly from decoded Position `p` (with attackers populated):
    // zero 90-square scan, zero moves[] buffer, and passes (grp, slot) for O(1) quiet-rank lookup!
    // If `onCap` or `onQuiet` returns `bool`, returning `false` immediately stops enumeration.
    template<class OnCapture, class OnQuiet>
    inline bool for_each_legal_move(const Position& p, int side,
                                    OnCapture&& onCap, OnQuiet&& onQuiet) const {
        constexpr bool CapEarly = std::is_same_v<decltype(onCap(uint8_t{}, 0, 0)), bool>;
        constexpr bool QuietEarly = std::is_same_v<decltype(onQuiet(uint8_t{}, uint8_t{}, 0, 0)), bool>;
        if constexpr (CapEarly || QuietEarly) {
            return for_each_pseudo_pos<0>(p, side, [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t cap, uint8_t t) -> bool {
                Squares after = p.occupied;
                after.toggle(from);
                if (!cap) after.toggle(to);
                const int king = (t == QK) ? to : p.board.kingPos[side];
                if (in_check(p, after, side, king, cap ? to : -1)) return true;
                if (cap) {
                    if constexpr (CapEarly) return onCap(cap, from, to);
                    else { onCap(cap, from, to); return true; }
                } else {
                    if constexpr (QuietEarly) return onQuiet(grp, slot, from, to);
                    else { onQuiet(grp, slot, from, to); return true; }
                }
            });
        } else {
            return for_each_pseudo_pos<0>(p, side, [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t cap, uint8_t t) {
                Squares after = p.occupied;
                after.toggle(from);
                if (!cap) after.toggle(to);
                const int king = (t == QK) ? to : p.board.kingPos[side];
                if (in_check(p, after, side, king, cap ? to : -1)) return;
                if (cap) onCap(cap, from, to);
                else onQuiet(grp, slot, from, to);
            });
        }
    }

    // Legal quiet-only move enumerator: skips all captures BEFORE `in_check` and stops
    // cannon rays at the first blocker. Supports bool-returning callbacks for early exit.
    template<class OnQuiet>
    inline bool for_each_legal_quiet(const Position& p, int side, OnQuiet&& onQuiet) const {
        constexpr bool QuietEarly = std::is_same_v<decltype(onQuiet(uint8_t{}, uint8_t{}, 0, 0)), bool>;
        if constexpr (QuietEarly) {
            return for_each_pseudo_pos<1>(p, side, [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t, uint8_t t) -> bool {
                Squares after = p.occupied;
                after.toggle(from);
                after.toggle(to);
                const int king = (t == QK) ? to : p.board.kingPos[side];
                if (in_check(p, after, side, king, -1)) return true;
                return onQuiet(grp, slot, from, to);
            });
        } else {
            return for_each_pseudo_pos<1>(p, side, [&](uint8_t grp, uint8_t slot, int from, int to, uint8_t, uint8_t t) {
                Squares after = p.occupied;
                after.toggle(from);
                after.toggle(to);
                const int king = (t == QK) ? to : p.board.kingPos[side];
                if (in_check(p, after, side, king, -1)) return;
                onQuiet(grp, slot, from, to);
            });
        }
    }

    // Fast flip_material index computation for symmetric materials (no Board decode!).
    inline uint64_t flip_index(uint64_t index) const {
        uint32_t pairOf[10] = {};
        uint64_t cur = index;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const Group& gr = group[id];
            uint64_t rem = 0;
            cur = gr.radixDiv.divmod(cur, rem);
            const uint8_t twin = (id < 5) ? (uint8_t)(id + 5) : (uint8_t)(id - 5);
            pairOf[twin] = gr.flipPair[rem];
        }
        const bool useMirror = (uint16_t)pairOf[pivotGroup] >= pivotCanonical;
        uint64_t dest = 0;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t g = activeGroups[idx];
            const uint32_t pr = pairOf[g];
            dest += uint64_t(useMirror ? (pr >> 16) : (pr & 0xFFFFu)) * group[g].stride;
        }
        return dest;
    }

    static inline bool in_check(const Position& p, Squares occupied, int side,
                                int king, int captured = -1) {
        const auto& g = retro_geo();
        const auto& flying = g.routes[king][p.board.kingPos[side ^ 1]];
        if ((flying.flags & RetroGeometry::File) && !occupied.intersects(flying.between)) return true;
        for (uint8_t j = 0; j < p.attackCount[side ^ 1]; ++j) {
            const int from = p.attackers[side ^ 1][j];
            if (from == captured) continue;
            const auto& route = g.routes[from][king];
            switch (piece_type(p.board.sq[from])) {
            case QR: if ((route.flags & RetroGeometry::Line) && !occupied.intersects(route.between)) return true; break;
            case QC: if ((route.flags & RetroGeometry::Line) && occupied.one_on(route.between)) return true; break;
            case QN: if ((route.flags & RetroGeometry::Knight) && !occupied.intersects(route.between)) return true; break;
            case QP: if (route.flags & (side == kRed ? RetroGeometry::BlackPawn : RetroGeometry::RedPawn)) return true; break;
            }
        }
        return false;
    }

    inline uint64_t quiet_child_slot(uint64_t index, const Position& p,
                                     uint8_t g, uint8_t slot, int to) const {
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return count;
        if (g != pivotGroup || uint16_t(pair) < pivotCanonical)
            return index - r * gr.stride + uint16_t(pair) * gr.stride;
        uint64_t dest = uint64_t(pair >> 16) * gr.stride;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t other = activeGroups[idx];
            if (other != g) dest += group[other].rows[p.rank[other]].mirror * group[other].stride;
        }
        return dest;
    }

    inline uint64_t quiet_child(uint64_t index, const Position& p, uint32_t move) const {
        const int from = move_from(move), to = move_to(move);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* squares = gr.sqs[r].sq;
        uint8_t slot = 0;
        while (slot < gr.pieceCount && squares[slot] != from) ++slot;
        return quiet_child_slot(index, p, g, slot, to);
    }

    // Apply a quiet move to canonical Position `p` (at index `index`), producing
    // canonical Position `pOut` and its unflipped canonical index `idxOut`.
    // Sets `mirroredOut = true` if horizontal mirroring was applied to canonicalize.
    inline bool make_quiet_pos(uint64_t index, const Position& p, uint32_t move,
                               Position& pOut, uint64_t& idxOut, bool& mirroredOut) const {
        const int from = move_from(move), to = move_to(move);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* squares = gr.sqs[r].sq;
        uint8_t slot = 0;
        while (slot < gr.pieceCount && squares[slot] != from) ++slot;
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return false;
        if (g != pivotGroup || uint16_t(pair) < pivotCanonical) {
            mirroredOut = false;
            idxOut = index - r * gr.stride + uint16_t(pair) * gr.stride;
            pOut = p;
            pOut.rank[g] = uint16_t(pair);
            pOut.board.sq[to] = piece;
            pOut.board.sq[from] = 0;
            if (type == QK) pOut.board.kingPos[side_of(piece)] = (int8_t)to;
            pOut.occupied.toggle(from);
            pOut.occupied.toggle(to);
            return true;
        }
        mirroredOut = true;
        uint64_t dest = uint64_t(pair >> 16) * gr.stride;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t other = activeGroups[idx];
            if (other != g) dest += group[other].rows[p.rank[other]].mirror * group[other].stride;
        }
        idxOut = dest;
        decode<false>(dest, pOut);
        return true;
    }

    inline int quiet_child_dual_slot(uint64_t index, const Position& p,
                                     uint8_t g, uint8_t slot, int to, uint64_t out[2]) const {
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return 0;
        const uint16_t normal = uint16_t(pair);
        const uint16_t reflected = uint16_t(pair >> 16);
        if (g != pivotGroup) {
            out[0] = index - r * gr.stride + normal * gr.stride;
            return 1;
        }
        int n = 0;
        if (normal < pivotCanonical) {
            out[n++] = index - r * gr.stride + normal * gr.stride;
            if (normal != reflected) return n;
        }
        uint64_t dest = uint64_t(reflected) * gr.stride;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t other = activeGroups[idx];
            if (other != g) dest += group[other].rows[p.rank[other]].mirror * group[other].stride;
        }
        out[n++] = dest;
        return n;
    }

    inline int quiet_child_dual(uint64_t index, const Position& p, uint32_t move, uint64_t out[2]) const {
        const int from = move_from(move), to = move_to(move);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* squares = gr.sqs[r].sq;
        uint8_t slot = 0;
        while (slot < gr.pieceCount && squares[slot] != from) ++slot;
        return quiet_child_dual_slot(index, p, g, slot, to, out);
    }

    // Fast capture child ranking directly from Position `p` (avoids Board copy,
    // b.make, b.flip_material, and 90-square scan!).
    inline bool capture_child_index(const Position& p, int from, int to,
                                    const RankConfig& childCfg, bool flipped,
                                    uint64_t& idxOut) const {
        uint8_t byPieceSq[16][12];
        uint8_t byPieceN[16] = {};
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t g = activeGroups[idx];
            const Group& gr = group[g];
            const uint8_t* squares = gr.sqs[p.rank[g]].sq;
            const uint8_t n = gr.pieceCount;
            for (uint8_t k = 0; k < n; ++k) {
                int sq = squares[k];
                if (sq == to) continue;        // captured piece removed
                if (sq == from) sq = to;       // moving piece relocated
                uint8_t pc = gr.pieceType[k];
                if (flipped) {
                    sq = mirror_tb(sq);
                    pc = (pc >= 9) ? (uint8_t)(pc - 8) : (uint8_t)(pc + 8);
                }
                byPieceSq[pc][byPieceN[pc]++] = (uint8_t)sq;
            }
        }
        // Keep each indistinguishable piece bucket sorted in ascending square order.
        for (int pc = 1; pc < 16; ++pc) {
            const uint8_t cnt = byPieceN[pc];
            if (cnt >= 2) {
                uint8_t* a = byPieceSq[pc];
                // Insertion sort for 2..5 elements (branch-friendly, zero overhead).
                for (uint8_t i = 1; i < cnt; ++i) {
                    const uint8_t key = a[i];
                    int j = i - 1;
                    while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; --j; }
                    a[j + 1] = key;
                }
            }
        }
        return rank_config_from_pieces(childCfg, byPieceSq, byPieceN, idxOut);
    }

    template<class Index>
    inline void decode_board_only(Index index, Position& p) const {
        std::memset(p.board.sq, 0, sizeof(p.board.sq));
        uint64_t cur = (uint64_t)index;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const Group& gr = group[id];
            uint64_t rem = 0;
            cur = gr.radixDiv.divmod(cur, rem);
            const uint16_t r = (uint16_t)rem;
            p.rank[id] = r;
            const uint8_t* squares = gr.sqs[r].sq;
            const uint8_t* codes = gr.pieceType;
            const uint8_t n = gr.pieceCount;
            for (uint8_t k = 0; k < n; ++k) p.board.sq[squares[k]] = codes[k];
        }
    }

    // Lazily populate `p.occupied` and `p.board.kingPos[0..1]` after `decode_board_only`
    // (avoids divmod + 90-byte memset on the rare path that needs capture/flag checks).
    inline void fill_board_meta(Position& p) const {
        p.occupied = {};
        p.board.kingPos[0] = p.board.kingPos[1] = -1;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const Group& gr = group[id];
            const uint8_t* squares = gr.sqs[p.rank[id]].sq;
            const uint8_t* codes = gr.pieceType;
            const uint8_t n = gr.pieceCount;
            for (uint8_t k = 0; k < n; ++k) {
                const uint8_t sq = squares[k], code = codes[k];
                p.occupied.toggle(sq);
                if (piece_type(code) == QK) p.board.kingPos[side_of(code)] = (int8_t)sq;
            }
        }
    }

    template<class Index, class Emit>
    inline void predecessors(Index index, int side, Emit&& emit) const {
        Position p;
        decode_board_only(index, p);
        const uint16_t pivRank = p.rank[pivotGroup];
        const uint16_t pivMir = group[pivotGroup].rows[pivRank].mirror;
        const bool twoBoards = pivMir != pivRank;
        const bool otherMirrorOk = twoBoards && (pivMir < pivotCanonical);
        Index mirror = 0;
        bool haveMirror = false;
        const uint8_t gc = sideGroupCount[side];
        for (uint8_t gi = 0; gi < gc; ++gi) {
            const uint8_t id = sideGroups[side][gi];
            const Group& gr = group[id];
            const uint16_t r = p.rank[id];
            const auto& row = gr.rows[r];
            const auto stride = (Index)gr.stride;
            const auto base = index - r * stride;
            const bool isPiv = (id == pivotGroup);
            const auto* rev = gr.reverse.data();
            for (uint32_t j = row.begin; j < row.end; ++j) {
                const auto& st = rev[j];
                if (p.board.sq[st.from]) {
                    if (st.blocker <= -2) j += (uint32_t)(-2 - st.blocker);
                    continue;
                }
                if (st.blocker >= 0 && p.board.sq[st.blocker]) continue;
                const auto normal = uint16_t(st.pair);
                const auto reflected = uint16_t(st.pair >> 16);
                if (!isPiv || normal < pivotCanonical)
                    emit(base + normal * stride);
                if (isPiv ? (twoBoards && reflected < pivotCanonical) : otherMirrorOk) {
                    if (!haveMirror) {
                        for (uint8_t ai = 0; ai < activeCount; ++ai) {
                            const uint8_t g = activeGroups[ai];
                            mirror += group[g].rows[p.rank[g]].mirror * (Index)group[g].stride;
                        }
                        haveMirror = true;
                    }
                    emit(mirror - row.mirror * stride + reflected * stride);
                }
            }
        }
    }

    // Symmetric single-stream forward child: red move on stream-0 position `p`,
    // folded back into canonical stream-0 index via flip_material().
    inline uint64_t quiet_child_sym_slot(const Position& p, uint8_t g, uint8_t slot, int to) const {
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return count;
        const uint16_t newRank = uint16_t(pair);
        uint32_t pairOf[10] = {};
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const uint8_t twin = (id < 5) ? (uint8_t)(id + 5) : (uint8_t)(id - 5);
            const uint16_t rk = (id == g) ? newRank : p.rank[id];
            pairOf[twin] = group[id].flipPair[rk];
        }
        const bool useMirror = (uint16_t)pairOf[pivotGroup] >= pivotCanonical;
        uint64_t dest = 0;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const uint32_t pr = pairOf[id];
            dest += uint64_t(useMirror ? (pr >> 16) : (pr & 0xFFFFu)) * group[id].stride;
        }
        return dest;
    }

    inline uint64_t quiet_child_sym(const Position& p, uint32_t move) const {
        const int from = move_from(move), to = move_to(move);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* squares = gr.sqs[r].sq;
        uint8_t slot = 0;
        while (slot < gr.pieceCount && squares[slot] != from) ++slot;
        return quiet_child_sym_slot(p, g, slot, to);
    }

    // Dual-orientation variant of quiet_child_sym (matches quiet_child_dual when
    // the flipped child lands on a self-symmetric pivot rank).
    inline int quiet_child_sym_dual_slot(const Position& p, uint8_t g, uint8_t slot, int to,
                                         uint64_t out[2]) const {
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint32_t pair = gr.moves[(size_t(r) * gr.pieceCount + slot) * 90 + to];
        if (pair == kNoRank) return 0;
        const uint16_t newRank = uint16_t(pair);
        uint32_t pairOf[10] = {};
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const uint8_t twin = (id < 5) ? (uint8_t)(id + 5) : (uint8_t)(id - 5);
            const uint16_t rk = (id == g) ? newRank : p.rank[id];
            pairOf[twin] = group[id].flipPair[rk];
        }
        const uint16_t pivNorm = uint16_t(pairOf[pivotGroup]);
        const uint16_t pivMir = uint16_t(pairOf[pivotGroup] >> 16);
        int n = 0;
        if (pivNorm < pivotCanonical) {
            uint64_t d0 = 0;
            for (uint8_t idx = 0; idx < activeCount; ++idx) {
                const uint8_t id = activeGroups[idx];
                d0 += uint64_t(pairOf[id] & 0xFFFFu) * group[id].stride;
            }
            out[n++] = d0;
            if (pivNorm != pivMir) return n;
        }
        uint64_t d1 = 0;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            d1 += uint64_t(pairOf[id] >> 16) * group[id].stride;
        }
        if (n == 0 || d1 != out[0]) out[n++] = d1;
        return n;
    }

    inline int quiet_child_sym_dual(const Position& p, uint32_t move, uint64_t out[2]) const {
        const int from = move_from(move), to = move_to(move);
        const auto piece = p.board.sq[from], type = piece_type(piece);
        const uint8_t g = (uint8_t)(side_of(piece) * 5 + (type == QP ? 4 : type <= QC ? type - 1 : 0));
        const Group& gr = group[g];
        const uint16_t r = p.rank[g];
        const uint8_t* squares = gr.sqs[r].sq;
        uint8_t slot = 0;
        while (slot < gr.pieceCount && squares[slot] != from) ++slot;
        return quiet_child_sym_dual_slot(p, g, slot, to, out);
    }

    // Symmetric single-stream predecessors: given stream-0 index `v`, emit all
    // canonical stream-0 indices `u` that have a red quiet move reaching `v`
    // (after flip_material). Preserves move multiplicity across mirror boundaries.
    template<class Index, class Emit>
    inline void predecessors_sym(Index v, Emit&& emit) const {
        // Step 1: decode v -> B1; check if v has two physical representatives.
        uint16_t bRank[10] = {};
        uint64_t cur = (uint64_t)v;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            uint64_t rem = 0;
            cur = group[id].radixDiv.divmod(cur, rem);
            bRank[id] = (uint16_t)rem;
        }
        const bool twoBoards = group[pivotGroup].rows[bRank[pivotGroup]].mirror != bRank[pivotGroup];

        // Step 2: Q1 = flip_material(B1) in non-canonicalized (full validCount) ranks.
        Position q;
        q.board.clear();
        q.occupied = {};
        Index qNormalIdx = 0;
        Index qMirrorIdx = 0;
        uint16_t qPivotNormal = 0;
        uint16_t qPivotMirror = 0;
        for (uint8_t idx = 0; idx < activeCount; ++idx) {
            const uint8_t id = activeGroups[idx];
            const uint8_t twin = (id < 5) ? (uint8_t)(id + 5) : (uint8_t)(id - 5);
            const uint32_t fp = group[id].flipPair[bRank[id]];
            const uint16_t nr = uint16_t(fp);
            const uint16_t mr = uint16_t(fp >> 16);
            q.rank[twin] = nr;
            qNormalIdx += (Index)nr * (Index)group[twin].stride;
            qMirrorIdx += (Index)mr * (Index)group[twin].stride;
            if (twin == pivotGroup) { qPivotNormal = nr; qPivotMirror = mr; }
            const GroupDesc& tdesc = *cfg.desc[twin];
            const auto& sqs = tdesc.combos[nr].squares;
            for (size_t k = 0; k < sqs.size(); ++k) {
                const uint8_t sq = sqs[k];
                q.board.sq[sq] = tdesc.pieceType[k];
                q.occupied.toggle(sq);
            }
        }

        // Step 3: unmake all RED moves from Q1.
        // Note: if pivotGroup is red, q.rank[pivotGroup] might be >= pivotCanonical!
        // So we must ensure reverse moves exist for full validCount on red groups
        // when symmetric == true (or simply handle red pivot non-canonical via mirror).
        const uint8_t gc = sideGroupCount[kRed];
        for (uint8_t gi = 0; gi < gc; ++gi) {
            const uint8_t id = sideGroups[kRed][gi];
            const Group& gr = group[id];
            const uint16_t rk = q.rank[id];
            const auto stride = (Index)gr.stride;
            const auto base = qNormalIdx - rk * stride;
            const uint16_t rkMir = (uint16_t)(group[id < 5 ? id + 5 : id - 5].flipPair[bRank[id < 5 ? id + 5 : id - 5]] >> 16);
            const auto mbase = qMirrorIdx - rkMir * stride;
            const auto& row = gr.rows[rk];
            const bool isPiv = (id == pivotGroup);
            const auto* rev = gr.reverse.data();
            for (uint32_t j = row.begin; j < row.end; ++j) {
                const auto& st = rev[j];
                if (q.board.sq[st.from]) {
                    if (st.blocker <= -2) j += (uint32_t)(-2 - st.blocker);
                    continue;
                }
                if (st.blocker >= 0 && q.board.sq[st.blocker]) continue;
                const auto normal = uint16_t(st.pair);
                const auto reflected = uint16_t(st.pair >> 16);
                const bool pCanon = isPiv ? (normal < pivotCanonical) : (qPivotNormal < pivotCanonical);
                if (pCanon) emit(base + normal * stride);
                const bool mpCanon = isPiv ? (reflected < pivotCanonical) : (qPivotMirror < pivotCanonical);
                if (twoBoards && mpCanon) emit(mbase + reflected * stride);
            }
        }
    }
};

} // namespace xq
