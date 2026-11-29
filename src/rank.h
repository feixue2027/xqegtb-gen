// rank.h - Compact-square mapping, the 36 rank descriptors, combinatorial
// ranking with left-right mirror double ranks, and mixed-radix index config.
// This module reproduces the index layout consumed by Pikafish's
// cyclone_egtb_index (verified field by field against the reference):
//   * ten groups: 0 = red K+A+B, 1..4 = red R/N/C/P, 5 = black K+A+B,
//     6..9 = black R/N/C/P;
//   * 36 effective descriptors (red 1..18, black 21..38);
//   * indistinguishable-piece runs enumerated in ascending board-square
//     order, runs combined with the LAST run outermost;
//   * canonical/non-canonical two-segment continuous ranking with
//     lookup[rawKey] = normalRank | (mirrorRank << 16);
//   * pivot group = smallest canonicalCount*10000/validCount;
//   * global index = sum(rank_g * stride_g), pivot radix = canonicalCount.
#pragma once
#include <cstdint>
#include <array>
#include <vector>
#include <optional>
#include <string>

namespace xq {

// Queryer piece type ids (red base; black = red + 8).
constexpr uint8_t QK = 1, QR = 2, QN = 3, QC = 4, QA = 5, QB = 6, QP = 7;

struct SideMaterial {
    uint8_t advisor = 0, bishop = 0, knight = 0, rook = 0, cannon = 0, pawn = 0;
    bool operator==(const SideMaterial& o) const {
        return advisor == o.advisor && bishop == o.bishop && knight == o.knight &&
               rook == o.rook && cannon == o.cannon && pawn == o.pawn;
    }
    bool operator!=(const SideMaterial& o) const { return !(*this == o); }
    bool empty() const {
        return advisor == 0 && bishop == 0 && knight == 0 && rook == 0 &&
               cannon == 0 && pawn == 0;
    }
};

struct MaterialSignature {
    SideMaterial red, black;
    bool operator==(const MaterialSignature& o) const {
        return red == o.red && black == o.black;
    }
    bool operator!=(const MaterialSignature& o) const { return !(*this == o); }
};

// Parse a table name like "KPK" / "KABNCRP" (first K = red side, second K
// switches to black). Returns nullopt on invalid material.
std::optional<MaterialSignature> parse_material_name(const std::string& name);

// Canonical table name: each side written in K A B R N C P order.
std::string material_name(const MaterialSignature& sig);

// One enumerated legal combination of a descriptor.
struct Combo {
    std::vector<uint8_t> squares;   // board squares in descriptor order
    uint32_t normalRank = 0;        // rank within the full (two-segment) order
    bool canonical = false;
};

struct GroupDesc {
    uint8_t id = 0;
    uint8_t pieceCount = 0;
    std::array<uint8_t, 6> pieceType{};      // queryer type ids (red base or +8)
    uint16_t validCount = 0;                 // number of legal combinations
    uint16_t canonicalCount = 0;             // canonical combinations (first segment)
    std::vector<uint16_t> multiplier;        // mixed-radix multipliers
    uint32_t rawSpaceSize = 0;               // lookup size
    std::vector<uint32_t> lookup;            // rawKey -> normalRank | mirrorRank<<16
    std::vector<Combo> combos;               // rank -> combination (rank order)
};

// O(1) compact-square lookup: table[black][redType][square] -> compact id
// (or -1). Black restricted pieces (K/A/B/P) are pre-mirrored top-bottom.
int compact_count(uint8_t redType);
int compact_id(uint8_t redType, int square);
int mirror_tb(int square);

struct CompactLut {
    int8_t table[2][8][90];
    int counts[8];
    CompactLut();
    static const CompactLut& instance();
};

// Runtime singleton: builds all 36 descriptors once.
class RankTables {
public:
    static const RankTables& instance();
    const GroupDesc* descriptor(uint8_t id) const;   // 1..18, 21..38

private:
    RankTables();
    std::vector<std::optional<GroupDesc>> desc_;
};

// Rank configuration of one table (mirrors the generator's TableMeta).
struct RankConfig {
    uint8_t pivotGroup = 0;
    uint8_t totalPieces = 0;
    uint8_t activeGroupCount = 0;
    std::array<uint8_t, 10> activeGroups{};
    std::array<uint8_t, 10> descriptorId{};
    std::array<const GroupDesc*, 10> desc{};
    std::array<uint64_t, 10> stride{};
    uint64_t logicalEntryCount = 0;
};

// Build the rank config for a material signature (nullptr descriptors mark
// empty groups). Returns nullopt if the material is invalid for ranking.
std::optional<RankConfig> build_rank_config(const MaterialSignature& sig);

// The material signature of one table, canonicalized (stronger side = red).
// `flipped` receives whether a swap happened relative to the input.
MaterialSignature canonical_material(const MaterialSignature& sig, bool* flipped);

// The 4-byte "aux" field of the container header (the word right after the
// magic, with the stream count in the low 2 bits).  Measured against the
// reference: it is a mixed-radix material key
//   P 1   B 36   A 324   C 2916   N 26244   R 236196        (red)
//   P 6   B 108  A 972   C 8748   N 78732   R 708588        (black)
// verified on KPK/KPPK/KCK/KCKP/KCCK/KCCKP/KCCKPP/KCKPP and on
// KRK/KNK/KAK/KBK/KRKB/KRKN/KRKA/KRKC/KAKA/KBKB/KCKC/KNKN/KPKP/KPPKP.
uint32_t material_aux(const MaterialSignature& sig);

} // namespace xq
