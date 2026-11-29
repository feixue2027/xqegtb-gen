// rank.cpp - see rank.h
#include "rank.h"
#include <algorithm>
#include <functional>
#include <map>
#include <cctype>
#include <climits>
#include <stdexcept>

namespace xq {

// ---------------------------------------------------------------------------
// Public compact lookup
// ---------------------------------------------------------------------------
CompactLut::CompactLut() {
    for (int pt = 0; pt < 8; ++pt) {
        counts[pt] = compact_count((uint8_t)pt);
        const bool restricted = (pt == QK || pt == QA || pt == QB || pt == QP);
        for (int sq = 0; sq < 90; ++sq) {
            table[0][pt][sq] = (int8_t)compact_id((uint8_t)pt, sq);
            const int bsq = restricted ? mirror_tb(sq) : sq;
            table[1][pt][sq] = (int8_t)compact_id((uint8_t)pt, bsq);
        }
    }
}

const CompactLut& CompactLut::instance() {
    static const CompactLut lut;
    return lut;
}

// ---------------------------------------------------------------------------
// Compact-square tables (red orientation), matching the reference layout.
// ---------------------------------------------------------------------------
namespace {

constexpr int kKingSquares[] = {3, 4, 5, 12, 13, 14, 21, 22, 23};      // 9
constexpr int kAdvisorSquares[] = {3, 5, 13, 21, 23};                  // 5
constexpr int kBishopSquares[] = {2, 6, 18, 22, 26, 38, 42};           // 7
constexpr int kPawnSquares[] = {                                       // 55
    27, 29, 31, 33, 35, 36, 38, 40, 42, 44,
    45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74,
    75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89};

int rank_of(int sq) { return sq / 9; }
int file_of(int sq) { return sq % 9; }
int mirror_lr(int sq) { return rank_of(sq) * 9 + (8 - file_of(sq)); }

} // namespace

int mirror_tb(int sq) { return (9 - rank_of(sq)) * 9 + file_of(sq); }

int compact_count(uint8_t redType) {
    switch (redType) {
    case QK: return 9;
    case QA: return 5;
    case QB: return 7;
    case QP: return 55;
    default: return 90;
    }
}

int compact_id(uint8_t redType, int square) {
    if (square < 0 || square >= 90) return -1;
    switch (redType) {
    case QK:
        for (int i = 0; i < 9; ++i) if (kKingSquares[i] == square) return i;
        return -1;
    case QA:
        for (int i = 0; i < 5; ++i) if (kAdvisorSquares[i] == square) return i;
        return -1;
    case QB:
        for (int i = 0; i < 7; ++i) if (kBishopSquares[i] == square) return i;
        return -1;
    case QP:
        for (int i = 0; i < 55; ++i) if (kPawnSquares[i] == square) return i;
        return -1;
    default:
        return square;
    }
}

namespace {

std::vector<int> red_legal_squares(uint8_t redType) {
    switch (redType) {
    case QK: return {std::begin(kKingSquares), std::end(kKingSquares)};
    case QA: return {std::begin(kAdvisorSquares), std::end(kAdvisorSquares)};
    case QB: return {std::begin(kBishopSquares), std::end(kBishopSquares)};
    case QP: return {std::begin(kPawnSquares), std::end(kPawnSquares)};
    default: {
        std::vector<int> v(90);
        for (int i = 0; i < 90; ++i) v[i] = i;
        return v;
    }
    }
}

bool black_needs_mirror(uint8_t blackType) {
    const uint8_t redType = (uint8_t)(blackType - 8);
    return redType == QK || redType == QA || redType == QB || redType == QP;
}

// ---------------------------------------------------------------------------
// The 36 descriptors
// ---------------------------------------------------------------------------
struct DescSpec {
    uint8_t id;
    uint8_t pieceType[5];
    uint8_t pieceCount;
};

constexpr DescSpec kRedSpecs[] = {
    {1,  {QK}, 1},
    {2,  {QK, QA}, 2},
    {3,  {QK, QB}, 2},
    {4,  {QK, QA, QA}, 3},
    {5,  {QK, QA, QB}, 3},
    {6,  {QK, QB, QB}, 3},
    {7,  {QK, QA, QA, QB}, 4},
    {8,  {QK, QA, QB, QB}, 4},
    {9,  {QK, QA, QA, QB, QB}, 5},
    {10, {QR}, 1},
    {11, {QN}, 1},
    {12, {QC}, 1},
    {13, {QP}, 1},
    {14, {QR, QR}, 2},
    {15, {QN, QN}, 2},
    {16, {QC, QC}, 2},
    {17, {QP, QP}, 2},
    {18, {QP, QP, QP}, 3},
};
constexpr uint8_t kBlackOffset = 20;

// ---------------------------------------------------------------------------
// build_lookup: enumerate combinations, rank canonical-first
// ---------------------------------------------------------------------------
struct RawCombo {
    std::vector<uint8_t> squares;
    std::vector<uint8_t> mirrored;
    uint64_t rawKey = 0, mirrorKey = 0;
    bool canonical = false;
};

void build_lookup_impl(GroupDesc& d) {
    const uint8_t n = d.pieceCount;

    std::vector<int> runStart, runLen;
    for (uint8_t i = 0; i < n;) {
        const int start = i;
        while (i < n && d.pieceType[i] == d.pieceType[start]) ++i;
        runStart.push_back(start);
        runLen.push_back(i - start);
    }
    const int numRuns = (int)runStart.size();

    std::vector<std::vector<int>> runSquares(numRuns);
    for (int r = 0; r < numRuns; ++r) {
        const uint8_t pt = d.pieceType[runStart[r]];
        if (pt >= 9 && black_needs_mirror(pt)) {
            for (int s : red_legal_squares((uint8_t)(pt - 8)))
                runSquares[r].push_back(mirror_tb(s));
        } else if (pt >= 9) {
            runSquares[r] = red_legal_squares((uint8_t)(pt - 8));
        } else {
            runSquares[r] = red_legal_squares(pt);
        }
        std::sort(runSquares[r].begin(), runSquares[r].end());
    }

    auto compact_id_fn = [&](int idx, int square) -> int {
        const uint8_t pt = d.pieceType[idx];
        if (pt >= 9) {
            if (black_needs_mirror(pt))
                return compact_id((uint8_t)(pt - 8), mirror_tb(square));
            return compact_id((uint8_t)(pt - 8), square);
        }
        return compact_id(pt, square);
    };

    std::vector<RawCombo> combos;
    std::vector<uint8_t> chosen(n);

    std::function<void(int)> rec = [&](int runPos) {
        if (runPos < 0) {
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    if (chosen[i] == chosen[j]) return;
            RawCombo c;
            c.squares.assign(chosen.begin(), chosen.end());
            uint64_t key = 0;
            for (uint8_t i = 0; i < n; ++i)
                key += (uint64_t)compact_id_fn(i, chosen[i]) * d.multiplier[i];
            c.rawKey = key;
            c.mirrored.resize(n);
            for (int r = 0; r < numRuns; ++r) {
                std::vector<int> m;
                for (int k = 0; k < runLen[r]; ++k)
                    m.push_back(mirror_lr(chosen[runStart[r] + k]));
                std::sort(m.begin(), m.end());
                for (int k = 0; k < runLen[r]; ++k)
                    c.mirrored[runStart[r] + k] = (uint8_t)m[k];
            }
            uint64_t mkey = 0;
            for (uint8_t i = 0; i < n; ++i)
                mkey += (uint64_t)compact_id_fn(i, c.mirrored[i]) * d.multiplier[i];
            c.mirrorKey = mkey;
            c.canonical = true;
            for (int r = numRuns - 1; r >= 0; --r) {
                bool decided = false;
                for (int k = 0; k < runLen[r]; ++k) {
                    const int a = chosen[runStart[r] + k];
                    const int b = c.mirrored[runStart[r] + k];
                    if (a != b) { c.canonical = a < b; decided = true; break; }
                }
                if (decided) break;
            }
            combos.push_back(std::move(c));
            return;
        }
        const int r = runPos, start = runStart[r], len = runLen[r];
        std::vector<uint8_t> combo;
        std::function<void(int, int)> pick = [&](int p, int next) {
            if (p == len) {
                for (int k = 0; k < len; ++k) chosen[start + k] = combo[k];
                rec(runPos - 1);
                return;
            }
            for (int i = next; i < (int)runSquares[r].size(); ++i) {
                combo.push_back((uint8_t)runSquares[r][i]);
                pick(p + 1, i + 1);
                combo.pop_back();
            }
        };
        pick(0, 0);
    };
    rec(numRuns - 1);

    auto enumLess = [&](const RawCombo& a, const RawCombo& b) {
        for (int r = numRuns - 1; r >= 0; --r)
            for (int k = 0; k < runLen[r]; ++k) {
                const int aa = a.squares[runStart[r] + k];
                const int bb = b.squares[runStart[r] + k];
                if (aa != bb) return aa < bb;
            }
        return false;
    };
    std::stable_sort(combos.begin(), combos.end(),
                     [&](const RawCombo& a, const RawCombo& b) {
                         if (a.canonical != b.canonical) return a.canonical > b.canonical;
                         return enumLess(a, b);
                     });

    d.validCount = (uint16_t)combos.size();
    d.canonicalCount = 0;
    for (const auto& c : combos) if (c.canonical) ++d.canonicalCount;

    std::map<uint64_t, uint16_t> rankOf;
    for (uint16_t i = 0; i < combos.size(); ++i) rankOf[combos[i].rawKey] = i;

    d.lookup.assign(d.rawSpaceSize, 0xFFFFFFFFu);
    d.combos.clear();
    d.combos.reserve(combos.size());
    for (uint16_t i = 0; i < combos.size(); ++i) {
        const auto& c = combos[i];
        const uint16_t mirrorRank = rankOf[c.mirrorKey];
        // low 16 = normal rank (validCount domain), high 16 = the rank of the
        // left-right mirrored combination.  The reference stores the *real*
        // mirror rank here (cyclone_egtb_index.cpp: lookup = normal | mirror<<16);
        // the pivot group's index decides globally whether the mirror column is
        // used, so the high column must be exact for every group.
        d.lookup[c.rawKey] = (uint32_t)i | ((uint32_t)mirrorRank << 16);
        Combo out;
        out.squares = c.squares;
        out.normalRank = i;
        out.canonical = c.canonical;
        d.combos.push_back(std::move(out));
    }
}

void fill_descriptor(GroupDesc& d, uint8_t id, const uint8_t* types, uint8_t count) {
    d.id = id;
    d.pieceCount = count;
    std::fill(d.pieceType.begin(), d.pieceType.end(), (uint8_t)0);
    for (uint8_t i = 0; i < count; ++i) d.pieceType[i] = types[i];
    d.multiplier.assign(count, 0);
    std::vector<int> legalCount;
    for (uint8_t i = 0; i < count; ++i)
        legalCount.push_back(compact_count((uint8_t)(types[i] >= 9 ? types[i] - 8 : types[i])));
    std::vector<uint64_t> mult(count);
    mult[0] = 1;
    for (uint8_t i = 1; i < count; ++i) mult[i] = mult[i - 1] * legalCount[i - 1];
    d.rawSpaceSize = (uint32_t)(mult[count - 1] * legalCount[count - 1]);
    for (uint8_t i = 0; i < count; ++i) d.multiplier[i] = (uint16_t)mult[i];
    build_lookup_impl(d);
}

} // namespace

// ---------------------------------------------------------------------------
// RankTables
// ---------------------------------------------------------------------------
RankTables::RankTables() {
    desc_.resize(40);
    for (const auto& spec : kRedSpecs) {
        GroupDesc& d = desc_[spec.id].emplace();
        fill_descriptor(d, spec.id, spec.pieceType, spec.pieceCount);
    }
    for (const auto& spec : kRedSpecs) {
        const uint8_t id = (uint8_t)(spec.id + kBlackOffset);
        uint8_t types[5];
        for (uint8_t i = 0; i < spec.pieceCount; ++i) types[i] = (uint8_t)(spec.pieceType[i] + 8);
        GroupDesc& d = desc_[id].emplace();
        fill_descriptor(d, id, types, spec.pieceCount);
    }
}

const RankTables& RankTables::instance() {
    static const RankTables t;
    return t;
}

const GroupDesc* RankTables::descriptor(uint8_t id) const {
    if (id == 0 || id >= desc_.size() || !desc_[id]) return nullptr;
    return &*desc_[id];
}

// ---------------------------------------------------------------------------
// Material names
// ---------------------------------------------------------------------------
std::optional<MaterialSignature> parse_material_name(const std::string& name) {
    if (name.empty()) return std::nullopt;
    if (name[0] != 'K' && name[0] != 'k') return std::nullopt;

    MaterialSignature out;
    SideMaterial* cur = &out.red;
    int kCount = 0;
    for (char raw : name) {
        const char c = (char)std::toupper((unsigned char)raw);
        uint8_t t;
        switch (c) {
        case 'K': t = QK; break;
        case 'A': t = QA; break;
        case 'B': t = QB; break;
        case 'N': t = QN; break;
        case 'R': t = QR; break;
        case 'C': t = QC; break;
        case 'P': t = QP; break;
        default: return std::nullopt;
        }
        if (t == QK) {
            ++kCount;
            if (kCount == 1) continue;
            if (kCount == 2) { cur = &out.black; continue; }
            return std::nullopt;
        }
        switch (t) {
        case QA: ++cur->advisor; break;
        case QB: ++cur->bishop; break;
        case QN: ++cur->knight; break;
        case QR: ++cur->rook; break;
        case QC: ++cur->cannon; break;
        case QP: ++cur->pawn; break;
        }
    }
    if (kCount != 2) return std::nullopt;
    const auto valid = [](const SideMaterial& s) {
        return s.advisor <= 2 && s.bishop <= 2 && s.knight <= 2 && s.rook <= 2 &&
               s.cannon <= 2 && s.pawn <= 3;
    };
    if (!valid(out.red) || !valid(out.black)) return std::nullopt;
    return out;
}

std::string material_name(const MaterialSignature& sig) {
    std::string name;
    for (const SideMaterial& side : {sig.red, sig.black}) {
        name += 'K';
        name.append(side.advisor, 'A');
        name.append(side.bishop, 'B');
        name.append(side.rook, 'R');
        name.append(side.knight, 'N');
        name.append(side.cannon, 'C');
        name.append(side.pawn, 'P');
    }
    return name;
}

MaterialSignature canonical_material(const MaterialSignature& sig, bool* flipped) {
    // File orientation (validated against the 18.2 autoList): compare rooks,
    // combined knights/cannons, pawns and combined advisors/bishops, then
    // prefer cannons and advisors as tie-breakers. This is NOT the aux order.
    const auto order = [](const SideMaterial& m) {
        return std::array<int, 6>{m.rook, m.knight + m.cannon, m.pawn,
                                  m.advisor + m.bishop, m.cannon, m.advisor};
    };
    const bool swap = order(sig.red) < order(sig.black);
    if (flipped) *flipped = swap;
    return swap ? MaterialSignature{sig.black, sig.red} : sig;
}

// ---------------------------------------------------------------------------
// Material key (container "aux" field)
// ---------------------------------------------------------------------------
uint32_t material_aux(const MaterialSignature& sig) {
    // Mixed-radix key over the material signature.  The weights are the
    // reference's own numbers, measured directly from GenNewTb.exe output by
    // generating one table per piece type (see rank.h).  Red and black differ:
    // every non-pawn black piece counts 3x its red counterpart, a black pawn 6x.
    auto side = [](const SideMaterial& m, bool black) -> uint64_t {
        const uint64_t k = black ? 3u : 1u;
        return uint64_t(m.pawn) * 1u * (black ? 6u : 1u) +
               uint64_t(m.bishop) * 36u * k +
               uint64_t(m.advisor) * 324u * k +
               uint64_t(m.cannon) * 2916u * k +
               uint64_t(m.knight) * 26244u * k +
               uint64_t(m.rook) * 236196u * k;
    };
    const auto direct = side(sig.red, false) + side(sig.black, true);
    const auto flipped = side(sig.black, false) + side(sig.red, true);
    return (uint32_t)std::min(direct, flipped);
}

// ---------------------------------------------------------------------------
// Rank config
// ---------------------------------------------------------------------------
namespace {

uint8_t kab_descriptor_id(uint8_t advisors, uint8_t bishops) {
    static constexpr uint8_t table[3][3] = {
        {1, 3, 6},
        {2, 5, 8},
        {4, 7, 9}};
    return table[advisors][bishops];
}

uint8_t single_descriptor_id(int group, uint8_t count) {
    const bool black = group >= 6;
    const int g = black ? group - 5 : group;
    static constexpr uint8_t base[4][4] = {
        {0, 10, 14, 0},
        {0, 11, 15, 0},
        {0, 12, 16, 0},
        {0, 13, 17, 18}};
    const uint8_t red = base[g - 1][count];
    if (red == 0) return 0;
    return black ? (uint8_t)(red + 20) : red;
}

} // namespace

std::optional<RankConfig> build_rank_config(const MaterialSignature& sig) {
    RankConfig cfg;
    cfg.descriptorId[0] = kab_descriptor_id(sig.red.advisor, sig.red.bishop);
    cfg.descriptorId[5] = (uint8_t)(kab_descriptor_id(sig.black.advisor, sig.black.bishop) + 20);
    cfg.descriptorId[1] = single_descriptor_id(1, sig.red.rook);
    cfg.descriptorId[2] = single_descriptor_id(2, sig.red.knight);
    cfg.descriptorId[3] = single_descriptor_id(3, sig.red.cannon);
    cfg.descriptorId[4] = single_descriptor_id(4, sig.red.pawn);
    cfg.descriptorId[6] = single_descriptor_id(6, sig.black.rook);
    cfg.descriptorId[7] = single_descriptor_id(7, sig.black.knight);
    cfg.descriptorId[8] = single_descriptor_id(8, sig.black.cannon);
    cfg.descriptorId[9] = single_descriptor_id(9, sig.black.pawn);

    const RankTables& rt = RankTables::instance();

    int bestRatio = INT32_MAX;
    uint8_t pivot = 0;
    uint8_t totalPcs = 0;
    for (unsigned g = 0; g < 10; ++g) {
        const auto* d = rt.descriptor(cfg.descriptorId[g]);
        cfg.desc[g] = d;
        if (!d) continue;
        cfg.activeGroups[cfg.activeGroupCount++] = (uint8_t)g;
        totalPcs += d->pieceCount;
        const int ratio = (int)d->canonicalCount * 10000 / d->validCount;
        if (ratio < bestRatio) { bestRatio = ratio; pivot = (uint8_t)g; }
    }
    cfg.pivotGroup = pivot;
    cfg.totalPieces = totalPcs;

    uint64_t count = 1;
    for (unsigned g = 0; g < 10; ++g) {
        const auto* d = cfg.desc[g];
        if (!d) continue;
        cfg.stride[g] = count;
        const uint64_t radix = (g == pivot) ? d->canonicalCount : d->validCount;
        if (radix != 0 && count > UINT64_MAX / radix) return std::nullopt;
        count *= radix;
    }
    cfg.logicalEntryCount = count;
    return cfg;
}

} // namespace xq
