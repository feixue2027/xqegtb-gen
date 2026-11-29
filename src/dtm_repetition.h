#pragma once

#include "chase.h"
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

// Refine provisional DTM in place, without recomputing WDL or chase marks.
// tc.dtm keeps repetition flags so callers can verify the phase independently.
// The capture lookup reads *smaller* DTM tables only.
bool refine_repetition_dtm(TableCtx&, bool thinkDoubleChase, const DtmCaptureLookup&);

} // namespace xq
