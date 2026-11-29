// solver_bitmap.h - Backend B (Tier 4): Wu-Beal 4-bit Bitmap Retrograde Solver
// with 64-bit word scanning (ctz64), on-the-fly capture-loss delay bucketing,
// per-distance gap-varint/LZ4 delta files on disk, and 1 MiB-window streaming
// merge directly into `.lzw`, `.lzdtc`, `.lzdtm`, and `.info`.
//
// Peak RAM (non-rep): ~1.25 B/index (2-stream) or ~0.625 B/index (symmetric).
#pragma once
#include "generator.h"

namespace xq {

bool run_backend_bitmap(const MaterialSignature& sig, const RankConfig& cfg,
                        const GenConfig& genCfg, DepStore& deps, int parentRefs,
                        bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                        std::string& errOut);

} // namespace xq
