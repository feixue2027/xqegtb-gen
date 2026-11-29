// solver_external.h - Backend C (Tier 5): External-Memory Sharded Wu-Beal
// Retrograde Solver with sequential NVMe bucket exchange, 2-phase cross-shard
// loss verification, per-layer checkpointing, and zero-transpose streaming
// container output. Breaks the physical RAM ceiling for 100B+ pawnless tables.
#pragma once
#include "generator.h"

namespace xq {

bool run_backend_external(const MaterialSignature& sig, const RankConfig& cfg,
                          const GenConfig& genCfg, DepStore& deps, int parentRefs,
                          bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                          std::string& errOut);

} // namespace xq
