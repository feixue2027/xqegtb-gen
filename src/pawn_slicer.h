// pawn_slicer.h - Pawn-Rank DAG Slicer (Tier 3) for pawned Xiangqi endgames.
//
// Partitions the table by (sorted red pawn ranks, sorted black pawn ranks),
// solves slices in descending pawn-progress DAG order (keeping only the active
// slice and its direct +1-push child slices in RAM), and performs a strictly
// sequential multi-way streaming merge directly into Pikafish-compatible
// `.lzw`, `.lzdtc`, `.lzdtm`, and `.info` files.
#pragma once
#include "generator.h"

namespace xq {

// Returns true if the table has at least one red or black pawn (eligible for Pawn Slicing).
inline bool can_pawn_slice(const MaterialSignature& sig) {
    return sig.red.pawn > 0 || sig.black.pawn > 0;
}

// Budget-independent geometry shared by the planner and the offline route catalogue.
struct PawnSliceGeometry {
    struct Layer {
        int progress = 0;
        uint64_t totalFactor = 0;
        uint64_t maxSliceFactor = 0;
    };
    uint64_t nonPawnProduct = 1;
    uint64_t mergeStride = 1;
    uint64_t redAxisCount = 1;
    uint64_t mergeEntriesFactor = 1;
    int numSlices = 0;
    std::vector<Layer> layers;  // descending progress; factors are in pawn-axis ranks
};

PawnSliceGeometry pawn_slice_geometry(const RankConfig& cfg);

// Preflight RAM/disk/layer plan for the Pawn Slicer backend.
struct PawnSlicePlan {
    bool valid = false;
    bool feasible = false;
    int numSlices = 0;
    int numLayers = 0;
    int bucketLayers = 0;
    int bitmapLayers = 0;
    int ramChildLayers = 0;
    int diskChildLayers = 0;
    uint64_t maxSliceEntries = 0;
    uint64_t estPeakRamBytes = 0;      // Peak solve RAM across all layers + merge buffer + optional rep DTM
    uint64_t estMergeBufBytes = 0;     // Pass 1/2 merge working buffers
    uint64_t estTmpDiskBytes = 0;      // Slice LZ4 temp files (+ active bitmap delta scratch)
    uint64_t minRequiredRamBytes = 0;  // Minimum solveBudget needed for PawnSlice to be feasible
    std::string reason;                // Non-empty when !feasible
};

// Fast exact preflight planner using only RankConfig (no RetroLayout build needed).
// Models per-layer automatic buckets/bitmap switching, adjacent P+1 child cache
// (ram-evict vs disk-lru), Pass 1/2 merge buffers, and Phase 2 global rep-DTM.
PawnSlicePlan plan_pawn_slicer(const MaterialSignature& sig,
                               const RankConfig& cfg,
                               uint64_t solveBudgetBytes,
                               uint64_t totalHashBytes,
                               bool needDtm,
                               bool forceSliceBitmap,
                               bool packInvalidDist, uint64_t packedDistanceBytes = 0);

// Run the Pawn Slicer backend for `sig`. Writes `.lzw`, `.lzdtc` (if saveDtc),
// `.lzdtm`, `.info` and registers the finished table in `deps`.
bool run_pawn_slicer(const MaterialSignature& sig, const RankConfig& cfg,
                     const GenConfig& genCfg, DepStore& deps, int parentRefs,
                     bool keepWdl, std::vector<uint8_t> (&wdlOut)[2],
                     std::string& errOut);

} // namespace xq
