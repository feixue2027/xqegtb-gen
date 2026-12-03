// generator.h - Table generation driver: dependency closure, per-table
// enumeration, auto-routed DTC/DTM retrograde backends (Compact A, Pawn Slicer,
// Wu-Beal Bitmap B, External Sharded C), WDL derivation, and streaming output.
#pragma once
#include "chess.h"
#include "container.h"
#include "dep_store.h"
#include "rank.h"
#include "retro_common.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace xq {

bool needs_reference_rules(const MaterialSignature& sig);
std::vector<MaterialSignature> dependency_closure(const std::vector<MaterialSignature>& targets);

enum class SolverMode {
    Auto,       // Automatic routing across Backend A / Pawn Slicer / Backend B / Backend C
    Compact,    // Force Backend A (in-memory u16 in-place + u8 counter)
    PawnSlice,  // Force Pawn Slicer wrapper (falls back to Auto if no pawns)
    Bitmap,     // Force Backend B (Wu-Beal 4-bit bitmap + disk delta merge)
    External,   // Force Backend C (external-memory sharded Wu-Beal + buckets)
};

enum class VerifyLevel {
    Off,        // Legacy file-exists-nonempty check only
    Header,     // L1 container magic/aux/stream/directory/length check (default, fast)
    Checksum,   // L1 full container + XXH64 checksum verification
    Semantic,   // L1 + L3 sampled DTM bit-domain, checkmate/parity, and .info cross-check
};

enum class SaveDtmMode {
    Off,        // 0 / off: skip DTM for leaf targets (dependencies still force DTM)
    On,         // 1 / on:  require DTM for all targets (default; fail fast if RAM insufficient)
    Auto,       // auto:    write DTM when RAM fits; auto-fallback to WDL+DTC for oversized leaf rep-rule targets
};

struct GenConfig {
    int threads = 16;
    uint64_t hashMB = 32000;          // RAM budget in MiB
    bool saveDtc = true;
    SaveDtmMode saveDtm = SaveDtmMode::On; // 1=on, 0=off, auto=leaf rep-table auto-fallback
    bool thinkDoubleChase = true;     // mutual-chase detection (genconfig.ini: ThinkDoubleChase)
    bool skipExisting = true;         // skip tables already present on disk / TB_Path
    bool packInvalidDist = false;     // P2: pack illegal slots in .lzdtc/.lzdtm for smaller size
    bool lzwFast = false;             // fast single-pass .lzw compression (skips dict & multi-candidate search)
    bool sliceBitmap = false;         // use Wu-Beal bitmap solver inside Pawn Slicer slices instead of u16+u8 buckets
    bool planOnly = false;            // dry-run: scan disk/TB_Path, verify deps, print schedule without solving
    bool ignoreDiskCheck = false;     // bypass external temp-disk preflight space check
    VerifyLevel verifyExisting = VerifyLevel::Header;
    SolverMode mode = SolverMode::Auto;
    uint64_t shardMB = 0;             // optional shard RAM cap (MiB) for External backend
    uint64_t depRamMB = 0;            // optional DepStore RAM cap (MiB); 0 = dynamic auto (no 4 GiB cap)
    uint64_t depLruMB = 0;            // optional DepStore LZ4 LRU cap (MiB); 0 = dynamic auto (no 1 GiB cap)
    uint64_t tmpLimitMB = 0;          // optional temp disk budget (MiB); 0 = query OS free space on tmpDir
    std::string tmpDir = "tmp";       // scratch directory for DepStore / Slicer / External
    std::vector<std::string> searchPaths;   // TB_Path entries + cwd defaults

    uint64_t repDtmPackedBytes = 0;   // measured distance storage for the current table
    uint64_t selectedSolveBudget = 0; // exact budget for the selected route

    bool want_dtm() const { return saveDtm != SaveDtmMode::Off; }
};

// Calibrated RAM/disk estimation and routing helpers shared across backends.
uint64_t calc_compact_ram_bytes(uint64_t count, bool symmetric, bool repRules = false, bool needDtm = true);
uint64_t calc_bitmap_ram_bytes(uint64_t count, bool symmetric, bool repRules, bool needDtm);
uint64_t calc_rep_dtm_ram_bytes(uint64_t count, bool symmetric);
uint64_t calc_rep_dtm_route_bytes(uint64_t count, bool symmetric, uint64_t packedDistanceBytes);
uint64_t calc_external_tmp_bytes(uint64_t count, bool symmetric, bool repRules);
uint64_t calc_direct_deps_ram_bytes(const MaterialSignature& sig);
uint64_t calc_table_solve_budget(const GenConfig& cfg, uint64_t directDepsBytes);
uint64_t get_dir_free_bytes(const std::string& dir);
uint64_t calc_min_hash_mb_for_solve(uint64_t requiredSolveBytes);

enum class BlockReason {
    None,
    Memory,        // Core solve RAM (or rep-DTM / slice peak) exceeds max solve budget
    TempDisk,      // All memory-feasible backends exceed available temp disk space
    DependencyDtm, // Parent requires DTM, but rep-DTM exceeds memory budget (cannot drop DTM)
};

struct RouteDecision {
    SolverMode backend = SolverMode::Compact;
    bool effectiveNeedDtm = true;
    bool feasible = true;
    bool fellBackNoDtm = false;
    bool usedTightDepCache = false;     // true when per-table dep cache fallback was triggered
    bool sliceAutoBitmap = false;       // true when PawnSlice uses bitmap on >= 1 layer
    int sliceBitmapLayers = 0;          // PawnSlice layers routed to bitmap
    int sliceBucketLayers = 0;          // PawnSlice layers routed to buckets
    int sliceDiskChildLayers = 0;       // PawnSlice child layers using disk-lru
    BlockReason blockReason = BlockReason::None;
    uint64_t solveBudgetBytes = 0;
    uint64_t estSolveRamBytes = 0;
    uint64_t repDtmPackedBytes = 0;
    uint64_t estTmpDiskBytes = 0;
    uint64_t directDepsBytes = 0;
    uint64_t depRamBytes = 0;
    uint64_t depLruBytes = 0;
    std::string error;
};

RouteDecision decide_table_route(const MaterialSignature& sigCanonical,
                                 const RankConfig& rank,
                                 const GenConfig& cfg,
                                 bool needDtm,
                                 int parentRefs);

// Statistics + output paths of one finished table.
struct TableResult {
    MaterialSignature sig;
    bool symmetric = false;
    uint64_t count = 0;               // logicalEntryCount
    StatBlock dtcStat, dtmStat;
    std::string lzwPath, lzdtcPath, lzdtmPath;
    bool ok = false;
};

// Live context of a table (kept backward-compatible for offline tools in tools/).
struct TableCtx {
    MaterialSignature sig;
    bool symmetric = false;
    RankConfig cfg;
    uint64_t count = 0;

    // per active group: rank -> combo squares, and the piece codes
    std::vector<std::vector<std::vector<uint8_t>>> rank2sq;      // [g][rank][i]
    std::vector<std::vector<std::vector<uint8_t>>> pieceCode;    // [g][rank][i]
    uint64_t stride[10];
    std::vector<uint8_t> groupSide;                              // [10]
    std::vector<uint8_t> activeGroups;
    uint8_t activeCount = 0;

    std::vector<uint8_t> valid[2];      // per-stream valid (non-illegal) positions
    std::vector<uint16_t> dtc[2];       // DTC code per stream
    std::vector<uint16_t> dtm[2];       // DTM code per stream
    std::vector<uint8_t> wdl[2];        // 2-bit packed WDL per stream
    uint8_t dtcLoop = 0;                // final DTC adjudication round count (for .info)
    bool dtcExpand127 = false;          // true if DTC loops exceeded 63 with maxDist < 510

    bool build(const MaterialSignature& s, bool sym, int threads, bool buildValidity = true);
    bool build_board(uint64_t index, Board& b) const;   // false = invalid
    bool board_to_index(const Board& b, int stream, uint64_t& index) const;
    uint16_t lookup_code(const uint16_t* values, int stream,
                         const Board& b) const;
};

// Helper shared with backends: format a board into the .info text string.
std::string format_info_board_text(const Board& b, int stream);

// Helper shared with backends: build precomputed direct CaptureTarget[16] for a table.
void build_capture_targets(const MaterialSignature& sig, DepStore& deps, int threads,
                           CaptureTarget out[16], bool wdlOnly = false);

// Helper shared with backends: check if a file exists and is non-empty.
bool file_exists_nonempty(const std::string& path);

// Phase profiler helper (enabled with XQ_PROF=1).
bool prof_enabled();
void prof_mark(const char* tag);

// Compute remaining RAM budget available for the optional N-byte Stage-5 remDeg
// degree-countdown table in repetition-rule DTM seeding (respects both solveBudget
// and total Hash budget so low-RAM / giant tables never silently overshoot by N bytes).
inline uint64_t calc_rep_dtm_remdeg_budget(uint64_t solveBudgetBytes,
                                           uint64_t totalHashBytes,
                                           uint64_t liveNonTableBytes,
                                           uint64_t stage5TableBytes) {
    const uint64_t solveHeadroom = (solveBudgetBytes > stage5TableBytes)
        ? (solveBudgetBytes - stage5TableBytes) : 0ull;
    const uint64_t totalLive = (liveNonTableBytes > UINT64_MAX - stage5TableBytes)
        ? UINT64_MAX : (liveNonTableBytes + stage5TableBytes);
    const uint64_t hashHeadroom = (totalHashBytes > totalLive)
        ? (totalHashBytes - totalLive) : 0ull;
    return std::min(solveHeadroom, hashHeadroom);
}

// Shared repetition-rule DTM seeding & refinement entrypoints used by
// Backend A, Pawn Slicer, Backend B, and Backend C.
bool seed_repetition_dtm_from_wdl_fn(
    const RetroLayout& layout,
    const std::function<bool(int, uint64_t)>& isValid,
    const std::function<uint8_t(int, uint64_t)>& wdlClass,
    LargeBuf<uint16_t> (&dtm)[2], bool singleStream,
    bool thinkDoubleChase,
    const std::function<uint16_t(uint8_t, int, const RetroLayout::Position&, int, int)>& fastCapture,
    int threads,
    uint64_t remDegBudgetBytes = UINT64_MAX);

bool refine_repetition_dtm_fast(const RetroLayout& layout,
                                uint16_t* dtmPlanes[2], bool singleStream,
                                bool thinkDoubleChase,
                                const std::function<uint16_t(uint8_t, int, const RetroLayout::Position&, int, int)>& capture,
                                int threads);

bool finish_repetition_dtm(const RetroLayout& layout, const MaterialSignature& sig,
                           const GenConfig& cfg, DepStore& deps, int parentRefs,
                           uint64_t solveBudget, int threads,
                           const std::function<bool(int, uint64_t)>& isValid,
                           const std::function<uint8_t(int, uint64_t)>& wdl,
                           const std::function<uint16_t(uint8_t, int, const RetroLayout::Position&, int, int)>& capture,
                           const std::function<void()>& releaseWdl,
                           std::string& error);

class Generator {
public:
    explicit Generator(const GenConfig& cfg);

    // Generate the closure of `mainName` (dependencies first). Returns the
    // number of tables written (or skipped if already on disk); 0 on failure.
    int generate(const std::string& mainName);

    // Generate the union dependency closure of all `names` in a single pass,
    // reusing dependencies across targets and evicting unreferenced tables.
    int generate_batch(const std::vector<std::string>& names);

    const std::vector<std::string>& errors() const { return errors_; }

    // Write "<prefix>.s0" / "<prefix>.s1" with the 2-bit packed WDL of the
    // most recently requested main table (differential-analysis helper).
    void dump_wdl_planes(const char* prefix) const;

    void set_keep_main_wdl(bool keep) { keepMainWdl_ = keep; }

private:
    GenConfig cfg_;
    std::vector<std::string> errors_;
    DepStore deps_;
    uint64_t mainKey_ = 0;
    bool keepMainWdl_ = false;
    std::vector<uint8_t> mainWdl_[2];

    void error(const std::string& msg) { errors_.push_back(msg); }

    bool verify_dtm_semantic(const MaterialSignature& sigCanonical, const RankConfig& rank,
                             const std::string& lzdtmPath, const std::string& infoPath,
                             std::string& reasonOut) const;
    bool target_complete_on_disk(const MaterialSignature& sigCanonical, const RankConfig& rank,
                                 bool needDtm, std::string* lzdtmOut = nullptr) const;
    std::string find_verified_dep_lzdtm(const MaterialSignature& sigCanonical,
                                        const RankConfig& rank,
                                        bool isExternalHint = false) const;
    bool generate_one(const MaterialSignature& sigCanonical, bool symmetric, int parentRefs,
                      size_t tableIdx, size_t totalTables);
};

// Parallel for over [begin, end): fn(begin_i, end_i) per slice (backed by ThreadPool).
void parallel_for(uint64_t begin, uint64_t end, uint64_t grain,
                  int threads, const std::function<void(uint64_t, uint64_t)>& fn);

} // namespace xq
