// main.cpp - Xiangqi endgame tablebase generator (native multi-tier engine and
// optional GenNewTb 18.2 backend). Usage:
//   xqegtb-gen [options] [material names ...]
// Options (override env vars and genconfig.ini):
//   -f <file>               read material names from a file    (genconfig.ini: ListFile)
//   -t <n>                  thread count                       (genconfig.ini: Threads)
//   -m <mb>                 memory budget in MiB               (genconfig.ini: Hash)
//   --mode <m>              auto|compact|slice|bitmap|external (genconfig.ini: Mode)
//   --tmp <dir>             scratch directory                  (genconfig.ini: Tmp_Path / TmpDir)
//   --shard-mb <mb>         external shard size hint in MiB    (genconfig.ini: ShardMB)
//   --dep-ram <mb>          DepStore RAM budget MiB (0=auto)   (genconfig.ini: DepRamMB)
//   --dep-lru <mb>          DepStore LZ4 LRU MiB (0=auto)      (genconfig.ini: DepLruMB)
//   --tmp-limit <mb>        temp disk budget MiB (0=OS free)   (genconfig.ini: TmpLimitMB)
//   --tb-path <dir>         existing EGTB dir (repeatable)     (genconfig.ini: TB_Path)
//   --verify <lvl>          off|header|checksum|semantic       (genconfig.ini: VerifyExisting)
//   --plan-only             dry-run: verify deps & print plan
//   --ignore-disk-check     skip external temp-disk preflight
//   --no-dtc / --save-dtc   skip or write .lzdtc               (genconfig.ini: SaveDTC=0/1)
//   --save-dtm / --no-dtm / --auto-dtm
//                           target DTM: 1|0|auto               (genconfig.ini: SaveDTM=1|0|auto)
//   --pack-invalid          pack illegal slots in .lzdtc/.lzdtm (genconfig.ini: PackInvalid=0/1)
//   --no-pack-invalid       disable --pack-invalid from ini/env
//   --slice-bitmap          use Wu-Beal bitmap inside pawn slice (genconfig.ini: SliceBitmap=0/1)
//   --no-slice-bitmap       disable --slice-bitmap from ini/env
//   --force / --no-force    overwrite existing tables / skip   (genconfig.ini: Force=0/1)
//   --reference <path>      optional path to GenNewTb.exe (18.2)
// With no names, ListFile ("autoList.txt") in the current directory is used.
#include "generator.h"
#include "reference_backend.h"
#include "rank.h"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <direct.h>   // _mkdir
#include <sys/stat.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool parse_bool_val(const std::string& val, bool fallback = false) {
    const std::string v = to_lower_ascii(val);
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    return fallback;
}

xq::SolverMode parse_mode(const char* s) {
    if (!s) return xq::SolverMode::Auto;
    const std::string v = to_lower_ascii(s);
    if (v == "compact") return xq::SolverMode::Compact;
    if (v == "slice" || v == "pawn") return xq::SolverMode::PawnSlice;
    if (v == "bitmap" || v == "wubeal") return xq::SolverMode::Bitmap;
    if (v == "external" || v == "ext") return xq::SolverMode::External;
    return xq::SolverMode::Auto;
}

const char* mode_name(xq::SolverMode m) {
    switch (m) {
    case xq::SolverMode::Auto: return "auto";
    case xq::SolverMode::Compact: return "compact";
    case xq::SolverMode::PawnSlice: return "slice";
    case xq::SolverMode::Bitmap: return "bitmap";
    case xq::SolverMode::External: return "external";
    }
    return "auto";
}

xq::VerifyLevel parse_verify(const char* s) {
    if (!s) return xq::VerifyLevel::Header;
    const std::string v = to_lower_ascii(s);
    if (v == "off" || v == "none" || v == "0") return xq::VerifyLevel::Off;
    if (v == "header" || v == "meta" || v == "fast") return xq::VerifyLevel::Header;
    if (v == "checksum" || v == "hash" || v == "xxh64") return xq::VerifyLevel::Checksum;
    if (v == "semantic" || v == "full" || v == "strict") return xq::VerifyLevel::Semantic;
    return xq::VerifyLevel::Header;
}

const char* verify_name(xq::VerifyLevel v) {
    switch (v) {
    case xq::VerifyLevel::Off: return "off";
    case xq::VerifyLevel::Header: return "header";
    case xq::VerifyLevel::Checksum: return "checksum";
    case xq::VerifyLevel::Semantic: return "semantic";
    }
    return "header";
}

xq::SaveDtmMode parse_save_dtm(const std::string& val, xq::SaveDtmMode fallback = xq::SaveDtmMode::On) {
    const std::string v = to_lower_ascii(val);
    if (v == "auto" || v == "fallback") return xq::SaveDtmMode::Auto;
    if (v == "1" || v == "true" || v == "yes" || v == "on") return xq::SaveDtmMode::On;
    if (v == "0" || v == "false" || v == "no" || v == "off") return xq::SaveDtmMode::Off;
    return fallback;
}

const char* save_dtm_name(xq::SaveDtmMode m) {
    switch (m) {
    case xq::SaveDtmMode::Off: return "0";
    case xq::SaveDtmMode::On: return "1";
    case xq::SaveDtmMode::Auto: return "auto";
    }
    return "1";
}

struct Ini {
    int threads = 16;
    uint64_t hashMB = 32000;
    bool saveDtc = true;
    xq::SaveDtmMode saveDtm = xq::SaveDtmMode::On;
    bool chase = true;
    xq::SolverMode mode = xq::SolverMode::Auto;
    xq::VerifyLevel verifyExisting = xq::VerifyLevel::Header;
    std::string tmpDir = "tmp";
    uint64_t shardMB = 0;
    uint64_t depRamMB = 0;
    uint64_t depLruMB = 0;
    uint64_t tmpLimitMB = 0;
    std::string listFile = "autoList.txt";
    bool packInvalidDist = false;
    bool lzwFast = false;
    bool sliceBitmap = false;
    bool ignoreDiskCheck = false;
    bool force = false;
    std::vector<std::string> tbPaths;
};

Ini read_ini(const char* path) {
    Ini ini;
    std::ifstream f(path);
    if (!f) return ini;
    std::string line;
    while (std::getline(f, line)) {
        // Strip UTF-8 BOM on first line if present
        if (line.size() >= 3 && (unsigned char)line[0] == 0xEF &&
            (unsigned char)line[1] == 0xBB && (unsigned char)line[2] == 0xBF) {
            line.erase(0, 3);
        }
        const size_t hash = line.find_first_of(";#");
        if (hash != std::string::npos) line.erase(hash);
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                                  s.front() == '\r')) s.erase(s.begin());
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                                  s.back() == '\r')) s.pop_back();
            return s;
        };
        const std::string key = to_lower_ascii(trim(line.substr(0, eq)));
        const std::string val = trim(line.substr(eq + 1));
        if (key == "threads" && !val.empty()) ini.threads = std::atoi(val.c_str());
        else if (key == "hash" && !val.empty()) ini.hashMB = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "savedtc" && !val.empty()) ini.saveDtc = parse_bool_val(val, ini.saveDtc);
        else if ((key == "savedtm" || key == "save_dtm") && !val.empty()) ini.saveDtm = parse_save_dtm(val, ini.saveDtm);
        else if (key == "thinkdoublechase" && !val.empty()) ini.chase = parse_bool_val(val, ini.chase);
        else if (key == "mode" && !val.empty()) ini.mode = parse_mode(val.c_str());
        else if ((key == "tmp_path" || key == "tmpdir" || key == "tmp") && !val.empty()) ini.tmpDir = val;
        else if ((key == "shardmb" || key == "shard_mb") && !val.empty()) ini.shardMB = std::strtoull(val.c_str(), nullptr, 10);
        else if ((key == "deprammb" || key == "dep_ram_mb") && !val.empty()) ini.depRamMB = std::strtoull(val.c_str(), nullptr, 10);
        else if ((key == "deplrumb" || key == "dep_lru_mb") && !val.empty()) ini.depLruMB = std::strtoull(val.c_str(), nullptr, 10);
        else if ((key == "tmplimitmb" || key == "tmp_limit_mb") && !val.empty()) ini.tmpLimitMB = std::strtoull(val.c_str(), nullptr, 10);
        else if ((key == "verifyexisting" || key == "verify_existing" || key == "verify") && !val.empty()) ini.verifyExisting = parse_verify(val.c_str());
        else if ((key == "autonodtm" || key == "auto_no_dtm") && !val.empty()) {
            if (parse_bool_val(val, false) && ini.saveDtm == xq::SaveDtmMode::On) ini.saveDtm = xq::SaveDtmMode::Auto;
        }
        else if ((key == "ignorediskcheck" || key == "ignore_disk_check") && !val.empty()) ini.ignoreDiskCheck = parse_bool_val(val, ini.ignoreDiskCheck);
        else if ((key == "listfile" || key == "autolist") && !val.empty()) ini.listFile = val;
        else if ((key == "packinvalid" || key == "pack_invalid") && !val.empty()) ini.packInvalidDist = parse_bool_val(val, ini.packInvalidDist);
        else if ((key == "lzwfast" || key == "lzw_fast") && !val.empty()) ini.lzwFast = parse_bool_val(val, ini.lzwFast);
        else if ((key == "slicebitmap" || key == "slice_bitmap") && !val.empty()) ini.sliceBitmap = parse_bool_val(val, ini.sliceBitmap);
        else if (key == "force" && !val.empty()) ini.force = parse_bool_val(val, ini.force);
        else if (key == "tb_path" && !val.empty()) ini.tbPaths.push_back(val);
    }
    return ini;
}

void ensure_dir(const char* path) { _mkdir(path); }

struct AutoPauseGuard {
    ~AutoPauseGuard() {
#ifdef _WIN32
        DWORD pids[2] = {};
        // If launched by double-clicking in Explorer, this process is the sole
        // owner of its console window (count == 1). Pause so output stays visible.
        if (GetConsoleProcessList(pids, 2) == 1) {
            std::printf("\nPress Enter to exit...");
            std::fflush(stdout);
            std::getchar();
        }
#endif
    }
};

std::string format_duration(double sec) {
    char buf[64];
    if (sec < 60.0) {
        std::snprintf(buf, sizeof(buf), "%.2f s", sec);
    } else if (sec < 3600.0) {
        const int m = (int)(sec / 60.0);
        const double s = sec - m * 60.0;
        std::snprintf(buf, sizeof(buf), "%.2f s (%dm %.1fs)", sec, m, s);
    } else {
        const int h = (int)(sec / 3600.0);
        const int m = (int)((sec - h * 3600.0) / 60.0);
        const double s = sec - h * 3600.0 - m * 60.0;
        std::snprintf(buf, sizeof(buf), "%.2f s (%dh %dm %.1fs)", sec, h, m, s);
    }
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    AutoPauseGuard pauseGuard;
    const auto appStart = std::chrono::steady_clock::now();

    // Precedence: CLI arguments > Environment variables > genconfig.ini > Built-in defaults
    Ini ini = read_ini("genconfig.ini");

    std::vector<std::string> names;
    std::string listFile = ini.listFile;
    const char* dumpPrefix = nullptr;
    const char* referenceExe = nullptr;
    bool skipExisting = !ini.force;
    bool packInvalidDist = ini.packInvalidDist;
    bool lzwFast = ini.lzwFast;
    bool sliceBitmap = ini.sliceBitmap;
    bool ignoreDiskCheck = ini.ignoreDiskCheck;
    bool planOnly = false;
    xq::SolverMode mode = ini.mode;
    xq::VerifyLevel verifyExisting = ini.verifyExisting;
    std::string tmpDir = ini.tmpDir;
    uint64_t shardMB = ini.shardMB;
    uint64_t depRamMB = ini.depRamMB;
    uint64_t depLruMB = ini.depLruMB;
    uint64_t tmpLimitMB = ini.tmpLimitMB;

    if (const char* envMode = std::getenv("XQ_MODE")) {
        if (*envMode) mode = parse_mode(envMode);
    }
    if (const char* envVerify = std::getenv("XQ_VERIFY")) {
        if (*envVerify) verifyExisting = parse_verify(envVerify);
    }
    if (const char* envSaveDtm = std::getenv("XQ_SAVE_DTM")) {
        if (*envSaveDtm) ini.saveDtm = parse_save_dtm(envSaveDtm, ini.saveDtm);
    }
    if (const char* envPack = std::getenv("XQ_PACK_INVALID")) {
        if (*envPack) packInvalidDist = parse_bool_val(envPack, true);
    }
    if (const char* envLzwFast = std::getenv("XQ_LZW_FAST")) {
        if (*envLzwFast) lzwFast = parse_bool_val(envLzwFast, true);
    }
    if (const char* envSliceBm = std::getenv("XQ_SLICE_BITMAP")) {
        if (*envSliceBm) sliceBitmap = parse_bool_val(envSliceBm, true);
    }

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-f") && i + 1 < argc) listFile = argv[++i];
        else if (!std::strcmp(argv[i], "-t") && i + 1 < argc) ini.threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-m") && i + 1 < argc) ini.hashMB = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--no-dtc")) ini.saveDtc = false;
        else if (!std::strcmp(argv[i], "--save-dtc")) ini.saveDtc = true;
        else if (!std::strcmp(argv[i], "--no-dtm")) ini.saveDtm = xq::SaveDtmMode::Off;
        else if (!std::strcmp(argv[i], "--save-dtm")) ini.saveDtm = xq::SaveDtmMode::On;
        else if (!std::strcmp(argv[i], "--auto-dtm") || !std::strcmp(argv[i], "--auto-no-dtm")) ini.saveDtm = xq::SaveDtmMode::Auto;
        else if (!std::strcmp(argv[i], "--plan-only")) planOnly = true;
        else if (!std::strcmp(argv[i], "--ignore-disk-check")) ignoreDiskCheck = true;
        else if (!std::strcmp(argv[i], "--force")) skipExisting = false;
        else if (!std::strcmp(argv[i], "--no-force")) skipExisting = true;
        else if (!std::strcmp(argv[i], "--pack-invalid")) packInvalidDist = true;
        else if (!std::strcmp(argv[i], "--no-pack-invalid")) packInvalidDist = false;
        else if (!std::strcmp(argv[i], "--lzw-fast")) lzwFast = true;
        else if (!std::strcmp(argv[i], "--no-lzw-fast")) lzwFast = false;
        else if (!std::strcmp(argv[i], "--slice-bitmap")) sliceBitmap = true;
        else if (!std::strcmp(argv[i], "--no-slice-bitmap")) sliceBitmap = false;
        else if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = parse_mode(argv[++i]);
        else if (!std::strcmp(argv[i], "--verify") && i + 1 < argc) verifyExisting = parse_verify(argv[++i]);
        else if (!std::strcmp(argv[i], "--tmp") && i + 1 < argc) tmpDir = argv[++i];
        else if (!std::strcmp(argv[i], "--shard-mb") && i + 1 < argc) shardMB = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--dep-ram") && i + 1 < argc) depRamMB = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--dep-lru") && i + 1 < argc) depLruMB = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--tmp-limit") && i + 1 < argc) tmpLimitMB = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--tb-path") && i + 1 < argc) ini.tbPaths.push_back(argv[++i]);
        else if (!std::strcmp(argv[i], "--reference")) {
            if (i + 1 == argc) { std::fprintf(stderr, "--reference requires the path to GenNewTb.exe (18.2)\n"); return 1; }
            referenceExe = argv[++i];
        }
        else if (!std::strcmp(argv[i], "--dump-wdl") && i + 1 < argc) dumpPrefix = argv[++i];
        else names.push_back(argv[i]);
    }

    std::printf("******************************************\n");
    std::printf("Xiangqi EGTB generator (v18.2-compatible rebuild)\n");
    std::printf("******************************************\n");
    std::printf("Threads=%d Hash=%lluMiB SaveDTC=%d SaveDTM=%s Chase=%d Mode=%s Verify=%s Tmp=%s ShardMB=%llu DepRam=%llu DepLru=%llu PackInvalid=%d LzwFast=%d SliceBitmap=%d Force=%d TBPaths=%zu%s\n",
                ini.threads, (unsigned long long)ini.hashMB,
                (int)ini.saveDtc, save_dtm_name(ini.saveDtm), (int)ini.chase, mode_name(mode),
                verify_name(verifyExisting),
                tmpDir.c_str(), (unsigned long long)shardMB,
                (unsigned long long)depRamMB, (unsigned long long)depLruMB,
                (int)packInvalidDist, (int)lzwFast, (int)sliceBitmap, (int)(!skipExisting),
                ini.tbPaths.size(), planOnly ? " [PLAN-ONLY]" : "");
    std::fflush(stdout);

    if (names.empty()) {
        std::ifstream f(listFile);
        if (!f) {
            std::printf("cannot open %s\n", listFile.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' ||
                                     line.back() == ' ')) line.pop_back();
            if (!line.empty()) names.push_back(line);
        }
    }

    xq::GenConfig cfg;
    cfg.threads = ini.threads > 0 ? ini.threads : 1;
    cfg.hashMB = ini.hashMB;
    cfg.saveDtc = ini.saveDtc;
    cfg.saveDtm = ini.saveDtm;
    cfg.thinkDoubleChase = ini.chase;
    cfg.skipExisting = skipExisting;
    cfg.packInvalidDist = packInvalidDist;
    cfg.lzwFast = lzwFast;
    cfg.sliceBitmap = sliceBitmap;
    cfg.planOnly = planOnly;
    cfg.ignoreDiskCheck = ignoreDiskCheck;
    cfg.verifyExisting = verifyExisting;
    cfg.mode = mode;
    cfg.tmpDir = tmpDir;
    cfg.shardMB = shardMB;
    cfg.depRamMB = depRamMB;
    cfg.depLruMB = depLruMB;
    cfg.tmpLimitMB = tmpLimitMB;
    cfg.searchPaths = ini.tbPaths;

    std::vector<std::string> native;
    std::vector<xq::MaterialSignature> reference;
    std::set<std::string> seen;
    for (const auto& name : names) {
        auto sig = xq::parse_material_name(name);
        if (!sig) { std::fprintf(stderr, "invalid material: %s\n", name.c_str()); return 1; }
        const auto canonical = xq::canonical_material(*sig, nullptr);
        if (!seen.insert(xq::material_name(canonical)).second) continue;
        if (referenceExe || xq::needs_reference_rules(canonical)) reference.push_back(canonical);
        else native.push_back(name);
    }
    if (!reference.empty()) {
        if (!referenceExe) {
            for (const auto& sig : reference)
                std::fprintf(stderr, "%s: native DTC adjudication and DTM candidate construction are not verified.\n",
                             xq::material_name(sig).c_str());
            std::fprintf(stderr, "No tables generated. Retry with --reference <GenNewTb.exe path> (18.2).\n");
            return 1;
        }
        if (dumpPrefix) {
            std::fprintf(stderr, "--dump-wdl is only available for native tables; run the batches separately.\n");
            return 1;
        }
    }

    size_t ok = 0;
    bool failed = false;
    if (!native.empty()) {
        if (!cfg.planOnly) {
            ensure_dir("sjk");
            ensure_dir("cjk");
            ensure_dir("dtm");
            ensure_dir(cfg.tmpDir.c_str());
        }

        // Reuse ONE Generator across the entire batch so shared dependencies are
        // computed only once and evicted as soon as their last parent completes.
        xq::Generator gen(cfg);
        if (dumpPrefix) gen.set_keep_main_wdl(true);
        const int n = gen.generate_batch(native);
        for (const auto& e : gen.errors()) std::printf("  error: %s\n", e.c_str());
        if (dumpPrefix) gen.dump_wdl_planes(dumpPrefix);
        if (n > 0) {
            ok += (size_t)n;
            std::printf("batch done (%d tables total)\n", n);
        } else {
            failed = true;
            std::printf("batch FAILED\n");
        }
        std::printf("=====================\n");
    }
    if (!failed && !reference.empty()) {
        std::printf("18.2 backend (repetition/chase rules):");
        for (const auto& sig : reference) std::printf(" %s", xq::material_name(sig).c_str());
        std::printf("\n");
        try {
            ok += xq::generate_reference(referenceExe, reference, cfg);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "18.2 backend FAILED: %s\n", e.what());
            failed = true;
        }
    }
    const double totalSec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - appStart).count();
    std::printf("finished, %zu table generations, total %s\n",
                ok, format_duration(totalSec).c_str());
    return failed || ok == 0 ? 1 : 0;
}
