#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0600
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "reference_backend.h"
#include "xxhash.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace xq {
namespace {
using Path = std::wstring;

void win_error(const char* what) {
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), what);
}

struct Handle {
    HANDLE value;
    explicit Handle(HANDLE h) : value(h) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
};

Path absolute(const wchar_t* path) {
    wchar_t buf[32768];
    const DWORD n = GetFullPathNameW(path, 32768, buf, nullptr);
    if (!n || n >= 32768) win_error("resolve absolute path");
    return Path(buf, n);
}

Path join(const Path& base, const Path& leaf) {
    return base + (base.back() == L'\\' ? L"" : L"\\") + leaf;
}

bool plain_directory(DWORD attr) {
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) &&
           !(attr & FILE_ATTRIBUTE_REPARSE_POINT);
}

// Only follow ordinary directories. Never follow a link or junction placed
// inside the staging tree by the child.
void discard_stage(const Path& path) {
    WIN32_FIND_DATAW entry{};
    const auto listing = FindFirstFileW(join(path, L"*").c_str(), &entry);
    if (listing != INVALID_HANDLE_VALUE) {
        do {
            const Path name(entry.cFileName);
            if (name == L"." || name == L"..") continue;
            const auto child = join(path, name);
            if (plain_directory(entry.dwFileAttributes)) discard_stage(child);
            else if (entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) RemoveDirectoryW(child.c_str());
            else DeleteFileW(child.c_str());
        } while (FindNextFileW(listing, &entry));
        FindClose(listing);
    }
    RemoveDirectoryW(path.c_str());
}

Path final_directory_path(const Path& path) {
    Handle dir(CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    if (dir.value == INVALID_HANDLE_VALUE) win_error("resolve directory");
    wchar_t buf[32768];
    const DWORD n = GetFinalPathNameByHandleW(dir.value, buf, 32768, FILE_NAME_NORMALIZED);
    if (!n || n >= 32768) win_error("resolve directory");
    return Path(buf, n);
}

struct Stage {
    const Path root = absolute(L".");
    const Path finalRoot = final_directory_path(root);
    Path path, name;
    Stage() {
        const Path prefix = L".xqegtb-18.2-" + std::to_wstring(GetCurrentProcessId()) +
                            L"-" + std::to_wstring(GetTickCount64()) + L"-";
        for (int i = 0; i < 100; ++i) {
            name = prefix + std::to_wstring(i);
            path = join(root, name);
            if (CreateDirectoryW(path.c_str(), nullptr)) return;
            if (GetLastError() != ERROR_ALREADY_EXISTS) win_error("create 18.2 staging directory");
        }
        throw std::runtime_error("cannot create clean 18.2 staging directory");
    }
    ~Stage() {
        try {
            if (plain_directory(GetFileAttributesW(path.c_str())) &&
                final_directory_path(path) == join(finalRoot, name)) discard_stage(path);
        } catch (...) {} // Do not follow an unverified location on cleanup.
    }
};

void write_text(const Path& path, const std::string& text) {
    Handle file(CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (file.value == INVALID_HANDLE_VALUE) win_error("create 18.2 input file");
    DWORD written = 0;
    if (text.size() > MAXDWORD) throw std::runtime_error("18.2 input file too large");
    if (!WriteFile(file.value, text.data(), static_cast<DWORD>(text.size()), &written, nullptr))
        win_error("write 18.2 input file");
    if (written != text.size()) throw std::runtime_error("short write of 18.2 input file");
}

void launch(const Path& exe, const Path& cwd) {
    // The reference reads autolist.txt in its working directory. Do not use a
    // shell, or let a reference-side getchar() consume the user's input.
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    Handle input(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (input.value == INVALID_HANDLE_VALUE) win_error("open NUL");
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = input.value;
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION child{};
    std::wstring command = L"\"" + exe + L"\"";
    fflush(nullptr);
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, 0, nullptr,
                        cwd.c_str(), &startup, &child)) win_error("launch 18.2 backend");
    Handle process(child.hProcess), thread(child.hThread);
    if (WaitForSingleObject(process.value, INFINITE) != WAIT_OBJECT_0)
        win_error("wait for 18.2 backend");
    DWORD status = 0;
    if (!GetExitCodeProcess(process.value, &status)) win_error("18.2 backend exit status");
    if (status != 0) throw std::runtime_error("18.2 backend exited with code " + std::to_string(status));
}

uint64_t le(const uint8_t* p, unsigned n) {
    uint64_t v = 0;
    for (unsigned i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

bool valid_container(const Path& path, uint32_t magic, uint32_t header) {
    Handle file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    LARGE_INTEGER length;
    if (file.value == INVALID_HANDLE_VALUE || !GetFileSizeEx(file.value, &length) ||
        length.QuadPart < 72 || length.QuadPart % 64 != 8 ||
        static_cast<uint64_t>(length.QuadPart) > std::numeric_limits<size_t>::max()) return false;
    Handle mapping(CreateFileMappingW(file.value, nullptr, PAGE_READONLY, 0, 0, nullptr));
    if (!mapping.value) return false;
    const auto* data = static_cast<const uint8_t*>(MapViewOfFile(mapping.value, FILE_MAP_READ, 0, 0, 0));
    if (!data) return false;
    const size_t body = static_cast<size_t>(length.QuadPart) - 8;
    const bool valid = le(data, 4) == magic && le(data + 4, 4) == header &&
                       xxh64(data, body) == le(data + body, 8);
    UnmapViewOfFile(data);
    return valid;
}
} // namespace

size_t generate_reference(const char* executable, const std::vector<MaterialSignature>& targets,
                          const GenConfig& cfg) {
    if (targets.empty()) return 0;
    wchar_t requested[32768];
    if (!MultiByteToWideChar(CP_ACP, 0, executable, -1, requested, 32768))
        win_error("decode --reference path");
    const auto exe = absolute(requested);
    const auto attr = GetFileAttributesW(exe.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY))
        throw std::runtime_error("18.2 backend executable not found");
    wchar_t caller[32768];
    const DWORD len = GetModuleFileNameW(nullptr, caller, 32768);
    if (len && len < 32768 && CompareStringOrdinal(exe.c_str(), -1, caller, -1, TRUE) == CSTR_EQUAL)
        throw std::runtime_error("--reference must not point to xqegtb-gen itself");

    const auto closure = dependency_closure(targets);
    // Apply the same per-table resource gate before launching the backend.
    constexpr uint64_t mb = 4ull * 1024 * 1024;
    const uint64_t allow = std::min(cfg.hashMB, UINT64_MAX / mb) * mb;
    for (const auto& sig : closure) {
        const auto rank = build_rank_config(sig);
        if (!rank || rank->logicalEntryCount > allow / 21)
            throw std::runtime_error("reference table exceeds the size gate: " + material_name(sig));
    }

    Stage stage;
    std::string names;
    for (const auto& sig : targets) names += material_name(sig) + "\r\n";
    write_text(join(stage.path, L"autolist.txt"), names);
    // Always compute both metrics in the official mode; --no-dtc just
    // omits publication. Never trust a cached dependency from the caller.
    write_text(join(stage.path, L"genconfig.ini"), "Threads=" + std::to_string(cfg.threads) +
        "\r\nHash=" + std::to_string(cfg.hashMB) + "\r\nSaveDTC=1\r\nThinkDoubleChase=" +
        std::to_string(int(cfg.thinkDoubleChase)) + "\r\nTmp_Path=\r\nTB_Path=\r\n");
    launch(exe, stage.path);

    struct Format { const wchar_t* dir; const wchar_t* ext; uint32_t magic; };
    const std::array<Format, 5> formats{{
        {L"sjk", L".lzw", 0x7550918Fu}, {L"cjk", L".lzdtc", 0xB19122DEu}, {L"cjk", L".info", 0},
        {L"dtm", L".lzdtm", 0xC7B382A6u}, {L"dtm", L".info", 0},
    }};
    auto publish = [&](const Format& f) { return cfg.saveDtc || Path(f.dir) != L"cjk"; };
    for (const auto& f : formats) {
        if (!plain_directory(GetFileAttributesW(join(stage.path, f.dir).c_str())))
            throw std::runtime_error("18.2 backend produced an incomplete output directory");
    }
    std::vector<Path> files;
    for (const auto& sig : closure) {
        const auto name = material_name(sig);
        const Path wideName(name.begin(), name.end());
        const uint32_t header = (material_aux(sig) << 2) | (sig.red == sig.black ? 1u : 2u);
        for (const auto& f : formats) {
            const auto rel = join(f.dir, wideName + f.ext);
            const auto source = join(stage.path, rel);
            WIN32_FILE_ATTRIBUTE_DATA attr{};
            const bool plain = GetFileAttributesExW(source.c_str(), GetFileExInfoStandard, &attr) &&
                !(attr.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT));
            const bool valid = plain && (f.magic ? valid_container(source, f.magic, header) :
                                        !attr.nFileSizeHigh && attr.nFileSizeLow == 0x148);
            if (!valid) throw std::runtime_error("18.2 backend produced an invalid or missing artifact: " +
                                                 std::string(rel.begin(), rel.end()));
            if (publish(f)) files.push_back(rel);
        }
    }
    for (const auto& f : formats) {
        if (!publish(f)) continue;
        const auto path = join(stage.root, f.dir);
        if (!CreateDirectoryW(path.c_str(), nullptr) && !plain_directory(GetFileAttributesW(path.c_str())))
            throw std::runtime_error("output directory is unavailable or a junction");
    }
    for (const auto& rel : files)
        if (!MoveFileExW(join(stage.path, rel).c_str(), join(stage.root, rel).c_str(), MOVEFILE_REPLACE_EXISTING))
            win_error("publish validated 18.2 output");
    return closure.size();
}
} // namespace xq
