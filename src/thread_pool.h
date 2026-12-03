// thread_pool.h - Persistent thread pool, reciprocal fast division,
// large-page-capable buffer allocator, bit-scan and prefetch helpers.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#include <xmmintrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <xmmintrin.h>
#endif

#ifdef _WIN32
#if !defined(_WIN32_WINNT) || (_WIN32_WINNT < 0x0600)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace xq {

// ---------------------------------------------------------------------------
// Bit-scan & prefetch helpers
// ---------------------------------------------------------------------------
inline unsigned ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (unsigned)idx;
#else
    return (unsigned)__builtin_ctzll(x);
#endif
}

inline unsigned popcnt64(uint64_t x) {
#if defined(_MSC_VER)
    return (unsigned)__popcnt64(x);
#else
    return (unsigned)__builtin_popcountll(x);
#endif
}

inline void prefetch_r(const void* p) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

inline void prefetch_w(const void* p) {
#if defined(__GNUC__)
    __builtin_prefetch(p, 1, 3);
#elif defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#else
    (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Portable in-place atomic ops on plain uint16_t / uint8_t arrays.
// Enables zero-copy in-place conversion from retrograde state planes to final
// output uint16_t planes without C++20 std::atomic_ref or transient copies.
// ---------------------------------------------------------------------------
inline uint16_t atomic_u16_load_relaxed(const uint16_t* p) {
#if defined(_MSC_VER)
    return *reinterpret_cast<const volatile uint16_t*>(p);
#else
    return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}

inline uint16_t atomic_u16_load_acquire(const uint16_t* p) {
#if defined(_MSC_VER)
    uint16_t v = *reinterpret_cast<const volatile uint16_t*>(p);
    _ReadWriteBarrier();
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

inline void atomic_u16_store_relaxed(uint16_t* p, uint16_t v) {
#if defined(_MSC_VER)
    *reinterpret_cast<volatile uint16_t*>(p) = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
#endif
}

inline bool atomic_u16_cas_weak(uint16_t* p, uint16_t& expected, uint16_t desired) {
#if defined(_MSC_VER)
    const short prev = _InterlockedCompareExchange16(
        reinterpret_cast<volatile short*>(p), (short)desired, (short)expected);
    if ((uint16_t)prev == expected) return true;
    expected = (uint16_t)prev;
    return false;
#else
    return __atomic_compare_exchange_n(p, &expected, desired, true,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
}

inline void atomic_u16_or_relaxed(uint16_t* p, uint16_t mask) {
    uint16_t cur = atomic_u16_load_relaxed(p);
    while ((cur & mask) != mask) {
        if (atomic_u16_cas_weak(p, cur, (uint16_t)(cur | mask))) return;
    }
}

inline uint8_t atomic_u8_load_relaxed(const uint8_t* p) {
#if defined(_MSC_VER)
    return *reinterpret_cast<const volatile uint8_t*>(p);
#else
    return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}

inline void atomic_u8_store_relaxed(uint8_t* p, uint8_t v) {
#if defined(_MSC_VER)
    *reinterpret_cast<volatile uint8_t*>(p) = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
#endif
}

inline void atomic_u8_or_relaxed(uint8_t* p, uint8_t mask) {
    uint8_t cur = atomic_u8_load_relaxed(p);
    if ((cur & mask) == mask) return;
#if defined(_MSC_VER)
    _InterlockedOr8(reinterpret_cast<volatile char*>(p), (char)mask);
#else
    __atomic_fetch_or(p, mask, __ATOMIC_RELAXED);
#endif
}

inline uint8_t atomic_u8_fetch_sub_acq_rel(uint8_t* p, uint8_t v) {
#if defined(_MSC_VER)
    return (uint8_t)_InterlockedExchangeAdd8(reinterpret_cast<volatile char*>(p), (char)(-(int)v));
#else
    return __atomic_fetch_sub(p, v, __ATOMIC_ACQ_REL);
#endif
}

// ---------------------------------------------------------------------------
// Fast 64-bit unsigned division by runtime-constant divisor (radix >= 1).
// Uses Granlund-Montgomery reciprocal multiply; exact for all uint64_t inputs
// on both GCC/Clang (__int128) and MSVC x64 (_udiv128 / __umulh).
// ---------------------------------------------------------------------------
struct FastDiv {
    uint64_t d = 1;
    uint64_t mult = 0;
    uint8_t shift = 0;
    bool pow2 = true;
    bool add = false;

    FastDiv() = default;
    explicit FastDiv(uint64_t divisor) { init(divisor); }

    void init(uint64_t divisor) {
        d = divisor ? divisor : 1;
        if ((d & (d - 1)) == 0) {
            pow2 = true;
            shift = 0;
            uint64_t t = d;
            while (t > 1) { t >>= 1; ++shift; }
            mult = 0;
            add = false;
            return;
        }
        pow2 = false;
        // floor(log2(d)) so 2^l < d < 2^(l+1)
        unsigned l = 0;
        for (uint64_t t = d; t > 1; t >>= 1) ++l;
#if defined(__SIZEOF_INT128__)
        const unsigned __int128 p = (unsigned __int128)1 << (64 + l);
        unsigned __int128 q = p / d;
        const uint64_t r = (uint64_t)(p % d);
        if (r != 0 && (d - r) < (uint64_t(1) << l)) {
            mult = (uint64_t)(q + 1);
            add = false;
            shift = (uint8_t)l;
        } else {
            // Standard add-indicator form: M = ceil(2^(64+l+1)/d) - 2^64
            const unsigned __int128 p2 = ((unsigned __int128)((uint64_t(1) << (l + 1)) - d)) << 64;
            mult = (uint64_t)(p2 / d) + 1;
            add = true;
            shift = (uint8_t)l;
        }
#elif defined(_MSC_VER) && defined(_M_X64)
        uint64_t r = 0;
        const uint64_t q = _udiv128(uint64_t(1) << l, 0, d, &r);
        if (r != 0 && (d - r) < (uint64_t(1) << l)) {
            mult = q + 1;
            add = false;
            shift = (uint8_t)l;
        } else {
            uint64_t r2 = 0;
            const uint64_t hi = (uint64_t(1) << (l + 1)) - d;
            mult = _udiv128(hi, 0, d, &r2) + 1;
            add = true;
            shift = (uint8_t)l;
        }
#else
        mult = 0;
        add = false;
        shift = 0;
#endif
    }

    inline uint64_t div(uint64_t n) const {
        if (pow2) return n >> shift;
#if defined(__SIZEOF_INT128__)
        const uint64_t t = (uint64_t)(((unsigned __int128)n * mult) >> 64);
        if (add) return (t + ((n - t) >> 1)) >> shift;
        return t >> shift;
#elif defined(_MSC_VER) && defined(_M_X64)
        const uint64_t t = __umulh(n, mult);
        if (add) return (t + ((n - t) >> 1)) >> shift;
        return t >> shift;
#else
        return n / d;
#endif
    }

    inline uint64_t divmod(uint64_t n, uint64_t& rem) const {
        if (pow2) {
            rem = n & (d - 1);
            return n >> shift;
        }
#if defined(__SIZEOF_INT128__) || (defined(_MSC_VER) && defined(_M_X64))
        const uint64_t q = div(n);
        rem = n - q * d;
        return q;
#else
        const uint64_t q = n / d;
        rem = n - q * d;
        return q;
#endif
    }
};

// ---------------------------------------------------------------------------
// Persistent ThreadPool (replaces per-call std::thread spawn/join overhead).
// Uses native Win32 SRWLOCK + CONDITION_VARIABLE on Windows to avoid
// MinGW-w64 winpthreads condvar overhead and lost-wakeup bugs.
// Safe for nested calls (nested parallel calls fall back to inline execution).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Persistent thread pool (Windows SRWLock + ConditionVariable, or std::mutex)
// with Windows >64-core Processor Group binding & multi-socket NUMA support.
// ---------------------------------------------------------------------------
#ifdef _WIN32
struct WinProcessorGroups {
    struct GroupInfo {
        uint16_t group = 0;
        uint32_t count = 0;
        uint64_t mask = 0;
    };
    using FnGroupCount = WORD(WINAPI*)();
    using FnProcCount = DWORD(WINAPI*)(WORD);
    using FnSetGroupAff = BOOL(WINAPI*)(HANDLE, const void*, void*);

    struct GroupAffinityCompat {
        uintptr_t Mask;
        WORD Group;
        WORD Reserved[3];
    };

    std::vector<GroupInfo> groups;
    uint32_t totalProcs = 0;
    FnSetGroupAff setGroupAffinity = nullptr;

    WinProcessorGroups() {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (!k32) return;
        auto getGrpCnt = reinterpret_cast<FnGroupCount>(GetProcAddress(k32, "GetActiveProcessorGroupCount"));
        auto getProcCnt = reinterpret_cast<FnProcCount>(GetProcAddress(k32, "GetActiveProcessorCount"));
        setGroupAffinity = reinterpret_cast<FnSetGroupAff>(GetProcAddress(k32, "SetThreadGroupAffinity"));
        if (!getGrpCnt || !getProcCnt || !setGroupAffinity) return;
        const WORD nGrp = getGrpCnt();
        if (nGrp <= 1) return;
        for (WORD g = 0; g < nGrp; ++g) {
            const DWORD cnt = getProcCnt(g);
            if (cnt == 0) continue;
            const uint64_t mask = (cnt >= 64) ? ~uint64_t(0) : ((uint64_t(1) << cnt) - 1ull);
            groups.push_back({g, (uint32_t)cnt, mask});
            totalProcs += (uint32_t)cnt;
        }
    }

    static const WinProcessorGroups& instance() {
        static const WinProcessorGroups info;
        return info;
    }

    bool multi_group() const { return groups.size() > 1 && setGroupAffinity != nullptr; }

    void bind_worker(int tid) const {
        if (!multi_group() || totalProcs == 0) return;
        // Round-robin across processor groups so workers span all sockets/NUMA nodes evenly.
        const auto& g = groups[(size_t)tid % groups.size()];
        GroupAffinityCompat aff{};
        aff.Mask = (uintptr_t)g.mask;
        aff.Group = g.group;
        setGroupAffinity(GetCurrentThread(), &aff, nullptr);
    }
};
#endif

class ThreadPool {
    std::vector<std::thread> workers_;
#ifdef _WIN32
    SRWLOCK srw_ = SRWLOCK_INIT;
    CONDITION_VARIABLE cvStart_ = CONDITION_VARIABLE_INIT;
    CONDITION_VARIABLE cvDone_ = CONDITION_VARIABLE_INIT;
#else
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::condition_variable cvDone_;
#endif
    std::function<void(int)> task_;
    int activeThreads_ = 0;
    int pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    std::atomic<bool> busy_{false};
    std::atomic<int> hintThreads_{1};

    void ensure_workers_locked(int needed) {
        const int want = std::max(0, needed - 1);
        while ((int)workers_.size() < want) {
            const int tid = (int)workers_.size() + 1;
            const uint64_t initGen = generation_;
            workers_.emplace_back([this, tid, initGen] {
#ifdef _WIN32
                WinProcessorGroups::instance().bind_worker(tid);
#endif
                uint64_t myGen = initGen;
                for (;;) {
                    std::function<void(int)> fn;
#ifdef _WIN32
                    AcquireSRWLockExclusive(&srw_);
                    while (!stop_ && generation_ == myGen) {
                        SleepConditionVariableSRW(&cvStart_, &srw_, INFINITE, 0);
                    }
                    if (stop_) { ReleaseSRWLockExclusive(&srw_); return; }
                    myGen = generation_;
                    if (tid < activeThreads_) fn = task_;
                    ReleaseSRWLockExclusive(&srw_);
#else
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cvStart_.wait(lk, [&] { return stop_ || generation_ != myGen; });
                        if (stop_) return;
                        myGen = generation_;
                        if (tid < activeThreads_) fn = task_;
                    }
#endif
                    if (fn) {
                        fn(tid);
#ifdef _WIN32
                        AcquireSRWLockExclusive(&srw_);
                        const bool last = (--pending_ == 0);
                        if (last) WakeConditionVariable(&cvDone_);
                        ReleaseSRWLockExclusive(&srw_);
#else
                        std::lock_guard<std::mutex> lk(mtx_);
                        if (--pending_ == 0) cvDone_.notify_one();
#endif
                    }
                }
            });
        }
    }

public:
    ThreadPool() = default;
    ~ThreadPool() {
#ifdef _WIN32
        AcquireSRWLockExclusive(&srw_);
        stop_ = true;
        ++generation_;
        WakeAllConditionVariable(&cvStart_);
        ReleaseSRWLockExclusive(&srw_);
#else
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
            cvStart_.notify_all();
        }
#endif
        for (auto& th : workers_) if (th.joinable()) th.join();
    }

    static ThreadPool& instance() {
        static ThreadPool pool;
        return pool;
    }

    int hint_threads() const {
        return std::max(1, hintThreads_.load(std::memory_order_relaxed));
    }

    // Run fn(tid) for tid in [0, threads). Caller runs tid=0 inline.
    template<class Fn>
    void run(int threads, Fn&& fn) {
        if (threads <= 1) { fn(0); return; }
        hintThreads_.store(threads, std::memory_order_relaxed);
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
            for (int t = 0; t < threads; ++t) fn(t);
            return;
        }
#ifdef _WIN32
        AcquireSRWLockExclusive(&srw_);
        ensure_workers_locked(threads);
        task_ = std::ref(fn);
        activeThreads_ = threads;
        pending_ = threads - 1;
        ++generation_;
        WakeAllConditionVariable(&cvStart_);
        ReleaseSRWLockExclusive(&srw_);

        fn(0);

        AcquireSRWLockExclusive(&srw_);
        while (pending_ > 0) {
            SleepConditionVariableSRW(&cvDone_, &srw_, INFINITE, 0);
        }
        task_ = nullptr;
        activeThreads_ = 0;
        ReleaseSRWLockExclusive(&srw_);
#else
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ensure_workers_locked(threads);
            task_ = std::ref(fn);
            activeThreads_ = threads;
            pending_ = threads - 1;
            ++generation_;
            cvStart_.notify_all();
        }
        fn(0);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cvDone_.wait(lk, [&] { return pending_ == 0; });
            task_ = nullptr;
            activeThreads_ = 0;
        }
#endif
        busy_.store(false, std::memory_order_release);
    }
};

// Dynamic chunked parallel_for backed by the persistent ThreadPool.
template<class Fn>
inline void fast_parallel_for(uint64_t begin, uint64_t end, uint64_t grain,
                              int threads, Fn&& fn) {
    if (end <= begin) return;
    if (threads <= 1 || end - begin <= grain) { fn(begin, end); return; }
    std::atomic<uint64_t> next{begin};
    const int nWorkers = (int)std::min<uint64_t>(threads, (end - begin + grain - 1) / grain);
    ThreadPool::instance().run(nWorkers, [&](int) {
        for (;;) {
            const uint64_t start = next.fetch_add(grain, std::memory_order_relaxed);
            if (start >= end) break;
            const uint64_t stop = std::min(end, start + grain);
            fn(start, stop);
        }
    });
}

// Per-worker indexed parallel execution: fn(tid) for tid in [0, threads).
template<class Fn>
inline void parallel_workers(int threads, Fn&& fn) {
    ThreadPool::instance().run(std::max(1, threads), std::forward<Fn>(fn));
}

// Parallel zero-fill helper for large contiguous byte buffers.
inline void parallel_zero_bytes(void* ptr, size_t bytes, int threads = 0) {
    if (!ptr || bytes == 0) return;
    const int t = threads > 0 ? threads : ThreadPool::instance().hint_threads();
    constexpr size_t kParallelThreshold = 16ull << 20; // 16 MiB
    if (t <= 1 || bytes < kParallelThreshold) {
        std::memset(ptr, 0, bytes);
        return;
    }
    auto* base = static_cast<uint8_t*>(ptr);
    fast_parallel_for(0, (uint64_t)bytes, 4ull << 20, t, [&](uint64_t lo, uint64_t hi) {
        std::memset(base + lo, 0, (size_t)(hi - lo));
    });
}

// ---------------------------------------------------------------------------
// LargeBuf<T> - Contiguous zero-initialized array with optional Windows
// Large Pages (2 MiB) to reduce TLB misses on multi-GB tables.
// On Windows, buffers >= 4 MiB fall back to VirtualAlloc (OS zero-pages with
// parallel first-touch and instant VirtualFree physical RAM return).
// On non-Windows or heap fallback, large zero-init runs in parallel.
// ---------------------------------------------------------------------------
#ifdef _WIN32
// Reuse OS 2 MiB Large Page chunks across table phases without calling VirtualFree
// between tables (eliminates Windows physical large-page fragmentation while growing
// lazily so small runs never commit unnecessary locked RAM).
class LargePageArena {
    struct Span { size_t offset; size_t bytes; };
    struct Chunk {
        uint8_t* base = nullptr;
        size_t capacity = 0;
        std::vector<Span> free;
    };
    std::mutex mutex_;
    std::vector<Chunk> chunks_;
    size_t lpMin_ = 0;
    size_t maxBytes_ = 0;
    size_t committed_ = 0;
    bool canGrow_ = false;
    bool initialized_ = false;

    void ensure_init_locked() {
        if (initialized_) return;
        initialized_ = true;
        if (std::getenv("XQ_NO_LARGE_PAGES")) return;
        lpMin_ = GetLargePageMinimum();
        if (lpMin_ == 0) return;
        if (const char* capEnv = std::getenv("XQ_LARGE_PAGE_ARENA_MB")) {
            const uint64_t mb = std::strtoull(capEnv, nullptr, 10);
            if (mb > 0 && mb <= (SIZE_MAX >> 20)) maxBytes_ = size_t(mb) << 20;
        }
        canGrow_ = true;
    }

public:
    static LargePageArena& instance() {
        static auto* arena = new LargePageArena;
        return *arena;
    }

    void set_budget_bytes(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_init_locked();
        if (maxBytes_ == 0 && bytes > 0) maxBytes_ = bytes;
    }

    void* allocate(size_t bytes, bool zeroInit, int zeroThreads) {
        void* reusedPtr = nullptr;
        size_t reusedBytes = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ensure_init_locked();
            if (lpMin_ == 0) return nullptr;
            if (bytes > SIZE_MAX - (lpMin_ - 1)) return nullptr;
            const size_t rounded = (bytes + lpMin_ - 1) & ~(lpMin_ - 1);

            // Best-fit search across existing large-page chunks
            size_t bestChunk = SIZE_MAX, bestIdx = SIZE_MAX, bestLen = SIZE_MAX;
            for (size_t ci = 0; ci < chunks_.size(); ++ci) {
                const auto& fl = chunks_[ci].free;
                for (size_t fi = 0; fi < fl.size(); ++fi) {
                    if (fl[fi].bytes >= rounded && fl[fi].bytes < bestLen) {
                        bestLen = fl[fi].bytes;
                        bestChunk = ci;
                        bestIdx = fi;
                    }
                }
            }
            if (bestChunk != SIZE_MAX) {
                auto& ch = chunks_[bestChunk];
                auto& sp = ch.free[bestIdx];
                reusedPtr = ch.base + sp.offset;
                reusedBytes = bytes;
                sp.offset += rounded;
                sp.bytes -= rounded;
                if (sp.bytes == 0) ch.free.erase(ch.free.begin() + (ptrdiff_t)bestIdx);
            } else if (canGrow_) {
                if (maxBytes_ > 0 && (committed_ > maxBytes_ || rounded > maxBytes_ - committed_))
                    return nullptr;
                const size_t minChunk = std::max<size_t>(rounded, 16u * 1024u * 1024u);
                size_t chunkBytes = (maxBytes_ > 0 && minChunk > maxBytes_ - committed_)
                                        ? rounded : minChunk;
                chunkBytes = (chunkBytes + lpMin_ - 1) & ~(lpMin_ - 1);
                void* p = VirtualAlloc(nullptr, chunkBytes,
                                       MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                       PAGE_READWRITE);
                if (!p && chunkBytes > rounded) {
                    chunkBytes = rounded;
                    p = VirtualAlloc(nullptr, chunkBytes,
                                     MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                     PAGE_READWRITE);
                }
                if (!p) {
                    canGrow_ = false;
                    return nullptr;
                }
                Chunk ch;
                ch.base = static_cast<uint8_t*>(p);
                ch.capacity = chunkBytes;
                if (chunkBytes > rounded) ch.free.push_back({rounded, chunkBytes - rounded});
                chunks_.push_back(std::move(ch));
                committed_ += chunkBytes;
                return p; // Brand-new OS large pages are guaranteed zero-initialized!
            }
        }
        if (reusedPtr && zeroInit) {
            parallel_zero_bytes(reusedPtr, reusedBytes, zeroThreads);
        }
        return reusedPtr;
    }

    bool release(void* ptr, size_t bytes) {
        if (!ptr) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (lpMin_ == 0 || chunks_.empty()) return false;
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const size_t rounded = (bytes + lpMin_ - 1) & ~(lpMin_ - 1);
        for (auto& ch : chunks_) {
            const uintptr_t start = reinterpret_cast<uintptr_t>(ch.base);
            if (p >= start && p - start < ch.capacity) {
                const size_t offset = p - start;
                auto it = std::lower_bound(ch.free.begin(), ch.free.end(), offset,
                                           [](const Span& span, size_t val) { return span.offset < val; });
                if (it != ch.free.begin() && (it - 1)->offset + (it - 1)->bytes == offset) {
                    --it;
                    it->bytes += rounded;
                } else {
                    it = ch.free.insert(it, {offset, rounded});
                }
                if (it + 1 != ch.free.end() && it->offset + it->bytes == (it + 1)->offset) {
                    it->bytes += (it + 1)->bytes;
                    ch.free.erase(it + 1);
                }
                return true;
            }
        }
        return false;
    }
};

// Reuse a reserved Windows address range while returning committed pages
// immediately when each table phase releases its buffer.
class LargeBufArena {
    struct Span { size_t offset; size_t bytes; };
    static constexpr size_t kAlignment = 64u << 10;
    static constexpr size_t kMaxAllocations = 2048;
    std::mutex mutex_;
    std::atomic<uint8_t*> base_{nullptr};
    size_t capacity_ = 0;
    size_t live_ = 0;
    std::vector<Span> free_;

    static size_t align_up(size_t bytes) {
        return bytes > SIZE_MAX - (kAlignment - 1) ? 0 : (bytes + kAlignment - 1) & ~(kAlignment - 1);
    }
public:
    static LargeBufArena& instance() {
        static auto* arena = new LargeBufArena;
        return *arena;
    }
    void reserve(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (base_.load(std::memory_order_relaxed)) return;
        capacity_ = align_up(bytes);
        if (!capacity_) return;
        free_.reserve(kMaxAllocations + 1);
        auto* base = static_cast<uint8_t*>(VirtualAlloc(nullptr, capacity_, MEM_RESERVE, PAGE_NOACCESS));
        if (!base) return;
        free_.push_back({0, capacity_});
        base_.store(base, std::memory_order_release);
    }
    void* allocate(size_t bytes) {
        auto* base = base_.load(std::memory_order_acquire);
        if (!base) return nullptr;
        bytes = align_up(bytes);
        if (!bytes) return nullptr;
        std::lock_guard<std::mutex> lock(mutex_);
        if (live_ == kMaxAllocations) return nullptr;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->bytes < bytes) continue;
            void* p = VirtualAlloc(base + it->offset, bytes, MEM_COMMIT, PAGE_READWRITE);
            if (!p) return nullptr;
            it->offset += bytes;
            it->bytes -= bytes;
            if (!it->bytes) free_.erase(it);
            ++live_;
            return p;
        }
        return nullptr;
    }
    bool release(void* ptr, size_t bytes) {
        const auto* base = base_.load(std::memory_order_acquire);
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t start = reinterpret_cast<uintptr_t>(base);
        if (!base || p < start || p - start >= capacity_) return false;
        const size_t offset = p - start;
        bytes = align_up(bytes);
        std::lock_guard<std::mutex> lock(mutex_);
        if (!VirtualFree(ptr, bytes, MEM_DECOMMIT)) return true;
        --live_;
        auto it = std::lower_bound(free_.begin(), free_.end(), offset,
                                   [](const Span& span, size_t value) { return span.offset < value; });
        if (it != free_.begin() && (it - 1)->offset + (it - 1)->bytes == offset) {
            --it;
            it->bytes += bytes;
        } else {
            it = free_.insert(it, {offset, bytes});
        }
        if (it + 1 != free_.end() && it->offset + it->bytes == (it + 1)->offset) {
            it->bytes += (it + 1)->bytes;
            free_.erase(it + 1);
        }
        return true;
    }
};
#endif

template<class T>
class LargeBuf {
    T* ptr_ = nullptr;
    size_t count_ = 0;
    bool valloc_ = false;

public:
    LargeBuf() = default;
    ~LargeBuf() { reset(); }
    LargeBuf(const LargeBuf&) = delete;
    LargeBuf& operator=(const LargeBuf&) = delete;
    LargeBuf(LargeBuf&& o) noexcept : ptr_(o.ptr_), count_(o.count_), valloc_(o.valloc_) {
        o.ptr_ = nullptr; o.count_ = 0; o.valloc_ = false;
    }
    LargeBuf& operator=(LargeBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_; count_ = o.count_; valloc_ = o.valloc_;
            o.ptr_ = nullptr; o.count_ = 0; o.valloc_ = false;
        }
        return *this;
    }

    void reset() {
        if (ptr_) {
#ifdef _WIN32
            if (valloc_) {
                if (!LargePageArena::instance().release(ptr_, count_ * sizeof(T)) &&
                    !LargeBufArena::instance().release(ptr_, count_ * sizeof(T))) {
                    VirtualFree(ptr_, 0, MEM_RELEASE);
                }
            }
            else _aligned_free(ptr_);
#else
#ifdef __linux__
            if (valloc_) munmap(ptr_, count_ * sizeof(T));
            else
#endif
                std::free(ptr_);
#endif
            ptr_ = nullptr;
            count_ = 0;
            valloc_ = false;
        }
    }

    bool allocate(size_t n, bool zeroInit = true, int zeroThreads = 0) {
        reset();
        if (n == 0) return true;
        if (n > SIZE_MAX / sizeof(T)) return false;
        const size_t bytes = n * sizeof(T);
#ifdef _WIN32
        if (bytes >= 4u * 1024u * 1024u) {
            // 1) Try reusable 2 MiB Large Page Arena first (zero fragmentation across tables).
            if (void* p = LargePageArena::instance().allocate(bytes, zeroInit, zeroThreads)) {
                ptr_ = static_cast<T*>(p);
                count_ = n;
                valloc_ = true;
                return true;
            }
            // 2) Standard 4 KiB VirtualAlloc (or 4K VirtualAlloc arena if XQ_WIN_ARENA=1):
            // 64 KiB aligned, OS-guaranteed zero pages.
            void* p = LargeBufArena::instance().allocate(bytes);
            if (!p) p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (p) {
                // On multi-socket (>64-core) Windows systems, parallel first-touch distributes
                // physical pages across NUMA nodes instead of concentrating them on node 0.
                static const bool numaInterleave =
                    WinProcessorGroups::instance().multi_group() ||
                    (std::getenv("XQ_NUMA_INTERLEAVE") != nullptr);
                if (numaInterleave && bytes >= (16u << 20)) {
                    const int t = zeroThreads > 0 ? zeroThreads : ThreadPool::instance().hint_threads();
                    if (t > 1) {
                        auto* base = static_cast<uint8_t*>(p);
                        fast_parallel_for(0, (uint64_t)bytes, 4ull << 20, t, [&](uint64_t lo, uint64_t hi) {
                            for (uint64_t off = lo; off < hi; off += 4096) base[off] = 0;
                        });
                    }
                }
                ptr_ = static_cast<T*>(p);
                count_ = n;
                valloc_ = true;
                return true;
            }
        }
        void* p = _aligned_malloc(bytes, 64);
        if (!p) return false;
        if (zeroInit) parallel_zero_bytes(p, bytes, zeroThreads);
        ptr_ = static_cast<T*>(p);
        count_ = n;
        valloc_ = false;
        return true;
#else
#ifdef __linux__
        if (bytes >= (4u << 20)) {
            void* mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapped != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
                madvise(mapped, bytes, MADV_HUGEPAGE);
#endif
                ptr_ = static_cast<T*>(mapped);
                count_ = n;
                valloc_ = true;
                return true;
            }
        }
#endif
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0 || !p) return false;
        if (zeroInit) parallel_zero_bytes(p, bytes, zeroThreads);
        ptr_ = static_cast<T*>(p);
        count_ = n;
        valloc_ = false;
        return true;
#endif
    }

    void zero_all(int threads = 0) {
        if (ptr_ && count_ > 0) parallel_zero_bytes(ptr_, count_ * sizeof(T), threads);
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    T& operator[](size_t i) { return ptr_[i]; }
    const T& operator[](size_t i) const { return ptr_[i]; }
};

} // namespace xq
