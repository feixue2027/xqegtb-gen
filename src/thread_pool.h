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
            if (valloc_) VirtualFree(ptr_, 0, MEM_RELEASE);
            else _aligned_free(ptr_);
#else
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
        const size_t bytes = n * sizeof(T);
#ifdef _WIN32
        static const size_t lpMin = []() -> size_t {
            if (std::getenv("XQ_NO_LARGE_PAGES")) return 0;
            return GetLargePageMinimum();
        }();
        static std::atomic<bool> lpEnabled{lpMin > 0};
        if (bytes >= 4u * 1024u * 1024u) {
            if (lpEnabled.load(std::memory_order_relaxed)) {
                const size_t rounded = (bytes + lpMin - 1) & ~(lpMin - 1);
                void* p = VirtualAlloc(nullptr, rounded,
                                       MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                       PAGE_READWRITE);
                if (p) {
                    // VirtualAlloc memory is guaranteed zero-initialized by the OS.
                    ptr_ = static_cast<T*>(p);
                    count_ = n;
                    valloc_ = true;
                    return true;
                }
                // Privilege not granted; disable further large-page attempts.
                lpEnabled.store(false, std::memory_order_relaxed);
            }
            // Standard 4 KiB VirtualAlloc: 64 KiB aligned, OS-guaranteed zero pages
            // (eliminates single-threaded memset stall), and VirtualFree returns RAM
            // to the OS immediately between table phases.
            void* p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (p) {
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
