#pragma once

// Futex-based synchronisation for the Darwin layer (runtime audit D1, D3, D8; docs/runtime-audit.md, stage 2 item 3).
//
// FutexSemaphore is the counting semaphore behind dispatch_semaphore (darwin_dispatch.cpp) and the Mach semaphores
// (darwin_threads.cpp). It follows libdispatch's own design (a signed count whose negative values are waiters, and a
// count handed to exactly one waiter): a signal with nobody waiting is one atomic operation and no system call, a wait
// with a free count is one CAS, a waiter spins briefly before it sleeps, a signal wakes ONE sleeper, and a timed wait
// that expires while a signal hands it the count either takes that count or withdraws, in one CAS, so no count is lost.
//
// unfair_lock_* serve os_unfair_lock with the lock word layout the runtime always used (0 free, 1 held, 2 held with
// possible sleepers; a private futex on the word), plus a bounded adaptive spin before sleeping.
//
// set_legacy_sync(true) (launcher debug mode "Runtime A/B", set by the runner before any game thread exists) puts
// dispatch semaphores, Mach semaphores and os_unfair_lock back on the code paths used before stage 2.

#include <atomic>
#include <cstdint>
#include <ctime>

namespace cyport::darwin {

// A/B switch: true = the pre-stage-2 implementations (std::mutex + condition_variable dispatch semaphores, bionic
// sem_t Mach semaphores, os_unfair_lock without a spin). Called once by the runner before the game's threads exist;
// without a call the futex path is used. The mode is logged once.
void set_legacy_sync(bool legacy);

namespace detail {
extern std::atomic<bool> g_legacy_sync;
}  // namespace detail

inline bool legacy_sync() noexcept { return detail::g_legacy_sync.load(std::memory_order_relaxed); }

// Logs the synchronisation mode the first time it is called (set_legacy_sync, or the first semaphore created).
void log_sync_mode_once();

// Which user a semaphore belongs to, for the statistics line.
enum class SemKind : uint8_t { Dispatch = 0, Mach = 1, Other = 2 };

class FutexSemaphore {
public:
    explicit FutexSemaphore(int32_t initial = 0, SemKind kind = SemKind::Other) noexcept;
    FutexSemaphore(const FutexSemaphore&) = delete;
    FutexSemaphore& operator=(const FutexSemaphore&) = delete;

    // Re-initialises a semaphore no thread is using (see idle()). Counts are >= 0: a negative initial value means
    // registered waiters in this design, so callers refuse it (Darwin does too) and it is clamped to 0 here.
    void reset(int32_t initial) noexcept;

    // Adds one count. With a waiter the count is handed to exactly one of them and true is returned (the
    // dispatch_semaphore_signal "a thread was woken" result); with none it stays free and false is returned.
    bool signal() noexcept;
    // Releases every waiter registered now (each gets a count) and leaves the count at 0, as Mach
    // semaphore_signal_all does; returns how many were released. With nobody waiting the count is unchanged.
    uint32_t signal_all() noexcept;

    bool try_wait() noexcept;
    void wait() noexcept;
    // `deadline` is absolute CLOCK_MONOTONIC. False = timed out (the semaphore is then as if never waited on).
    bool wait_until(const timespec& deadline) noexcept;
    // Relative timeout in nanoseconds (<= 0: try_wait).
    bool wait_for_ns(int64_t ns) noexcept;

    // Diagnostics. count(): > 0 free counts, < 0 minus the waiters still owed a count.
    int32_t count() const noexcept;
    // No waiter registered, no handed-over count pending, nobody asleep: safe to reset().
    bool idle() const noexcept;

private:
    bool wait_registered(const timespec* deadline) noexcept;
    bool take_handoff() noexcept;
    uint32_t* futex_word() noexcept;

    // High 32 bits: the count (int32, negative = registered waiters not yet served). Low 32 bits: counts handed to
    // registered waiters and not yet taken ("handoffs"); this half is the futex word sleepers wait on.
    std::atomic<uint64_t> state_;
    std::atomic<uint32_t> sleepers_{0};  // threads that may be inside FUTEX_WAIT (signal skips the wake when 0)
    SemKind kind_;
};

// os_unfair_lock. `word` is the game's 32-bit lock (OS_UNFAIR_LOCK_INIT = 0). Flags: OS_UNFAIR_LOCK_ADAPTIVE_SPIN
// (0x40000) gets the long adaptive spin, no flag a short one; OS_UNFAIR_LOCK_DATA_SYNCHRONIZATION (0x10000) is a
// kernel scheduling hint with no Linux equivalent. Each distinct flags value is logged once with its caller.
void unfair_lock_lock(uint32_t* word, uint32_t flags, const void* caller) noexcept;
bool unfair_lock_trylock(uint32_t* word) noexcept;
void unfair_lock_unlock(uint32_t* word) noexcept;
// The flags log alone (used by the legacy path, so both modes report what the game passes).
void unfair_lock_note_flags(uint32_t flags, const void* caller) noexcept;

// Totals since start (slow paths only; the fast paths count nothing).
struct SemStats {
    uint64_t slow_waits = 0;   // waits that found no free count and registered as waiters
    uint64_t spin_hits = 0;    // of those, served while spinning (no sleep)
    uint64_t sleeps = 0;       // FUTEX_WAIT calls
    uint64_t timeouts = 0;     // timed waits that expired without a count
    uint64_t late_handoffs = 0;  // timed waits whose timeout fired while a signal handed them a count (taken: success)
    uint64_t handoffs = 0;     // signals that handed their count to a waiter
    uint64_t wake_calls = 0;   // FUTEX_WAKE system calls made by signals
};
struct SyncStats {
    SemStats sem[3];               // indexed by SemKind
    uint64_t lock_contended = 0;   // os_unfair_lock acquisitions that missed the first CAS
    uint64_t lock_spin_hits = 0;   // of those, acquired while spinning
    uint64_t lock_sleeps = 0;      // FUTEX_WAIT calls
};
SyncStats sync_stats() noexcept;
// One "Darwin sync" log line with what happened since the previous call (called with the "Darwin threads" line).
void log_sync_stats();

}  // namespace cyport::darwin
