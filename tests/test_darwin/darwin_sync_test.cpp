// GoogleTest device tests of the futex synchronisation module (runtime/darwin/darwin_sync.*, audit D1 / D3 / D8) and
// of its Darwin users in darwin_threads.cpp (Mach semaphores, os_unfair_lock, the A/B legacy switch).
// Built and run on the phone by tests/test_darwin/run_darwin_sync_test.py.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "core/logger.hpp"
#include "darwin/darwin_sync.hpp"

// darwin_threads.cpp is linked for the Mach semaphore / os_unfair_lock entry points; the errno helpers it calls live
// in darwin_errno_fs.cpp, which drags in the whole file layer, so they are stubbed here (not used by these paths).
namespace cyport::darwin {
int linux_errno_to_darwin(int linux_err) { return linux_err; }
int* darwin_errno_ptr() {
    static thread_local int e = 0;
    return &e;
}
void sync_darwin_errno_from_host() {}
}  // namespace cyport::darwin

extern "C" {
int darwin_mach_semaphore_create(uint32_t task, uint32_t* out_sem, int policy, int value);
int darwin_mach_semaphore_destroy(uint32_t task, uint32_t sem);
int darwin_mach_semaphore_signal(uint32_t sem);
int darwin_mach_semaphore_wait(uint32_t sem);
void darwin_os_unfair_lock_lock_with_flags(uint32_t* lock, uint32_t flags);
bool darwin_os_unfair_lock_trylock(uint32_t* lock);
void darwin_os_unfair_lock_unlock(uint32_t* lock);
void darwin_thread_stats(uint64_t out[6]);
}

using cyport::darwin::FutexSemaphore;
using cyport::darwin::SemKind;
using cyport::darwin::sync_stats;
using namespace std::chrono_literals;

namespace {

constexpr int kKernSuccess = 0;
constexpr int kKernInvalidArgument = 4;
constexpr int kKernFailure = 5;
constexpr int kKernInvalidName = 15;
constexpr int kKernTerminated = 37;

constexpr uint32_t kFlagDataSync = 0x00010000;
constexpr uint32_t kFlagAdaptiveSpin = 0x00040000;

// A lost wake-up shows as a hang: the watchdog ends the process with a message instead of blocking adb forever.
class Watchdog {
public:
    Watchdog(const char* name, int seconds) : name_(name) {
        thread_ = std::thread([this, seconds] {
            std::unique_lock lk(mtx_);
            if (!cv_.wait_for(lk, std::chrono::seconds(seconds), [this] { return done_; })) {
                std::fprintf(stderr, "WATCHDOG: '%s' did not finish within %d s (lost wake-up or deadlock)\n", name_,
                             seconds);
                std::fflush(stdout);
                std::fflush(stderr);
                std::_Exit(3);
            }
        });
    }
    ~Watchdog() {
        {
            std::lock_guard lk(mtx_);
            done_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

private:
    const char* name_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;
};

template <typename Pred>
bool eventually(Pred pred, std::chrono::milliseconds timeout) {
    const auto end = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(200us);
    }
    return true;
}

int64_t mono_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

timespec ns_to_timespec(int64_t ns) {
    timespec ts{};
    ts.tv_sec = static_cast<time_t>(ns / 1000000000LL);
    ts.tv_nsec = static_cast<long>(ns % 1000000000LL);
    return ts;
}

void spin_until_ns(int64_t t) {
    while (mono_ns() < t) {
    }
}

const cyport::darwin::SemStats& other_stats(const cyport::darwin::SyncStats& s) {
    return s.sem[static_cast<unsigned>(SemKind::Other)];
}

void print_sem_stats(const char* what, const cyport::darwin::SyncStats& a, const cyport::darwin::SyncStats& b) {
    const auto& x = other_stats(a);
    const auto& y = other_stats(b);
    std::printf("    [%s] blocked waits %llu, caught by the spin %llu, futex sleeps %llu, timeouts %llu, count taken at "
                "the timeout %llu, handoffs %llu, wake syscalls %llu\n",
                what, static_cast<unsigned long long>(y.slow_waits - x.slow_waits),
                static_cast<unsigned long long>(y.spin_hits - x.spin_hits),
                static_cast<unsigned long long>(y.sleeps - x.sleeps),
                static_cast<unsigned long long>(y.timeouts - x.timeouts),
                static_cast<unsigned long long>(y.late_handoffs - x.late_handoffs),
                static_cast<unsigned long long>(y.handoffs - x.handoffs),
                static_cast<unsigned long long>(y.wake_calls - x.wake_calls));
}

// ------------------------------------------------------------------------------------------------------------------
// FutexSemaphore
// ------------------------------------------------------------------------------------------------------------------

TEST(FutexSemaphore, FastPathsAndCount) {
    FutexSemaphore sem(2);
    EXPECT_EQ(sem.count(), 2);
    EXPECT_TRUE(sem.try_wait());
    EXPECT_TRUE(sem.try_wait());
    EXPECT_FALSE(sem.try_wait());
    const auto before = sync_stats();
    EXPECT_FALSE(sem.signal());  // nobody waiting: no handoff, no wake
    EXPECT_FALSE(sem.signal());
    const auto after = sync_stats();
    EXPECT_EQ(other_stats(after).handoffs, other_stats(before).handoffs);
    EXPECT_EQ(other_stats(after).wake_calls, other_stats(before).wake_calls);
    EXPECT_EQ(sem.count(), 2);
    sem.wait();
    EXPECT_TRUE(sem.wait_for_ns(1000000));
    EXPECT_FALSE(sem.wait_for_ns(0));
    EXPECT_FALSE(sem.wait_for_ns(2000000));  // 2 ms, times out
    EXPECT_EQ(sem.count(), 0);
    EXPECT_TRUE(sem.idle());
}

TEST(FutexSemaphore, SignalWakesExactlyOneOfNWaiters) {
    Watchdog wd("SignalWakesExactlyOneOfNWaiters", 30);
    constexpr int kWaiters = 8;
    FutexSemaphore sem(0);
    std::atomic<int> returned{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kWaiters; ++i) {
        threads.emplace_back([&] {
            sem.wait();
            returned.fetch_add(1);
        });
    }
    ASSERT_TRUE(eventually([&] { return sem.count() == -kWaiters; }, 2000ms));
    std::this_thread::sleep_for(30ms);  // past the spin: every waiter is asleep in the kernel
    const auto before = sync_stats();
    EXPECT_TRUE(sem.signal());  // a waiter was there: handed over
    ASSERT_TRUE(eventually([&] { return returned.load() >= 1; }, 2000ms));
    std::this_thread::sleep_for(100ms);
    const auto after = sync_stats();
    EXPECT_EQ(returned.load(), 1) << "one signal released more than one waiter";
    EXPECT_EQ(sem.count(), -(kWaiters - 1));
    // Wake-one at the kernel level: with a wake-all (bionic sem_post) the other 7 would wake, find nothing and go back
    // to sleep, which would count new FUTEX_WAIT calls.
    EXPECT_EQ(other_stats(after).sleeps, other_stats(before).sleeps) << "other waiters were woken and slept again";
    EXPECT_EQ(other_stats(after).wake_calls - other_stats(before).wake_calls, 1u);
    for (int i = 1; i < kWaiters; ++i) EXPECT_TRUE(sem.signal());
    for (auto& t : threads) t.join();
    EXPECT_EQ(returned.load(), kWaiters);
    EXPECT_EQ(sem.count(), 0);
    EXPECT_TRUE(sem.idle());
}

TEST(FutexSemaphore, SignalAllReleasesEveryWaiterAndOnlyThem) {
    Watchdog wd("SignalAllReleasesEveryWaiterAndOnlyThem", 30);
    FutexSemaphore sem(0);
    EXPECT_EQ(sem.signal_all(), 0u);  // nobody waits: unchanged
    EXPECT_EQ(sem.count(), 0);
    sem.signal();
    sem.signal();
    EXPECT_EQ(sem.signal_all(), 0u);  // free counts are not touched either
    EXPECT_EQ(sem.count(), 2);
    EXPECT_TRUE(sem.try_wait());
    EXPECT_TRUE(sem.try_wait());

    constexpr int kWaiters = 6;
    std::atomic<int> returned{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kWaiters; ++i) {
        threads.emplace_back([&] {
            sem.wait();
            returned.fetch_add(1);
        });
    }
    ASSERT_TRUE(eventually([&] { return sem.count() == -kWaiters; }, 2000ms));
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(sem.signal_all(), static_cast<uint32_t>(kWaiters));
    for (auto& t : threads) t.join();
    EXPECT_EQ(returned.load(), kWaiters);
    EXPECT_EQ(sem.count(), 0);
    EXPECT_TRUE(sem.idle());
    EXPECT_FALSE(sem.wait_for_ns(2000000));  // signal_all left no count behind
}

TEST(FutexSemaphore, NoLostWakeupsUnderProducerConsumerStress) {
    Watchdog wd("NoLostWakeupsUnderProducerConsumerStress", 180);
    constexpr int kProducers = 4, kConsumers = 6, kPerProducer = 60000;
    constexpr int kTotal = kProducers * kPerProducer;
    static_assert(kTotal % kConsumers == 0);
    FutexSemaphore sem(0);
    std::atomic<int> consumed{0};
    const auto before = sync_stats();
    std::vector<std::thread> threads;
    for (int c = 0; c < kConsumers; ++c) {
        threads.emplace_back([&] {
            for (int i = 0; i < kTotal / kConsumers; ++i) {
                sem.wait();
                consumed.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (int p = 0; p < kProducers; ++p) {
        threads.emplace_back([&, p] {
            std::minstd_rand rng(static_cast<unsigned>(p + 1));
            for (int i = 0; i < kPerProducer; ++i) {
                sem.signal();
                // Pauses of varied length let consumers drain the count and go through spin / sleep / handoff.
                const unsigned r = rng() & 1023u;
                if (r < 8) {
                    std::this_thread::sleep_for(std::chrono::microseconds(20 + (rng() % 400)));
                } else if (r < 64) {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (auto& t : threads) t.join();
    const auto after = sync_stats();
    EXPECT_EQ(consumed.load(), kTotal);
    EXPECT_EQ(sem.count(), 0);
    EXPECT_TRUE(sem.idle());
    print_sem_stats("stress", before, after);
}

TEST(FutexSemaphore, TimedWaitsConserveCountsUnderStress) {
    Watchdog wd("TimedWaitsConserveCountsUnderStress", 180);
    constexpr int kProducers = 3, kConsumers = 5, kPerProducer = 40000;
    constexpr int kTotal = kProducers * kPerProducer;
    FutexSemaphore sem(0);
    std::atomic<int> consumed{0};
    std::atomic<int> timeouts{0};
    std::atomic<bool> producers_done{false};
    const auto before = sync_stats();
    std::vector<std::thread> consumers, producers;
    for (int c = 0; c < kConsumers; ++c) {
        consumers.emplace_back([&, c] {
            std::minstd_rand rng(static_cast<unsigned>(100 + c));
            for (;;) {
                if (producers_done.load() && consumed.load() >= kTotal) return;
                if (sem.wait_for_ns(static_cast<int64_t>(rng() % 150000))) {  // 0..150 us
                    consumed.fetch_add(1);
                } else {
                    timeouts.fetch_add(1, std::memory_order_relaxed);
                    if (producers_done.load() && sem.count() <= 0 && consumed.load() >= kTotal) return;
                }
            }
        });
    }
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p] {
            std::minstd_rand rng(static_cast<unsigned>(p + 7));
            for (int i = 0; i < kPerProducer; ++i) {
                sem.signal();
                const unsigned r = rng() & 511u;
                if (r < 8) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
            }
        });
    }
    for (auto& t : producers) t.join();
    producers_done.store(true);
    for (auto& t : consumers) t.join();
    const auto after = sync_stats();
    EXPECT_EQ(consumed.load(), kTotal) << "a count was lost or taken twice";
    EXPECT_EQ(sem.count(), 0);
    EXPECT_TRUE(sem.idle());
    std::printf("    %d timed-out waits\n", timeouts.load());
    print_sem_stats("timed stress", before, after);
}

// One waiter with a deadline, one signal fired by a busy-waiting thread from 24 us before to ~300 us after the
// deadline (a futex timeout fires late: timer slack plus the wake-up, ~100 us here): whichever wins, exactly one
// count must exist afterwards (taken by the waiter, or left in the semaphore).
TEST(FutexSemaphore, SignalRacingTheTimeoutNeverLosesOrDuplicatesACount) {
    Watchdog wd("SignalRacingTheTimeoutNeverLosesOrDuplicatesACount", 180);
    constexpr int kRounds = 6000;
    constexpr int64_t kWaitNs = 120000;
    const auto before = sync_stats();
    int64_t late_sum_ns = 0;
    FutexSemaphore sem(0);
    std::atomic<int64_t> fire_at{0};
    std::atomic<int> armed{0}, fired{0};
    std::atomic<bool> quit{false};
    std::thread signaller([&] {
        int seen = 0;
        while (!quit.load()) {
            const int a = armed.load(std::memory_order_acquire);
            if (a == seen) {
                std::this_thread::yield();
                continue;
            }
            seen = a;
            spin_until_ns(fire_at.load(std::memory_order_relaxed));
            sem.signal();
            fired.store(a, std::memory_order_release);
        }
    });
    int got = 0, timed_out = 0, bad = 0;
    for (int i = 0; i < kRounds; ++i) {
        const int64_t deadline = mono_ns() + kWaitNs;
        const int64_t offset_ns = (static_cast<int64_t>(i % 108) - 8) * 3000;  // -24 .. +297 us
        fire_at.store(deadline + offset_ns, std::memory_order_relaxed);
        armed.store(i + 1, std::memory_order_release);
        const bool ok = sem.wait_until(ns_to_timespec(deadline));
        if (!ok) late_sum_ns += mono_ns() - deadline;
        while (fired.load(std::memory_order_acquire) != i + 1) {
        }
        const int leftover = sem.try_wait() ? 1 : 0;
        if ((ok ? 1 : 0) + leftover != 1 || sem.try_wait() || !sem.idle() || sem.count() != 0) ++bad;
        (ok ? got : timed_out) += 1;
    }
    quit.store(true);
    armed.store(kRounds + 1, std::memory_order_release);
    fire_at.store(0);
    signaller.join();
    while (sem.try_wait()) {
    }
    const auto after = sync_stats();
    EXPECT_EQ(bad, 0) << "rounds where the count was lost or duplicated";
    std::printf("    %d rounds: the waiter got the count %d times (%llu of them after its timeout had fired: the race "
                "path), timed out %d times (returning %.1f us after the deadline on average)\n",
                kRounds, got,
                static_cast<unsigned long long>(other_stats(after).late_handoffs - other_stats(before).late_handoffs),
                timed_out, timed_out ? static_cast<double>(late_sum_ns) / timed_out / 1000.0 : 0.0);
    EXPECT_GT(timed_out, 0) << "the timeout side of the race was never exercised";
}

// Several timed waiters and several signallers per round, signals spread over the waiters' timeout.
TEST(FutexSemaphore, ManyTimedWaitersAndSignallersConserveCounts) {
    Watchdog wd("ManyTimedWaitersAndSignallersConserveCounts", 180);
    constexpr int kRounds = 400, kWaiters = 4, kSignallers = 4;
    constexpr int64_t kWaitNs = 100000;
    FutexSemaphore sem(0);
    int bad = 0;
    long total_got = 0, total_left = 0;
    std::minstd_rand rng(42);
    const auto before = sync_stats();
    for (int r = 0; r < kRounds; ++r) {
        std::atomic<int> got{0};
        std::atomic<bool> go{false};
        const int64_t start = mono_ns() + 3000000;  // 3 ms from now (after the threads started), all aligned on it
        std::vector<std::thread> ts;
        for (int w = 0; w < kWaiters; ++w) {
            ts.emplace_back([&] {
                while (!go.load()) {
                }
                spin_until_ns(start);
                if (sem.wait_until(ns_to_timespec(start + kWaitNs))) got.fetch_add(1);
            });
        }
        for (int s = 0; s < kSignallers; ++s) {
            const int64_t at = start + static_cast<int64_t>(rng() % 160000);  // 0 .. 160 us after the start
            ts.emplace_back([&, at] {
                while (!go.load()) {
                }
                spin_until_ns(at);
                sem.signal();
            });
        }
        go.store(true);
        for (auto& t : ts) t.join();
        int left = 0;
        while (sem.try_wait()) ++left;
        if (got.load() + left != kSignallers || !sem.idle() || sem.count() != 0) ++bad;
        total_got += got.load();
        total_left += left;
    }
    EXPECT_EQ(bad, 0) << "rounds where counts were lost or duplicated";
    std::printf("    %d rounds: %ld counts taken by waiters, %ld left in the semaphore\n", kRounds, total_got,
                total_left);
    const auto after = sync_stats();
    print_sem_stats("many timed", before, after);
    EXPECT_GT(other_stats(after).slow_waits, other_stats(before).slow_waits) << "the waiters never blocked";
}

// ------------------------------------------------------------------------------------------------------------------
// Mach semaphores (darwin_threads.cpp)
// ------------------------------------------------------------------------------------------------------------------

TEST(MachSemaphore, ReturnCodes) {
    uint32_t sem = 0;
    EXPECT_EQ(darwin_mach_semaphore_create(0, &sem, 0, -1), kKernInvalidArgument);
    ASSERT_EQ(darwin_mach_semaphore_create(0, &sem, 0, 1), kKernSuccess);
    EXPECT_NE(sem, 0u);
    EXPECT_EQ(darwin_mach_semaphore_wait(sem), kKernSuccess);  // takes the initial count
    EXPECT_EQ(darwin_mach_semaphore_signal(0), kKernInvalidArgument);
    EXPECT_EQ(darwin_mach_semaphore_wait(0), kKernInvalidArgument);
    EXPECT_EQ(darwin_mach_semaphore_signal(0x3FFFFFF), kKernInvalidName);
    EXPECT_EQ(darwin_mach_semaphore_signal(sem), kKernSuccess);
    EXPECT_EQ(darwin_mach_semaphore_wait(sem), kKernSuccess);
    EXPECT_EQ(darwin_mach_semaphore_destroy(0, sem), kKernSuccess);
    EXPECT_EQ(darwin_mach_semaphore_signal(sem), kKernInvalidName);
    EXPECT_EQ(darwin_mach_semaphore_destroy(0, sem), kKernInvalidName);
}

TEST(MachSemaphore, SignalWakesOneWaiterAndCountersAdvance) {
    Watchdog wd("MachSemaphore.SignalWakesOneWaiter", 30);
    uint64_t st0[6]{};
    darwin_thread_stats(st0);
    uint32_t sem = 0;
    ASSERT_EQ(darwin_mach_semaphore_create(0, &sem, 0, 0), kKernSuccess);
    constexpr int kWaiters = 5;
    std::atomic<int> returned{0}, bad{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < kWaiters; ++i) {
        ts.emplace_back([&] {
            if (darwin_mach_semaphore_wait(sem) != kKernSuccess) bad.fetch_add(1);
            returned.fetch_add(1);
        });
    }
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(darwin_mach_semaphore_signal(sem), kKernSuccess);
    ASSERT_TRUE(eventually([&] { return returned.load() >= 1; }, 2000ms));
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(returned.load(), 1);
    for (int i = 1; i < kWaiters; ++i) EXPECT_EQ(darwin_mach_semaphore_signal(sem), kKernSuccess);
    for (auto& t : ts) t.join();
    EXPECT_EQ(bad.load(), 0);
    EXPECT_EQ(darwin_mach_semaphore_destroy(0, sem), kKernSuccess);
    uint64_t st1[6]{};
    darwin_thread_stats(st1);  // also prints the "Darwin sync" line through the log sink
    EXPECT_EQ(st1[0] - st0[0], static_cast<uint64_t>(kWaiters));  // semaphore_signal calls
    EXPECT_EQ(st1[1] - st0[1], static_cast<uint64_t>(kWaiters));  // semaphore_wait calls
    EXPECT_EQ(st1[2] - st0[2], 1u);                                // created
}

TEST(MachSemaphore, DestroyReleasesWaitersWithKernTerminated) {
    Watchdog wd("MachSemaphore.DestroyReleasesWaiters", 30);
    uint32_t sem = 0;
    ASSERT_EQ(darwin_mach_semaphore_create(0, &sem, 0, 0), kKernSuccess);
    constexpr int kWaiters = 3;
    std::atomic<int> terminated{0}, other{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < kWaiters; ++i) {
        ts.emplace_back([&] {
            (darwin_mach_semaphore_wait(sem) == kKernTerminated ? terminated : other).fetch_add(1);
        });
    }
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(darwin_mach_semaphore_destroy(0, sem), kKernSuccess);
    for (auto& t : ts) t.join();
    EXPECT_EQ(terminated.load(), kWaiters);
    EXPECT_EQ(other.load(), 0);
    // The name and the object are reused by the next create, which starts clean.
    uint32_t sem2 = 0;
    ASSERT_EQ(darwin_mach_semaphore_create(0, &sem2, 0, 0), kKernSuccess);
    EXPECT_EQ(darwin_mach_semaphore_signal(sem2), kKernSuccess);
    EXPECT_EQ(darwin_mach_semaphore_wait(sem2), kKernSuccess);
    EXPECT_EQ(darwin_mach_semaphore_destroy(0, sem2), kKernSuccess);
}

TEST(MachSemaphore, LegacyModeKeepsTheBionicPath) {
    Watchdog wd("MachSemaphore.LegacyMode", 60);
    cyport::darwin::set_legacy_sync(true);
    uint32_t sem = 0;
    EXPECT_EQ(darwin_mach_semaphore_create(0, &sem, 0, -1), kKernFailure);  // as before: sem_init refuses it
    EXPECT_EQ(darwin_mach_semaphore_signal(0), kKernInvalidName);           // as before: 15 for any bad name
    ASSERT_EQ(darwin_mach_semaphore_create(0, &sem, 0, 0), kKernSuccess);
    constexpr int kPerSide = 20000;
    std::atomic<int> consumed{0};
    std::thread consumer([&] {
        for (int i = 0; i < kPerSide; ++i) {
            if (darwin_mach_semaphore_wait(sem) == kKernSuccess) consumed.fetch_add(1);
        }
    });
    for (int i = 0; i < kPerSide; ++i) darwin_mach_semaphore_signal(sem);
    consumer.join();
    EXPECT_EQ(consumed.load(), kPerSide);
    EXPECT_EQ(darwin_mach_semaphore_destroy(0, sem), kKernSuccess);
    cyport::darwin::set_legacy_sync(false);
}

// ------------------------------------------------------------------------------------------------------------------
// os_unfair_lock (darwin_threads.cpp entry points)
// ------------------------------------------------------------------------------------------------------------------

void run_unfair_lock_exclusion(bool legacy) {
    cyport::darwin::set_legacy_sync(legacy);
    constexpr int kThreads = 8, kIters = 150000;
    static constexpr uint32_t kFlags[] = {0, kFlagAdaptiveSpin, kFlagDataSync, kFlagAdaptiveSpin | kFlagDataSync};
    uint32_t lock = 0;
    long counter = 0;  // plain: only the lock protects it
    std::atomic<int> inside{0}, overlaps{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
        ts.emplace_back([&, t] {
            const uint32_t flags = kFlags[t % 4];
            for (int i = 0; i < kIters; ++i) {
                if ((i & 15) == 0) {
                    while (!darwin_os_unfair_lock_trylock(&lock)) std::this_thread::yield();
                } else {
                    darwin_os_unfair_lock_lock_with_flags(&lock, flags);
                }
                if (inside.fetch_add(1, std::memory_order_relaxed) != 0) overlaps.fetch_add(1);
                ++counter;
                if ((i & 1023) == 0) std::this_thread::sleep_for(5us);  // an occasional long hold: sleepers
                inside.fetch_sub(1, std::memory_order_relaxed);
                darwin_os_unfair_lock_unlock(&lock);
            }
        });
    }
    for (auto& th : ts) th.join();
    EXPECT_EQ(overlaps.load(), 0);
    EXPECT_EQ(counter, static_cast<long>(kThreads) * kIters);
    EXPECT_EQ(lock, 0u);
    cyport::darwin::set_legacy_sync(false);
}

TEST(UnfairLock, MutualExclusionUnderContention) {
    Watchdog wd("UnfairLock.MutualExclusion", 180);
    const auto before = sync_stats();
    run_unfair_lock_exclusion(false);
    const auto after = sync_stats();
    std::printf("    contended %llu, taken in the spin %llu, futex sleeps %llu\n",
                static_cast<unsigned long long>(after.lock_contended - before.lock_contended),
                static_cast<unsigned long long>(after.lock_spin_hits - before.lock_spin_hits),
                static_cast<unsigned long long>(after.lock_sleeps - before.lock_sleeps));
    EXPECT_GT(after.lock_contended, before.lock_contended);
}

TEST(UnfairLock, MutualExclusionUnderContentionLegacy) {
    Watchdog wd("UnfairLock.MutualExclusionLegacy", 180);
    run_unfair_lock_exclusion(true);
}

TEST(UnfairLock, LongHoldSleepsAndEveryWaiterGetsIn) {
    Watchdog wd("UnfairLock.LongHold", 30);
    uint32_t lock = 0;
    darwin_os_unfair_lock_lock_with_flags(&lock, kFlagAdaptiveSpin);
    const auto before = sync_stats();
    constexpr int kWaiters = 4;
    std::atomic<int> entered{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < kWaiters; ++i) {
        ts.emplace_back([&, i] {
            darwin_os_unfair_lock_lock_with_flags(&lock, i % 2 ? kFlagAdaptiveSpin : 0);
            entered.fetch_add(1);
            std::this_thread::sleep_for(1ms);
            darwin_os_unfair_lock_unlock(&lock);
        });
    }
    std::this_thread::sleep_for(30ms);
    EXPECT_EQ(entered.load(), 0);
    EXPECT_EQ(lock, 2u);  // held, sleepers marked
    darwin_os_unfair_lock_unlock(&lock);
    for (auto& t : ts) t.join();
    const auto after = sync_stats();
    EXPECT_EQ(entered.load(), kWaiters);
    EXPECT_EQ(lock, 0u);
    EXPECT_GE(after.lock_sleeps - before.lock_sleeps, static_cast<uint64_t>(kWaiters));
}

// ------------------------------------------------------------------------------------------------------------------
// Numbers for tuning the spin budgets (always passes).
// ------------------------------------------------------------------------------------------------------------------
TEST(Info, SpinClockAndRelaxCost) {
#if defined(__aarch64__)
    uint64_t hz = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
    constexpr int kN = 1000000;
    const int64_t t0 = mono_ns();
    for (int i = 0; i < kN; ++i) asm volatile("isb sy" ::: "memory");
    const int64_t t1 = mono_ns();
    uint64_t c0 = 0, c1 = 0;
    asm volatile("mrs %0, cntvct_el0" : "=r"(c0));
    for (int i = 0; i < kN; ++i) asm volatile("mrs %0, cntvct_el0" : "=r"(c1));
    const int64_t t2 = mono_ns();
    std::printf("    cntfrq %llu Hz; isb %.1f ns; cntvct read %.1f ns (this core)\n",
                static_cast<unsigned long long>(hz), static_cast<double>(t1 - t0) / kN,
                static_cast<double>(t2 - t1) / kN);
#endif
    // Wake latency: a sleeper's time from signal to return (futex wake + scheduling).
    FutexSemaphore sem(0);
    std::atomic<int64_t> woke_at{0};
    int64_t total = 0;
    constexpr int kRounds = 200;
    for (int r = 0; r < kRounds; ++r) {
        std::thread t([&] {
            sem.wait();
            woke_at.store(mono_ns());
        });
        std::this_thread::sleep_for(2ms);
        const int64_t s = mono_ns();
        sem.signal();
        t.join();
        total += woke_at.load() - s;
    }
    std::printf("    futex wake-to-run latency: %.1f us on average over %d rounds\n",
                static_cast<double>(total) / kRounds / 1000.0, kRounds);
}

void stdout_sink(cyport::LogLevel, const char* tag, const char* msg) {
    std::printf("    log %s: %s\n", tag ? tag : "", msg ? msg : "");
}

}  // namespace

int main(int argc, char** argv) {
    cyport::set_log_sink(&stdout_sink);
    cyport::set_min_log_level(cyport::LogLevel::Info);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    std::printf(rc == 0 ? "ALL DARWIN SYNC TESTS PASSED\n" : "DARWIN SYNC TESTS FAILED\n");
    return rc;
}
