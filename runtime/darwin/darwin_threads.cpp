#include "darwin_abi.hpp"
#include "darwin_sync.hpp"
#include "thread_policy.hpp"
#include "../core/device_info.hpp"
#include "../core/logger.hpp"

#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#include "../core/logger.hpp"

namespace cyport::darwin {
namespace {

constexpr int64_t kReadySig = 0x4D324452LL;  // "CypR"

static_assert(sizeof(pthread_mutex_t) <= sizeof(DarwinPthreadMutex::opaque),
              "Bionic pthread_mutex_t must fit inside DarwinPthreadMutex::opaque");
static_assert(sizeof(pthread_mutexattr_t) <= sizeof(DarwinPthreadMutexAttr::opaque),
              "Bionic pthread_mutexattr_t must fit inside DarwinPthreadMutexAttr::opaque");
static_assert(sizeof(pthread_cond_t*) <= sizeof(DarwinPthreadCond::opaque),
              "Pointer must fit in DarwinPthreadCond::opaque");
static_assert(sizeof(pthread_rwlock_t) <= sizeof(DarwinPthreadRwlock::opaque),
              "Bionic pthread_rwlock_t must fit inside DarwinPthreadRwlock::opaque");
static_assert(sizeof(pthread_attr_t) <= sizeof(DarwinPthreadAttr::opaque),
              "Bionic pthread_attr_t must fit inside DarwinPthreadAttr::opaque");

std::mutex g_lazy_init_mutex;

// Darwin's static initializers put the mutex type into the signature word (<pthread/pthread_impl.h>):
// PTHREAD_MUTEX_INITIALIZER 0x32AAABA7, PTHREAD_ERRORCHECK_MUTEX_INITIALIZER 0x32AAABA1,
// PTHREAD_RECURSIVE_MUTEX_INITIALIZER 0x32AAABA2. Until 0.1.95 every statically initialized mutex became a normal
// one, so a recursive lock of a PTHREAD_RECURSIVE_MUTEX_INITIALIZER mutex would have deadlocked.
constexpr int64_t kDarwinErrorCheckMutexSigInit = 0x32AAABA1;
constexpr int64_t kDarwinRecursiveMutexSigInit = 0x32AAABA2;

pthread_mutex_t* ensure_mutex(DarwinPthreadMutex* m) {
    auto* sig_atomic = reinterpret_cast<std::atomic<int64_t>*>(&m->sig);
    if (sig_atomic->load(std::memory_order_acquire) != kReadySig) {
        std::lock_guard lock(g_lazy_init_mutex);
        const int64_t sig = sig_atomic->load(std::memory_order_relaxed);
        if (sig != kReadySig) {
            auto* native = reinterpret_cast<pthread_mutex_t*>(m->opaque);
            int type = PTHREAD_MUTEX_NORMAL;
            if (sig == kDarwinRecursiveMutexSigInit) type = PTHREAD_MUTEX_RECURSIVE;
            if (sig == kDarwinErrorCheckMutexSigInit) type = PTHREAD_MUTEX_ERRORCHECK;
            if (type == PTHREAD_MUTEX_NORMAL) {
                pthread_mutex_init(native, nullptr);
            } else {
                pthread_mutexattr_t attr;
                pthread_mutexattr_init(&attr);
                pthread_mutexattr_settype(&attr, type);
                pthread_mutex_init(native, &attr);
                pthread_mutexattr_destroy(&attr);
                static std::atomic<uint32_t> s_logs{0};
                if (s_logs.fetch_add(1, std::memory_order_relaxed) < 4) {
                    CYP_LOGI("CYP_THR", "Statically initialized %s mutex %p", type == PTHREAD_MUTEX_RECURSIVE
                                                                                     ? "recursive" : "error-checking",
                             static_cast<void*>(m));
                }
            }
            sig_atomic->store(kReadySig, std::memory_order_release);
        }
    }
    return reinterpret_cast<pthread_mutex_t*>(m->opaque);
}

pthread_cond_t* ensure_cond(DarwinPthreadCond* c) {
    auto* sig_atomic = reinterpret_cast<std::atomic<int64_t>*>(&c->sig);
    if (sig_atomic->load(std::memory_order_acquire) != kReadySig) {
        std::lock_guard lock(g_lazy_init_mutex);
        if (c->sig != kReadySig) {
            auto* heap_cond = new pthread_cond_t;
            pthread_cond_init(heap_cond, nullptr);
            std::memcpy(c->opaque, &heap_cond, sizeof(heap_cond));
            sig_atomic->store(kReadySig, std::memory_order_release);
        }
    }
    pthread_cond_t* heap_cond = nullptr;
    std::memcpy(&heap_cond, c->opaque, sizeof(heap_cond));
    return heap_cond;
}

pthread_rwlock_t* ensure_rwlock(DarwinPthreadRwlock* rw) {
    auto* sig_atomic = reinterpret_cast<std::atomic<int64_t>*>(&rw->sig);
    if (sig_atomic->load(std::memory_order_acquire) != kReadySig) {
        std::lock_guard lock(g_lazy_init_mutex);
        if (rw->sig != kReadySig) {
            auto* native = reinterpret_cast<pthread_rwlock_t*>(rw->opaque);
            pthread_rwlock_init(native, nullptr);
            sig_atomic->store(kReadySig, std::memory_order_release);
        }
    }
    return reinterpret_cast<pthread_rwlock_t*>(rw->opaque);
}

}  // namespace

// --- pthread mutex ---
extern "C" int darwin_pthread_mutexattr_init(DarwinPthreadMutexAttr* attr) {
    std::memset(attr, 0, sizeof(*attr));
    attr->sig = kReadySig;
    return linux_errno_to_darwin(pthread_mutexattr_init(reinterpret_cast<pthread_mutexattr_t*>(attr->opaque)));
}

extern "C" int darwin_pthread_mutexattr_destroy(DarwinPthreadMutexAttr* attr) {
    return linux_errno_to_darwin(pthread_mutexattr_destroy(reinterpret_cast<pthread_mutexattr_t*>(attr->opaque)));
}

extern "C" int darwin_pthread_mutexattr_settype(DarwinPthreadMutexAttr* attr, int dtype) {
    // Darwin: PTHREAD_MUTEX_NORMAL=0, ERRORCHECK=1, RECURSIVE=2 -> matches Bionic!
    int ltype = PTHREAD_MUTEX_NORMAL;
    if (dtype == 1) ltype = PTHREAD_MUTEX_ERRORCHECK;
    else if (dtype == 2) ltype = PTHREAD_MUTEX_RECURSIVE;
    return linux_errno_to_darwin(pthread_mutexattr_settype(reinterpret_cast<pthread_mutexattr_t*>(attr->opaque), ltype));
}

namespace {

// Calling thread's name for the scheduling / protocol logs below.
void current_thread_name(char* buf, size_t n) {
    std::strncpy(buf, "?", n);
    pthread_getname_np(pthread_self(), buf, n);
}

const char* darwin_sched_policy_name(int policy) {
    switch (policy) {  // Darwin <pthread/sched.h>: SCHED_OTHER 1, SCHED_RR 2, SCHED_FIFO 4
        case 1: return "SCHED_OTHER";
        case 2: return "SCHED_RR";
        case 4: return "SCHED_FIFO";
        default: return "unknown";
    }
}

constexpr uint32_t kSchedLogLimit = 16;
std::atomic<uint32_t> g_protocol_logs{0}, g_attr_policy_logs{0}, g_attr_param_logs{0}, g_attr_getparam_logs{0};
std::atomic<uint64_t> g_pi_mutex_attrs{0};

}  // namespace

// Darwin PTHREAD_PRIO_NONE 0 / INHERIT 1 / PROTECT 2. INHERIT and PROTECT are accepted and logged but the mutex stays
// a plain one: a bionic PI futex mutex would move contention onto the kernel's rt_mutex path (no user-space fast path
// on contention, EPERM on a non-owner unlock) for possibly hot game mutexes, which is not done without a phone run.
// Whether to apply INHERIT is decided from the log in phase 2 (thread policy), see docs/workarounds.md. The first
// calls and the number of INHERIT attributes are logged.
extern "C" int darwin_pthread_mutexattr_setprotocol(DarwinPthreadMutexAttr* attr, int proto) {
    if (g_protocol_logs.fetch_add(1, std::memory_order_relaxed) < kSchedLogLimit) {
        char name[32];
        current_thread_name(name, sizeof(name));
        CYP_LOGI("CYP_THR", "pthread_mutexattr_setprotocol(%p, %d %s) on '%s' caller=%p (first %u logged)",
                 static_cast<void*>(attr), proto,
                 proto == 0 ? "PRIO_NONE" : proto == 1 ? "PRIO_INHERIT (not applied, plain mutex)"
                                          : proto == 2 ? "PRIO_PROTECT (not applied, plain mutex)"
                                                       : "unknown",
                 name, __builtin_return_address(0), kSchedLogLimit);
    }
    if (!attr || attr->sig != kReadySig) return kDarwinEINVAL;
    auto* nattr = reinterpret_cast<pthread_mutexattr_t*>(attr->opaque);
    switch (proto) {
        case 0:
            return linux_errno_to_darwin(pthread_mutexattr_setprotocol(nattr, PTHREAD_PRIO_NONE));
        case 1: {
            const uint64_t n = g_pi_mutex_attrs.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((n & (n - 1)) == 0 && n > kSchedLogLimit) {  // powers of two after the first calls
                CYP_LOGI("CYP_THR", "pthread_mutexattr_setprotocol: %llu PRIO_INHERIT attributes so far (not applied)",
                         static_cast<unsigned long long>(n));
            }
            return 0;
        }
        case 2:
            return 0;
        default:
            return kDarwinEINVAL;
    }
}

extern "C" int darwin_pthread_mutex_init(DarwinPthreadMutex* m, const DarwinPthreadMutexAttr* attr) {
    std::memset(m, 0, sizeof(*m));
    const pthread_mutexattr_t* nattr =
        (attr && attr->sig == kReadySig) ? reinterpret_cast<const pthread_mutexattr_t*>(attr->opaque) : nullptr;
    int r = pthread_mutex_init(reinterpret_cast<pthread_mutex_t*>(m->opaque), nattr);
    if (r == 0) m->sig = kReadySig;
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_pthread_mutex_destroy(DarwinPthreadMutex* m) {
    if (!m || m->sig != kReadySig) return 0;
    int r = pthread_mutex_destroy(reinterpret_cast<pthread_mutex_t*>(m->opaque));
    m->sig = 0;
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_pthread_mutex_lock(DarwinPthreadMutex* m) {
    return linux_errno_to_darwin(pthread_mutex_lock(ensure_mutex(m)));
}

extern "C" int darwin_pthread_mutex_trylock(DarwinPthreadMutex* m) {
    return linux_errno_to_darwin(pthread_mutex_trylock(ensure_mutex(m)));
}

extern "C" int darwin_pthread_mutex_unlock(DarwinPthreadMutex* m) {
    return linux_errno_to_darwin(pthread_mutex_unlock(ensure_mutex(m)));
}

// --- pthread cond ---
extern "C" int darwin_pthread_condattr_init(DarwinPthreadCondAttr* attr) {
    std::memset(attr, 0, sizeof(*attr));
    attr->sig = kReadySig;
    return 0;
}

extern "C" int darwin_pthread_condattr_destroy(DarwinPthreadCondAttr* /*attr*/) {
    return 0;
}

extern "C" int darwin_pthread_cond_init(DarwinPthreadCond* c, const DarwinPthreadCondAttr* /*attr*/) {
    std::memset(c, 0, sizeof(*c));
    auto* heap_cond = new pthread_cond_t;
    int r = pthread_cond_init(heap_cond, nullptr);
    if (r == 0) {
        std::memcpy(c->opaque, &heap_cond, sizeof(heap_cond));
        c->sig = kReadySig;
    } else {
        delete heap_cond;
    }
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_pthread_cond_destroy(DarwinPthreadCond* c) {
    if (!c || c->sig != kReadySig) return 0;
    pthread_cond_t* heap_cond = nullptr;
    std::memcpy(&heap_cond, c->opaque, sizeof(heap_cond));
    int r = 0;
    if (heap_cond) {
        r = pthread_cond_destroy(heap_cond);
        delete heap_cond;
    }
    std::memset(c, 0, sizeof(*c));
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_pthread_cond_wait(DarwinPthreadCond* c, DarwinPthreadMutex* m) {
    return linux_errno_to_darwin(pthread_cond_wait(ensure_cond(c), ensure_mutex(m)));
}

// Darwin's _pthread_cond_wait() treats a NULL time as "no timeout", for the absolute and the relative variant alike.
extern "C" int darwin_pthread_cond_timedwait(DarwinPthreadCond* c, DarwinPthreadMutex* m, const DarwinTimespec* abstime) {
    if (!abstime) return darwin_pthread_cond_wait(c, m);
    timespec ts{abstime->tv_sec, abstime->tv_nsec};
    return linux_errno_to_darwin(pthread_cond_timedwait(ensure_cond(c), ensure_mutex(m), &ts));
}

extern "C" int darwin_pthread_cond_timedwait_relative_np(
    DarwinPthreadCond* c,
    DarwinPthreadMutex* m,
    const DarwinTimespec* reltime) {
    if (!reltime) return darwin_pthread_cond_wait(c, m);
    // A relative wait must not depend on the wall clock (a time sync would stretch or cut it): monotonic deadline.
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    now.tv_sec += reltime->tv_sec;
    now.tv_nsec += reltime->tv_nsec;
    if (now.tv_nsec >= 1000000000L) {
        now.tv_sec += now.tv_nsec / 1000000000L;
        now.tv_nsec %= 1000000000L;
    }
    return linux_errno_to_darwin(pthread_cond_timedwait_monotonic_np(ensure_cond(c), ensure_mutex(m), &now));
}

extern "C" int darwin_pthread_cond_signal(DarwinPthreadCond* c) {
    return linux_errno_to_darwin(pthread_cond_signal(ensure_cond(c)));
}

extern "C" int darwin_pthread_cond_broadcast(DarwinPthreadCond* c) {
    return linux_errno_to_darwin(pthread_cond_broadcast(ensure_cond(c)));
}

// --- pthread rwlock ---
extern "C" int darwin_pthread_rwlock_init(DarwinPthreadRwlock* rw, const void* /*attr*/) {
    std::memset(rw, 0, sizeof(*rw));
    int r = pthread_rwlock_init(reinterpret_cast<pthread_rwlock_t*>(rw->opaque), nullptr);
    if (r == 0) rw->sig = kReadySig;
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_pthread_rwlock_destroy(DarwinPthreadRwlock* rw) {
    if (!rw || rw->sig != kReadySig) return 0;
    int r = pthread_rwlock_destroy(reinterpret_cast<pthread_rwlock_t*>(rw->opaque));
    rw->sig = 0;
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_pthread_rwlock_rdlock(DarwinPthreadRwlock* rw) {
    return linux_errno_to_darwin(pthread_rwlock_rdlock(ensure_rwlock(rw)));
}

extern "C" int darwin_pthread_rwlock_wrlock(DarwinPthreadRwlock* rw) {
    return linux_errno_to_darwin(pthread_rwlock_wrlock(ensure_rwlock(rw)));
}

extern "C" int darwin_pthread_rwlock_unlock(DarwinPthreadRwlock* rw) {
    return linux_errno_to_darwin(pthread_rwlock_unlock(ensure_rwlock(rw)));
}

// --- pthread once ---
extern "C" int darwin_pthread_once(DarwinPthreadOnce* once, void (*init_routine)(void)) {
    constexpr int64_t kOncePending = 1;
    constexpr int64_t kOnceDone = 2;
    auto* state = reinterpret_cast<std::atomic<int64_t>*>(&once->sig);
    if (state->load(std::memory_order_acquire) == kOnceDone) {
        return 0;
    }
    static std::mutex s_once_mtx;
    static std::condition_variable s_once_cv;
    std::unique_lock lock(s_once_mtx);
    while (state->load(std::memory_order_acquire) == kOncePending) {
        s_once_cv.wait(lock);
    }
    const int64_t cur = state->load(std::memory_order_relaxed);
    if (cur == kOnceDone) {
        return 0;
    }
    state->store(kOncePending, std::memory_order_relaxed);
    lock.unlock();
    try {
        if (init_routine) init_routine();
    } catch (...) {
        lock.lock();
        state->store(cur, std::memory_order_release);
        s_once_cv.notify_all();
        throw;
    }
    lock.lock();
    state->store(kOnceDone, std::memory_order_release);
    s_once_cv.notify_all();
    return 0;
}

// --- pthread attr & threads ---
extern "C" int darwin_pthread_attr_init(DarwinPthreadAttr* attr) {
    std::memset(attr, 0, sizeof(*attr));
    attr->sig = kReadySig;
    return linux_errno_to_darwin(pthread_attr_init(reinterpret_cast<pthread_attr_t*>(attr->opaque)));
}

extern "C" int darwin_pthread_attr_destroy(DarwinPthreadAttr* attr) {
    return linux_errno_to_darwin(pthread_attr_destroy(reinterpret_cast<pthread_attr_t*>(attr->opaque)));
}

extern "C" int darwin_pthread_attr_setstacksize(DarwinPthreadAttr* attr, size_t sz) {
    return linux_errno_to_darwin(pthread_attr_setstacksize(reinterpret_cast<pthread_attr_t*>(attr->opaque), sz));
}

extern "C" int darwin_pthread_attr_setdetachstate(DarwinPthreadAttr* attr, int state) {
    // Darwin: PTHREAD_CREATE_JOINABLE=1, PTHREAD_CREATE_DETACHED=2
    // Bionic: PTHREAD_CREATE_JOINABLE=0, PTHREAD_CREATE_DETACHED=1
    int bstate = (state == 2) ? PTHREAD_CREATE_DETACHED : PTHREAD_CREATE_JOINABLE;
    return linux_errno_to_darwin(pthread_attr_setdetachstate(reinterpret_cast<pthread_attr_t*>(attr->opaque), bstate));
}

extern "C" int darwin_pthread_attr_setinheritsched(DarwinPthreadAttr* /*attr*/, int /*inherit*/) {
    return 0;
}

extern "C" int darwin_pthread_attr_getinheritsched(const DarwinPthreadAttr* /*attr*/, int* inherit) {
    if (inherit) *inherit = 1;
    return 0;
}

// Thread scheduling attributes are accepted and not applied (thread policy is a later stage); the first calls are
// logged with the creating thread's name so the game's requests are known.
extern "C" int darwin_pthread_attr_setschedpolicy(DarwinPthreadAttr* attr, int pol) {
    if (g_attr_policy_logs.fetch_add(1, std::memory_order_relaxed) < kSchedLogLimit) {
        char name[32];
        current_thread_name(name, sizeof(name));
        CYP_LOGI("CYP_THR", "pthread_attr_setschedpolicy(%p, %d %s) on '%s' caller=%p: not applied (first %u logged)",
                 static_cast<void*>(attr), pol, darwin_sched_policy_name(pol), name, __builtin_return_address(0),
                 kSchedLogLimit);
    }
    return 0;
}

extern "C" int darwin_pthread_attr_setschedparam(DarwinPthreadAttr* attr, const sched_param* p) {
    if (g_attr_param_logs.fetch_add(1, std::memory_order_relaxed) < kSchedLogLimit) {
        char name[32];
        current_thread_name(name, sizeof(name));
        CYP_LOGI("CYP_THR", "pthread_attr_setschedparam(%p, priority=%d) on '%s' caller=%p: not applied (first %u "
                 "logged)", static_cast<void*>(attr), p ? p->sched_priority : -1, name, __builtin_return_address(0),
                 kSchedLogLimit);
    }
    return 0;
}

// Darwin's default thread priority is 31 (the middle of sched_get_priority_min/max, 15..47).
extern "C" int darwin_pthread_attr_getschedparam(const DarwinPthreadAttr* attr, sched_param* p) {
    if (p) p->sched_priority = 31;
    if (g_attr_getparam_logs.fetch_add(1, std::memory_order_relaxed) < kSchedLogLimit) {
        char name[32];
        current_thread_name(name, sizeof(name));
        CYP_LOGI("CYP_THR", "pthread_attr_getschedparam(%p) on '%s' caller=%p -> priority 31 (first %u logged)",
                 static_cast<const void*>(attr), name, __builtin_return_address(0), kSchedLogLimit);
    }
    return 0;
}

// --- Thread policy (runtime audit D4 / D2, thread_policy.hpp) -------------------------------------------------------
// QoS classes -> Linux nice (darwin_pthread_set_qos_class_self_np, below), the runtime threads' policy (D4a), the
// big-core affinity experiment (D4b), the CPU count the game is told (D4c) and the staged sched_yield (D2). Kept in
// this file so it has no link dependency beyond darwin_sync.cpp and the logger (tests/test_darwin builds it so).
namespace {

std::atomic<uint64_t> g_qos_calls{0}, g_qos_applied{0}, g_qos_failed{0};
std::atomic<bool> g_qos_enabled{true};

constexpr int kQosUserInteractive = 0x21;
constexpr int kQosUserInitiated = 0x19;

int qos_to_nice(int qos, bool* known) {
    *known = true;
    switch (qos) {
        case 0x21: return -4;
        case 0x19: return -2;
        case 0x15: return 0;
        case 0x00: return 0;
        case 0x11: return 4;
        case 0x09: return 10;
        default: *known = false; return 0;
    }
}

// A/B switches (thread_policy.hpp). Written once at start, before the game's threads run; read relaxed.
std::atomic<bool> g_rt_policy{true};        // D4a, new default
std::atomic<bool> g_big_affinity{false};    // D4b, experiment
std::atomic<int> g_cpu_count_override{0};   // D4c, experiment (0 = system)
std::atomic<bool> g_staged_yield{false};    // D2, experiment

// 10 us: a deadline sleep of the pacer or the completion thread ends within ~10 us of its deadline instead of up to
// Android's 50 us foreground default, while wake-ups within the same 10 us can still be merged by the kernel.
constexpr long kRuntimeTimerSlackNs = 10'000;
constexpr uint32_t kPolicyLogLimit = 32;

std::atomic<uint64_t> g_rt_threads{0}, g_rt_refused{0};
std::atomic<uint64_t> g_binds{0}, g_bind_failed{0}, g_unbinds{0}, g_children_unbound{0}, g_inherit_resets{0};
std::atomic<uint32_t> g_bind_logs{0}, g_rt_logs{0}, g_inherit_logs{0};
std::atomic<bool> g_main_thread_bound{false};
std::atomic<bool> g_policy_logged{false};
thread_local bool t_big_bound = false;  // this thread carries a big-core binding of ours

// --- CPU layout (D4b): core classes from sysfs, read once -----------------------------------------------------------
struct CpuLayout {
    int cpus = 0;             // cpuN directories present (cpu0 .. cpu(N-1))
    cpu_set_t big{};          // every core of a faster class than the slowest one (empty with a single class)
    int big_count = 0;
    bool by_khz = true;       // classes by cpuinfo_max_freq; false = by cpu_capacity (the clock files are closed)
    char classes[256] = "";  // "0-1 2.02 GHz, 5-6 2.80 GHz, 2-4 3.01 GHz, 7 3.21 GHz" (slowest first)
    char big_list[64] = "";  // "2-7"
};

uint64_t read_sys_u64(const char* path) {
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    char b[32];
    const ssize_t n = read(fd, b, sizeof(b) - 1);
    close(fd);
    if (n <= 0) return 0;
    b[n] = '\0';
    return std::strtoull(b, nullptr, 10);
}

// "0-1,5" for {0, 1, 5} (sorted input).
void cpu_list_text(const std::vector<int>& cpus, char* out, size_t cap) {
    size_t off = 0;
    out[0] = '\0';
    for (size_t i = 0; i < cpus.size();) {
        size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) ++j;
        const int n = (i == j) ? std::snprintf(out + off, cap - off, "%s%d", off ? "," : "", cpus[i])
                               : std::snprintf(out + off, cap - off, "%s%d-%d", off ? "," : "", cpus[i], cpus[j]);
        if (n < 0 || static_cast<size_t>(n) >= cap - off) break;
        off += static_cast<size_t>(n);
        i = j + 1;
    }
}

void cpu_set_text(const cpu_set_t& s, char* out, size_t cap) {
    std::vector<int> v;
    for (int c = 0; c < 64; ++c) {
        if (CPU_ISSET(c, &s)) v.push_back(c);
    }
    cpu_list_text(v, out, cap);
}

// Classes by maximum clock, as the "Thread scheduling (M2)" log line builds them (cpu_capacity when the cpufreq
// files cannot be read). Never hard-coded: the phones the game runs on differ (8s Gen 4: 0-1 2.0 GHz, 5-6 2.8 GHz,
// 2-4 3.0 GHz, 7 3.2 GHz in log 20261201_000213).
const CpuLayout& cpu_layout() {
    static CpuLayout s_layout;
    static std::once_flag s_once;
    std::call_once(s_once, [] {
        CpuLayout& l = s_layout;
        CPU_ZERO(&l.big);
        std::vector<std::pair<int, uint64_t>> cpus;  // (cpu, key)
        char path[96];
        for (int c = 0; c < 64; ++c) {
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", c);
            if (access(path, F_OK) != 0) break;
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            cpus.emplace_back(c, read_sys_u64(path));
        }
        l.cpus = static_cast<int>(cpus.size());
        if (std::all_of(cpus.begin(), cpus.end(), [](const std::pair<int, uint64_t>& p) { return p.second == 0; })) {
            l.by_khz = false;
            for (auto& p : cpus) {
                std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", p.first);
                p.second = read_sys_u64(path);
            }
        }
        std::vector<uint64_t> keys;
        for (const auto& p : cpus) {
            if (p.second != 0) keys.push_back(p.second);
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        size_t off = 0;
        const size_t cap = sizeof(l.classes);
        // Unreadable cores (key 0) come first as "unknown": they are never counted as big.
        for (size_t k = 0; k <= keys.size(); ++k) {
            const uint64_t key = (k == 0) ? 0 : keys[k - 1];
            std::vector<int> members;
            for (const auto& p : cpus) {
                if (p.second == key) members.push_back(p.first);
            }
            if (members.empty()) continue;
            char list[64];
            cpu_list_text(members, list, sizeof(list));
            int n = 0;
            if (key == 0) {
                n = std::snprintf(l.classes + off, cap - off, "%s%s unknown", off ? ", " : "", list);
            } else if (l.by_khz) {
                n = std::snprintf(l.classes + off, cap - off, "%s%s %.2f GHz", off ? ", " : "", list,
                                  static_cast<double>(key) * 1e-6);
            } else {
                n = std::snprintf(l.classes + off, cap - off, "%s%s capacity %llu", off ? ", " : "", list,
                                  static_cast<unsigned long long>(key));
            }
            if (n > 0 && static_cast<size_t>(n) < cap - off) off += static_cast<size_t>(n);
            if (key != 0 && key != keys.front()) {
                for (int c : members) CPU_SET(c, &l.big);
            }
        }
        l.big_count = CPU_COUNT(&l.big);
        cpu_set_text(l.big, l.big_list, sizeof(l.big_list));
    });
    return s_layout;
}

// The cores the process may use: the mask of its main thread (the Java UI thread). That is the app's cpuset, or the
// launcher's "CPU cores" mask, which jni_bridge applies to every thread. The UI thread asks for no QoS class, so it
// never carries a big-core binding of ours; if it ever did, every core the layout saw stands in.
void base_mask(cpu_set_t* out) {
    CPU_ZERO(out);
    if (!g_main_thread_bound.load(std::memory_order_relaxed) &&
        sched_getaffinity(getpid(), sizeof(*out), out) == 0 && CPU_COUNT(out) > 0) {
        return;
    }
    CPU_ZERO(out);
    const int n = std::max(1, cpu_layout().cpus);
    for (int c = 0; c < n; ++c) CPU_SET(c, out);
}

// D4b: binds the calling thread to the big cores it may use. `why` names the request in the log. Own threads may be
// rebound without any permission; a core outside the app's cpuset is refused by the kernel (EINVAL), which is logged.
void bind_self_to_big(const char* why) {
    const CpuLayout& l = cpu_layout();
    char name[32];
    current_thread_name(name, sizeof(name));
    const pid_t tid = gettid();
    if (l.big_count == 0) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            CYP_LOGW("CYP_THR", "Big-core affinity (experiment): sysfs shows no faster core class (%d cores: %s); '%s' "
                     "(tid %d, %s) and every other thread stay unbound (logged once)", l.cpus,
                     l.classes[0] ? l.classes : "nothing readable", name, static_cast<int>(tid), why);
        }
        return;
    }
    cpu_set_t base, want;
    base_mask(&base);
    CPU_AND(&want, &base, &l.big);
    if (CPU_COUNT(&want) == 0) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            char base_txt[64];
            cpu_set_text(base, base_txt, sizeof(base_txt));
            CYP_LOGW("CYP_THR", "Big-core affinity (experiment): the process may only use cores %s, none of the big "
                     "cores %s (launcher CPU mask?); '%s' (tid %d, %s) stays unbound (logged once)", base_txt,
                     l.big_list, name, static_cast<int>(tid), why);
        }
        return;
    }
    const int rc = sched_setaffinity(0, sizeof(want), &want);
    const int err = rc != 0 ? errno : 0;
    if (rc == 0) {
        t_big_bound = true;
        g_binds.fetch_add(1, std::memory_order_relaxed);
        if (tid == getpid()) g_main_thread_bound.store(true, std::memory_order_relaxed);
    } else {
        g_bind_failed.fetch_add(1, std::memory_order_relaxed);
    }
    if (g_bind_logs.fetch_add(1, std::memory_order_relaxed) < kPolicyLogLimit) {
        char want_txt[64];
        cpu_set_text(want, want_txt, sizeof(want_txt));
        if (rc == 0) {
            CYP_LOGI("CYP_THR", "Big-core affinity (experiment): '%s' (tid %d, %s) bound to cores %s (first %u logged)",
                     name, static_cast<int>(tid), why, want_txt, kPolicyLogLimit);
        } else {
            CYP_LOGW("CYP_THR", "Big-core affinity (experiment): '%s' (tid %d, %s): sched_setaffinity(cores %s) "
                     "FAILED: errno %d %s; the thread stays where it was (first %u logged)", name,
                     static_cast<int>(tid), why, want_txt, err, std::strerror(err), kPolicyLogLimit);
        }
    }
}

// D4b: undoes bind_self_to_big (the thread asked for a lower QoS class).
void unbind_self(const char* why) {
    if (!t_big_bound) return;
    cpu_set_t base;
    base_mask(&base);
    const int rc = sched_setaffinity(0, sizeof(base), &base);
    const int err = rc != 0 ? errno : 0;
    if (rc == 0) {
        t_big_bound = false;
        g_unbinds.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_bind_failed.fetch_add(1, std::memory_order_relaxed);
    }
    if (g_bind_logs.fetch_add(1, std::memory_order_relaxed) < kPolicyLogLimit) {
        char name[32], base_txt[64];
        current_thread_name(name, sizeof(name));
        cpu_set_text(base, base_txt, sizeof(base_txt));
        if (rc == 0) {
            CYP_LOGI("CYP_THR", "Big-core affinity (experiment): '%s' (tid %d, %s) unbound, cores %s again (first %u "
                     "logged)", name, static_cast<int>(gettid()), why, base_txt, kPolicyLogLimit);
        } else {
            CYP_LOGW("CYP_THR", "Big-core affinity (experiment): '%s' (tid %d, %s): unbinding to cores %s FAILED: "
                     "errno %d %s (first %u logged)", name, static_cast<int>(gettid()), why, base_txt, err,
                     std::strerror(err), kPolicyLogLimit);
        }
    }
}

// One line with every switch, and the CPU layout, once the log file is open (the launcher sets the switches before).
void log_thread_policy_once() {
    if (g_policy_logged.load(std::memory_order_relaxed)) return;
    if (get_log_file_fd() < 0) return;
    if (g_policy_logged.exchange(true, std::memory_order_relaxed)) return;
    const CpuLayout& l = cpu_layout();
    const bool qos = g_qos_enabled.load(std::memory_order_relaxed);
    bool known = false;
    const int rt_nice = qos ? qos_to_nice(kQosUserInteractive, &known) : 0;
    const int over = g_cpu_count_override.load(std::memory_order_relaxed);
    const long sys = sysconf(_SC_NPROCESSORS_ONLN);
    char rt[96], cpus[96];
    if (g_rt_policy.load(std::memory_order_relaxed)) {
        std::snprintf(rt, sizeof(rt), "on (new): nice %d + timer slack %ld us", rt_nice, kRuntimeTimerSlackNs / 1000);
    } else {
        std::snprintf(rt, sizeof(rt), "off (old path: inherited nice and timer slack)");
    }
    if (over > 0) {
        std::snprintf(cpus, sizeof(cpus), "%d (EXPERIMENT override; the system has %ld online)", over, sys);
    } else {
        std::snprintf(cpus, sizeof(cpus), "%d usable by the process (%ld online; no override)",
                      device::usable_cpu_count(), sys);
    }
    CYP_LOGI("CYP_THR", "Thread policy (runtime A/B, audit D4/D2): runtime threads %s | big-core affinity of QoS "
             "user-interactive/initiated threads: %s | CPU count told to the game: %s | sched_yield: %s | QoS classes "
             "-> nice: %s", rt, g_big_affinity.load(std::memory_order_relaxed) ? "ON (experiment)" : "off", cpus,
             g_staged_yield.load(std::memory_order_relaxed)
                 ? "STAGED (experiment): ~300 ns pause x4, then sched_yield to the 64th call in a row, then 50 us sleeps"
                 : "plain (each call is sched_yield)",
             qos ? "on" : "off (cyport_no_qos)");
    CYP_LOGI("CYP_THR", "CPU layout (%s): %s | big cores (all but the slowest class): %s (%d of %d)",
             l.by_khz ? "cpuinfo_max_freq" : "cpu_capacity", l.classes[0] ? l.classes : "nothing readable",
             l.big_count ? l.big_list : "none", l.big_count, l.cpus);
}

}  // namespace

void set_runtime_thread_policy(bool enabled) {
    g_rt_policy.store(enabled, std::memory_order_relaxed);
    CYP_LOGI("CYP_THR", "Thread policy: runtime threads %s", enabled ? "interactive priority + 10 us timer slack (new)"
                                                                       : "inherit priority and timer slack (old path)");
    log_thread_policy_once();
}

void set_big_core_affinity(bool enabled) {
    g_big_affinity.store(enabled, std::memory_order_relaxed);
    CYP_LOGI("CYP_THR", "Thread policy: big-core affinity of interactive QoS threads %s",
             enabled ? "ON (experiment)" : "off");
    log_thread_policy_once();
}

void set_reported_cpu_count(int count) {
    const int n = std::clamp(count, 0, 256);
    g_cpu_count_override.store(n, std::memory_order_relaxed);
    CYP_LOGI("CYP_THR", "Thread policy: CPU count told to the game %d%s (the system has %ld online)", n,
             n ? " (experiment)" : " = the cores the process may use", sysconf(_SC_NPROCESSORS_ONLN));
    log_thread_policy_once();
}

void set_staged_yield(bool enabled) {
    g_staged_yield.store(enabled, std::memory_order_relaxed);
    CYP_LOGI("CYP_THR", "Thread policy: sched_yield %s", enabled ? "STAGED (experiment)" : "plain");
    log_thread_policy_once();
}

// Without the experiment override: the cores this process may use, not the online count, so a phone with a different
// core count, or a launcher "CPU cores" mask, sizes the game's worker pools to the cores its threads can really run on.
// The mask is applied before the game starts (GameActivity -> nativeSetCpuAffinity), and the engine asks at start.
int reported_cpu_count() {
    if (const int over = g_cpu_count_override.load(std::memory_order_relaxed); over > 0) return over;
    return device::usable_cpu_count();
}

bool reported_cpu_count_is_override() { return g_cpu_count_override.load(std::memory_order_relaxed) > 0; }

extern "C" int darwin_reported_cpu_count() { return reported_cpu_count(); }

void apply_runtime_thread_policy(const char* role) {
    log_thread_policy_once();
    g_rt_threads.fetch_add(1, std::memory_order_relaxed);
    const char* r = role ? role : "?";
    char name[32];
    current_thread_name(name, sizeof(name));
    const pid_t tid = gettid();
    errno = 0;
    const int prev_nice = getpriority(PRIO_PROCESS, static_cast<id_t>(tid));
    const bool prev_nice_known = errno == 0;
    const int prev_slack = prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
    if (!g_rt_policy.load(std::memory_order_relaxed)) {
        // Old path: nothing changes. Under the affinity experiment the thread must still not keep a big-core binding
        // inherited from a bound creator: without the policy it is not one of the interactive threads.
        reset_inherited_affinity();
        if (g_rt_logs.fetch_add(1, std::memory_order_relaxed) < kPolicyLogLimit) {
            CYP_LOGI("CYP_THR", "Runtime thread '%s' (tid %d, %s): thread policy off (old path), keeps the inherited "
                     "nice %d%s and timer slack %d ns (first %u logged)", name, static_cast<int>(tid), r, prev_nice,
                     prev_nice_known ? "" : " (unread)", prev_slack, kPolicyLogLimit);
        }
        return;
    }
    // The game's QoS USER_INTERACTIVE threads (GameThread, redDispatcher1-7) run at this nice; at nice 0 the present
    // and completion threads lost the CPU to them under load (audit D4: "waiting for a core" 60 ms/s on the pacer).
    // Lowering nice below 0 needs RLIMIT_NICE, which Android's init raises for every process (setrlimit nice 40 40),
    // so it is allowed for the app's own threads; a refusal is logged with its errno.
    bool known = false;
    const int want_nice = g_qos_enabled.load(std::memory_order_relaxed) ? qos_to_nice(kQosUserInteractive, &known) : 0;
    const int nrc = setpriority(PRIO_PROCESS, static_cast<id_t>(tid), want_nice);
    const int nerr = nrc != 0 ? errno : 0;
    const int src = prctl(PR_SET_TIMERSLACK, static_cast<unsigned long>(kRuntimeTimerSlackNs), 0, 0, 0);
    const int serr = src != 0 ? errno : 0;
    if (nrc != 0 || src != 0) g_rt_refused.fetch_add(1, std::memory_order_relaxed);
    if (g_rt_logs.fetch_add(1, std::memory_order_relaxed) < kPolicyLogLimit) {
        if (nrc == 0 && src == 0) {
            CYP_LOGI("CYP_THR", "Runtime thread policy: '%s' (tid %d, %s): nice %d%s -> %d, timer slack %d -> %ld ns "
                     "(first %u logged)", name, static_cast<int>(tid), r, prev_nice, prev_nice_known ? "" : "?",
                     want_nice, prev_slack, kRuntimeTimerSlackNs, kPolicyLogLimit);
        } else {
            CYP_LOGW("CYP_THR", "Runtime thread policy: '%s' (tid %d, %s): nice %d%s -> %d %s%s%s, timer slack %d -> "
                     "%ld ns %s%s%s (first %u logged)", name, static_cast<int>(tid), r, prev_nice,
                     prev_nice_known ? "" : "?", want_nice, nrc ? "REFUSED (errno " : "ok", nrc ? std::strerror(nerr) : "",
                     nrc ? ")" : "", prev_slack, kRuntimeTimerSlackNs, src ? "REFUSED (errno " : "ok",
                     src ? std::strerror(serr) : "", src ? ")" : "", kPolicyLogLimit);
        }
    }
    if (g_big_affinity.load(std::memory_order_relaxed)) bind_self_to_big(r);  // logs its own line
}

void reset_inherited_affinity() {
    if (!g_big_affinity.load(std::memory_order_relaxed)) return;
    cpu_set_t cur, base, big_part;
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
    base_mask(&base);
    if (CPU_EQUAL(&cur, &base)) return;
    // Only a binding of ours is dropped: a mask with a core outside the big cores was set by someone else.
    const CpuLayout& l = cpu_layout();
    CPU_AND(&big_part, &cur, &l.big);
    if (l.big_count == 0 || !CPU_EQUAL(&big_part, &cur)) return;
    const int rc = sched_setaffinity(0, sizeof(base), &base);
    const int err = rc != 0 ? errno : 0;
    if (rc == 0) {
        t_big_bound = false;
        g_inherit_resets.fetch_add(1, std::memory_order_relaxed);
    }
    if (g_inherit_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
        char name[32], base_txt[64];
        current_thread_name(name, sizeof(name));
        cpu_set_text(base, base_txt, sizeof(base_txt));
        CYP_LOGI("CYP_THR", "Big-core affinity (experiment): '%s' (tid %d) inherited a big-core binding from its "
                 "creator; %s cores %s%s%s (first 8 logged)", name, static_cast<int>(gettid()),
                 rc == 0 ? "back on" : "FAILED to set", base_txt, rc ? ": " : "", rc ? std::strerror(err) : "");
    }
}

extern "C" int darwin_pthread_create(
    pthread_t* thread,
    const DarwinPthreadAttr* attr,
    void* (*start_routine)(void*),
    void* arg) {
    log_thread_policy_once();
    const pthread_attr_t* nattr =
        (attr && attr->sig == kReadySig) ? reinterpret_cast<const pthread_attr_t*>(attr->opaque) : nullptr;
    // D4b: a new thread inherits its creator's CPU mask. GameThread asks for QoS user-interactive before it starts
    // most of the game's threads, so under the experiment it would pass its big-core binding on to all of them: the
    // creator is unbound around the call (two sched_setaffinity calls per created thread, a rare event).
    cpu_set_t bound;
    bool rebind = false;
    if (t_big_bound && sched_getaffinity(0, sizeof(bound), &bound) == 0) {
        cpu_set_t base;
        base_mask(&base);
        rebind = sched_setaffinity(0, sizeof(base), &base) == 0;
        if (!rebind) {
            const int err = errno;
            static std::atomic<bool> s_logged{false};
            if (!s_logged.exchange(true, std::memory_order_relaxed)) {
                CYP_LOGW("CYP_THR", "Big-core affinity (experiment): unbinding the creator before pthread_create failed "
                         "(errno %d %s): the new thread inherits the binding (logged once)", err, std::strerror(err));
            }
        }
    }
    int rc = pthread_create(thread, nattr, start_routine, arg);
    if (rebind) {
        if (sched_setaffinity(0, sizeof(bound), &bound) != 0) {
            t_big_bound = false;  // left on the base mask
            g_bind_failed.fetch_add(1, std::memory_order_relaxed);
        }
        if (rc == 0) g_children_unbound.fetch_add(1, std::memory_order_relaxed);
    }
    CYP_LOGI("CYP_THR", "pthread_create(start=%p) -> rc=%d", reinterpret_cast<void*>(start_routine), rc);
    return linux_errno_to_darwin(rc);
}

// Darwin pthread_setname_np takes ONLY 1 argument (const char*), unlike Linux (2 args)!
extern "C" int darwin_pthread_setname_np(const char* name) {
    if (!name) return 0;
    char truncated[16];
    std::strncpy(truncated, name, 15);
    truncated[15] = '\0';
    return linux_errno_to_darwin(pthread_setname_np(pthread_self(), truncated));
}

// --- QoS classes -> Linux nice ---------------------------------------------------------------------------------
// Until 0.1.95 pthread_set_qos_class_self_np did nothing (silently): every game thread ran at nice 0, so the
// scheduler could not tell the frame's threads from background work. Darwin QoS classes map to nice values (lower =
// more CPU under contention); the game's own choice is logged once per class and thread name.
//   QOS_CLASS_USER_INTERACTIVE 0x21 -> -4   USER_INITIATED 0x19 -> -2   DEFAULT 0x15 / UNSPECIFIED 0 -> 0
//   QOS_CLASS_UTILITY 0x11 -> +4            BACKGROUND 0x09 -> +10
// relative_priority (0..-15 inside a class) is ignored. Marker file cyport_no_qos (next to the game folder, read
// by the runner) keeps every thread at nice 0 for an A/B run. (g_qos_* and qos_to_nice are defined with the thread
// policy above.) Under the big-core affinity experiment (D4b) the interactive classes also bind the thread to the
// big cores, and a lower class unbinds it.

extern "C" void darwin_set_qos_mapping_enabled(bool enabled) {
    g_qos_enabled.store(enabled, std::memory_order_relaxed);
}

extern "C" int darwin_pthread_set_qos_class_self_np(int qos_class, int relative_priority) {
    log_thread_policy_once();
    g_qos_calls.fetch_add(1, std::memory_order_relaxed);
    bool known = false;
    const int nice_val = qos_to_nice(qos_class, &known);
    const bool disabled = !g_qos_enabled.load(std::memory_order_relaxed);
    const pid_t tid = static_cast<pid_t>(syscall(SYS_gettid));
    int rc = 0;
    int err = 0;
    if (known && !disabled) {
        rc = setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_val);
        err = rc ? errno : 0;
        (rc == 0 ? g_qos_applied : g_qos_failed).fetch_add(1, std::memory_order_relaxed);
    }
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 48) {
        char name[32] = "?";
        pthread_getname_np(pthread_self(), name, sizeof(name));
        CYP_LOGI("CYP_THR", "pthread_set_qos_class_self_np(qos=0x%x, relpri=%d) on '%s' (tid %d) -> %s nice %d%s", qos_class,
                 relative_priority, name, static_cast<int>(tid),
                 !known ? "UNKNOWN class, kept at" : disabled ? "mapping off, kept at" : rc == 0 ? "set" : "FAILED to set",
                 known && !disabled ? nice_val : 0, err == EACCES || err == EPERM ? " (not permitted)" : "");
    }
    if (known && g_big_affinity.load(std::memory_order_relaxed)) {
        if (qos_class == kQosUserInteractive || qos_class == kQosUserInitiated) {
            if (!t_big_bound) {
                bind_self_to_big(qos_class == kQosUserInteractive ? "QoS user-interactive" : "QoS user-initiated");
            }
        } else {
            unbind_self("QoS below user-initiated");
        }
    }
    return 0;
}

extern "C" uint32_t darwin_pthread_mach_thread_np(pthread_t thr) {
    return static_cast<uint32_t>(static_cast<uintptr_t>(thr) & 0xFFFFFFFFu);
}

// --- os_unfair_lock & os_sync ---
// Lock word: 0 free, 1 held, 2 held with possible sleepers (private futex on the word), in both A/B modes, so the
// mode only decides whether a contended lock spins first (darwin_sync.cpp, audit D8). The flags the game passes are
// logged once per distinct value in both modes; trylock and unlock are the same code in both.
namespace {
void legacy_unfair_lock_lock(uint32_t* lock) {
    auto* a = reinterpret_cast<std::atomic<uint32_t>*>(lock);
    uint32_t expected = 0;
    if (a->compare_exchange_strong(expected, 1, std::memory_order_acquire)) {
        return;
    }
    while (a->exchange(2, std::memory_order_acquire) != 0) {
        syscall(SYS_futex, lock, FUTEX_WAIT_PRIVATE, 2, nullptr, nullptr, 0);
    }
}
}  // namespace

extern "C" void darwin_os_unfair_lock_lock_with_flags(uint32_t* lock, uint32_t options) {
    if (legacy_sync()) {
        unfair_lock_note_flags(options, __builtin_return_address(0));
        legacy_unfair_lock_lock(lock);
        return;
    }
    unfair_lock_lock(lock, options, __builtin_return_address(0));
}

extern "C" bool darwin_os_unfair_lock_trylock(uint32_t* lock) {
    return unfair_lock_trylock(lock);
}

extern "C" void darwin_os_unfair_lock_unlock(uint32_t* lock) {
    unfair_lock_unlock(lock);
}

// os_sync_wait_on_address / os_sync_wake_by_address_any / _all (<os/os_sync_wait_on_address.h>, macOS 14.4).
// Darwin contract:
//   wait: blocks while *addr == value (4- or 8-byte, naturally aligned). Returns >= 0 when woken or when the value
//         already differs (the count of threads still waiting, best effort); -1 with errno EINVAL (size, alignment),
//         EFAULT or EINTR otherwise.
//   wake: 0 when a waiter was woken, -1 with ENOENT when nobody waited.
//   OS_SYNC_*_SHARED (flag 1): the address may be shared between processes (not supported, see os_sync_futex).
// 4-byte waits are a futex on the address itself. Linux futexes are 32-bit only, so 8-byte waits park on the
// sequence word of a hashed bucket (a parking lot): the waiter registers in the bucket, reads the sequence, then
// compares the full 64-bit value; a waker bumps the sequence and wakes the whole bucket, so a hash collision can
// cause a spurious wake-up (allowed by the contract: callers re-check) but never a lost one.
namespace {

constexpr uint32_t kOsSyncShared = 1;
constexpr size_t kOsSyncBuckets = 256;

struct alignas(64) OsSyncBucket {
    std::atomic<uint32_t> seq{0};       // futex word of 8-byte waiters
    std::atomic<uint32_t> waiters64{0};  // threads parked on seq
    std::atomic<uint32_t> waiters32{0};  // threads in a 4-byte futex wait on an address hashed here (return value)
};
OsSyncBucket g_os_sync_buckets[kOsSyncBuckets];

OsSyncBucket& os_sync_bucket(const void* addr) {
    const uint64_t a = reinterpret_cast<uintptr_t>(addr) >> 2;
    return g_os_sync_buckets[(a * 0x9E3779B97F4A7C15ULL) >> 56];
}

// Each distinct (operation, size, flags) combination is logged once, with its call site.
std::atomic<uint32_t> g_os_sync_combos_logged{0};

void log_os_sync_combo_once(int op, size_t size, uint32_t flags, const void* addr, const void* caller) {
    static constexpr const char* kOps[] = {"os_sync_wait_on_address", "os_sync_wake_by_address_any",
                                           "os_sync_wake_by_address_all"};
    const unsigned size_idx = size == 4 ? 0u : size == 8 ? 1u : 2u;
    const unsigned flags_idx = flags == 0 ? 0u : flags == kOsSyncShared ? 1u : 2u;
    const uint32_t bit = 1u << (static_cast<unsigned>(op) * 9u + size_idx * 3u + flags_idx);
    if (g_os_sync_combos_logged.load(std::memory_order_relaxed) & bit) return;
    if (g_os_sync_combos_logged.fetch_or(bit, std::memory_order_relaxed) & bit) return;
    char name[32];
    current_thread_name(name, sizeof(name));
    CYP_LOGI("CYP_THR", "%s first use with size=%zu flags=0x%x: addr=%p on '%s' caller=%p%s", kOps[op], size, flags,
             addr, name, caller,
             size_idx == 2 ? " -> EINVAL (size must be 4 or 8)"
             : flags_idx == 2 ? " (unknown flag bits ignored)"
             : flags_idx == 1 ? " (SHARED: served by a process-private futex, works inside this process only)"
                              : "");
}

bool os_sync_args_valid(const void* addr, size_t size) {
    return addr && (size == 4 || size == 8) && (reinterpret_cast<uintptr_t>(addr) & (size - 1)) == 0;
}

// Always a process-private futex, as before phase 1: the game shares no memory with another process, and a
// private futex skips the shared-key page lookup. A SHARED flag is logged by log_os_sync_combo_once.
long os_sync_futex(void* word, int op, uint32_t val) {
    return syscall(SYS_futex, word, op | FUTEX_PRIVATE_FLAG, val, nullptr, nullptr, 0);
}

}  // namespace

extern "C" int darwin_os_sync_wait_on_address(void* addr, uint64_t value, size_t size, uint32_t flags) {
    log_os_sync_combo_once(0, size, flags, addr, __builtin_return_address(0));
    if (!os_sync_args_valid(addr, size)) {
        *darwin_errno_ptr() = kDarwinEINVAL;
        return -1;
    }
    OsSyncBucket& b = os_sync_bucket(addr);
    long r = 0;
    int err = 0;
    if (size == 4) {
        b.waiters32.fetch_add(1, std::memory_order_relaxed);
        r = os_sync_futex(addr, FUTEX_WAIT, static_cast<uint32_t>(value));
        err = r < 0 ? errno : 0;
        const uint32_t left = b.waiters32.fetch_sub(1, std::memory_order_relaxed) - 1;
        if (r == 0 || err == EAGAIN) return static_cast<int>(left);  // woken, or the value already differed
    } else {
        b.waiters64.fetch_add(1, std::memory_order_seq_cst);
        const uint32_t seq = b.seq.load(std::memory_order_seq_cst);
        const uint64_t cur = reinterpret_cast<std::atomic<uint64_t>*>(addr)->load(std::memory_order_seq_cst);
        if (cur != value) {
            return static_cast<int>(b.waiters64.fetch_sub(1, std::memory_order_relaxed) - 1);
        }
        r = os_sync_futex(&b.seq, FUTEX_WAIT, seq);
        err = r < 0 ? errno : 0;
        const uint32_t left = b.waiters64.fetch_sub(1, std::memory_order_relaxed) - 1;
        if (r == 0 || err == EAGAIN) return static_cast<int>(left);  // woken, or the sequence moved on
    }
    errno = err;
    sync_darwin_errno_from_host();  // EINTR / EFAULT
    return -1;
}

namespace {

int os_sync_wake(int op, void* addr, size_t size, uint32_t flags, const void* caller) {
    log_os_sync_combo_once(op, size, flags, addr, caller);
    if (!os_sync_args_valid(addr, size)) {
        *darwin_errno_ptr() = kDarwinEINVAL;
        return -1;
    }
    const bool all = op == 2;
    if (size == 4) {
        long r = os_sync_futex(addr, FUTEX_WAKE, all ? static_cast<uint32_t>(INT32_MAX) : 1u);
        if (r < 0) {
            sync_darwin_errno_from_host();
            return -1;
        }
        if (r == 0) {
            *darwin_errno_ptr() = kDarwinENOENT;
            return -1;
        }
        return 0;
    }
    OsSyncBucket& b = os_sync_bucket(addr);
    // Orders the caller's store to *addr before the sequence bump (pairs with the waiter's seq_cst loads).
    std::atomic_thread_fence(std::memory_order_seq_cst);
    b.seq.fetch_add(1, std::memory_order_seq_cst);
    if (b.waiters64.load(std::memory_order_seq_cst) == 0) {
        // Nobody parked in this bucket, so nobody waits on addr. (A waiter on another address of the bucket makes
        // this return 0 where Darwin would say ENOENT: the bucket cannot tell the addresses apart.)
        *darwin_errno_ptr() = kDarwinENOENT;
        return -1;
    }
    // Whole bucket even for wake_any: waking one thread could pick a waiter of another address in the bucket.
    long r = os_sync_futex(&b.seq, FUTEX_WAKE, static_cast<uint32_t>(INT32_MAX));
    if (r < 0) {
        sync_darwin_errno_from_host();
        return -1;
    }
    return 0;
}

}  // namespace

extern "C" int darwin_os_sync_wake_by_address_any(void* addr, size_t size, uint32_t flags) {
    return os_sync_wake(1, addr, size, flags, __builtin_return_address(0));
}

extern "C" int darwin_os_sync_wake_by_address_all(void* addr, size_t size, uint32_t flags) {
    return os_sync_wake(2, addr, size, flags, __builtin_return_address(0));
}

// --- sched_yield (runtime audit D2) -----------------------------------------------------------------------------------
// The engine calls sched_yield from 842 places, one of them an endless wait loop. On the kernel's EEVDF scheduler a
// yield is either an empty system call (~1 us, nothing else runnable on the core) or it moves the thread behind every
// other runnable thread for up to a whole slice (~3 ms). Staged mode (experiment, set_staged_yield):
//   calls 1..4 of a run      pause ~300 ns in user space (isb loop on the virtual counter), no system call: the
//                            waited-for value often changes within that time and nobody else wanted the core anyway;
//   calls 5..64              sched_yield, as before;
//   calls 65..               sleep 50 us: a wait that went through 64 yields is not about to end, and the sleep gives
//                            the core away for a bounded time instead of spinning on yields.
// A "run" is consecutive calls from one call site on one thread with less than 20 us between the return of one call
// and the next call (a wait loop only re-checks its condition in between); a later call, or one from another call
// site, starts a new run. Both modes count the calls of each stage and the call sites of runs that went past 64 calls
// (the "Darwin yield" line, with darwin_thread_stats); the plain mode is the old sched_yield plus those counters.
namespace {

constexpr uint32_t kYieldPauseCalls = 4;
constexpr uint32_t kYieldSyscallCalls = 64;
constexpr uint64_t kYieldPauseNs = 300;
constexpr long kYieldSleepNs = 50'000;
constexpr uint64_t kYieldRunGapNs = 20'000;
constexpr uint32_t kYieldShards = 16;
constexpr size_t kYieldSites = 32;

inline void yield_cpu_relax() {
#if defined(__aarch64__)
    asm volatile("isb sy" ::: "memory");  // a short pause that, unlike `yield`, really delays the next instruction
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// The arm64 virtual counter (what the vDSO's clock_gettime reads; 19.2 MHz on Snapdragon): no system call.
inline uint64_t yield_clock() {
#if defined(__aarch64__)
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
#endif
}

uint64_t yield_clock_hz() {
    static std::atomic<uint64_t> s_hz{0};
    uint64_t hz = s_hz.load(std::memory_order_relaxed);
    if (hz != 0) return hz;
#if defined(__aarch64__)
    asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
    if (hz < 1000000ULL || hz > 10000000000ULL) hz = 19200000ULL;  // nonsense from firmware: assume Qualcomm's
#else
    hz = 1000000000ULL;
#endif
    s_hz.store(hz, std::memory_order_relaxed);
    return hz;
}

uint64_t yield_ticks(uint64_t ns) { return std::max<uint64_t>(1, ns * yield_clock_hz() / 1000000000ULL); }

// Counters in 16 cache-line shards (a thread keeps its shard): threads that yield in a loop do not fight over one line.
struct alignas(64) YieldShard {
    std::atomic<uint64_t> calls{0}, pauses{0}, syscalls{0}, sleeps{0}, long_runs{0};
};
YieldShard g_yield_shards[kYieldShards];
std::atomic<uint32_t> g_yield_next_shard{0};

// Call sites (return addresses: the game is mapped at its link address, so these are the vm addresses of
// work/cp2077_export_labels.tsv) of runs that went past kYieldSyscallCalls calls.
struct YieldSite {
    std::atomic<uintptr_t> caller{0};
    std::atomic<uint64_t> long_runs{0}, sleeps{0};
};
YieldSite g_yield_sites[kYieldSites];
std::atomic<uint64_t> g_yield_sites_full{0};

YieldSite* yield_site(uintptr_t caller) {
    for (YieldSite& s : g_yield_sites) {
        uintptr_t c = s.caller.load(std::memory_order_acquire);
        if (c == 0 && (s.caller.compare_exchange_strong(c, caller, std::memory_order_acq_rel) || c == caller)) {
            return &s;
        }
        if (c == caller) return &s;
    }
    g_yield_sites_full.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
}

struct YieldThread {
    uint64_t last = 0;        // yield_clock() when the previous call returned
    uintptr_t caller = 0;     // its call site
    uint32_t run = 0;         // calls in the current run
    uint32_t shard = UINT32_MAX;
};
thread_local YieldThread t_yield;

inline void bump(std::atomic<uint64_t>& c) { c.fetch_add(1, std::memory_order_relaxed); }

struct YieldTotals {
    uint64_t calls = 0, pauses = 0, syscalls = 0, sleeps = 0, long_runs = 0;
};

YieldTotals yield_totals() {
    YieldTotals t;
    for (const YieldShard& s : g_yield_shards) {
        t.calls += s.calls.load(std::memory_order_relaxed);
        t.pauses += s.pauses.load(std::memory_order_relaxed);
        t.syscalls += s.syscalls.load(std::memory_order_relaxed);
        t.sleeps += s.sleeps.load(std::memory_order_relaxed);
        t.long_runs += s.long_runs.load(std::memory_order_relaxed);
    }
    return t;
}

// One "Darwin yield" line per statistics interval (called with the "Darwin threads" line), plus the affinity counters
// while that experiment is on.
void log_yield_stats() {
    static std::mutex s_mtx;
    static YieldTotals s_prev;
    static uint64_t s_prev_ns = 0;
    std::lock_guard lock(s_mtx);
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const uint64_t now_ns = static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    const double secs = s_prev_ns ? static_cast<double>(now_ns - s_prev_ns) * 1e-9 : 0.0;
    const YieldTotals n = yield_totals();
    const YieldTotals p = s_prev;
    s_prev = n;
    s_prev_ns = now_ns;
    auto d = [](uint64_t a, uint64_t b) { return static_cast<unsigned long long>(a - b); };
    // The call sites of long runs over the whole run, most sleeps (or most long runs) first.
    struct Site {
        uintptr_t caller;
        uint64_t long_runs, sleeps;
    };
    std::vector<Site> sites;
    for (const YieldSite& s : g_yield_sites) {
        const uintptr_t c = s.caller.load(std::memory_order_acquire);
        if (c == 0) break;
        sites.push_back({c, s.long_runs.load(std::memory_order_relaxed), s.sleeps.load(std::memory_order_relaxed)});
    }
    std::sort(sites.begin(), sites.end(), [](const Site& a, const Site& b) {
        return a.sleeps != b.sleeps ? a.sleeps > b.sleeps : a.long_runs > b.long_runs;
    });
    char sites_txt[512];
    size_t off = 0;
    sites_txt[0] = '\0';
    for (size_t i = 0; i < sites.size() && i < 8; ++i) {
        const int k = std::snprintf(sites_txt + off, sizeof(sites_txt) - off, "%s%p %llu/%llu", i ? ", " : "",
                                    reinterpret_cast<void*>(sites[i].caller),
                                    static_cast<unsigned long long>(sites[i].long_runs),
                                    static_cast<unsigned long long>(sites[i].sleeps));
        if (k < 0 || static_cast<size_t>(k) >= sizeof(sites_txt) - off) break;
        off += static_cast<size_t>(k);
    }
    const unsigned long long full = static_cast<unsigned long long>(g_yield_sites_full.load(std::memory_order_relaxed));
    char aff[256] = "";
    if (g_big_affinity.load(std::memory_order_relaxed)) {
        std::snprintf(aff, sizeof(aff), " | big-core affinity (run): %llu bound, %llu unbound, %llu failed, %llu "
                      "threads started unbound by a bound creator, %llu inherited bindings dropped",
                      static_cast<unsigned long long>(g_binds.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(g_unbinds.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(g_bind_failed.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(g_children_unbound.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(g_inherit_resets.load(std::memory_order_relaxed)));
    }
    if (g_staged_yield.load(std::memory_order_relaxed)) {
        CYP_LOGI("CYP_THR", "Darwin yield %.1fs: %llu sched_yield calls, STAGED: %llu paused ~%llu ns in user space, %llu "
                 "sched_yield, %llu slept %ld us; %llu runs went past %u calls in a row | call sites of long runs "
                 "(whole run, vm address runs/sleeps): %s%s%s",
                 secs, d(n.calls, p.calls), d(n.pauses, p.pauses), static_cast<unsigned long long>(kYieldPauseNs),
                 d(n.syscalls, p.syscalls), d(n.sleeps, p.sleeps), kYieldSleepNs / 1000, d(n.long_runs, p.long_runs),
                 kYieldSyscallCalls, sites.empty() ? "none" : sites_txt, full ? " (+ sites not tracked)" : "", aff);
    } else {
        CYP_LOGI("CYP_THR", "Darwin yield %.1fs: %llu sched_yield calls (plain, staged mode off); %llu runs went past %u "
                 "calls in a row (staged mode would sleep there) | call sites of long runs (whole run, vm address "
                 "runs): %s%s%s",
                 secs, d(n.calls, p.calls), d(n.long_runs, p.long_runs), kYieldSyscallCalls,
                 sites.empty() ? "none" : sites_txt, full ? " (+ sites not tracked)" : "", aff);
    }
}

}  // namespace

extern "C" int darwin_sched_yield() {
    const uintptr_t caller = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
    YieldThread& t = t_yield;
    if (t.shard == UINT32_MAX) t.shard = g_yield_next_shard.fetch_add(1, std::memory_order_relaxed) % kYieldShards;
    YieldShard& sh = g_yield_shards[t.shard];
    bump(sh.calls);
    static const uint64_t s_gap_ticks = yield_ticks(kYieldRunGapNs);
    if (caller != t.caller || yield_clock() - t.last > s_gap_ticks) t.run = 0;
    t.caller = caller;
    if (t.run < UINT32_MAX) ++t.run;
    const uint32_t n = t.run;
    if (n == kYieldSyscallCalls + 1) {
        bump(sh.long_runs);
        if (YieldSite* s = yield_site(caller)) bump(s->long_runs);
    }
    if (!g_staged_yield.load(std::memory_order_relaxed)) {
        bump(sh.syscalls);
        sched_yield();
    } else if (n <= kYieldPauseCalls) {
        bump(sh.pauses);
        static const uint64_t s_pause_ticks = yield_ticks(kYieldPauseNs);
        const uint64_t t0 = yield_clock();
        do {
            yield_cpu_relax();
        } while (yield_clock() - t0 < s_pause_ticks);
    } else if (n <= kYieldSyscallCalls) {
        bump(sh.syscalls);
        sched_yield();
    } else {
        bump(sh.sleeps);
        if (YieldSite* s = yield_site(caller)) bump(s->sleeps);
        const timespec ts{0, kYieldSleepNs};
        nanosleep(&ts, nullptr);  // EINTR (the stall sampler's signal) only shortens this one sleep
    }
    t.last = yield_clock();
    return 0;
}

// --- Mach time & Mach semaphores ---
extern "C" uint64_t darwin_mach_absolute_time() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

extern "C" int darwin_mach_timebase_info(DarwinMachTimebaseInfo* info) {
    if (info) {
        info->numer = 1;
        info->denom = 1;
    }
    return 0;
}

extern "C" int darwin_clock_gettime(int clk_id, DarwinTimespec* tp) {
    // Darwin: CLOCK_REALTIME=0, CLOCK_MONOTONIC_RAW=4, CLOCK_MONOTONIC_RAW_APPROX=5, CLOCK_MONOTONIC=6,
    // CLOCK_UPTIME_RAW=8, CLOCK_UPTIME_RAW_APPROX=9, CLOCK_PROCESS_CPUTIME_ID=12, CLOCK_THREAD_CPUTIME_ID=16.
    clockid_t lclk = CLOCK_REALTIME;
    if (clk_id == 4 || clk_id == 5 || clk_id == 6 || clk_id == 8 || clk_id == 9) {
        lclk = CLOCK_MONOTONIC;
    } else if (clk_id == 12) {
        lclk = CLOCK_PROCESS_CPUTIME_ID;
    } else if (clk_id == 16) {
        lclk = CLOCK_THREAD_CPUTIME_ID;
    } else if (clk_id != 0) {
        static std::atomic<int> s_warned{0};
        if (s_warned.fetch_add(1, std::memory_order_relaxed) < 4) {
            CYP_LOGW("CYP_SYS", "clock_gettime: unknown Darwin clock id %d, using CLOCK_REALTIME", clk_id);
        }
    }
    timespec ts{};
    int r = clock_gettime(lclk, &ts);
    if (r < 0) {
        sync_darwin_errno_from_host();
        return r;
    }
    if (tp) {
        tp->tv_sec = ts.tv_sec;
        tp->tv_nsec = ts.tv_nsec;
    }
    return 0;
}

// Mach semaphores: semaphore_create / destroy / signal / wait are all the game imports (checked in the binary and in
// its four dylibs). Until 0.1.95 every semaphore_signal / semaphore_wait took one process-wide mutex to look the name
// up. Now the table is read without a lock: fixed-size chunks of atomic slots that are allocated under the mutex and
// never freed or moved. A destroyed semaphore object is kept and reused by a later create, so a thread that raced
// with the destroy touches a valid (if unrelated) object instead of freed memory.
// Stage 2 (audit D3): the semaphore is a FutexSemaphore (darwin_sync.hpp): semaphore_signal hands its count to ONE
// waiter, with no system call when nobody sleeps; bionic's sem_post woke every waiter, which then fought over the one
// count. The sem_t stays for Runtime A/B "old"; each object keeps the mode it was created in.
namespace {
constexpr int kKernSuccess = 0;
constexpr int kKernNoSpace = 3;
constexpr int kKernInvalidArgument = 4;
constexpr int kKernFailure = 5;
constexpr int kKernInvalidName = 15;
constexpr int kKernTerminated = 37;

struct MachSemaphore {
    FutexSemaphore fsem{0, SemKind::Mach};
    sem_t legacy_sem{};
    std::atomic<uint32_t> generation{0};  // bumped by semaphore_destroy: the waiters it releases get KERN_TERMINATED
    std::atomic<bool> legacy{false};
};

constexpr uint32_t kSemChunkBits = 10;
constexpr uint32_t kSemChunkSize = 1u << kSemChunkBits;
constexpr uint32_t kSemMaxChunks = 256;  // 262144 names
struct SemChunk {
    std::atomic<MachSemaphore*> slots[kSemChunkSize];
};
std::atomic<SemChunk*> g_sem_chunks[kSemMaxChunks];
std::mutex g_sem_table_mtx;        // create / destroy only
uint32_t g_sem_next = 1;           // name 0 is MACH_PORT_NULL (guarded by g_sem_table_mtx)
std::vector<uint32_t> g_sem_free_names;
std::vector<MachSemaphore*> g_sem_free_objs;
std::atomic<uint64_t> g_sem_signals{0}, g_sem_waits{0}, g_sem_created{0}, g_sem_bad{0};

MachSemaphore* sem_lookup(uint32_t name) {
    const uint32_t ci = name >> kSemChunkBits;
    if (ci >= kSemMaxChunks) return nullptr;
    SemChunk* c = g_sem_chunks[ci].load(std::memory_order_acquire);
    return c ? c->slots[name & (kSemChunkSize - 1)].load(std::memory_order_acquire) : nullptr;
}

// A name with no semaphore: counted and logged with the caller (first 8). xnu's port_name_to_semaphore answers
// KERN_INVALID_ARGUMENT for MACH_PORT_NULL and KERN_INVALID_NAME for a dead name; the legacy path always said 15.
int sem_bad_name(const char* op, uint32_t name, const void* caller) {
    const bool legacy = legacy_sync();
    const int kr = (!legacy && name == 0) ? kKernInvalidArgument : kKernInvalidName;
    if (g_sem_bad.fetch_add(1, std::memory_order_relaxed) < 8) {
        char tname[32];
        current_thread_name(tname, sizeof(tname));
        CYP_LOGW("CYP_THR", "%s(%u): no such semaphore, on '%s' caller=%p -> %d (first 8 logged)", op, name, tname,
                 caller, kr);
    }
    return kr;
}
}  // namespace

extern "C" void darwin_thread_stats(uint64_t out[6]) {
    out[0] = g_sem_signals.load(std::memory_order_relaxed);
    out[1] = g_sem_waits.load(std::memory_order_relaxed);
    out[2] = g_sem_created.load(std::memory_order_relaxed);
    out[3] = g_qos_calls.load(std::memory_order_relaxed);
    out[4] = g_qos_applied.load(std::memory_order_relaxed);
    out[5] = g_qos_failed.load(std::memory_order_relaxed);
    // The metal statistics thread calls this once per log interval, right before its "Darwin threads" line: the
    // futex counters go to a "Darwin sync" line beside it, the sched_yield counters to a "Darwin yield" line.
    log_thread_policy_once();
    log_sync_stats();
    log_yield_stats();
}

extern "C" int darwin_mach_semaphore_create(uint32_t /*task*/, uint32_t* out_sem, int policy, int value) {
    log_sync_mode_once();
    const bool legacy = legacy_sync();
    if (!legacy && (!out_sem || value < 0)) {  // xnu semaphore_create: a negative value is KERN_INVALID_ARGUMENT
        static std::atomic<uint32_t> s_logs{0};
        if (s_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            CYP_LOGW("CYP_THR", "semaphore_create(out=%p, policy=%d, value=%d) caller=%p -> KERN_INVALID_ARGUMENT "
                     "(first 8 logged)", static_cast<void*>(out_sem), policy, value, __builtin_return_address(0));
        }
        return kKernInvalidArgument;
    }
    std::lock_guard lock(g_sem_table_mtx);
    MachSemaphore* sem = nullptr;
    // Reuse a destroyed object: the newest one (as before) on the legacy path; on the futex path the newest one no
    // thread is still inside (a waiter released by the destroy may not have taken its count yet).
    for (size_t i = g_sem_free_objs.size(); i-- > 0;) {
        if (legacy || g_sem_free_objs[i]->fsem.idle()) {
            sem = g_sem_free_objs[i];
            g_sem_free_objs.erase(g_sem_free_objs.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    if (!sem) sem = new MachSemaphore();
    if (legacy) {
        if (sem_init(&sem->legacy_sem, 0, static_cast<unsigned int>(value)) != 0) {
            g_sem_free_objs.push_back(sem);
            return kKernFailure;
        }
    } else {
        sem->fsem.reset(value);
    }
    sem->legacy.store(legacy, std::memory_order_relaxed);
    uint32_t name = 0;
    if (!g_sem_free_names.empty()) {
        name = g_sem_free_names.back();
        g_sem_free_names.pop_back();
    } else if ((g_sem_next >> kSemChunkBits) < kSemMaxChunks) {
        name = g_sem_next++;
    } else {
        CYP_LOGE("CYP_THR", "semaphore_create: name table full (%u semaphores alive)", g_sem_next);
        g_sem_free_objs.push_back(sem);
        return kKernNoSpace;
    }
    const uint32_t ci = name >> kSemChunkBits;
    SemChunk* c = g_sem_chunks[ci].load(std::memory_order_relaxed);
    if (!c) {
        c = new SemChunk();
        g_sem_chunks[ci].store(c, std::memory_order_release);
    }
    c->slots[name & (kSemChunkSize - 1)].store(sem, std::memory_order_release);
    g_sem_created.fetch_add(1, std::memory_order_relaxed);
    *out_sem = name;
    return kKernSuccess;
}

extern "C" int darwin_mach_semaphore_destroy(uint32_t /*task*/, uint32_t sem_id) {
    std::lock_guard lock(g_sem_table_mtx);
    const uint32_t ci = sem_id >> kSemChunkBits;
    SemChunk* c = ci < kSemMaxChunks ? g_sem_chunks[ci].load(std::memory_order_relaxed) : nullptr;
    MachSemaphore* sem =
        c ? c->slots[sem_id & (kSemChunkSize - 1)].exchange(nullptr, std::memory_order_acq_rel) : nullptr;
    if (!sem) {
        if (legacy_sync()) return kKernSuccess;  // the pre-stage-2 answer
        return sem_bad_name("semaphore_destroy", sem_id, __builtin_return_address(0));
    }
    if (!sem->legacy.load(std::memory_order_relaxed)) {
        // Darwin releases the threads still waiting on a destroyed semaphore with KERN_TERMINATED.
        sem->generation.fetch_add(1, std::memory_order_release);
        if (const uint32_t n = sem->fsem.signal_all()) {
            static std::atomic<uint32_t> s_logs{0};
            if (s_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
                CYP_LOGW("CYP_THR", "semaphore_destroy(%u) caller=%p: %u thread(s) still waiting, released with "
                         "KERN_TERMINATED (first 8 logged)", sem_id, __builtin_return_address(0), n);
            }
        }
    }
    g_sem_free_objs.push_back(sem);  // not sem_destroy'ed: a racing waiter may still be inside sem_wait
    g_sem_free_names.push_back(sem_id);
    return kKernSuccess;
}

extern "C" int darwin_mach_semaphore_signal(uint32_t sem_id) {
    MachSemaphore* s = sem_lookup(sem_id);
    if (!s) return sem_bad_name("semaphore_signal", sem_id, __builtin_return_address(0));
    g_sem_signals.fetch_add(1, std::memory_order_relaxed);
    if (s->legacy.load(std::memory_order_relaxed)) {
        sem_post(&s->legacy_sem);
        return kKernSuccess;
    }
    s->fsem.signal();  // KERN_SUCCESS whether or not a thread was waiting, as xnu's semaphore_signal
    return kKernSuccess;
}

// An interrupted wait (EINTR) is retried inside, never reported: Darwin answers KERN_ABORTED (14) there, and a retry
// is the same as the signal handler having run just before the call.
extern "C" int darwin_mach_semaphore_wait(uint32_t sem_id) {
    MachSemaphore* s = sem_lookup(sem_id);
    if (!s) return sem_bad_name("semaphore_wait", sem_id, __builtin_return_address(0));
    g_sem_waits.fetch_add(1, std::memory_order_relaxed);
    if (s->legacy.load(std::memory_order_relaxed)) {
        while (sem_wait(&s->legacy_sem) != 0 && errno == EINTR) {}
        return kKernSuccess;
    }
    const uint32_t gen = s->generation.load(std::memory_order_acquire);
    s->fsem.wait();
    return s->generation.load(std::memory_order_acquire) == gen ? kKernSuccess : kKernTerminated;
}

// thread_policy_set flavors (THREAD_EXTENDED_POLICY 1, TIME_CONSTRAINT 2, PRECEDENCE 3, AFFINITY 4, ...) have no
// Linux equivalent that an app may set; the requests are logged (first 24) so that it is known what the game asks.
extern "C" int darwin_thread_policy_set(uint32_t thr, uint32_t flavor, void* policy, uint32_t count) {
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 24) {
        char name[32] = "?";
        pthread_getname_np(pthread_self(), name, sizeof(name));
        const auto* p = static_cast<const int32_t*>(policy);
        CYP_LOGI("CYP_THR", "thread_policy_set(thread=0x%x, flavor=%u, count=%u, data=[%d %d %d %d]) from '%s': not "
                 "applied (no Linux equivalent)", thr, flavor, count, (p && count > 0) ? p[0] : 0,
                 (p && count > 1) ? p[1] : 0, (p && count > 2) ? p[2] : 0, (p && count > 3) ? p[3] : 0, name);
    }
    return 0;
}

// --- ___chkstk_darwin: x9 contains byte size to probe down from sp; preserves all regs ---
#if defined(__aarch64__)
extern "C" void darwin_chkstk_darwin();
__asm__(
    ".text\n"
    ".align 4\n"
    ".global darwin_chkstk_darwin\n"
    ".type darwin_chkstk_darwin, %function\n"
    "darwin_chkstk_darwin:\n"
    "  stp x10, x11, [sp, #-16]!\n"
    "  add x10, sp, #16\n"
    "  mov x11, x9\n"
    "1:\n"
    "  cmp x11, #4096\n"
    "  b.le 2f\n"
    "  sub x10, x10, #4096\n"
    "  ldr xzr, [x10]\n"
    "  sub x11, x11, #4096\n"
    "  b 1b\n"
    "2:\n"
    "  ldp x10, x11, [sp], #16\n"
    "  ret\n"
);
#else
extern "C" void darwin_chkstk_darwin() {}
#endif

}  // namespace cyport::darwin
