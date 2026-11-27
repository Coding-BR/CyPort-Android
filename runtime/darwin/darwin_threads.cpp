#include "darwin_abi.hpp"
#include "../core/logger.hpp"

#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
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

extern "C" int darwin_pthread_mutexattr_setprotocol(DarwinPthreadMutexAttr* /*attr*/, int /*proto*/) {
    return 0;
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

extern "C" int darwin_pthread_cond_timedwait(DarwinPthreadCond* c, DarwinPthreadMutex* m, const DarwinTimespec* abstime) {
    timespec ts{abstime->tv_sec, abstime->tv_nsec};
    return linux_errno_to_darwin(pthread_cond_timedwait(ensure_cond(c), ensure_mutex(m), &ts));
}

extern "C" int darwin_pthread_cond_timedwait_relative_np(
    DarwinPthreadCond* c,
    DarwinPthreadMutex* m,
    const DarwinTimespec* reltime) {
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

extern "C" int darwin_pthread_attr_setschedpolicy(DarwinPthreadAttr* /*attr*/, int /*pol*/) {
    return 0;
}

extern "C" int darwin_pthread_attr_setschedparam(DarwinPthreadAttr* /*attr*/, const sched_param* /*p*/) {
    return 0;
}

extern "C" int darwin_pthread_attr_getschedparam(const DarwinPthreadAttr* /*attr*/, sched_param* p) {
    if (p) p->sched_priority = 0;
    return 0;
}

extern "C" int darwin_pthread_create(
    pthread_t* thread,
    const DarwinPthreadAttr* attr,
    void* (*start_routine)(void*),
    void* arg) {
    const pthread_attr_t* nattr =
        (attr && attr->sig == kReadySig) ? reinterpret_cast<const pthread_attr_t*>(attr->opaque) : nullptr;
    int rc = pthread_create(thread, nattr, start_routine, arg);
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
// by the runner) keeps every thread at nice 0 for an A/B run.
namespace {
std::atomic<uint64_t> g_qos_calls{0}, g_qos_applied{0}, g_qos_failed{0};
std::atomic<bool> g_qos_enabled{true};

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
}  // namespace

extern "C" void darwin_set_qos_mapping_enabled(bool enabled) {
    g_qos_enabled.store(enabled, std::memory_order_relaxed);
}

extern "C" int darwin_pthread_set_qos_class_self_np(int qos_class, int relative_priority) {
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
    return 0;
}

extern "C" uint32_t darwin_pthread_mach_thread_np(pthread_t thr) {
    return static_cast<uint32_t>(static_cast<uintptr_t>(thr) & 0xFFFFFFFFu);
}

// --- os_unfair_lock & os_sync ---
extern "C" void darwin_os_unfair_lock_lock_with_flags(uint32_t* lock, uint32_t /*options*/) {
    auto* a = reinterpret_cast<std::atomic<uint32_t>*>(lock);
    uint32_t expected = 0;
    if (a->compare_exchange_strong(expected, 1, std::memory_order_acquire)) {
        return;
    }
    while (a->exchange(2, std::memory_order_acquire) != 0) {
        syscall(SYS_futex, lock, FUTEX_WAIT_PRIVATE, 2, nullptr, nullptr, 0);
    }
}

extern "C" bool darwin_os_unfair_lock_trylock(uint32_t* lock) {
    auto* a = reinterpret_cast<std::atomic<uint32_t>*>(lock);
    uint32_t expected = 0;
    return a->compare_exchange_strong(expected, 1, std::memory_order_acquire);
}

extern "C" void darwin_os_unfair_lock_unlock(uint32_t* lock) {
    auto* a = reinterpret_cast<std::atomic<uint32_t>*>(lock);
    if (a->exchange(0, std::memory_order_release) == 2) {
        syscall(SYS_futex, lock, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    }
}

extern "C" int darwin_os_sync_wait_on_address(void* addr, uint64_t value, size_t size, uint32_t /*flags*/) {
    if (size == 4) {
        long r = syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, static_cast<uint32_t>(value), nullptr, nullptr, 0);
        if (r < 0) sync_darwin_errno_from_host();
        return static_cast<int>(r);
    }
    // 64-bit fallback: wait on low 32 bits
    long r = syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, static_cast<uint32_t>(value & 0xFFFFFFFFu), nullptr, nullptr, 0);
    if (r < 0) sync_darwin_errno_from_host();
    return static_cast<int>(r);
}

extern "C" int darwin_os_sync_wake_by_address_any(void* addr, size_t /*size*/, uint32_t /*flags*/) {
    return static_cast<int>(syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0));
}

extern "C" int darwin_os_sync_wake_by_address_all(void* addr, size_t /*size*/, uint32_t /*flags*/) {
    return static_cast<int>(syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0));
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

// Mach semaphore names -> sem_t. Until 0.1.95 every semaphore_signal / semaphore_wait took one process-wide mutex
// to look the name up. Now the table is read without a lock: fixed-size chunks of atomic slots that are allocated
// under the mutex and never freed or moved. A destroyed semaphore's sem_t is kept and reused by a later create, so
// a thread that raced with the destroy touches a valid (if unrelated) sem_t instead of freed memory.
namespace {
constexpr uint32_t kSemChunkBits = 10;
constexpr uint32_t kSemChunkSize = 1u << kSemChunkBits;
constexpr uint32_t kSemMaxChunks = 256;  // 262144 names
struct SemChunk {
    std::atomic<sem_t*> slots[kSemChunkSize];
};
std::atomic<SemChunk*> g_sem_chunks[kSemMaxChunks];
std::mutex g_sem_table_mtx;        // create / destroy only
uint32_t g_sem_next = 1;           // name 0 is MACH_PORT_NULL (guarded by g_sem_table_mtx)
std::vector<uint32_t> g_sem_free_names;
std::vector<sem_t*> g_sem_free_objs;
std::atomic<uint64_t> g_sem_signals{0}, g_sem_waits{0}, g_sem_created{0}, g_sem_bad{0};

sem_t* sem_lookup(uint32_t name) {
    const uint32_t ci = name >> kSemChunkBits;
    if (ci >= kSemMaxChunks) return nullptr;
    SemChunk* c = g_sem_chunks[ci].load(std::memory_order_acquire);
    return c ? c->slots[name & (kSemChunkSize - 1)].load(std::memory_order_acquire) : nullptr;
}
}  // namespace

extern "C" void darwin_thread_stats(uint64_t out[6]) {
    out[0] = g_sem_signals.load(std::memory_order_relaxed);
    out[1] = g_sem_waits.load(std::memory_order_relaxed);
    out[2] = g_sem_created.load(std::memory_order_relaxed);
    out[3] = g_qos_calls.load(std::memory_order_relaxed);
    out[4] = g_qos_applied.load(std::memory_order_relaxed);
    out[5] = g_qos_failed.load(std::memory_order_relaxed);
}

extern "C" int darwin_mach_semaphore_create(uint32_t /*task*/, uint32_t* out_sem, int /*policy*/, int value) {
    std::lock_guard lock(g_sem_table_mtx);
    sem_t* sem = nullptr;
    if (!g_sem_free_objs.empty()) {
        sem = g_sem_free_objs.back();
        g_sem_free_objs.pop_back();
    } else {
        sem = new sem_t;
    }
    if (sem_init(sem, 0, static_cast<unsigned int>(value)) != 0) {
        g_sem_free_objs.push_back(sem);
        return 5;
    }
    uint32_t name = 0;
    if (!g_sem_free_names.empty()) {
        name = g_sem_free_names.back();
        g_sem_free_names.pop_back();
    } else if ((g_sem_next >> kSemChunkBits) < kSemMaxChunks) {
        name = g_sem_next++;
    } else {
        CYP_LOGE("CYP_THR", "semaphore_create: name table full (%u semaphores alive)", g_sem_next);
        g_sem_free_objs.push_back(sem);
        return 3;  // KERN_NO_SPACE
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
    return 0;
}

extern "C" int darwin_mach_semaphore_destroy(uint32_t /*task*/, uint32_t sem_id) {
    std::lock_guard lock(g_sem_table_mtx);
    const uint32_t ci = sem_id >> kSemChunkBits;
    SemChunk* c = ci < kSemMaxChunks ? g_sem_chunks[ci].load(std::memory_order_relaxed) : nullptr;
    sem_t* sem = c ? c->slots[sem_id & (kSemChunkSize - 1)].exchange(nullptr, std::memory_order_acq_rel) : nullptr;
    if (sem) {
        g_sem_free_objs.push_back(sem);  // not sem_destroy'ed: a racing waiter may still be inside sem_wait
        g_sem_free_names.push_back(sem_id);
    }
    return 0;
}

extern "C" int darwin_mach_semaphore_signal(uint32_t sem_id) {
    sem_t* s = sem_lookup(sem_id);
    if (!s) {
        g_sem_bad.fetch_add(1, std::memory_order_relaxed);
        return 15;  // KERN_INVALID_NAME
    }
    g_sem_signals.fetch_add(1, std::memory_order_relaxed);
    sem_post(s);
    return 0;
}

extern "C" int darwin_mach_semaphore_wait(uint32_t sem_id) {
    sem_t* s = sem_lookup(sem_id);
    if (!s) {
        g_sem_bad.fetch_add(1, std::memory_order_relaxed);
        return 15;
    }
    g_sem_waits.fetch_add(1, std::memory_order_relaxed);
    while (sem_wait(s) != 0 && errno == EINTR) {}
    return 0;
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
