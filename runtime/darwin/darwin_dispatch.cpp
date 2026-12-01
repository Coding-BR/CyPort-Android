#include "darwin_abi.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <semaphore.h>
#include <thread>
#include <time.h>
#include <vector>

#include <algorithm>

#include "../core/logger.hpp"
#include "../objc/objc_runtime.hpp"
#include "darwin_sync.hpp"
#include "thread_policy.hpp"

namespace cyport::darwin {

extern "C" void* darwin_NSConcreteMallocBlock[32];
extern "C" uint8_t darwin_dispatch_main_q[256];
extern "C" uint64_t darwin_mach_absolute_time();

namespace {

// Apple Block ABI layout
struct BlockDescriptor {
    unsigned long reserved;
    unsigned long size;
    void (*copy_helper)(void* dst, void* src);
    void (*dispose_helper)(void* src);
};

struct BlockLiteral {
    void* isa;
    int flags;
    int reserved;
    void (*invoke)(void*, ...);
    BlockDescriptor* descriptor;
};

// Block flags (Apple Block ABI / libclosure runtime.cpp).
constexpr int kBlockDeallocating = 0x0001;
constexpr int kBlockRefcountMask = 0xfffe;
constexpr int kBlockNeedsFree = 1 << 24;
constexpr int kBlockHasCopyDispose = 1 << 25;
constexpr int kBlockIsGlobal = 1 << 28;

// __block variable storage. The compiler emits these on the stack; the first Block_copy of a block
// capturing one moves it to the heap (_Block_object_assign BLOCK_FIELD_IS_BYREF) and points both copies'
// `forwarding` at the heap one, which every access goes through. Without that move a copied block keeps
// pointing into a dead stack frame (crash seen in a MTLCommandBuffer completion handler).
struct Byref {
    void* isa;
    Byref* forwarding;
    int32_t flags;  // BLOCK_BYREF_* | refcount (same bit layout as block flags)
    uint32_t size;
};
struct ByrefCopyDispose {
    void (*keep)(Byref* dst, Byref* src);
    void (*destroy)(Byref*);
};
constexpr int kByrefLayoutExtended = 1 << 28;
constexpr int kByrefHasCopyDispose = 1 << 25;
constexpr int kByrefNeedsFree = 1 << 24;

// _Block_object_assign / _dispose field kinds.
constexpr int kFieldIsObject = 3;
constexpr int kFieldIsBlock = 7;
constexpr int kFieldIsByref = 8;
constexpr int kFieldIsWeak = 16;
constexpr int kByrefCaller = 128;

void* block_copy_impl(void* blk_raw);
void block_release_impl(void* blk_raw);

// Adds 2 to the refcount bits unless saturated; returns the new flags.
int32_t latching_incr(int32_t* where) {
    int32_t old = __atomic_load_n(where, __ATOMIC_RELAXED);
    for (;;) {
        if ((old & kBlockRefcountMask) == kBlockRefcountMask) return old;
        if (__atomic_compare_exchange_n(where, &old, old + 2, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return old + 2;
    }
}
// Subtracts 2; returns true when the count dropped to zero (caller frees).
bool latching_decr_is_zero(int32_t* where) {
    int32_t old = __atomic_load_n(where, __ATOMIC_RELAXED);
    for (;;) {
        if ((old & kBlockRefcountMask) == kBlockRefcountMask) return false;  // saturated: immortal
        if ((old & kBlockRefcountMask) == 0) return false;                  // underflow: ignore
        int32_t nv = old - 2;
        bool zero = false;
        if ((old & kBlockRefcountMask) == 2) {
            nv = old - 1;  // keep the count bits at 0..1: mark deallocating
            zero = true;
        }
        if (__atomic_compare_exchange_n(where, &old, nv, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return zero;
    }
}

void* byref_copy(void* arg) {
    auto* src = static_cast<Byref*>(arg);
    if (!src) return nullptr;
    Byref* fwd = src->forwarding ? src->forwarding : src;
    if ((__atomic_load_n(&fwd->flags, __ATOMIC_ACQUIRE) & kBlockRefcountMask) == 0) {
        // Stack byref: move it to the heap. Refcount 2 = one for the caller, one for the stack copy.
        auto* copy = static_cast<Byref*>(std::malloc(src->size));
        copy->isa = nullptr;
        copy->flags = src->flags | kByrefNeedsFree | 4;
        copy->forwarding = copy;
        src->forwarding = copy;
        copy->size = src->size;
        if (src->flags & kByrefHasCopyDispose) {
            auto* s2 = reinterpret_cast<ByrefCopyDispose*>(src + 1);
            auto* c2 = reinterpret_cast<ByrefCopyDispose*>(copy + 1);
            c2->keep = s2->keep;
            c2->destroy = s2->destroy;
            if (src->flags & kByrefLayoutExtended) {
                *reinterpret_cast<const char**>(c2 + 1) = *reinterpret_cast<const char* const*>(s2 + 1);
            }
            s2->keep(copy, src);
        } else {
            std::memmove(copy + 1, src + 1, src->size - sizeof(Byref));
        }
        return copy;
    }
    if (fwd->flags & kByrefNeedsFree) latching_incr(&fwd->flags);
    return fwd;
}

void byref_release(void* arg) {
    auto* b = static_cast<Byref*>(arg);
    if (!b) return;
    b = b->forwarding ? b->forwarding : b;
    if (!(b->flags & kByrefNeedsFree)) return;  // still on the stack
    if (latching_decr_is_zero(&b->flags)) {
        if (b->flags & kByrefHasCopyDispose) {
            reinterpret_cast<ByrefCopyDispose*>(b + 1)->destroy(b);
        }
        std::free(b);
    }
}

void* block_copy_impl(void* blk_raw) {
    auto* blk = static_cast<BlockLiteral*>(blk_raw);
    if (!blk) return nullptr;
    if (blk->flags & kBlockNeedsFree) {  // already on the heap: share it
        latching_incr(&blk->flags);
        return blk;
    }
    if (blk->flags & kBlockIsGlobal) return blk;
    const size_t sz = blk->descriptor ? blk->descriptor->size : sizeof(BlockLiteral);
    auto* copy = static_cast<BlockLiteral*>(std::malloc(std::max(sz, sizeof(BlockLiteral))));
    std::memmove(copy, blk, sz);
    copy->isa = darwin_NSConcreteMallocBlock;  // libclosure _Block_copy: the heap copy is a malloc block
    copy->flags &= ~(kBlockRefcountMask | kBlockDeallocating);
    copy->flags |= kBlockNeedsFree | 2;  // refcount 1
    if ((blk->flags & kBlockHasCopyDispose) && blk->descriptor && blk->descriptor->copy_helper) {
        blk->descriptor->copy_helper(copy, blk);
    }
    return copy;
}

void block_release_impl(void* blk_raw) {
    auto* blk = static_cast<BlockLiteral*>(blk_raw);
    if (!blk || (blk->flags & kBlockIsGlobal) || !(blk->flags & kBlockNeedsFree)) return;
    if (latching_decr_is_zero(&blk->flags)) {
        if ((blk->flags & kBlockHasCopyDispose) && blk->descriptor && blk->descriptor->dispose_helper) {
            blk->descriptor->dispose_helper(blk);
        }
        std::free(blk);
    }
}

// libdispatch drains an autorelease pool around the blocks it runs; objects the block autoreleases die here.
void invoke_and_release_block(void* blk_raw) {
    objc::AutoreleasePoolScope pool;
    auto* blk = static_cast<BlockLiteral*>(blk_raw);
    if (blk && blk->invoke) {
        blk->invoke(blk);
    }
    block_release_impl(blk);
}

// Dispatch objects are host ObjC objects (as on macOS, where dispatch_retain / dispatch_release are objc_retain /
// objc_release for OS objects): one reference count whichever API the game uses. Until 0.1.95 they were plain
// `new` allocations and dispatch_release did nothing, so every semaphore and every dispatch_data (one copy of each
// shader library the game loads) stayed for ever.
objc::ObjcClass* dispatch_class(const char* name, size_t size) {
    return objc::register_class(name, objc::lookup_class("NSObject"), size);
}

void* clone_block_for_async(void* blk_raw) { return block_copy_impl(blk_raw); }

// Concurrent queues grow like GCD's overcommitting root queues: when every worker is busy (e.g. a block
// that sleeps in a loop, like CP2077's controller-assignment waiter at 0x100030aa0) a new worker is
// started, up to kMaxConcurrentWorkers. A fixed pool of 4 let long-running blocks starve the rest.
constexpr size_t kMaxConcurrentWorkers = 64;

struct DispatchQueue : objc::ObjcObject {
    std::string label;
    bool serial = true;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<void*> tasks;
    bool stop = false;
    size_t idle = 0;  // workers waiting for a task (guarded by mtx)
    std::vector<std::thread> workers;

    DispatchQueue(std::string lbl, bool is_serial, size_t num_workers)
        : label(std::move(lbl)), serial(is_serial) {
        std::lock_guard lock(mtx);
        for (size_t i = 0; i < num_workers; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~DispatchQueue() {
        {
            std::lock_guard lock(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    void enqueue(void* copied_block) {
        {
            std::lock_guard lock(mtx);
            tasks.push_back(copied_block);
            if (!serial && idle < tasks.size() && workers.size() < kMaxConcurrentWorkers) {
                workers.emplace_back([this]() { worker_loop(); });
                CYP_LOGI("CYP_GCD", "Queue '%s': all %zu workers busy, started worker #%zu (pending=%zu)",
                         label.c_str(), workers.size() - 1, workers.size(), tasks.size());
            }
        }
        cv.notify_one();
    }

    void worker_loop() {
        // A worker is started by whichever thread enqueues; under the big-core affinity experiment (audit D4b) that
        // thread may be bound to the big cores, and the worker would inherit the binding without asking for it.
        reset_inherited_affinity();
        while (true) {
            void* blk = nullptr;
            {
                std::unique_lock lock(mtx);
                ++idle;
                cv.wait(lock, [this]() { return stop || !tasks.empty(); });
                --idle;
                if (stop && tasks.empty()) return;
                blk = tasks.front();
                tasks.pop_front();
            }
            invoke_and_release_block(blk);
        }
    }
};

// Stage 2 (audit D1): a FutexSemaphore (darwin_sync.hpp): signal with nobody waiting is one atomic operation, a wait
// with a free count one CAS, a signal hands its count to ONE waiter. `legacy` keeps the pre-stage-2 mutex + condition
// variable (Runtime A/B "old", or an initial value outside 0..INT32_MAX, which the futex word cannot hold).
struct DispatchSemaphore : objc::ObjcObject {
    DispatchSemaphore(long value, bool legacy_path)
        : count(value),
          fsem(legacy_path ? 0 : static_cast<int32_t>(value), SemKind::Dispatch),
          legacy(legacy_path) {}
    // Legacy path.
    std::mutex mtx;
    std::condition_variable cv;
    long count = 0;
    // Futex path.
    FutexSemaphore fsem;
    const bool legacy;
};

struct DispatchData : objc::ObjcObject {
    std::vector<uint8_t> bytes;
    void* destructor = nullptr;  // copied block the creator passed: runs once, when the data object is destroyed
    ~DispatchData() {
        if (auto* blk = static_cast<BlockLiteral*>(destructor)) {
            if (blk->invoke) blk->invoke(blk);
            block_release_impl(blk);
        }
    }
};

objc::ObjcClass* queue_class() {
    static objc::ObjcClass* cls = dispatch_class("OS_dispatch_queue", sizeof(DispatchQueue));
    return cls;
}

// Queues live for the whole run: their worker threads use the object, and libdispatch itself keeps a released queue
// alive until its blocks finished. The extra reference keeps release from ever destroying one.
DispatchQueue* make_queue(const char* label, bool is_serial, size_t num_workers) {
    auto* q = objc::make_object<DispatchQueue>(queue_class(), std::string(label ? label : "anon"), is_serial,
                                               num_workers);
    objc::retain_object(q);
    return q;
}

// Label of a dispatch object for the log: queues have one, anything else (semaphore, source, ...) is named by kind.
const char* dispatch_object_label(void* obj) {
    if (!obj) return "NULL";
    if (obj == darwin_dispatch_main_q) return "main queue";
    auto* o = static_cast<objc::ObjcObject*>(obj);
    if (o->isa == queue_class()) return static_cast<DispatchQueue*>(obj)->label.c_str();
    return "(not a queue)";
}

DispatchQueue& get_global_queue_singleton() {
    static DispatchQueue* q = make_queue("com.cyport.global", false, 4);
    return *q;
}

}  // namespace

// Global ABI symbols for Blocks and GCD main queue
extern "C" void* darwin_NSConcreteGlobalBlock[32] = {};
extern "C" void* darwin_NSConcreteStackBlock[32] = {};
extern "C" void* darwin_NSConcreteMallocBlock[32] = {};
extern "C" uint8_t darwin_dispatch_main_q[256] = {};

extern "C" void* darwin_Block_copy(void* blk) {
    return block_copy_impl(blk);
}

extern "C" void darwin_Block_release(void* blk) {
    block_release_impl(blk);
}

// Called by compiler-generated block / byref copy helpers.
extern "C" void darwin_Block_object_assign(void* dst, const void* src, int flags) {
    if (!dst) return;
    auto* out = static_cast<void**>(dst);
    void* obj = const_cast<void*>(src);
    switch (flags & (kFieldIsObject | kFieldIsBlock | kFieldIsByref | kFieldIsWeak | kByrefCaller)) {
        case kFieldIsObject:
            objc::retain_object(static_cast<objc::ObjcObject*>(obj));
            *out = obj;
            break;
        case kFieldIsBlock:
            *out = block_copy_impl(obj);
            break;
        case kFieldIsByref:
        case kFieldIsByref | kFieldIsWeak:
            *out = byref_copy(obj);
            break;
        default:  // kByrefCaller variants (inside byref keep helpers) and weak objects: plain store
            *out = obj;
            break;
    }
}

extern "C" void darwin_Block_object_dispose(const void* object, int flags) {
    void* obj = const_cast<void*>(object);
    switch (flags & (kFieldIsObject | kFieldIsBlock | kFieldIsByref | kFieldIsWeak | kByrefCaller)) {
        case kFieldIsByref:
        case kFieldIsByref | kFieldIsWeak:
            byref_release(obj);
            break;
        case kFieldIsBlock:
            block_release_impl(obj);
            break;
        case kFieldIsObject:
            objc::release_object(static_cast<objc::ObjcObject*>(obj));
            break;
        default:
            break;
    }
}

extern "C" void darwin_dispatch_once_f(std::atomic<intptr_t>* predicate, void* context, void (*fn)(void*)) {
    constexpr intptr_t kPending = 1;
    constexpr intptr_t kDone = -1;
    if (predicate->load(std::memory_order_acquire) == kDone) {
        return;
    }
    static std::mutex s_once_mtx;
    static std::condition_variable s_once_cv;
    std::unique_lock lock(s_once_mtx);
    while (predicate->load(std::memory_order_acquire) == kPending) {
        s_once_cv.wait(lock);
    }
    if (predicate->load(std::memory_order_relaxed) == kDone) {
        return;
    }
    predicate->store(kPending, std::memory_order_relaxed);
    lock.unlock();
    try {
        if (fn) fn(context);
    } catch (...) {
        lock.lock();
        predicate->store(0, std::memory_order_release);
        s_once_cv.notify_all();
        throw;
    }
    lock.lock();
    predicate->store(kDone, std::memory_order_release);
    s_once_cv.notify_all();
}

extern "C" void darwin_dispatch_once(std::atomic<intptr_t>* predicate, void* block) {
    auto* blk = static_cast<BlockLiteral*>(block);
    darwin_dispatch_once_f(predicate, blk, [](void* ctx) {
        auto* b = static_cast<BlockLiteral*>(ctx);
        if (b && b->invoke) b->invoke(b);
    });
}

namespace {

// Global queue identifiers: QoS classes (USER_INTERACTIVE 0x21, USER_INITIATED 0x19, DEFAULT 0x15, UTILITY 0x11,
// BACKGROUND 0x09, UNSPECIFIED 0) and the legacy priorities (HIGH 2, DEFAULT 0, LOW -2, BACKGROUND INT16_MIN).
const char* global_queue_identifier_name(long identifier, unsigned* slot) {
    switch (identifier) {
        case 0x21: *slot = 0; return "QOS_CLASS_USER_INTERACTIVE";
        case 0x19: *slot = 1; return "QOS_CLASS_USER_INITIATED";
        case 0x15: *slot = 2; return "QOS_CLASS_DEFAULT";
        case 0x11: *slot = 3; return "QOS_CLASS_UTILITY";
        case 0x09: *slot = 4; return "QOS_CLASS_BACKGROUND";
        case 0: *slot = 5; return "DEFAULT (QOS_CLASS_UNSPECIFIED / PRIORITY_DEFAULT)";
        case 2: *slot = 6; return "DISPATCH_QUEUE_PRIORITY_HIGH";
        case -2: *slot = 7; return "DISPATCH_QUEUE_PRIORITY_LOW";
        case -32768: *slot = 8; return "DISPATCH_QUEUE_PRIORITY_BACKGROUND";
        default: *slot = 9; return "unknown";
    }
}

std::atomic<uint32_t> g_global_queue_ids_logged{0};
std::atomic<uint32_t> g_global_queue_unknown_logs{0};
std::atomic<uint32_t> g_set_target_logs{0};

}  // namespace

// Every identifier maps to the one shared concurrent pool (no per-QoS pools or thread priorities yet); each distinct
// identifier is logged once with its call site so the game's use of priorities is known.
extern "C" void* darwin_dispatch_get_global_queue(long identifier, unsigned long flags) {
    unsigned slot = 0;
    const char* name = global_queue_identifier_name(identifier, &slot);
    const uint32_t bit = 1u << slot;
    const bool first = (g_global_queue_ids_logged.load(std::memory_order_relaxed) & bit) == 0 &&
                       (g_global_queue_ids_logged.fetch_or(bit, std::memory_order_relaxed) & bit) == 0;
    if (first || (slot == 9 && g_global_queue_unknown_logs.fetch_add(1, std::memory_order_relaxed) < 8)) {
        CYP_LOGI("CYP_GCD", "dispatch_get_global_queue(identifier=%ld %s, flags=0x%lx) caller=%p -> shared pool "
                 "(first use of this identifier)", identifier, name, flags, __builtin_return_address(0));
    }
    return &get_global_queue_singleton();
}

extern "C" void* darwin_dispatch_queue_create(const char* label, void* attr) {
    bool is_serial = (attr == nullptr);
    return make_queue(label, is_serial, is_serial ? 1 : 2);
}

// Not implemented: a queue keeps running on its own workers whatever its target. Logged (first 16) so it is known
// what the game re-targets and to which queue.
extern "C" void darwin_dispatch_set_target_queue(void* obj, void* target) {
    if (g_set_target_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
        CYP_LOGW("CYP_GCD", "dispatch_set_target_queue(%p '%s' -> %p '%s') caller=%p: ignored (first 16 logged)", obj,
                 dispatch_object_label(obj), target,
                 target == &get_global_queue_singleton() ? "global pool" : dispatch_object_label(target),
                 __builtin_return_address(0));
    }
}

// The main queue is serial and runs on the main thread: blocks wait here until the main run loop pumps
// (frameworks tick_run_loop_timers: -nextEventMatchingMask:…, -runMode:beforeDate:, NSApp run). Before 0.1.18
// they ran concurrently on the global pool, off the main thread (CP2077's -assignControllerToPlayers among them).
namespace {
std::mutex g_main_q_mtx;
std::deque<void*> g_main_q_tasks;
// Set by frameworks (NSApp run waits on a wake-up instead of polling every 4 ms, audit 5 Ch6 in 0.1.192).
std::atomic<void (*)()> g_main_q_waker{nullptr};
}  // namespace

extern "C" void darwin_dispatch_set_main_queue_waker(void (*waker)()) {
    g_main_q_waker.store(waker, std::memory_order_release);
}

extern "C" void darwin_dispatch_drain_main_queue() {
    std::deque<void*> batch;
    {
        std::lock_guard lock(g_main_q_mtx);
        if (g_main_q_tasks.empty()) return;
        batch.swap(g_main_q_tasks);
    }
    static std::atomic<uint32_t> s_logs{0};
    for (void* blk : batch) {
        const bool log = s_logs.fetch_add(1, std::memory_order_relaxed) < 32;
        void* inv = reinterpret_cast<void*>(static_cast<BlockLiteral*>(blk)->invoke);
        if (log) CYP_LOGI("CYP_GCD", "main queue: run block invoke=%p", inv);
        invoke_and_release_block(blk);
        if (log) CYP_LOGI("CYP_GCD", "main queue: block invoke=%p done", inv);
    }
}

extern "C" void darwin_dispatch_async(void* queue_raw, void* block) {
    if (queue_raw == darwin_dispatch_main_q) {
        static std::atomic<uint32_t> s_logs{0};
        if (s_logs.fetch_add(1, std::memory_order_relaxed) < 32 && block) {
            CYP_LOGI("CYP_GCD", "dispatch_async(main queue): block invoke=%p",
                     reinterpret_cast<void*>(static_cast<BlockLiteral*>(block)->invoke));
        }
        void* copy = clone_block_for_async(block);
        {
            std::lock_guard lock(g_main_q_mtx);
            g_main_q_tasks.push_back(copy);
        }
        if (auto wake = g_main_q_waker.load(std::memory_order_acquire)) wake();
        return;
    }
    DispatchQueue* q = queue_raw ? static_cast<DispatchQueue*>(queue_raw) : &get_global_queue_singleton();
    q->enqueue(clone_block_for_async(block));
}

extern "C" void darwin_dispatch_release(void* obj) {
    // Global queues ignore retain / release in libdispatch.
    if (!obj || obj == darwin_dispatch_main_q || obj == &get_global_queue_singleton()) return;
    // Host object header: semaphores and data objects are destroyed with their last reference, queues never are
    // (make_queue). Anything that is not a host object is ignored by release_object.
    objc::release_object(static_cast<objc::ObjcObject*>(obj));
}

extern "C" void* darwin_dispatch_semaphore_create(long value) {
    static objc::ObjcClass* cls = dispatch_class("OS_dispatch_semaphore", sizeof(DispatchSemaphore));
    log_sync_mode_once();
    bool legacy = legacy_sync();
    if (!legacy && (value < 0 || value > INT32_MAX)) {
        static std::atomic<uint32_t> s_logs{0};
        if (s_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            CYP_LOGW("CYP_GCD", "dispatch_semaphore_create(%ld) caller=%p: value outside 0..INT32_MAX (libdispatch "
                     "returns NULL for a negative one); this semaphore keeps the pre-stage-2 mutex path (first 8 "
                     "logged)", value, __builtin_return_address(0));
        }
        legacy = true;
    }
    return objc::make_object<DispatchSemaphore>(cls, value, legacy);
}

// libdispatch: non-zero when a thread was woken. The legacy path always answered 1.
extern "C" long darwin_dispatch_semaphore_signal(void* sem_raw) {
    auto* s = static_cast<DispatchSemaphore*>(sem_raw);
    if (!s) return 0;
    if (!s->legacy) return s->fsem.signal() ? 1 : 0;
    {
        std::lock_guard lock(s->mtx);
        ++s->count;
    }
    s->cv.notify_one();
    return 1;
}

// Blocking dispatch_semaphore_wait calls (count was 0 on entry) and the time spent blocked: the Metal
// frames-in-flight pattern waits here for a completion handler, so this shows CPU time lost waiting on the GPU.
static std::atomic<uint64_t> g_sem_blocked_waits{0}, g_sem_blocked_ns{0};
extern "C" void darwin_dispatch_semaphore_stats(uint64_t* blocked_waits, uint64_t* blocked_ns) {
    if (blocked_waits) *blocked_waits = g_sem_blocked_waits.load(std::memory_order_relaxed);
    if (blocked_ns) *blocked_ns = g_sem_blocked_ns.load(std::memory_order_relaxed);
}

namespace {

constexpr long kKernOperationTimedOut = 49;  // what libdispatch's dispatch_semaphore_wait returns on a timeout

// A dispatch_time_t is an absolute deadline (libdispatch _dispatch_time_to_clock_and_value): bit 63 clear = uptime
// clock in mach_absolute_time units (ns here, timebase 1/1); bits 63..62 = 11 = wall clock, -value ns since the
// epoch (DISPATCH_WALLTIME_NOW = ~1 is "now"); bits 63..62 = 10 = continuous clock (counts sleep), low 62 bits.
// Until phase 1 the value was taken as a relative timeout, so dispatch_time(NOW, 5 ms) waited ~days.
// Returns the time left until the deadline (<= 0: passed). Not for DISPATCH_TIME_NOW / FOREVER.
int64_t dispatch_timeout_remaining_ns(uint64_t timeout, const void* caller) {
    int64_t remaining_ns = 0;
    const char* clock_name = "uptime";
    if (static_cast<int64_t>(timeout) >= 0) {
        remaining_ns = static_cast<int64_t>(timeout - darwin_mach_absolute_time());
    } else if (timeout & (1ULL << 62)) {
        clock_name = "wall";
        timespec now{};
        clock_gettime(CLOCK_REALTIME, &now);
        const int64_t now_ns = static_cast<int64_t>(now.tv_sec) * 1000000000LL + now.tv_nsec;
        const int64_t deadline_ns = timeout == ~1ULL ? now_ns : -static_cast<int64_t>(timeout);
        remaining_ns = deadline_ns - now_ns;
    } else {
        clock_name = "continuous";
        timespec now{};
        clock_gettime(CLOCK_BOOTTIME, &now);
        const uint64_t now_ns = static_cast<uint64_t>(now.tv_sec) * 1000000000ULL + static_cast<uint64_t>(now.tv_nsec);
        remaining_ns = static_cast<int64_t>((timeout & ~(1ULL << 63)) - now_ns);
    }
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
        CYP_LOGI("CYP_GCD", "dispatch_semaphore_wait(timeout=0x%llx: %s clock, %.3f ms from now) caller=%p (first 8 "
                 "timed waits logged)", static_cast<unsigned long long>(timeout), clock_name,
                 static_cast<double>(remaining_ns) / 1e6, caller);
    }
    return remaining_ns;
}

// The pre-stage-2 wait (Runtime A/B "old"), unchanged: one mutex per semaphore, a condition variable, and a free
// count that any thread may take (no handoff). Answers 1 on a timeout.
long legacy_dispatch_semaphore_wait(DispatchSemaphore* s, uint64_t timeout, const void* caller) {
    std::unique_lock lock(s->mtx);
    if (timeout == ~0ULL /* DISPATCH_TIME_FOREVER */) {
        if (s->count <= 0) {
            const auto t0 = std::chrono::steady_clock::now();
            s->cv.wait(lock, [s]() { return s->count > 0; });
            g_sem_blocked_waits.fetch_add(1, std::memory_order_relaxed);
            g_sem_blocked_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0).count()),
                                       std::memory_order_relaxed);
        }
        --s->count;
        return 0;
    }
    if (timeout == 0 /* DISPATCH_TIME_NOW */) {
        if (s->count > 0) {
            --s->count;
            return 0;
        }
        return 1;
    }
    const int64_t remaining_ns = dispatch_timeout_remaining_ns(timeout, caller);
    if (remaining_ns <= 0) {  // deadline already passed: take a free count or time out at once
        if (s->count > 0) {
            --s->count;
            return 0;
        }
        return 1;
    }
    constexpr int64_t kMaxWaitNs = 365LL * 24 * 3600 * 1000000000LL;  // keeps now() + remaining from overflowing
    auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(std::min(remaining_ns, kMaxWaitNs));
    if (s->cv.wait_until(lock, deadline, [s]() { return s->count > 0; })) {
        --s->count;
        return 0;
    }
    return 1;
}

}  // namespace

extern "C" long darwin_dispatch_semaphore_wait(void* sem_raw, uint64_t timeout) {
    auto* s = static_cast<DispatchSemaphore*>(sem_raw);
    if (!s) return 0;
    if (s->legacy) return legacy_dispatch_semaphore_wait(s, timeout, __builtin_return_address(0));
    if (timeout == ~0ULL /* DISPATCH_TIME_FOREVER */) {
        if (!s->fsem.try_wait()) {
            const auto t0 = std::chrono::steady_clock::now();
            s->fsem.wait();
            g_sem_blocked_waits.fetch_add(1, std::memory_order_relaxed);
            g_sem_blocked_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0).count()),
                                       std::memory_order_relaxed);
        }
        return 0;
    }
    if (timeout == 0 /* DISPATCH_TIME_NOW */) return s->fsem.try_wait() ? 0 : kKernOperationTimedOut;
    const int64_t remaining_ns = dispatch_timeout_remaining_ns(timeout, __builtin_return_address(0));
    // remaining_ns <= 0: a try_wait. The deadline becomes a CLOCK_MONOTONIC one, as the legacy path's steady_clock.
    return s->fsem.wait_for_ns(remaining_ns) ? 0 : kKernOperationTimedOut;
}

extern "C" void* darwin_dispatch_data_create(
    const void* buffer,
    size_t size,
    void* /*queue*/,
    void* destructor) {
    static objc::ObjcClass* cls = dispatch_class("OS_dispatch_data", sizeof(DispatchData));
    auto* d = objc::make_object<DispatchData>(cls);
    if (buffer && size > 0) {
        const auto* p = static_cast<const uint8_t*>(buffer);
        d->bytes.assign(p, p + size);
    }
    // DISPATCH_DATA_DESTRUCTOR_DEFAULT is NULL (libdispatch copies the buffer, as done above). Any other value is a
    // block that frees the creator's buffer when the data object dies; it was never called before 0.1.96, which
    // leaked that buffer as well.
    if (destructor) {
        d->destructor = block_copy_impl(destructor);
        static std::atomic<uint32_t> s_logs{0};
        if (s_logs.fetch_add(1, std::memory_order_relaxed) < 4) {
            CYP_LOGI("CYP_GCD", "dispatch_data_create(%zu bytes) with a destructor block %p: it runs when the data "
                     "object is released", size, destructor);
        }
    }
    return d;
}

// Contents of a dispatch_data object (Metal newLibraryWithData:). False when `data` is not one of ours.
extern "C" bool darwin_dispatch_data_get(void* data, const uint8_t** out_bytes, size_t* out_size) {
    static objc::ObjcClass* cls = dispatch_class("OS_dispatch_data", sizeof(DispatchData));
    auto* d = static_cast<DispatchData*>(data);
    if (!d || d->isa != cls) return false;
    if (out_bytes) *out_bytes = d->bytes.data();
    if (out_size) *out_size = d->bytes.size();
    return true;
}

}  // namespace cyport::darwin
