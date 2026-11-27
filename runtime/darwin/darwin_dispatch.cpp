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
#include <vector>

#include <algorithm>

#include "../core/logger.hpp"
#include "../objc/objc_runtime.hpp"

namespace cyport::darwin {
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

struct DispatchSemaphore : objc::ObjcObject {
    std::mutex mtx;
    std::condition_variable cv;
    long count = 0;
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

// Queues live for the whole run: their worker threads use the object, and libdispatch itself keeps a released queue
// alive until its blocks finished. The extra reference keeps release from ever destroying one.
DispatchQueue* make_queue(const char* label, bool is_serial, size_t num_workers) {
    static objc::ObjcClass* cls = dispatch_class("OS_dispatch_queue", sizeof(DispatchQueue));
    auto* q = objc::make_object<DispatchQueue>(cls, std::string(label ? label : "anon"), is_serial, num_workers);
    objc::retain_object(q);
    return q;
}

DispatchQueue& get_global_queue_singleton() {
    static DispatchQueue* q = make_queue("com.cyport.global", false, 4);
    return *q;
}

}  // namespace

// Global ABI symbols for Blocks and GCD main queue
extern "C" void* darwin_NSConcreteGlobalBlock[32] = {};
extern "C" void* darwin_NSConcreteStackBlock[32] = {};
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

extern "C" void* darwin_dispatch_get_global_queue(long /*identifier*/, unsigned long /*flags*/) {
    return &get_global_queue_singleton();
}

extern "C" void* darwin_dispatch_queue_create(const char* label, void* attr) {
    bool is_serial = (attr == nullptr);
    return make_queue(label, is_serial, is_serial ? 1 : 2);
}

extern "C" void darwin_dispatch_set_target_queue(void* /*obj*/, void* /*target*/) {}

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
    auto* s = objc::make_object<DispatchSemaphore>(cls);
    s->count = value;
    return s;
}

extern "C" long darwin_dispatch_semaphore_signal(void* sem_raw) {
    auto* s = static_cast<DispatchSemaphore*>(sem_raw);
    if (!s) return 0;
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

extern "C" long darwin_dispatch_semaphore_wait(void* sem_raw, uint64_t timeout) {
    auto* s = static_cast<DispatchSemaphore*>(sem_raw);
    if (!s) return 0;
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
    auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout);
    if (s->cv.wait_until(lock, deadline, [s]() { return s->count > 0; })) {
        --s->count;
        return 0;
    }
    return 1;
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
