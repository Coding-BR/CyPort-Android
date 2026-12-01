#include "objc_runtime.hpp"

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "../core/logger.hpp"

// Fallback IMP for unimplemented selectors (assembly below): logs, then returns nil / 0 in x0, x1 and d0-d3.
extern "C" void cyp_objc_unimplemented_sel();
// Host libc++abi (the game's C++ frames already use it as ___gxx_personality_v0).
extern "C" int __gxx_personality_v0(int, int, uint64_t, void*, void*);
extern "C" void* __cxa_begin_catch(void* exception_object);
extern "C" void __cxa_end_catch();

// --- objc_msgSend method cache ------------------------------------------------------------------------------------
// Until 0.1.78 every objc_msgSend (metal-cpp sends ~15-25k per frame from the game's render threads) took the global
// g_objc_mtx, did two hash lookups on the receiver and built a std::string from the selector for every class level it
// searched (a heap allocation for selectors longer than 22 characters). Now a global open-addressing cache maps
// (isa, SEL pointer) -> IMP. cyp_objc_msgSend probes it in assembly without locks or register spills; a miss takes the
// C++ slow path (cyp_objc_lookup_imp), which searches the class tables by selector NAME (so selectors that were not
// interned still resolve correctly) and inserts the result.
//
// Concurrency: entries are filled in place, only into empty slots, and never change afterwards: the writer stores
// sel and imp, then publishes isa with a release store; readers load isa with acquire. A grown table is a fresh copy
// published through cyp_objc_imp_cache. Method registration (startup, lazily registered classes) drops the whole
// table (pointer set to null, the next miss builds a new one). Old tables are never freed: a reader may still be
// probing one; they are small and only replaced when the cache grows or methods change.
namespace cyport::objc {
struct ImpCacheEntry {
    std::atomic<uintptr_t> isa;  // 0 = empty slot
    std::atomic<uintptr_t> sel;
    std::atomic<uintptr_t> imp;
    uintptr_t pad;
};
struct ImpCache {
    uint64_t mask;   // capacity - 1 (capacity is a power of two)
    uint64_t shift;  // 64 - log2(capacity): slot = ((isa ^ (sel << 7)) * kImpHashMul) >> shift
    uint64_t mul;    // kImpHashMul (read by the assembly probe)
    uint64_t count;  // filled slots (guarded by g_imp_cache_mtx)
    ImpCacheEntry entries[1];
};
static_assert(sizeof(ImpCacheEntry) == 32, "cyp_objc_msgSend indexes entries with lsl #5");
static_assert(offsetof(ImpCache, entries) == 32, "cyp_objc_msgSend expects the entries at +32");
}  // namespace cyport::objc

extern "C" __attribute__((visibility("hidden"))) std::atomic<cyport::objc::ImpCache*> cyp_objc_imp_cache{nullptr};

namespace cyport::objc {
namespace {

constexpr const char* kTag = "CYP_OBJC";
constexpr uint64_t kHostObjMagic = 0x4D32444F424A4331ULL;  // "CypOBJC1"
constexpr uint64_t kImpHashMul = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kImpCacheMinCapacity = 1024;

// 32 bytes in front of every host object: with calloc's 16-byte alignment the object itself is 16-byte aligned, as
// on Darwin (the 24-byte header before 0.1.96 put objects at 8 mod 16).
struct HostObjHeader {
    uint64_t magic;
    std::atomic<int32_t> refcount;
    void (*dtor)(ObjcObject*);
    ObjcClass* cls;  // class at allocation time (object accounting, autorelease policy)
};
static_assert(sizeof(HostObjHeader) == 32, "host objects must stay 16-byte aligned");

std::mutex g_objc_mtx;  // classes, selectors, method tables, associated objects
std::unordered_map<std::string, ObjcClass*, SelNameHash, std::equal_to<>> g_classes;
std::unordered_map<std::string, SEL, SelNameHash, std::equal_to<>> g_selectors;
std::unordered_map<void*, std::unordered_map<const void*, void*>> g_assoc_objects;
// Raw guest class / metaclass pointer -> host class. Written only while an image's ObjC metadata is registered.
std::shared_mutex g_raw_mtx;
std::unordered_map<const void*, ObjcClass*> g_raw_class_map;
void* g_empty_cache[2] = {nullptr, nullptr};

ObjcClass* g_ns_object_class = nullptr;
ObjcClass* g_ns_object_meta = nullptr;

std::mutex g_imp_cache_mtx;  // cache writers (insert, grow, invalidate)
std::vector<ImpCache*> g_imp_cache_retired;  // replaced tables (kept alive: readers may still probe them)
std::atomic<uint64_t> g_imp_slow_lookups{0};
std::atomic<uint64_t> g_imp_invalidations{0};
std::atomic<uint64_t> g_imp_epoch{0};  // bumped by every invalidation (under g_imp_cache_mtx)
// objc_msgSendSuper2 lookups (runtime audit O4): same table layout and rules as cyp_objc_imp_cache, keyed by
// (ObjcSuper::super_class as the game passes it, SEL). Dropped together with the objc_msgSend cache, and filled only
// on the new paths (see set_legacy_paths). Small first table: every invalidation retires the current one.
std::atomic<ImpCache*> g_super_cache{nullptr};
constexpr uint64_t kSuperCacheMinCapacity = 64;

// --- A/B switch (set_legacy_paths, runtime audit O4 / O10) ---
// Read on every hot path, so it sits alone on its cache line: the counters written next to it in .bss would
// otherwise keep invalidating the line that every thread reads.
struct alignas(64) LegacyPathsFlag {
    std::atomic<bool> on{false};
};
LegacyPathsFlag g_legacy_paths;
std::atomic<bool> g_legacy_paths_set{false};  // set_legacy_paths was called (register_objc_runtime stays quiet)
inline bool legacy() { return g_legacy_paths.on.load(std::memory_order_relaxed); }

// The main executable's mapping (register_macho_objc_metadata): host address - slide = game vm address.
std::atomic<uintptr_t> g_main_span_start{0}, g_main_span_end{0};
std::atomic<intptr_t> g_main_slide{0};

// Game vm address of a host address inside the main executable, 0 outside it.
uint64_t game_vm_of(const void* p) {
    const auto u = reinterpret_cast<uintptr_t>(p);
    const uintptr_t lo = g_main_span_start.load(std::memory_order_relaxed);
    const uintptr_t hi = g_main_span_end.load(std::memory_order_relaxed);
    if (!lo || u < lo || u >= hi) return 0;
    return static_cast<uint64_t>(static_cast<intptr_t>(u) - g_main_slide.load(std::memory_order_relaxed));
}

// "tid 'name'" of the calling thread, for log lines.
struct ThreadLabel {
    char text[48];
    ThreadLabel() {
        char name[32] = "?";
        pthread_getname_np(pthread_self(), name, sizeof(name));
        std::snprintf(text, sizeof(text), "%d '%s'", static_cast<int>(gettid()), name);
    }
};

// Autorelease checkpoint statistics (log_object_stats).
std::atomic<uint64_t> g_ckpt_hits{0}, g_ckpt_drained{0}, g_ckpt_with_pool{0};

// --- Raw guest class -> host class without a lock (runtime audit O4) ---
// normalize_class runs on every alloc, -class, isKindOfClass and slow lookup. Under g_raw_mtx each call did two atomic
// read-modify-writes on the shared_mutex's one cache line, which every game thread shares (about 6000
// NSAutoreleasePool alloc + release pairs per frame alone, each normalizing twice). The map only changes while an
// image's ObjC metadata is registered, so it is mirrored into an open-addressing table that readers probe without a
// lock, like the objc_msgSend cache: a slot is filled once (value first, then the key with a release store; a key that
// is set again only gets a new value), a grown table is a fresh copy published with a release store, and replaced
// tables are never freed (a reader may still be probing one; with doubling growth they add up to less than the live
// table). Writers hold g_raw_mtx exclusively and update g_raw_class_map in the same critical section, so the legacy
// path (which keeps reading the std::unordered_map) and this table always agree.
constexpr uint64_t kRawMapMinCapacity = 1024;
struct RawMapEntry {
    std::atomic<uintptr_t> key;  // raw class / metaclass pointer, 0 = empty slot
    std::atomic<ObjcClass*> value;
};
struct RawMap {
    uint64_t mask;   // capacity - 1 (a power of two)
    uint64_t shift;  // 64 - log2(capacity)
    uint64_t count;  // filled slots (written under g_raw_mtx only)
    RawMapEntry entries[1];
};
std::atomic<RawMap*> g_raw_map{nullptr};
std::vector<RawMap*> g_raw_map_retired;  // replaced tables, kept alive for readers (written under g_raw_mtx)

uint64_t raw_map_slot(const RawMap* m, uintptr_t key) { return ((key >> 3) * kImpHashMul) >> m->shift; }

void raw_map_put(RawMap* m, uintptr_t key, ObjcClass* value) {
    for (uint64_t i = raw_map_slot(m, key);; i = (i + 1) & m->mask) {
        RawMapEntry& e = m->entries[i];
        const uintptr_t k = e.key.load(std::memory_order_relaxed);
        if (k == key) {
            e.value.store(value, std::memory_order_release);
            return;
        }
        if (k == 0) {
            e.value.store(value, std::memory_order_relaxed);
            e.key.store(key, std::memory_order_release);
            ++m->count;
            return;
        }
    }
}

// Caller holds g_raw_mtx exclusively (and writes g_raw_class_map in the same critical section).
void raw_map_set_locked(const void* raw, ObjcClass* host) {
    const auto key = reinterpret_cast<uintptr_t>(raw);
    if (key == 0) return;
    RawMap* m = g_raw_map.load(std::memory_order_relaxed);
    if (!m || (m->count + 1) * 2 > m->mask + 1) {
        // Grow (or create) at load factor 1/2, so a probe always meets an empty slot quickly.
        const uint64_t cap = m ? (m->mask + 1) * 2 : kRawMapMinCapacity;
        uint32_t bits = 0;
        while ((1ULL << bits) < cap) ++bits;
        auto* n = static_cast<RawMap*>(
            std::calloc(1, offsetof(RawMap, entries) + sizeof(RawMapEntry) * (1ULL << bits)));
        if (!n) {
            // A missing entry would silently turn a guest class into a bogus host class: stop here, as alloc_object does.
            CYP_LOGE(kTag, "calloc failed for the raw class map (%llu slots)", static_cast<unsigned long long>(cap));
            std::abort();
        }
        n->mask = (1ULL << bits) - 1;
        n->shift = 64 - bits;
        if (m) {
            for (uint64_t i = 0; i <= m->mask; ++i) {
                const uintptr_t k = m->entries[i].key.load(std::memory_order_relaxed);
                if (k) raw_map_put(n, k, m->entries[i].value.load(std::memory_order_relaxed));
            }
            g_raw_map_retired.push_back(m);
        }
        g_raw_map.store(n, std::memory_order_release);
        m = n;
    }
    raw_map_put(m, key, host);
}

// Host class of a raw guest class / metaclass pointer; nullptr when `p` is none (a host class, an object, nil).
ObjcClass* raw_map_find(const void* p) {
    const RawMap* m = g_raw_map.load(std::memory_order_acquire);
    if (!m || !p) return nullptr;
    const auto key = reinterpret_cast<uintptr_t>(p);
    for (uint64_t i = raw_map_slot(m, key);; i = (i + 1) & m->mask) {
        const RawMapEntry& e = m->entries[i];
        const uintptr_t k = e.key.load(std::memory_order_acquire);
        if (k == key) return e.value.load(std::memory_order_acquire);
        if (k == 0) return nullptr;
    }
}

ObjcClass* normalize_class(void* ptr) {
    if (!ptr) return nullptr;
    if (!legacy()) {
        ObjcClass* host = raw_map_find(ptr);
        return host ? host : static_cast<ObjcClass*>(ptr);
    }
    std::shared_lock lock(g_raw_mtx);
    auto it = g_raw_class_map.find(ptr);
    if (it != g_raw_class_map.end()) return it->second;
    return static_cast<ObjcClass*>(ptr);
}

// Superclass link read without g_objc_mtx (isKindOfClass on the new paths). The links are written only while an
// image's metadata is registered (register_macho_objc_metadata stores them with release), never torn on AArch64.
ObjcClass* superclass_of(const ObjcClass* c) { return __atomic_load_n(&c->superclass, __ATOMIC_ACQUIRE); }

// --- Per-thread statistics (runtime audit O4) ---
// The object and autorelease counters were shared atomics: every alloc and release did two read-modify-writes on its
// class's cache line (ObjcClass::live / created: the same line for every NSAutoreleasePool of every thread), every
// pool push, autorelease and pool release one more on a g_ar_* counter. On the new paths each thread adds to its own
// block instead (still an atomic add, but on a line no other thread writes, so it costs a few cycles and no cache-line
// transfer) and log_object_stats sums the blocks. Blocks are never freed: they stay on g_stats_all, which the logger
// walks without a lock, and the block of an exited thread goes to the next new thread, which keeps adding to the same
// totals. An update that arrives after the owner gave its block back (a later thread-exit destructor releasing an
// object) is still an atomic add, so two writers on one block lose nothing.
enum StatId : unsigned {
    kStArAdded,       // autoreleases that went into a pool (g_ar_added on the legacy paths)
    kStArReleased,    // objects released by pool pops / checkpoint (g_ar_released)
    kStArNoPool,      // autoreleases on a thread with no pool open (g_ar_no_pool)
    kStArPushes,      // pools pushed (g_ar_pushes)
    kStArIgnored,     // autoreleases ignored, class not pool-managed (g_ar_ignored)
    kStPoolReused,    // NSAutoreleasePool objects taken from the thread's free list
    kStPoolFresh,     // NSAutoreleasePool objects calloc'ed (free list empty)
    kStSuperHits,     // objc_msgSendSuper2 lookups answered by g_super_cache
    kStSuperMisses,   // objc_msgSendSuper2 lookups under g_objc_mtx
    kStKindOf,        // -isKindOfClass: / objc_opt_isKindOfClass on the lock-free path
    kStRvElided,      // objc_retainAutoreleasedReturnValue / claim took the callee's reference: no pool, no retain
    kStRvNotManaged,  // objc_autoreleaseReturnValue of a class that is not pool-managed (no hand-off, see below)
    kStRvOutside,     // objc_autoreleaseReturnValue returning outside the game image (our C++ called the method)
    kStRvNoMarker,    // objc_autoreleaseReturnValue whose caller has no `mov x29, x29` after the call
    kStRvStale,       // a hand-off that the next call did not claim (given to the pool instead)
    kStCount
};
struct ClassStats {
    std::atomic<int64_t> live{0};
    std::atomic<uint64_t> created{0};
    std::atomic<uint64_t> ignored{0};
};
constexpr uint32_t kClassStatsChunk = 128;   // classes per chunk (3 KiB, allocated when the thread first counts one)
constexpr uint32_t kClassStatsChunks = 128;  // index limit 16384; a class past it keeps its shared atomics
// Cache-line aligned, like the blocks: two threads' allocations never share a line.
struct alignas(64) ClassStatsChunk {
    ClassStats c[kClassStatsChunk];
};
struct alignas(64) ThreadStats {
    std::atomic<uint64_t> n[kStCount]{};
    std::atomic<ClassStatsChunk*> chunks[kClassStatsChunks]{};
    ThreadStats* next_all = nullptr;   // registry link, set before the block is published on g_stats_all
    ThreadStats* next_free = nullptr;  // free-list link (g_stats_mtx)
};
std::atomic<ThreadStats*> g_stats_all{nullptr};
std::mutex g_stats_mtx;               // the free list below
ThreadStats* g_stats_free = nullptr;  // blocks of exited threads
std::atomic<uint32_t> g_next_stats_index{1};  // next ObjcClass::stats_index (0 = none)
thread_local ThreadStats* t_stats = nullptr;  // trivially destructible: still valid during thread-exit destructors

void note_thread_stats_attached();  // defined with PoolTls: its destructor gives the block back at thread exit

ThreadStats* attach_thread_stats() {
    ThreadStats* s = nullptr;
    {
        std::lock_guard lock(g_stats_mtx);
        s = g_stats_free;
        if (s) {
            g_stats_free = s->next_free;
            s->next_free = nullptr;
        }
    }
    if (!s) {
        s = new ThreadStats();
        ThreadStats* head = g_stats_all.load(std::memory_order_relaxed);
        do {
            s->next_all = head;
        } while (!g_stats_all.compare_exchange_weak(head, s, std::memory_order_release, std::memory_order_relaxed));
    }
    t_stats = s;
    note_thread_stats_attached();
    return s;
}

// Thread exit: the block goes to the free list. t_stats keeps pointing at it (see above: late adds stay exact).
void detach_thread_stats() {
    ThreadStats* s = t_stats;
    if (!s) return;
    std::lock_guard lock(g_stats_mtx);
    s->next_free = g_stats_free;
    g_stats_free = s;
}

inline ThreadStats* thread_stats() {
    ThreadStats* s = t_stats;
    return s ? s : attach_thread_stats();
}
inline void stat_add(StatId id, uint64_t v = 1) { thread_stats()->n[id].fetch_add(v, std::memory_order_relaxed); }
// The shared counter on the legacy paths, the thread's block otherwise.
inline void count_event(StatId id, std::atomic<uint64_t>& shared, uint64_t v = 1) {
    if (legacy()) {
        shared.fetch_add(v, std::memory_order_relaxed);
    } else {
        stat_add(id, v);
    }
}
uint64_t stat_total(StatId id) {
    uint64_t sum = 0;
    for (const ThreadStats* s = g_stats_all.load(std::memory_order_acquire); s; s = s->next_all) {
        sum += s->n[id].load(std::memory_order_relaxed);
    }
    return sum;
}

// The calling thread's counters of `cls`, nullptr when the class has no index (it then uses its shared atomics).
ClassStats* class_stats(const ObjcClass* cls) {
    const uint32_t idx = cls->stats_index;
    if (idx == 0 || idx >= kClassStatsChunk * kClassStatsChunks) return nullptr;
    std::atomic<ClassStatsChunk*>& slot = thread_stats()->chunks[idx / kClassStatsChunk];
    ClassStatsChunk* chunk = slot.load(std::memory_order_acquire);
    if (!chunk) {
        // Normally only the owner writes here; the CAS covers a late writer on a block handed to a new thread.
        auto* fresh = new ClassStatsChunk();
        if (slot.compare_exchange_strong(chunk, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
            chunk = fresh;
        } else {
            delete fresh;
        }
    }
    return &chunk->c[idx % kClassStatsChunk];
}

void count_object_created(ObjcClass* cls) {
    if (!legacy()) {
        if (ClassStats* cs = class_stats(cls)) {
            cs->live.fetch_add(1, std::memory_order_relaxed);
            cs->created.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    cls->live.fetch_add(1, std::memory_order_relaxed);
    cls->created.fetch_add(1, std::memory_order_relaxed);
}
void count_object_freed(ObjcClass* cls) {
    if (!legacy()) {
        if (ClassStats* cs = class_stats(cls)) {
            cs->live.fetch_sub(1, std::memory_order_relaxed);
            return;
        }
    }
    cls->live.fetch_sub(1, std::memory_order_relaxed);
}
void count_autorelease_ignored(ObjcClass* cls) {
    if (!legacy()) {
        if (ClassStats* cs = class_stats(cls)) {
            cs->ignored.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    cls->autorelease_ignored.fetch_add(1, std::memory_order_relaxed);
}

uint64_t imp_slot(const ImpCache* c, uintptr_t isa, uintptr_t sel) {
    return ((isa ^ (sel << 7)) * kImpHashMul) >> c->shift;
}

ImpCache* new_imp_cache(uint64_t capacity) {
    uint32_t bits = 0;
    while ((1ULL << bits) < capacity) ++bits;
    const size_t bytes = offsetof(ImpCache, entries) + sizeof(ImpCacheEntry) * (1ULL << bits);
    auto* c = static_cast<ImpCache*>(std::calloc(1, bytes));
    if (!c) return nullptr;
    c->mask = (1ULL << bits) - 1;
    c->shift = 64 - bits;
    c->mul = kImpHashMul;
    c->count = 0;
    return c;
}

// Caller holds g_imp_cache_mtx.
void imp_cache_put_locked(ImpCache* c, uintptr_t isa, uintptr_t sel, uintptr_t imp) {
    for (uint64_t i = imp_slot(c, isa, sel);; i = (i + 1) & c->mask) {
        ImpCacheEntry& e = c->entries[i];
        const uintptr_t k = e.isa.load(std::memory_order_relaxed);
        if (k == 0) {
            e.sel.store(sel, std::memory_order_relaxed);
            e.imp.store(imp, std::memory_order_relaxed);
            e.isa.store(isa, std::memory_order_release);
            ++c->count;
            return;
        }
        if (k == isa && e.sel.load(std::memory_order_relaxed) == sel) return;  // raced with another inserter
    }
}

// `epoch` is g_imp_epoch read before the lookup that produced `imp`: a method registered (or classes linked) while
// that lookup ran bumps the epoch, and the possibly stale result is then not cached. `table` is cyp_objc_imp_cache or
// g_super_cache.
void imp_cache_insert_into(std::atomic<ImpCache*>& table, uint64_t min_capacity, uintptr_t isa, uintptr_t sel,
                           uintptr_t imp, uint64_t epoch) {
    if (isa == 0 || sel == 0 || imp == 0) return;
    std::lock_guard lock(g_imp_cache_mtx);
    if (g_imp_epoch.load(std::memory_order_relaxed) != epoch) return;
    ImpCache* c = table.load(std::memory_order_relaxed);
    if (!c || (c->count + 1) * 2 > c->mask + 1) {
        // Grow (or create): keep the load factor <= 1/2, so a probe always meets an empty slot quickly.
        const uint64_t cap = c ? (c->mask + 1) * 2 : min_capacity;
        ImpCache* n = new_imp_cache(cap);
        if (!n) return;
        if (c) {
            for (uint64_t i = 0; i <= c->mask; ++i) {
                const uintptr_t k = c->entries[i].isa.load(std::memory_order_relaxed);
                if (k) {
                    imp_cache_put_locked(n, k, c->entries[i].sel.load(std::memory_order_relaxed),
                                         c->entries[i].imp.load(std::memory_order_relaxed));
                }
            }
            g_imp_cache_retired.push_back(c);
        }
        table.store(n, std::memory_order_release);
        c = n;
    }
    imp_cache_put_locked(c, isa, sel, imp);
}

void imp_cache_insert(uintptr_t isa, uintptr_t sel, uintptr_t imp, uint64_t epoch) {
    imp_cache_insert_into(cyp_objc_imp_cache, kImpCacheMinCapacity, isa, sel, imp, epoch);
}

// The C++ twin of the probe in cyp_objc_msgSend: the cached IMP of (key, sel), 0 on a miss. Lock-free; entries are
// published before their key (release), which is read with acquire.
uintptr_t imp_cache_probe(const ImpCache* c, uintptr_t key, uintptr_t sel) {
    for (uint64_t i = imp_slot(c, key, sel);; i = (i + 1) & c->mask) {
        const ImpCacheEntry& e = c->entries[i];
        const uintptr_t k = e.isa.load(std::memory_order_acquire);
        if (k == 0) return 0;
        if (k == key && e.sel.load(std::memory_order_relaxed) == sel) return e.imp.load(std::memory_order_relaxed);
    }
}

// Method tables or class links changed: every cached lookup may be stale (objc_msgSend and objc_msgSendSuper2 alike).
void imp_cache_invalidate() {
    std::lock_guard lock(g_imp_cache_mtx);
    g_imp_epoch.fetch_add(1, std::memory_order_relaxed);
    ImpCache* c = cyp_objc_imp_cache.exchange(nullptr, std::memory_order_acq_rel);
    if (c) {
        g_imp_cache_retired.push_back(c);
        g_imp_invalidations.fetch_add(1, std::memory_order_relaxed);
    }
    if (ImpCache* s = g_super_cache.exchange(nullptr, std::memory_order_acq_rel)) g_imp_cache_retired.push_back(s);
}

// The IMP that unimplemented selectors resolve to (cyp_objc_unimplemented_sel, cached like any IMP).
IMP unimplemented_imp() { return reinterpret_cast<IMP>(&cyp_objc_unimplemented_sel); }

}  // namespace

ImpCacheStats imp_cache_stats() {
    ImpCacheStats s;
    s.slow_lookups = g_imp_slow_lookups.load(std::memory_order_relaxed);
    s.invalidations = g_imp_invalidations.load(std::memory_order_relaxed);
    std::lock_guard lock(g_imp_cache_mtx);
    if (const ImpCache* c = cyp_objc_imp_cache.load(std::memory_order_relaxed)) {
        s.entries = c->count;
        s.capacity = c->mask + 1;
    }
    return s;
}

SEL register_selector(const char* name) {
    if (!name) return nullptr;
    std::lock_guard lock(g_objc_mtx);
    auto it = g_selectors.find(std::string_view(name));
    if (it != g_selectors.end()) return it->second;
    char* interned = strdup(name);
    g_selectors.emplace(interned, interned);
    return interned;
}

ObjcClass* register_class(const char* name, ObjcClass* superclass, size_t instance_size) {
    std::lock_guard lock(g_objc_mtx);
    if (auto it = g_classes.find(std::string_view(name)); it != g_classes.end()) {
        return it->second;
    }
    auto* meta = new ObjcClass();
    meta->name = strdup(name);
    meta->is_metaclass = true;
    meta->superclass = superclass ? superclass->isa : g_ns_object_meta;
    meta->isa = g_ns_object_meta ? g_ns_object_meta : meta;
    meta->instance_size = sizeof(ObjcClass);
    meta->stats_index = g_next_stats_index.fetch_add(1, std::memory_order_relaxed);

    auto* cls = new ObjcClass();
    cls->name = meta->name;
    cls->isa = meta;
    cls->superclass = superclass;
    cls->instance_size = instance_size;
    cls->stats_index = g_next_stats_index.fetch_add(1, std::memory_order_relaxed);

    g_classes.emplace(cls->name, cls);
    return cls;
}

void register_method(ObjcClass* cls, const char* sel_name, IMP imp) {
    if (!cls || !sel_name || !imp) return;
    SEL s = register_selector(sel_name);
    {
        std::lock_guard lock(g_objc_mtx);
        cls->methods[s] = imp;
    }
    imp_cache_invalidate();
}

void register_class_method(ObjcClass* cls, const char* sel_name, IMP imp) {
    if (!cls || !cls->isa || !sel_name || !imp) return;
    SEL s = register_selector(sel_name);
    {
        std::lock_guard lock(g_objc_mtx);
        cls->isa->methods[s] = imp;
    }
    imp_cache_invalidate();
}

ObjcClass* lookup_class(const char* name) {
    if (!name) return nullptr;
    std::lock_guard lock(g_objc_mtx);
    auto it = g_classes.find(std::string_view(name));
    return (it != g_classes.end()) ? it->second : nullptr;
}

// Game-facing objc_lookUpClass / objc_getClass / NSClassFromString: a nil class silently turns every message to
// it into a no-op (how MTLVertexDescriptor went missing until 0.1.15), so unknown names are logged once.
ObjcClass* rt_lookup_class_logged(const char* name) {
    ObjcClass* c = lookup_class(name);
    if (!c && name) {
        static std::mutex s_mtx;
        static std::unordered_set<std::string> s_seen;
        bool first = false;
        {
            std::lock_guard lock(s_mtx);
            first = s_seen.size() < 512 && s_seen.insert(name).second;
        }
        if (first) {
            CYP_LOGW(kTag, "objc_lookUpClass(\"%s\") -> nil: class not implemented (caller LR=%p)", name,
                     __builtin_return_address(0));
        }
    }
    return c;
}

ObjcObject* alloc_object(ObjcClass* cls, size_t size_bytes) {
    cls = normalize_class(cls);  // raw guest class -> host class (lock-free on the new paths)
    size_t cls_sz = cls ? cls->instance_size : sizeof(ObjcObject);
    if (cls_sz > 64ULL * 1024 * 1024) {
        CYP_LOGE(kTag, "Suspicious instance_size=%zu for class %p (%s), clamping",
                 cls_sz, static_cast<void*>(cls), (cls && cls->name) ? cls->name : "?");
        cls_sz = sizeof(ObjcObject);
    }
    size_t body_sz = std::max<size_t>(std::max<size_t>(size_bytes, cls_sz), sizeof(ObjcObject));
    auto* raw = static_cast<uint8_t*>(std::calloc(1, sizeof(HostObjHeader) + body_sz));
    if (!raw) {
        CYP_LOGE(kTag, "calloc failed in alloc_object(body_sz=%zu)", body_sz);
        std::abort();
    }
    auto* hdr = reinterpret_cast<HostObjHeader*>(raw);
    hdr->magic = kHostObjMagic;
    hdr->refcount.store(1, std::memory_order_relaxed);
    hdr->dtor = nullptr;
    hdr->cls = cls;
    if (cls) count_object_created(cls);
    auto* obj = reinterpret_cast<ObjcObject*>(raw + sizeof(HostObjHeader));
    obj->isa = cls;
    return obj;
}

namespace {
bool is_valid_heap_objc_ptr(const void* p) {
    uintptr_t u = reinterpret_cast<uintptr_t>(p) & 0x00FFFFFFFFFFFFFFULL;
    return u >= 0x10000ULL && (u & 0x7ULL) == 0;
}
HostObjHeader* header_of(ObjcObject* obj) {
    return reinterpret_cast<HostObjHeader*>(reinterpret_cast<uint8_t*>(obj) - sizeof(HostObjHeader));
}
}  // namespace

// Logging half of cyp_objc_unimplemented_sel: once per (class, selector), with the guest call site (objc_msgSend
// branches to the IMP, so the stub's LR is the instruction after the caller's bl) and the thread. Runs on every such
// message, so the "already logged" check stays cheap (pointer pair, no string building). The receiver is checked
// before its isa is read: the slow path also hands this IMP to receivers that are no heap object at all.
extern "C" void cyp_objc_log_unimplemented(void* self, SEL op, void* caller) {
    struct PairHash {
        size_t operator()(const std::pair<const void*, const void*>& p) const noexcept {
            return std::hash<const void*>{}(p.first) * 31 ^ std::hash<const void*>{}(p.second);
        }
    };
    static std::mutex s_warn_mtx;
    static std::unordered_set<std::pair<const void*, const void*>, PairHash> s_warned;
    const bool valid = is_valid_heap_objc_ptr(self);
    const ObjcObject* obj = static_cast<const ObjcObject*>(self);
    const ObjcClass* cls = (valid && obj->isa) ? normalize_class(obj->isa) : nullptr;
    // Invalid receivers share one key per selector (their "class" would be whatever the pointer points at).
    const void* key_cls = valid ? static_cast<const void*>(cls) : reinterpret_cast<const void*>(1);
    bool first = false;
    {
        std::lock_guard lock(s_warn_mtx);
        first = s_warned.size() < 4096 && s_warned.insert({key_cls, op}).second;
    }
    if (!first) return;
    const char* cls_name = !valid ? "<invalid receiver>" : (cls && cls->name) ? cls->name : "<no class>";
    const char kind = (cls && cls->is_metaclass) ? '+' : '-';
    const ThreadLabel thread;
    if (const uint64_t vm = game_vm_of(caller)) {
        CYP_LOGW(kTag, "Unimplemented ObjC selector: %c[%s %s] (receiver %p), called from game vm 0x%llx, thread %s",
                 kind, cls_name, op ? op : "<null>", self, static_cast<unsigned long long>(vm), thread.text);
    } else {
        CYP_LOGW(kTag, "Unimplemented ObjC selector: %c[%s %s] (receiver %p), called from %p (outside the game "
                 "image), thread %s", kind, cls_name, op ? op : "<null>", self, caller, thread.text);
    }
}

uint64_t game_vm_address(const void* host_addr) { return game_vm_of(host_addr); }

const ObjcClass* object_class(const void* obj) {
    if (!is_valid_heap_objc_ptr(obj)) return nullptr;
    void* isa = static_cast<const ObjcObject*>(obj)->isa;
    return isa ? normalize_class(isa) : nullptr;
}

void retain_object(ObjcObject* obj) {
    if (!is_valid_heap_objc_ptr(obj)) return;
    auto* hdr = reinterpret_cast<HostObjHeader*>(reinterpret_cast<uint8_t*>(obj) - sizeof(HostObjHeader));
    if (hdr->magic == kHostObjMagic) {
        hdr->refcount.fetch_add(1, std::memory_order_relaxed);
    }
}

void release_object(ObjcObject* obj) {
    if (!is_valid_heap_objc_ptr(obj)) return;
    auto* hdr = reinterpret_cast<HostObjHeader*>(reinterpret_cast<uint8_t*>(obj) - sizeof(HostObjHeader));
    if (hdr->magic == kHostObjMagic) {
        if (hdr->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (hdr->dtor) hdr->dtor(obj);
            if (hdr->cls) count_object_freed(hdr->cls);
            hdr->magic = 0;  // a stale extra release of freed memory must not run the dtor twice
            std::free(hdr);
        }
    }
}

void set_object_dtor(ObjcObject* obj, void (*dtor)(ObjcObject*)) {
    if (!is_valid_heap_objc_ptr(obj)) return;
    auto* hdr = reinterpret_cast<HostObjHeader*>(reinterpret_cast<uint8_t*>(obj) - sizeof(HostObjHeader));
    if (hdr->magic == kHostObjMagic) hdr->dtor = dtor;
}

// --- Autorelease pools --------------------------------------------------------------------------------------------
// Until 0.1.95 objc_autorelease was the identity, objc_autoreleasePoolPop did nothing and NSAutoreleasePool did not
// exist (objc_lookUpClass("NSAutoreleasePool") -> nil in every log since 0.1.15, from the game's Metal backend): no
// object returned at +0 was ever released. See docs/optimization-audit-3.md, A1.
namespace {
std::atomic<bool> g_autorelease_enabled{true};
std::atomic<uint64_t> g_ar_added{0}, g_ar_released{0}, g_ar_no_pool{0}, g_ar_pushes{0}, g_ar_ignored{0};

struct PoolTls {
    static constexpr size_t kNoMark = ~size_t{0};
    static constexpr uint32_t kFreePoolObjs = 16;  // deeper than the game's pool nesting on any one thread
    std::vector<ObjcObject*> objs;  // autoreleased objects, oldest first
    uint32_t depth = 0;             // pools open on this thread
    bool warned = false;
    bool owns_stats = false;  // this thread attached a ThreadStats block: hand it back at thread exit
    size_t checkpoint_mark = kNoMark;  // objs.size() at the previous autorelease checkpoint hit (kNoMark = none yet)
    // Runtime audit O10: the object objc_autoreleaseReturnValue handed to the caller at +1 instead of autoreleasing
    // it; the caller's objc_retainAutoreleasedReturnValue (right after the `mov x29, x29` marker) takes it.
    ObjcObject* rv_handoff = nullptr;
    // Runtime audit O4: NSAutoreleasePool objects of drained pools (header magic cleared), reused by the next +alloc
    // on this thread instead of a free() + calloc() pair per pool.
    uint32_t n_free_pool_objs = 0;
    ObjcObject* free_pool_objs[kFreePoolObjs] = {};

    void drain_to(size_t mark) {
        // Releasing may autorelease more objects or open and close pools: always take the newest entry.
        const bool shared_counter = legacy();
        uint64_t released = 0;
        while (objs.size() > mark) {
            ObjcObject* o = objs.back();
            objs.pop_back();
            if (shared_counter) {
                g_ar_released.fetch_add(1, std::memory_order_relaxed);
            } else {
                ++released;
            }
            release_object(o);
        }
        if (released) stat_add(kStArReleased, released);
    }
    // A hand-off that the next runtime call did not claim (the protocol says it must): the object goes to the pool,
    // which is what objc_autoreleaseReturnValue would have done with it.
    void flush_handoff() {
        ObjcObject* h = rv_handoff;
        rv_handoff = nullptr;
        stat_add(kStRvStale);
        autorelease_object(h);
    }
    ~PoolTls() {  // thread exit: objc4 also releases what is left
        if (rv_handoff) flush_handoff();
        drain_to(0);
        for (uint32_t i = 0; i < n_free_pool_objs; ++i) std::free(header_of(free_pool_objs[i]));
        n_free_pool_objs = 0;
        if (owns_stats) detach_thread_stats();
    }
};
PoolTls& pool_tls() {
    thread_local PoolTls t;
    return t;
}

void note_thread_stats_attached() { pool_tls().owns_stats = true; }

ObjcClass* g_pool_class = nullptr;  // NSAutoreleasePool (register_objc_runtime)

// +alloc / objc_alloc of NSAutoreleasePool on the new paths: an object from the thread's free list, reset to what
// alloc_object returns (zeroed body, one reference, counted as created), or a fresh one when the list is empty.
ObjcObject* pool_object_alloc(ObjcClass* cls) {
    PoolTls& t = pool_tls();
    if (t.n_free_pool_objs == 0) {
        stat_add(kStPoolFresh);
        return alloc_object(cls, cls->instance_size);
    }
    ObjcObject* obj = t.free_pool_objs[--t.n_free_pool_objs];
    HostObjHeader* hdr = header_of(obj);
    std::memset(static_cast<void*>(obj), 0, cls->instance_size);  // the body alloc_object made for this class
    hdr->refcount.store(1, std::memory_order_relaxed);
    hdr->dtor = nullptr;
    hdr->cls = cls;
    hdr->magic = kHostObjMagic;
    obj->isa = cls;
    count_object_created(cls);
    stat_add(kStPoolReused);
    return obj;
}

// -drain / -release of an NSAutoreleasePool on the new paths, after its pool was popped: keeps the object for the next
// +alloc when this is its last reference. false = not recyclable here (another reference, a dtor, a subclass, or the
// list is full): the caller releases it as before.
bool pool_object_recycle(ObjcObject* obj) {
    HostObjHeader* hdr = header_of(obj);
    if (hdr->magic != kHostObjMagic || hdr->cls != g_pool_class || hdr->cls == nullptr || hdr->dtor) return false;
    PoolTls& t = pool_tls();
    if (t.n_free_pool_objs >= PoolTls::kFreePoolObjs) return false;
    int32_t expected = 1;
    if (!hdr->refcount.compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) return false;
    hdr->magic = 0;  // as for freed memory: a stale retain / release of it is ignored, and no dtor runs
    count_object_freed(hdr->cls);
    t.free_pool_objs[t.n_free_pool_objs++] = obj;
    return true;
}
}  // namespace

void set_autorelease_enabled(bool enabled) { g_autorelease_enabled.store(enabled, std::memory_order_relaxed); }
bool autorelease_enabled() { return g_autorelease_enabled.load(std::memory_order_relaxed); }

void set_pool_managed(ObjcClass* cls, bool managed) {
    if (cls) cls->pool_managed.store(managed, std::memory_order_relaxed);
}

size_t set_pool_managed_by_prefix(std::initializer_list<const char*> prefixes) {
    size_t n = 0;
    std::lock_guard lock(g_objc_mtx);
    for (auto& [name, cls] : g_classes) {
        for (const char* p : prefixes) {
            if (name.compare(0, std::strlen(p), p) == 0) {
                cls->pool_managed.store(true, std::memory_order_relaxed);
                ++n;
                break;
            }
        }
    }
    return n;
}

void* autorelease_pool_push() {
    PoolTls& t = pool_tls();
    ++t.depth;
    count_event(kStArPushes, g_ar_pushes);
    // Token = number of objects below this pool + 1 (never null). Popping an outer pool also pops the inner ones.
    return reinterpret_cast<void*>(static_cast<uintptr_t>(t.objs.size()) + 1);
}

void autorelease_pool_pop(void* token) {
    if (!token) return;
    PoolTls& t = pool_tls();
    if (t.rv_handoff) t.flush_handoff();  // never on a correct handshake; the pool then still releases the object
    const size_t mark = static_cast<size_t>(reinterpret_cast<uintptr_t>(token) - 1);
    if (t.depth) --t.depth;
    if (mark <= t.objs.size()) t.drain_to(mark);
}

std::atomic<uintptr_t> g_autorelease_checkpoint_ra{0};

// One iteration of the checkpointed loop has ended (see objc_runtime.hpp). The first hit only records the mark:
// whatever the thread autoreleased before it (the loop's setup and its first iteration, a handful of objects) stays,
// as it would under objc4. Every later hit releases what was autoreleased since the previous one. A thread that does
// have a pool open is left alone: its pool pops will release the objects.
void autorelease_checkpoint_hit() {
    PoolTls& t = pool_tls();
    if (t.rv_handoff) t.flush_handoff();
    g_ckpt_hits.fetch_add(1, std::memory_order_relaxed);
    if (t.depth != 0) {
        if (g_ckpt_with_pool.fetch_add(1, std::memory_order_relaxed) == 0) {
            const ThreadLabel thread;
            CYP_LOGW(kTag, "Autorelease checkpoint: hit on thread %s with %u pool(s) open; nothing released there",
                     thread.text, t.depth);
        }
        return;
    }
    if (t.checkpoint_mark == PoolTls::kNoMark || t.objs.size() < t.checkpoint_mark) {
        if (t.checkpoint_mark == PoolTls::kNoMark) {
            const ThreadLabel thread;
            CYP_LOGI(kTag, "Autorelease checkpoint: first hit on thread %s (no pool open, %zu objects autoreleased "
                     "before it stay); from now on each hit releases what the thread autoreleased since the last",
                     thread.text, t.objs.size());
        }
        t.checkpoint_mark = t.objs.size();
        return;
    }
    const size_t n = t.objs.size() - t.checkpoint_mark;
    if (n) {
        t.drain_to(t.checkpoint_mark);
        g_ckpt_drained.fetch_add(n, std::memory_order_relaxed);
    }
}

ObjcObject* autorelease_object(ObjcObject* obj) {
    if (!is_valid_heap_objc_ptr(obj)) return obj;
    auto* hdr = reinterpret_cast<HostObjHeader*>(reinterpret_cast<uint8_t*>(obj) - sizeof(HostObjHeader));
    if (hdr->magic != kHostObjMagic) return obj;  // constant / static object: nothing to release
    ObjcClass* cls = hdr->cls;
    if (!cls || !cls->pool_managed.load(std::memory_order_relaxed) || !autorelease_enabled()) {
        if (cls) count_autorelease_ignored(cls);
        count_event(kStArIgnored, g_ar_ignored);
        return obj;
    }
    PoolTls& t = pool_tls();
    t.objs.push_back(obj);
    count_event(kStArAdded, g_ar_added);
    if (t.depth == 0) {
        // No pool on this thread: the object lives until the thread exits, as with objc4 (which logs "autoreleased
        // with no pool in place - just leaking"). Named once per thread so that a busy pool-less thread shows up.
        count_event(kStArNoPool, g_ar_no_pool);
        if (!t.warned && t.objs.size() >= 4096) {
            t.warned = true;
            CYP_LOGW(kTag, "Autorelease: this thread has released no pool for %zu autoreleased objects (latest "
                     "class %s): they stay alive until the thread exits", t.objs.size(), cls->name ? cls->name : "?");
        }
    }
    return obj;
}

// --- Return-value handshake (runtime audit O10) ---
// ARC code that keeps a returned object emits `bl <call>; mov x29, x29; bl objc_retainAutoreleasedReturnValue`, and a
// method returning an object at +0 ends with `b objc_autoreleaseReturnValue`. objc4 elides the pair: when the
// instruction at objc_autoreleaseReturnValue's return address (the caller's return point, since the callee
// tail-called it) is that marker, the object is not autoreleased but handed over in TLS at +1, and
// objc_retainAutoreleasedReturnValue takes it instead of retaining. The marker means the very next thing the caller
// does is that call with the same object in x0, so the hand-off cannot leak; still, it is claimed only for the same
// object, and an unclaimed one goes to the pool at the next claim, pool pop, checkpoint or thread exit.
// It is applied only where it is valid and changes nothing but the pool round trip:
//  - the return address must lie in the game image (and is read only then). A game method called from our C++
//    (cyp_objc_msgSend from a framework shim) returns into our code, which never claims.
//  - only for instances of pool-managed classes. For the others autorelease_object is a counted no-op, so the
//    retain in objc_retainAutoreleasedReturnValue left one reference for ever; a hand-off would let the game's
//    release free an object that host code may still hold without a retain (ObjcClass::pool_managed).
// Our own framework methods never call objc_autoreleaseReturnValue (they autorelease in C++), so this only touches
// methods implemented in the game binary.
// Measured in the 2.5 macOS binary (work/cp2077_bin, scan of __text): 66 `mov x29, x29` markers, every one followed by
// `bl objc_retainAutoreleasedReturnValue`; one `b objc_autoreleaseReturnValue` (vm 0x100499f34, a Wwise
// AVAudioEngine sink function returning an AVAudioFormat, 4 of the marker call sites call it). AVAudioFormat is not
// pool-managed, so in this build the hand-off is not expected to fire; the "ObjC paths" log line counts every case.
namespace {
constexpr uint32_t kArcReturnMarker = 0xAA1D03FD;  // mov x29, x29

ObjcObject* autorelease_return_value(ObjcObject* obj, const void* ra) {
    if (!is_valid_heap_objc_ptr(obj)) return obj;
    HostObjHeader* hdr = header_of(obj);
    if (hdr->magic != kHostObjMagic) return obj;  // constant / static object: autorelease_object ignores it too
    ObjcClass* cls = hdr->cls;
    if (!cls || !cls->pool_managed.load(std::memory_order_relaxed) || !autorelease_enabled()) {
        stat_add(kStRvNotManaged);
        return autorelease_object(obj);
    }
    const auto ra_u = reinterpret_cast<uintptr_t>(ra);
    if (game_vm_of(ra) == 0 || (ra_u & 3) != 0) {
        stat_add(kStRvOutside);
        return autorelease_object(obj);
    }
    uint32_t insn = 0;
    std::memcpy(&insn, ra, sizeof(insn));  // __TEXT of the game image is mapped r-x
    if (insn != kArcReturnMarker) {
        stat_add(kStRvNoMarker);
        return autorelease_object(obj);
    }
    PoolTls& t = pool_tls();
    if (t.rv_handoff) t.flush_handoff();
    t.rv_handoff = obj;
    return obj;
}

// objc_retainAutoreleasedReturnValue / objc_claimAutoreleasedReturnValue / objc_unsafeClaimAutoreleasedReturnValue:
// true when `obj` is the object handed over at +1 (that reference is now the caller's). A different pending object
// was not claimed by its caller: it goes to the pool as objc_autoreleaseReturnValue would have put it.
bool take_return_value(ObjcObject* obj) {
    PoolTls& t = pool_tls();
    ObjcObject* h = t.rv_handoff;
    if (!h) return false;
    if (h == obj) {
        t.rv_handoff = nullptr;
        stat_add(kStRvElided);
        return true;
    }
    t.flush_handoff();
    return false;
}
}  // namespace

void log_object_stats(double secs, uint64_t frames) {
    struct Row {
        const char* name;
        int64_t live;
        uint64_t created, ignored;
    };
    static std::unordered_map<const ObjcClass*, std::pair<uint64_t, uint64_t>> s_prev;  // created, ignored
    static uint64_t s_added = 0, s_released = 0, s_no_pool = 0, s_pushes = 0;
    // Per-thread class counters (new paths) summed by stats_index; the shared atomics of the class (legacy paths, or
    // a class without an index) are added below, so a switch of the paths at any time keeps the totals right.
    struct ClassSum {
        int64_t live = 0;
        uint64_t created = 0, ignored = 0;
    };
    const uint32_t n_indices = std::min(g_next_stats_index.load(std::memory_order_relaxed),
                                        kClassStatsChunk * kClassStatsChunks);
    std::vector<ClassSum> sums(n_indices);
    for (const ThreadStats* s = g_stats_all.load(std::memory_order_acquire); s; s = s->next_all) {
        for (uint32_t c = 0; c < kClassStatsChunks && c * kClassStatsChunk < n_indices; ++c) {
            const ClassStatsChunk* chunk = s->chunks[c].load(std::memory_order_acquire);
            if (!chunk) continue;
            for (uint32_t j = 0; j < kClassStatsChunk && c * kClassStatsChunk + j < n_indices; ++j) {
                ClassSum& sum = sums[c * kClassStatsChunk + j];
                sum.live += chunk->c[j].live.load(std::memory_order_relaxed);
                sum.created += chunk->c[j].created.load(std::memory_order_relaxed);
                sum.ignored += chunk->c[j].ignored.load(std::memory_order_relaxed);
            }
        }
    }
    std::vector<Row> rows;
    int64_t total_live = 0;
    {
        std::lock_guard lock(g_objc_mtx);
        for (const auto& [name, cls] : g_classes) {
            const ClassSum per_thread = cls->stats_index < n_indices ? sums[cls->stats_index] : ClassSum{};
            const int64_t live = cls->live.load(std::memory_order_relaxed) + per_thread.live;
            const uint64_t created = cls->created.load(std::memory_order_relaxed) + per_thread.created;
            const uint64_t ignored = cls->autorelease_ignored.load(std::memory_order_relaxed) + per_thread.ignored;
            auto& prev = s_prev[cls];
            Row r{cls->name, live, created - prev.first, ignored - prev.second};
            prev = {created, ignored};
            total_live += live;
            if (live > 0 || r.created || r.ignored) rows.push_back(r);
        }
    }
    const double f = static_cast<double>(frames ? frames : 1);
    std::string by_live, by_ignored;
    char buf[160];
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.live > b.live; });
    for (size_t i = 0; i < rows.size() && i < 10; ++i) {
        std::snprintf(buf, sizeof(buf), " %s=%lld(+%.1f/frame)", rows[i].name ? rows[i].name : "?",
                      static_cast<long long>(rows[i].live), static_cast<double>(rows[i].created) / f);
        by_live += buf;
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ignored > b.ignored; });
    for (size_t i = 0; i < rows.size() && i < 6 && rows[i].ignored; ++i) {
        std::snprintf(buf, sizeof(buf), " %s=%.1f/frame", rows[i].name ? rows[i].name : "?",
                      static_cast<double>(rows[i].ignored) / f);
        by_ignored += buf;
    }
    const uint64_t added = g_ar_added.load(std::memory_order_relaxed) + stat_total(kStArAdded);
    const uint64_t released = g_ar_released.load(std::memory_order_relaxed) + stat_total(kStArReleased);
    const uint64_t no_pool = g_ar_no_pool.load(std::memory_order_relaxed) + stat_total(kStArNoPool);
    const uint64_t pushes = g_ar_pushes.load(std::memory_order_relaxed) + stat_total(kStArPushes);
    // Autorelease checkpoint of the frame-generation present thread: hits, objects it released (they are part of
    // "released by pools" too), hits on a thread that had a pool open.
    static uint64_t s_ckpt_hits = 0, s_ckpt_drained = 0;
    const uint64_t ckpt_hits = g_ckpt_hits.load(std::memory_order_relaxed);
    const uint64_t ckpt_drained = g_ckpt_drained.load(std::memory_order_relaxed);
    std::string ckpt;
    if (g_autorelease_checkpoint_ra.load(std::memory_order_relaxed) == 0) {
        ckpt = "not armed";
    } else {
        std::snprintf(buf, sizeof(buf), "%llu hits, %.1f/frame released, %llu hits with a pool open",
                      static_cast<unsigned long long>(ckpt_hits - s_ckpt_hits),
                      static_cast<double>(ckpt_drained - s_ckpt_drained) / f,
                      static_cast<unsigned long long>(g_ckpt_with_pool.load(std::memory_order_relaxed)));
        ckpt = buf;
    }
    CYP_LOGI(kTag, "ObjC objects %.1fs: %lld live | most live (created per frame):%s | autorelease%s: %.1f/frame "
             "added, %.1f/frame released by pools, %.1f pools/frame, %.1f/frame on threads without a pool, %llu "
             "waiting | frame-generation present checkpoint: %s | not pool-managed (autorelease ignored):%s",
             secs, static_cast<long long>(total_live), by_live.c_str(), autorelease_enabled() ? "" : " (OFF)",
             static_cast<double>(added - s_added) / f, static_cast<double>(released - s_released) / f,
             static_cast<double>(pushes - s_pushes) / f, static_cast<double>(no_pool - s_no_pool) / f,
             static_cast<unsigned long long>(added - released), ckpt.c_str(),
             by_ignored.empty() ? " none" : by_ignored.c_str());
    s_added = added;
    s_released = released;
    s_no_pool = no_pool;
    s_pushes = pushes;
    s_ckpt_hits = ckpt_hits;
    s_ckpt_drained = ckpt_drained;

    // Runtime audit O4 / O10 fast paths (counted on the new paths only; the legacy paths have no such counters).
    if (legacy()) {
        CYP_LOGI(kTag, "ObjC paths %.1fs: LEGACY (set_legacy_paths(true): shared_mutex normalize_class, shared "
                 "counters, calloc'ed NSAutoreleasePool objects, isKindOfClass and super sends under the runtime "
                 "mutex, no return-value handshake)", secs);
        return;
    }
    static uint64_t s_st[kStCount] = {};
    uint64_t d[kStCount];
    for (unsigned i = 0; i < kStCount; ++i) {
        const uint64_t now = stat_total(static_cast<StatId>(i));
        d[i] = now - s_st[i];
        s_st[i] = now;
    }
    auto pf = [&](StatId id) { return static_cast<double>(d[id]) / f; };
    CYP_LOGI(kTag, "ObjC paths %.1fs: new | NSAutoreleasePool objects %.1f/frame reused from the thread's free list, "
             "%.1f/frame allocated | super sends %.1f/frame from the cache, %.1f/frame looked up under the mutex | "
             "isKindOfClass %.1f/frame without the mutex | return-value handshake: %.1f/frame elided, pooled "
             "because: %.1f/frame class not pool-managed, %.1f/frame caller outside the game image, %.1f/frame no "
             "mov x29,x29 marker; %llu unclaimed hand-offs",
             secs, pf(kStPoolReused), pf(kStPoolFresh), pf(kStSuperHits), pf(kStSuperMisses), pf(kStKindOf),
             pf(kStRvElided), pf(kStRvNotManaged), pf(kStRvOutside), pf(kStRvNoMarker),
             static_cast<unsigned long long>(d[kStRvStale]));
}

// Slow path of cyp_objc_msgSend (cache miss, or a receiver the assembly probe does not handle).
extern "C" IMP cyp_objc_lookup_imp(ObjcObject* self, SEL op) {
    if (!is_valid_heap_objc_ptr(self) || !op) return unimplemented_imp();
    g_imp_slow_lookups.fetch_add(1, std::memory_order_relaxed);
    const uint64_t epoch = g_imp_epoch.load(std::memory_order_acquire);
    ObjcClass* cls = nullptr;
    if (!legacy()) {
        // A raw guest class object as receiver: class method of its host class.
        if (ObjcClass* host = raw_map_find(self)) cls = host->isa;
    } else {
        std::shared_lock lock(g_raw_mtx);
        if (auto it = g_raw_class_map.find(self); it != g_raw_class_map.end()) {
            cls = it->second->isa;  // a raw guest class object as receiver: class method of its host class
        }
    }
    // The cache is keyed by the receiver's isa, so a result is cacheable only when it follows from the isa alone. A
    // raw guest class receiver qualifies when its raw metaclass maps to the same host metaclass.
    const ObjcClass* isa_cls = self->isa ? normalize_class(self->isa) : nullptr;
    const bool cacheable = self->isa != nullptr && (!cls || cls == isa_cls);
    if (!cls) cls = const_cast<ObjcClass*>(isa_cls);
    IMP found = unimplemented_imp();
    {
        std::lock_guard lock(g_objc_mtx);
        int depth = 0;
        for (ObjcClass* cur = cls; cur != nullptr && depth < 64; cur = normalize_class(cur->superclass), ++depth) {
            if (auto it = cur->methods.find(std::string_view(op)); it != cur->methods.end()) {
                found = it->second;
                break;
            }
        }
    }
    if (cacheable) {
        imp_cache_insert(reinterpret_cast<uintptr_t>(self->isa), reinterpret_cast<uintptr_t>(op),
                         reinterpret_cast<uintptr_t>(found), epoch);
    }
    return found;
}

namespace {
IMP super_lookup_locked(ObjcSuper* sup, SEL op) {
    ObjcClass* current = normalize_class(sup->super_class);
    // objc_msgSendSuper2 passes the CURRENT class (whose method invokes [super ...])
    // in sup->super_class, so lookup MUST start at current->superclass.
    ObjcClass* start = current ? normalize_class(current->superclass) : nullptr;
    std::lock_guard lock(g_objc_mtx);
    int depth = 0;
    for (ObjcClass* cur = start; cur != nullptr && depth < 64;
         cur = normalize_class(cur->superclass), ++depth) {
        if (auto it = cur->methods.find(std::string_view(op)); it != cur->methods.end()) {
            return it->second;
        }
    }
    return unimplemented_imp();
}
}  // namespace

// Lookup half of cyp_objc_msgSendSuper2. On the new paths (runtime audit O4) answered from g_super_cache without a
// lock: the result depends only on (super_class as passed, SEL), i.e. on the raw-class map, the superclass links and
// the method tables, and every change to those runs imp_cache_invalidate (which drops this table too). A miss looks
// up under g_objc_mtx as before and caches the result, the unimplemented-selector IMP included (as objc_msgSend's
// cache does), unless an invalidation ran meanwhile (epoch check in imp_cache_insert_into).
extern "C" IMP cyp_objc_lookup_super_imp(ObjcSuper* sup, SEL op) {
    if (!sup || !sup->receiver || !sup->super_class || !op) {
        return unimplemented_imp();
    }
    if (legacy()) return super_lookup_locked(sup, op);
    const auto key = reinterpret_cast<uintptr_t>(sup->super_class);
    const auto sel = reinterpret_cast<uintptr_t>(op);
    if (const ImpCache* c = g_super_cache.load(std::memory_order_acquire)) {
        if (const uintptr_t imp = imp_cache_probe(c, key, sel)) {
            stat_add(kStSuperHits);
            return reinterpret_cast<IMP>(imp);
        }
    }
    stat_add(kStSuperMisses);
    const uint64_t epoch = g_imp_epoch.load(std::memory_order_acquire);
    const IMP found = super_lookup_locked(sup, op);
    imp_cache_insert_into(g_super_cache, kSuperCacheMinCapacity, key, sel, reinterpret_cast<uintptr_t>(found), epoch);
    return found;
}

#if defined(__aarch64__)
// cyp_objc_msgSend fast path: probe cyp_objc_imp_cache for (isa, SEL) and tail-jump to the IMP. Only x9-x17 are
// touched, so the argument registers (x0-x8, q0-q7) reach the IMP unchanged. A null table, an empty slot (miss) or
// a receiver that fails the heap-pointer check (misaligned / below 64 KiB, the C++ is_valid_heap_objc_ptr test)
// goes to the slow path, which saves the argument registers around cyp_objc_lookup_imp.
__asm__(
    ".text\n"
    ".align 4\n"
    ".global cyp_objc_msgSend\n"
    ".type cyp_objc_msgSend, %function\n"
    "cyp_objc_msgSend:\n"
    "  cbz x0, 1f\n"
    "  tst x0, #7\n"
    "  b.ne 3f\n"
    "  and x9, x0, #0x00ffffffffffffff\n"
    "  cmp x9, #16, lsl #12\n" /* 0x10000 */
    "  b.lo 3f\n"
    "  ldr x9, [x0]\n"                       /* isa */
    "  adrp x10, cyp_objc_imp_cache\n"
    "  ldr x10, [x10, :lo12:cyp_objc_imp_cache]\n"
    "  cbz x10, 3f\n"
    "  ldp x11, x12, [x10]\n"                /* mask, shift */
    "  ldr x14, [x10, #16]\n"                /* hash multiplier */
    "  eor x13, x9, x1, lsl #7\n"
    "  mul x13, x13, x14\n"
    "  lsr x13, x13, x12\n"
    "  add x15, x10, #32\n"                  /* entries */
    "4:\n"
    "  add x16, x15, x13, lsl #5\n"
    "  ldar x17, [x16]\n"                    /* entry isa (acquire: sel / imp are published before it) */
    "  cbz x17, 3f\n"
    "  cmp x17, x9\n"
    "  b.ne 5f\n"
    "  ldr x17, [x16, #8]\n"
    "  cmp x17, x1\n"
    "  b.ne 5f\n"
    "  ldr x16, [x16, #16]\n"
    "  br x16\n"
    "5:\n"
    "  add x13, x13, #1\n"
    "  and x13, x13, x11\n"
    "  b 4b\n"
    "3:\n"
    "  stp x29, x30, [sp, #-224]!\n"
    "  mov x29, sp\n"
    "  stp x0, x1, [sp, #16]\n"
    "  stp x2, x3, [sp, #32]\n"
    "  stp x4, x5, [sp, #48]\n"
    "  stp x6, x7, [sp, #64]\n"
    "  str x8, [sp, #80]\n"
    "  stp q0, q1, [sp, #96]\n"
    "  stp q2, q3, [sp, #128]\n"
    "  stp q4, q5, [sp, #160]\n"
    "  stp q6, q7, [sp, #192]\n"
    "  bl  cyp_objc_lookup_imp\n"
    "  mov x16, x0\n"
    "  ldp q6, q7, [sp, #192]\n"
    "  ldp q4, q5, [sp, #160]\n"
    "  ldp q2, q3, [sp, #128]\n"
    "  ldp q0, q1, [sp, #96]\n"
    "  ldr x8, [sp, #80]\n"
    "  ldp x6, x7, [sp, #64]\n"
    "  ldp x4, x5, [sp, #48]\n"
    "  ldp x2, x3, [sp, #32]\n"
    "  ldp x0, x1, [sp, #16]\n"
    "  ldp x29, x30, [sp], #224\n"
    "  br  x16\n"
    /* nil receiver: objc4 returns 0 in x0 / x1 and d0-d3 (integer pairs, double and HFA struct returns such as an
       NSRect of four doubles). Memory behind x8 (larger struct returns) is left as it is, as in objc4. */
    "1:\n"
    "  mov x0, #0\n"
    "  mov x1, #0\n"
    "  fmov d0, xzr\n"
    "  fmov d1, xzr\n"
    "  fmov d2, xzr\n"
    "  fmov d3, xzr\n"
    "  ret\n"

    ".align 4\n"
    ".global cyp_objc_msgSendSuper2\n"
    ".type cyp_objc_msgSendSuper2, %function\n"
    "cyp_objc_msgSendSuper2:\n"
    "  cbz x0, 2f\n"
    "  ldr x16, [x0]\n"
    "  cbz x16, 2f\n"
    "  stp x29, x30, [sp, #-224]!\n"
    "  mov x29, sp\n"
    "  stp x0, x1, [sp, #16]\n"
    "  stp x2, x3, [sp, #32]\n"
    "  stp x4, x5, [sp, #48]\n"
    "  stp x6, x7, [sp, #64]\n"
    "  str x8, [sp, #80]\n"
    "  stp q0, q1, [sp, #96]\n"
    "  stp q2, q3, [sp, #128]\n"
    "  stp q4, q5, [sp, #160]\n"
    "  stp q6, q7, [sp, #192]\n"
    "  bl  cyp_objc_lookup_super_imp\n"
    "  mov x16, x0\n"
    "  ldp q6, q7, [sp, #192]\n"
    "  ldp q4, q5, [sp, #160]\n"
    "  ldp q2, q3, [sp, #128]\n"
    "  ldp q0, q1, [sp, #96]\n"
    "  ldr x8, [sp, #80]\n"
    "  ldp x6, x7, [sp, #64]\n"
    "  ldp x4, x5, [sp, #48]\n"
    "  ldp x2, x3, [sp, #32]\n"
    "  ldp x0, x1, [sp, #16]\n"
    "  ldp x29, x30, [sp], #224\n"
    "  ldr x0, [x0]\n" /* replace ObjcSuper* with receiver in x0 */
    "  br  x16\n"
    "2:\n"
    "  mov x0, #0\n"
    "  mov x1, #0\n"
    "  fmov d0, xzr\n"
    "  fmov d1, xzr\n"
    "  fmov d2, xzr\n"
    "  fmov d3, xzr\n"
    "  ret\n"

    /* IMP of unimplemented selectors. Reached by br from objc_msgSend / objc_msgSendSuper2, so x30 is the guest call
       site. Logs (cyp_objc_log_unimplemented, once per class + selector), then returns like a message to nil: 0 in
       x0 / x1 and d0-d3 whatever the method's return type. */
    ".align 4\n"
    ".global cyp_objc_unimplemented_sel\n"
    ".type cyp_objc_unimplemented_sel, %function\n"
    "cyp_objc_unimplemented_sel:\n"
    "  stp x29, x30, [sp, #-16]!\n"
    "  mov x29, sp\n"
    "  mov x2, x30\n"
    "  bl  cyp_objc_log_unimplemented\n"
    "  ldp x29, x30, [sp], #16\n"
    "  mov x0, #0\n"
    "  mov x1, #0\n"
    "  fmov d0, xzr\n"
    "  fmov d1, xzr\n"
    "  fmov d2, xzr\n"
    "  fmov d3, xzr\n"
    "  ret\n"
);
#else
// No objc_msgSend outside AArch64; the symbol only keeps the lookup functions above linkable.
extern "C" void cyp_objc_unimplemented_sel() {}
#endif

namespace {

// Apple ARM64 Mach-O internal ObjC ABI structs
struct RawObjcMethod {
    uint64_t name;   // const char*
    uint64_t types;  // const char*
    uint64_t imp;    // IMP
};

struct RawObjcMethodList {
    uint32_t entsize_and_flags;
    uint32_t count;
};

struct RawObjcClassRo {
    uint32_t flags;
    uint32_t instance_start;
    uint32_t instance_size;
    uint32_t reserved;
    uint64_t ivar_layout;
    uint64_t name;
    uint64_t base_methods;
    uint64_t base_protocols;
    uint64_t ivars;
    uint64_t weak_ivar_layout;
    uint64_t base_properties;
};

struct RawObjcClass {
    uint64_t isa;
    uint64_t superclass;
    uint64_t cache;
    uint64_t vtable;
    uint64_t data;  // pointer to class_ro_t (low bits are flags)
};

// Base NSObject methods
ObjcObject* ns_alloc(ObjcClass* cls, SEL) {
    ObjcClass* norm = normalize_class(cls);
    return alloc_object(norm, norm ? norm->instance_size : sizeof(ObjcObject));
}
ObjcObject* ns_init(ObjcObject* self, SEL) { return self; }
ObjcObject* ns_new(ObjcClass* cls, SEL s) { return ns_init(ns_alloc(cls, s), s); }
ObjcObject* ns_retain(ObjcObject* self, SEL) { retain_object(self); return self; }
void ns_release(ObjcObject* self, SEL) { release_object(self); }
ObjcObject* ns_autorelease(ObjcObject* self, SEL) { return autorelease_object(self); }

// NSAutoreleasePool: -init opens a pool on the calling thread, -release / -drain pop it (and free the object).
// The game's Metal backend creates and drains thousands of them per frame (metal-cpp NS::AutoreleasePool: +alloc,
// -init, -release through objc_msgSend). On the new paths (runtime audit O4) +alloc takes a drained object from the
// thread's free list (pool_object_alloc / pool_object_recycle) instead of calloc + free.
struct NSAutoreleasePoolObj : ObjcObject {
    void* token;
};
ObjcObject* nspool_alloc(ObjcClass* cls, SEL s) {
    if (!legacy() && g_pool_class && normalize_class(cls) == g_pool_class) return pool_object_alloc(g_pool_class);
    return ns_alloc(cls, s);  // legacy paths, or a subclass (its instance size may differ)
}
ObjcObject* nspool_init(NSAutoreleasePoolObj* self, SEL) {
    if (self) self->token = autorelease_pool_push();
    return self;
}
ObjcObject* nspool_new(ObjcClass* cls, SEL s) {
    return nspool_init(static_cast<NSAutoreleasePoolObj*>(nspool_alloc(cls, s)), s);
}
void nspool_drain(NSAutoreleasePoolObj* self, SEL) {
    if (!self) return;
    void* token = self->token;
    self->token = nullptr;
    autorelease_pool_pop(token);
    if (!legacy() && is_valid_heap_objc_ptr(self) && pool_object_recycle(self)) return;
    release_object(self);
}
void nspool_add_object(NSAutoreleasePoolObj*, SEL, ObjcObject* obj) { autorelease_object(obj); }
// -class and objc_opt_class: a class (or metaclass) object answers itself, like +[NSObject class] and objc4's
// objc_opt_class ("cls->isMetaClass() ? obj : cls"); an instance answers its isa. Before the runtime audit of
// 2026-11-30 both returned the isa for class receivers too, so [SomeClass class] gave the metaclass. A raw guest class pointer answers the host
// class it was registered as, which is what the rewritten __objc_classrefs hold.
ObjcClass* class_of(ObjcObject* self) {
    if (!self || !is_valid_heap_objc_ptr(self) || !self->isa) return nullptr;
    const ObjcClass* isa = normalize_class(self->isa);
    if (isa && isa->is_metaclass) return normalize_class(self);
    return self->isa;
}
ObjcClass* ns_class(ObjcObject* self, SEL) { return class_of(self); }
// -isKindOfClass: / objc_opt_isKindOfClass. The walk reads only the raw-class map and the superclass links, never a
// method table, so on the new paths (runtime audit O4) it takes no lock: normalize_class is lock-free and the links
// are read atomically (superclass_of). The legacy path took the exclusive g_objc_mtx, which every thread doing a type
// check contended for (and which never guarded the links anyway: register_macho_objc_metadata writes them without
// it). The depth limit matches the method lookups; a receiver that cannot be an object answers NO, as a message to it
// through objc_msgSend would.
bool ns_is_kind_of(ObjcObject* self, SEL, ObjcClass* cls) {
    if (!legacy()) {
        stat_add(kStKindOf);
        if (!self || !is_valid_heap_objc_ptr(self)) return false;
        const ObjcClass* target = normalize_class(cls);
        int depth = 0;
        for (const ObjcClass* c = normalize_class(self->isa); c != nullptr && depth < 64;
             c = normalize_class(superclass_of(c)), ++depth) {
            if (c == target) return true;
        }
        return false;
    }
    std::lock_guard lock(g_objc_mtx);
    ObjcClass* target = normalize_class(cls);
    for (ObjcClass* c = self ? normalize_class(self->isa) : nullptr; c; c = normalize_class(c->superclass)) {
        if (c == target) return true;
    }
    return false;
}
bool ns_responds_to(ObjcObject* self, SEL, SEL target) {
    if (!self || !target) return false;
    std::lock_guard lock(g_objc_mtx);
    for (ObjcClass* c = normalize_class(self->isa); c; c = normalize_class(c->superclass)) {
        if (c->methods.count(target)) return true;
    }
    return false;
}
// -[NSObject methodSignatureForSelector:]: nil, which is Foundation's answer for a selector the receiver does not
// implement (callers probe optional API with it before building an NSInvocation). Host methods carry no type
// encodings, so an implemented selector has no NSMethodSignature either: that case is logged as a gap, once per
// class + selector, because the caller will then treat the method as missing.
void* ns_method_signature(ObjcObject* self, SEL, SEL target) {
    const bool responds = ns_responds_to(self, nullptr, target);
    const char* cls_name = (self && self->isa && self->isa->name) ? self->isa->name : "<nil>";
    static std::mutex s_mtx;
    static std::unordered_set<std::string> s_logged;
    const std::string key = std::string(cls_name) + "::" + (target ? target : "<null>");
    std::lock_guard lock(s_mtx);
    if (s_logged.insert(key).second) {
        if (responds) {
            CYP_LOGW(kTag, "[%s methodSignatureForSelector:%s] -> nil: implemented, but NSMethodSignature is not "
                     "supported (the caller sees the method as missing)", cls_name, target ? target : "<null>");
        } else {
            CYP_LOGI(kTag, "[%s methodSignatureForSelector:%s] -> nil (not implemented)", cls_name,
                     target ? target : "<null>");
        }
    }
    return nullptr;
}

// Runtime C API
void* rt_objc_alloc(ObjcClass* cls) {
    ObjcClass* norm = normalize_class(cls);
    // objc4's objc_alloc sends +alloc when the class overrides it, as NSAutoreleasePool does here (nspool_alloc).
    if (norm && norm == g_pool_class && !legacy()) return pool_object_alloc(norm);
    return alloc_object(norm, norm ? norm->instance_size : sizeof(ObjcObject));
}
void* rt_objc_alloc_init(ObjcClass* cls) {
    static const SEL s_init = register_selector("init");
    void* obj = rt_objc_alloc(cls);
    return cyp_objc_msgSend(obj, s_init);
}
void* rt_objc_retain(void* obj) {
    retain_object(static_cast<ObjcObject*>(obj));
    return obj;
}
void rt_objc_release(void* obj) { release_object(static_cast<ObjcObject*>(obj)); }
// The return-value pair: on the legacy paths it is not elided (the callee's reference goes to the pool, the caller
// takes its own; same net result, a pool pop later). On the new paths (runtime audit O10) objc4's handshake: when the
// caller carries the `mov x29, x29` marker, the callee's reference is handed over and both halves are skipped (see
// autorelease_return_value for where that applies). For classes that are not pool-managed autorelease_object does
// nothing and the pair leaves one reference for ever, as before 0.1.96, on both paths.
void* rt_objc_autorelease(void* obj) { return autorelease_object(static_cast<ObjcObject*>(obj)); }
// The game reaches this through its __stubs (adrp / ldr / br x16), which keep x30: our return address is the one the
// game's method would have returned to, i.e. the caller's return point when the method tail-called us.
void* rt_objc_autoreleaseReturnValue(void* obj) {
    if (legacy()) return autorelease_object(static_cast<ObjcObject*>(obj));
    return autorelease_return_value(static_cast<ObjcObject*>(obj), __builtin_return_address(0));
}
void* rt_objc_retainAutoreleasedReturnValue(void* obj) {
    if (!legacy() && take_return_value(static_cast<ObjcObject*>(obj))) return obj;
    return rt_objc_retain(obj);
}
// Not imported by the 2.5 game binary (only objc_retainAutoreleasedReturnValue is); provided with objc4's semantics so
// that the handshake is complete. claim = retain-or-take (no marker needed in objc4 since macOS 13); unsafeClaim =
// the caller keeps nothing: a handed-over reference is released at once, otherwise the object stays in its pool.
void* rt_objc_claimAutoreleasedReturnValue(void* obj) { return rt_objc_retainAutoreleasedReturnValue(obj); }
void* rt_objc_unsafeClaimAutoreleasedReturnValue(void* obj) {
    if (!legacy() && take_return_value(static_cast<ObjcObject*>(obj))) release_object(static_cast<ObjcObject*>(obj));
    return obj;
}
void* rt_objc_retainAutorelease(void* obj) {
    rt_objc_retain(obj);
    return autorelease_object(static_cast<ObjcObject*>(obj));
}
void* rt_objc_autoreleasePoolPush() { return autorelease_pool_push(); }
void rt_objc_autoreleasePoolPop(void* token) { autorelease_pool_pop(token); }
void rt_objc_storeStrong(void** location, void* obj) {
    void* prev = *location;
    if (obj != prev) {
        rt_objc_retain(obj);
        *location = obj;
        rt_objc_release(prev);
    }
}
ObjcClass* rt_objc_opt_class(void* obj) { return class_of(static_cast<ObjcObject*>(obj)); }
bool rt_objc_opt_isKindOfClass(void* obj, ObjcClass* cls) {
    return ns_is_kind_of(static_cast<ObjcObject*>(obj), nullptr, cls);
}
bool rt_objc_opt_respondsToSelector(void* obj, SEL sel) {
    return ns_responds_to(static_cast<ObjcObject*>(obj), nullptr, sel);
}
void* rt_objc_getAssociatedObject(void* obj, const void* key) {
    std::lock_guard lock(g_objc_mtx);
    auto oit = g_assoc_objects.find(obj);
    if (oit == g_assoc_objects.end()) return nullptr;
    auto kit = oit->second.find(key);
    return (kit != oit->second.end()) ? kit->second : nullptr;
}
void rt_objc_setAssociatedObject(void* obj, const void* key, void* value, uintptr_t /*policy*/) {
    std::lock_guard lock(g_objc_mtx);
    if (value) g_assoc_objects[obj][key] = value;
    else g_assoc_objects[obj].erase(key);
}
void rt_objc_copyStruct(void* dest, const void* src, ptrdiff_t size, bool /*atomic*/, bool /*hasStrong*/) {
    if (dest && src && size > 0) std::memcpy(dest, src, static_cast<size_t>(size));
}
// Compiler-synthesized accessors of `atomic` / non-trivial ObjC properties (objc4 objc-accessors.mm).
// Before 0.1.20 getProperty returned nil and the setters did nothing: every such property of the game's
// own classes read as nil (e.g. -[GameApplicationDelegate connectedControllers], so the controller was
// never assigned to a player). Atomic slots are guarded by address-striped locks like objc4's PropertyLocks.
std::mutex& property_lock(const void* slot) {
    static std::mutex s_locks[64];
    return s_locks[(reinterpret_cast<uintptr_t>(slot) >> 4) & 63];
}
void* rt_objc_getProperty(void* self, SEL /*cmd*/, ptrdiff_t offset, bool atomic) {
    if (!self) return nullptr;
    void** slot = reinterpret_cast<void**>(static_cast<uint8_t*>(self) + offset);
    if (!atomic) return *slot;
    std::lock_guard lock(property_lock(slot));
    return *slot;  // +0 (no autorelease pools here; objc4 returns retain+autorelease, net +0)
}
void set_property_impl(void* self, ptrdiff_t offset, void* new_value, bool atomic) {
    if (!self) return;
    void** slot = reinterpret_cast<void**>(static_cast<uint8_t*>(self) + offset);
    rt_objc_retain(new_value);
    void* old = nullptr;
    if (atomic) {
        std::lock_guard lock(property_lock(slot));
        old = *slot;
        *slot = new_value;
    } else {
        old = *slot;
        *slot = new_value;
    }
    rt_objc_release(old);
}
void rt_objc_setProperty_atomic(void* self, SEL /*cmd*/, void* new_value, ptrdiff_t offset) {
    set_property_impl(self, offset, new_value, true);
}
void rt_objc_setProperty_nonatomic(void* self, SEL /*cmd*/, void* new_value, ptrdiff_t offset) {
    set_property_impl(self, offset, new_value, false);
}
void* rt_objc_getProtocol(const char* /*name*/) { return nullptr; }
// Called by fast enumeration when the collection's mutation counter changed under it. Foundation raises
// NSGenericException ("Collection was mutated while being enumerated"); nothing here can catch that, so this logs the
// collection and the guest call site, then aborts.
void rt_objc_enumerationMutation(void* obj) {
    const bool valid = is_valid_heap_objc_ptr(obj) && static_cast<ObjcObject*>(obj)->isa;
    const ObjcClass* cls = valid ? normalize_class(static_cast<ObjcObject*>(obj)->isa) : nullptr;
    void* caller = __builtin_return_address(0);
    const ThreadLabel thread;
    CYP_LOGE(kTag, "objc_enumerationMutation: collection %p (%s) was mutated while being enumerated; called from %p "
             "(game vm 0x%llx), thread %s. Aborting (Foundation raises NSGenericException here).", obj,
             (cls && cls->name) ? cls->name : "?", caller, static_cast<unsigned long long>(game_vm_of(caller)),
             thread.text);
    std::abort();
}
// objc4 forwards both to libc++abi: with ___objc_personality_v0 = __gxx_personality_v0 (register_objc_runtime) the
// exception that reaches an @catch / @finally landing pad is a C++ exception and must be begun and ended as one.
void* rt_objc_begin_catch(void* exc) { return __cxa_begin_catch(exc); }
void rt_objc_end_catch() { __cxa_end_catch(); }

}  // namespace

void load_raw_method_list(ObjcClass* target, uint64_t base_methods_addr) {
    if (!target || !base_methods_addr) return;
    const auto* mlist = reinterpret_cast<const RawObjcMethodList*>(base_methods_addr);
    bool is_small = (mlist->entsize_and_flags & 0x80000000u) != 0;
    uint32_t entsize = mlist->entsize_and_flags & 0xFFFFu;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(mlist) + sizeof(RawObjcMethodList);
    if (!is_small && entsize >= sizeof(RawObjcMethod)) {
        for (uint32_t m = 0; m < mlist->count; ++m) {
            const auto* meth = reinterpret_cast<const RawObjcMethod*>(ptr + m * entsize);
            if (meth->name && meth->imp) {
                register_method(target, reinterpret_cast<const char*>(meth->name),
                                reinterpret_cast<IMP>(meth->imp));
            }
        }
    } else if (is_small && entsize == 12) {
        for (uint32_t m = 0; m < mlist->count; ++m) {
            const int32_t* offs = reinterpret_cast<const int32_t*>(ptr + m * 12);
            const int8_t* base = reinterpret_cast<const int8_t*>(offs);
            const char* const* mname_ptr = reinterpret_cast<const char* const*>(base + offs[0]);
            const void* imp = reinterpret_cast<const void*>(base + 8 + offs[2]);
            if (mname_ptr && *mname_ptr && imp) {
                register_method(target, *mname_ptr, const_cast<void*>(imp));
            }
        }
    }
}

namespace {
// Arms the autorelease checkpoint (objc_runtime.hpp) in the game's frame-generation present thread, vm 0x103a96518.
// Its loop (0x103a965d8..0x103a969dc) runs twice per queued frame: -nextDrawable, -commandBuffer, encodeWaitForEvent,
// -blitCommandEncoder + copy + endEncoding, encodeSignalEvent, presentDrawable[:afterMinimumDuration:], commit. All of
// it is plain objc_msgSend (metal-cpp style, no ARC) and no pool is ever pushed, so each presented frame left a
// drawable, a command buffer and a blit encoder in the thread's pool-less autorelease list for good (~5000 of each
// after a few minutes of frame generation, audit 2026-11-30). At 0x103a969bc the iteration has committed both
// command buffers and calls std::mutex::lock (the frames-in-flight counter): the checkpoint fires there. The words
// around the call are compared first; a different game build leaves it disarmed.
void arm_fg_present_checkpoint(const loader::LoadedImage& img) {
    constexpr uint64_t kWindowVm = 0x103a969a8;
    constexpr uint64_t kReturnVm = 0x103a969c0;  // after `bl std::mutex::lock` at 0x103a969bc
    static constexpr uint32_t kExpected[] = {
        0xf9401be0,  // ldr  x0, [sp, #0x30]
        0xb4000400,  // cbz  x0, 0x103a96a2c
        0x3940e3e8,  // ldrb w8, [sp, #0x38]
        0x7100051f,  // cmp  w8, #0x1
        0x540002a0,  // b.eq 0x103a96a0c
        0x94604762,  // bl   0x1052a8744 (stub: std::__1::mutex::lock)
        0x3900e3f9,  // strb w25, [sp, #0x38]
        0xb9411668,  // ldr  w8, [x19, #0x114]
        0x71000508,  // subs w8, w8, #0x1
        0xb9011668,  // str  w8, [x19, #0x114]
    };
    const auto* first = static_cast<const uint8_t*>(img.vm_to_host(kWindowVm));
    const auto* last = static_cast<const uint8_t*>(img.vm_to_host(kWindowVm + sizeof(kExpected) - 1));
    if (!first || !last || std::memcmp(first, kExpected, sizeof(kExpected)) != 0) {
        CYP_LOGW(kTag, "Autorelease checkpoint NOT armed: the code at vm 0x%llx is not the frame-generation present "
                 "loop this runtime knows (different game build?). Its drawables / command buffers / blit encoders "
                 "will stay alive (the pool-less autorelease warning names that thread).",
                 static_cast<unsigned long long>(kWindowVm));
        return;
    }
    const auto ra = reinterpret_cast<uintptr_t>(img.vm_to_host(kReturnVm));
    g_autorelease_checkpoint_ra.store(ra, std::memory_order_release);
    CYP_LOGI(kTag, "Autorelease checkpoint armed: frame-generation present thread, std::mutex::lock returning to vm "
             "0x%llx (host %p); its pool-less autoreleases are released once per loop iteration",
             static_cast<unsigned long long>(kReturnVm), reinterpret_cast<void*>(ra));
}
}  // namespace

void register_macho_objc_metadata(const loader::LoadedImage& img) {
    if (img.parsed.header.filetype == macho::kMhExecute) {
        g_main_slide.store(img.slide, std::memory_order_relaxed);
        g_main_span_end.store(img.span_start + img.span_size, std::memory_order_relaxed);
        g_main_span_start.store(img.span_start, std::memory_order_relaxed);
        arm_fg_present_checkpoint(img);
    }

    // Intern all __objc_selrefs pointers so selector comparisons work
    for (const char* seg_name : {"__DATA", "__DATA_CONST"}) {
        if (const auto* sec = img.parsed.find_section(seg_name, "__objc_selrefs")) {
            auto** refs = reinterpret_cast<const char**>(img.vm_to_host(sec->addr));
            size_t cnt = sec->size / sizeof(char*);
            for (size_t i = 0; i < cnt; ++i) {
                if (refs[i]) refs[i] = register_selector(refs[i]);
            }
        }
    }

    // Pass 1: register all guest classes from __objc_classlist and record raw -> host ObjcClass* mapping
    struct PendingClass {
        RawObjcClass* raw;
        const RawObjcClassRo* ro;
        ObjcClass* host;
    };
    std::vector<PendingClass> pending;

    for (const char* seg_name : {"__DATA_CONST", "__DATA"}) {
        if (const auto* sec = img.parsed.find_section(seg_name, "__objc_classlist")) {
            auto** raw_classes = reinterpret_cast<RawObjcClass**>(img.vm_to_host(sec->addr));
            size_t cnt = sec->size / sizeof(RawObjcClass*);
            for (size_t i = 0; i < cnt; ++i) {
                RawObjcClass* rc = raw_classes[i];
                if (!rc) continue;
                auto* ro = reinterpret_cast<const RawObjcClassRo*>(rc->data & ~0x7ULL);
                if (!ro || !ro->name) continue;
                const char* cname = reinterpret_cast<const char*>(ro->name);
                ObjcClass* registered = register_class(cname, g_ns_object_class,
                                                       std::max<size_t>(ro->instance_size, sizeof(ObjcObject)));
                {
                    // Both views of the map change together (normalize_class reads the lock-free one on the new
                    // paths, g_raw_class_map on the legacy paths).
                    std::unique_lock lock(g_raw_mtx);
                    g_raw_class_map[rc] = registered;
                    raw_map_set_locked(rc, registered);
                    if (rc->isa && registered->isa) {
                        g_raw_class_map[reinterpret_cast<const void*>(rc->isa)] = registered->isa;
                        raw_map_set_locked(reinterpret_cast<const void*>(rc->isa), registered->isa);
                    }
                }
                pending.push_back({rc, ro, registered});
            }
        }
    }

    // Pass 2: link superclasses (including guest-to-guest) & load instance + class methods
    for (const auto& pc : pending) {
        ObjcClass* super_cls = g_ns_object_class;
        if (pc.raw->superclass) {
            super_cls = normalize_class(reinterpret_cast<void*>(pc.raw->superclass));
        }
        // Atomic stores: isKindOfClass reads the links without a lock on the new paths (superclass_of).
        __atomic_store_n(&pc.host->superclass, super_cls, __ATOMIC_RELEASE);
        if (pc.host->isa && super_cls && super_cls->isa) {
            __atomic_store_n(&pc.host->isa->superclass, super_cls->isa, __ATOMIC_RELEASE);
        }
        load_raw_method_list(pc.host, pc.ro->base_methods);
        if (pc.raw->isa && pc.host->isa) {
            const auto* meta_rc = reinterpret_cast<const RawObjcClass*>(pc.raw->isa);
            const auto* meta_ro = reinterpret_cast<const RawObjcClassRo*>(meta_rc->data & ~0x7ULL);
            if (meta_ro) {
                load_raw_method_list(pc.host->isa, meta_ro->base_methods);
            }
        }
        CYP_LOGI(kTag, "Registered guest ObjC class: %s (inst=%u)", pc.host->name, pc.ro->instance_size);
    }
    // Superclass links changed outside the method tables: cached lookups through these classes may be stale.
    imp_cache_invalidate();

    // Pass 3: rewrite __objc_classrefs and __objc_superrefs from RawObjcClass* to host ObjcClass*
    for (const char* seg_name : {"__DATA", "__DATA_CONST"}) {
        for (const char* sec_name : {"__objc_classrefs", "__objc_superrefs"}) {
            if (const auto* sec = img.parsed.find_section(seg_name, sec_name)) {
                auto** refs = reinterpret_cast<void**>(img.vm_to_host(sec->addr));
                size_t cnt = sec->size / sizeof(void*);
                for (size_t i = 0; i < cnt; ++i) {
                    if (refs[i]) {
                        refs[i] = normalize_class(refs[i]);
                    }
                }
            }
        }
    }
}

namespace {
void log_paths_mode(const char* source) {
    if (legacy()) {
        CYP_LOGI(kTag, "ObjC runtime paths: LEGACY (%s): shared_mutex normalize_class, shared object / autorelease "
                 "counters, calloc'ed NSAutoreleasePool objects, isKindOfClass and objc_msgSendSuper2 under the runtime "
                 "mutex, no return-value handshake", source);
    } else {
        CYP_LOGI(kTag, "ObjC runtime paths: new (%s): lock-free normalize_class, per-thread object / autorelease "
                 "counters, NSAutoreleasePool free list, isKindOfClass without the mutex, objc_msgSendSuper2 cache, "
                 "return-value handshake (mov x29,x29)", source);
    }
}
}  // namespace

void set_legacy_paths(bool legacy_on) {
    g_legacy_paths.on.store(legacy_on, std::memory_order_relaxed);
    g_legacy_paths_set.store(true, std::memory_order_relaxed);
    log_paths_mode("set_legacy_paths");
}

bool legacy_paths() { return legacy(); }

void register_objc_runtime(loader::SymbolResolver& resolver) {
    if (!g_ns_object_class) {
        g_ns_object_meta = new ObjcClass();
        g_ns_object_meta->name = "NSObject";
        g_ns_object_meta->is_metaclass = true;
        g_ns_object_meta->isa = g_ns_object_meta;

        g_ns_object_class = new ObjcClass();
        g_ns_object_class->name = "NSObject";
        g_ns_object_class->isa = g_ns_object_meta;
        g_ns_object_meta->superclass = g_ns_object_class;
        g_ns_object_meta->stats_index = g_next_stats_index.fetch_add(1, std::memory_order_relaxed);
        g_ns_object_class->stats_index = g_next_stats_index.fetch_add(1, std::memory_order_relaxed);

        {
            std::lock_guard lock(g_objc_mtx);
            g_classes["NSObject"] = g_ns_object_class;
        }

        register_class_method(g_ns_object_class, "alloc", reinterpret_cast<IMP>(&ns_alloc));
        register_class_method(g_ns_object_class, "new", reinterpret_cast<IMP>(&ns_new));
        register_method(g_ns_object_class, "init", reinterpret_cast<IMP>(&ns_init));
        register_method(g_ns_object_class, "retain", reinterpret_cast<IMP>(&ns_retain));
        register_method(g_ns_object_class, "release", reinterpret_cast<IMP>(&ns_release));
        register_method(g_ns_object_class, "autorelease", reinterpret_cast<IMP>(&ns_autorelease));
        register_method(g_ns_object_class, "class", reinterpret_cast<IMP>(&ns_class));
        register_method(g_ns_object_class, "isKindOfClass:", reinterpret_cast<IMP>(&ns_is_kind_of));
        register_method(g_ns_object_class, "respondsToSelector:", reinterpret_cast<IMP>(&ns_responds_to));
        register_method(g_ns_object_class, "methodSignatureForSelector:", reinterpret_cast<IMP>(&ns_method_signature));

        // The game's Metal backend brackets its work with NSAutoreleasePool objects (metal-cpp NS::AutoreleasePool).
        ObjcClass* pool_cls = register_class("NSAutoreleasePool", g_ns_object_class, sizeof(NSAutoreleasePoolObj));
        g_pool_class = pool_cls;
        // Own +alloc (it was NSObject's) for the per-thread free list of pool objects; on the legacy paths it
        // forwards to ns_alloc.
        register_class_method(pool_cls, "alloc", reinterpret_cast<IMP>(&nspool_alloc));
        register_class_method(pool_cls, "new", reinterpret_cast<IMP>(&nspool_new));
        register_method(pool_cls, "init", reinterpret_cast<IMP>(&nspool_init));
        register_method(pool_cls, "drain", reinterpret_cast<IMP>(&nspool_drain));
        register_method(pool_cls, "release", reinterpret_cast<IMP>(&nspool_drain));
        register_method(pool_cls, "addObject:", reinterpret_cast<IMP>(&nspool_add_object));
    }

    auto reg = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("libobjc.A.dylib", name, reinterpret_cast<void*>(ptr));
    };

    reg("_OBJC_CLASS_$_NSObject", g_ns_object_class);
    reg("_OBJC_METACLASS_$_NSObject", g_ns_object_meta);
    reg("__objc_empty_cache", g_empty_cache);
    reg("_objc_msgSend", &cyp_objc_msgSend);
    reg("_objc_msgSendSuper2", &cyp_objc_msgSendSuper2);
    reg("_objc_alloc", &rt_objc_alloc);
    reg("_objc_alloc_init", &rt_objc_alloc_init);
    reg("_objc_retain", &rt_objc_retain);
    reg("_objc_release", &rt_objc_release);
    reg("_objc_autorelease", &rt_objc_autorelease);
    reg("_objc_autoreleaseReturnValue", &rt_objc_autoreleaseReturnValue);
    reg("_objc_retainAutoreleasedReturnValue", &rt_objc_retainAutoreleasedReturnValue);
    reg("_objc_claimAutoreleasedReturnValue", &rt_objc_claimAutoreleasedReturnValue);
    reg("_objc_unsafeClaimAutoreleasedReturnValue", &rt_objc_unsafeClaimAutoreleasedReturnValue);
    reg("_objc_retainAutorelease", &rt_objc_retainAutorelease);
    reg("_objc_autoreleasePoolPush", &rt_objc_autoreleasePoolPush);
    reg("_objc_autoreleasePoolPop", &rt_objc_autoreleasePoolPop);
    reg("_objc_storeStrong", &rt_objc_storeStrong);
    reg("_objc_opt_class", &rt_objc_opt_class);
    reg("_objc_opt_isKindOfClass", &rt_objc_opt_isKindOfClass);
    reg("_objc_opt_respondsToSelector", &rt_objc_opt_respondsToSelector);
    reg("_sel_registerName", &register_selector);
    reg("_objc_lookUpClass", &rt_lookup_class_logged);
    reg("_objc_getClass", &rt_lookup_class_logged);
    reg("_objc_getRequiredClass", &rt_lookup_class_logged);
    reg("_objc_getProtocol", &rt_objc_getProtocol);
    reg("_objc_getProperty", &rt_objc_getProperty);
    reg("_objc_setProperty_atomic", &rt_objc_setProperty_atomic);
    reg("_objc_setProperty_nonatomic", &rt_objc_setProperty_nonatomic);
    reg("_objc_getAssociatedObject", &rt_objc_getAssociatedObject);
    reg("_objc_setAssociatedObject", &rt_objc_setAssociatedObject);
    reg("_objc_copyStruct", &rt_objc_copyStruct);
    reg("_objc_enumerationMutation", &rt_objc_enumerationMutation);
    reg("_objc_begin_catch", &rt_objc_begin_catch);
    reg("_objc_end_catch", &rt_objc_end_catch);
    // objc4's __objc_personality_v0 is a forwarder to __gxx_personality_v0 (ObjC exceptions are C++ exceptions whose
    // @catch type is an objc_ehtype_t). In this game only the Wwise AVAudioEngine sink (20 functions at vm
    // 0x100498240..0x10049adcc) uses it: ARC cleanups and four @catch sites. Before the runtime audit of
    // 2026-11-30 it returned 0 (_URC_NO_REASON), which libunwind's search phase turns into _URC_FATAL_PHASE1_ERROR:
    // any exception unwinding through one of those frames ended in std::terminate. OBJC_EHTYPE_$_NSException carries a
    // real host type_info vtable (frameworks_ext.cpp), so its can_catch() answers "no" to every C++ exception, as
    // objc4's does.
    reg("___objc_personality_v0", &__gxx_personality_v0);

    if (!g_legacy_paths_set.load(std::memory_order_relaxed)) log_paths_mode("default; set_legacy_paths not called");
}

}  // namespace cyport::objc
