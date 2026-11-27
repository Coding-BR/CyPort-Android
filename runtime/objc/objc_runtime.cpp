#include "objc_runtime.hpp"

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

ObjcClass* normalize_class(void* ptr) {
    if (!ptr) return nullptr;
    std::shared_lock lock(g_raw_mtx);
    auto it = g_raw_class_map.find(ptr);
    if (it != g_raw_class_map.end()) return it->second;
    return static_cast<ObjcClass*>(ptr);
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
// that lookup ran bumps the epoch, and the possibly stale result is then not cached.
void imp_cache_insert(uintptr_t isa, uintptr_t sel, uintptr_t imp, uint64_t epoch) {
    if (isa == 0 || sel == 0 || imp == 0) return;
    std::lock_guard lock(g_imp_cache_mtx);
    if (g_imp_epoch.load(std::memory_order_relaxed) != epoch) return;
    ImpCache* c = cyp_objc_imp_cache.load(std::memory_order_relaxed);
    if (!c || (c->count + 1) * 2 > c->mask + 1) {
        // Grow (or create): keep the load factor <= 1/2, so a probe always meets an empty slot quickly.
        const uint64_t cap = c ? (c->mask + 1) * 2 : kImpCacheMinCapacity;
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
        cyp_objc_imp_cache.store(n, std::memory_order_release);
        c = n;
    }
    imp_cache_put_locked(c, isa, sel, imp);
}

// Method tables or class links changed: every cached lookup may be stale.
void imp_cache_invalidate() {
    std::lock_guard lock(g_imp_cache_mtx);
    g_imp_epoch.fetch_add(1, std::memory_order_relaxed);
    ImpCache* c = cyp_objc_imp_cache.exchange(nullptr, std::memory_order_acq_rel);
    if (c) {
        g_imp_cache_retired.push_back(c);
        g_imp_invalidations.fetch_add(1, std::memory_order_relaxed);
    }
}

// Fallback IMP for unimplemented selectors: logs once per (class, sel) and returns 0. Cached like any IMP, so it
// runs on every such message: the "already logged" check must stay cheap (pointer pair, no string building).
uintptr_t unimplemented_sel_fallback(void* self, SEL op) {
    struct PairHash {
        size_t operator()(const std::pair<const void*, const void*>& p) const noexcept {
            return std::hash<const void*>{}(p.first) * 31 ^ std::hash<const void*>{}(p.second);
        }
    };
    static std::mutex s_warn_mtx;
    static std::unordered_set<std::pair<const void*, const void*>, PairHash> s_warned;
    const ObjcClass* cls = self ? static_cast<ObjcObject*>(self)->isa : nullptr;
    bool first = false;
    {
        std::lock_guard lock(s_warn_mtx);
        first = s_warned.size() < 4096 && s_warned.insert({cls, op}).second;
    }
    if (first) {
        const char* cls_name = (cls && cls->name) ? cls->name : "<nil>";
        CYP_LOGW(kTag, "Unimplemented ObjC selector: [%s %s]", cls_name, op ? op : "<null>");
    }
    return 0;
}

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

    auto* cls = new ObjcClass();
    cls->name = meta->name;
    cls->isa = meta;
    cls->superclass = superclass;
    cls->instance_size = instance_size;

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
    cls = normalize_class(cls);  // shared lock on the raw-class map only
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
    if (cls) {
        cls->live.fetch_add(1, std::memory_order_relaxed);
        cls->created.fetch_add(1, std::memory_order_relaxed);
    }
    auto* obj = reinterpret_cast<ObjcObject*>(raw + sizeof(HostObjHeader));
    obj->isa = cls;
    return obj;
}

namespace {
bool is_valid_heap_objc_ptr(const void* p) {
    uintptr_t u = reinterpret_cast<uintptr_t>(p) & 0x00FFFFFFFFFFFFFFULL;
    return u >= 0x10000ULL && (u & 0x7ULL) == 0;
}
}  // namespace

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
            if (hdr->cls) hdr->cls->live.fetch_sub(1, std::memory_order_relaxed);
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
    std::vector<ObjcObject*> objs;  // autoreleased objects, oldest first
    uint32_t depth = 0;             // pools open on this thread
    bool warned = false;
    void drain_to(size_t mark) {
        // Releasing may autorelease more objects or open and close pools: always take the newest entry.
        while (objs.size() > mark) {
            ObjcObject* o = objs.back();
            objs.pop_back();
            g_ar_released.fetch_add(1, std::memory_order_relaxed);
            release_object(o);
        }
    }
    ~PoolTls() { drain_to(0); }  // thread exit: objc4 also releases what is left
};
PoolTls& pool_tls() {
    thread_local PoolTls t;
    return t;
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
    g_ar_pushes.fetch_add(1, std::memory_order_relaxed);
    // Token = number of objects below this pool + 1 (never null). Popping an outer pool also pops the inner ones.
    return reinterpret_cast<void*>(static_cast<uintptr_t>(t.objs.size()) + 1);
}

void autorelease_pool_pop(void* token) {
    if (!token) return;
    PoolTls& t = pool_tls();
    const size_t mark = static_cast<size_t>(reinterpret_cast<uintptr_t>(token) - 1);
    if (t.depth) --t.depth;
    if (mark <= t.objs.size()) t.drain_to(mark);
}

ObjcObject* autorelease_object(ObjcObject* obj) {
    if (!is_valid_heap_objc_ptr(obj)) return obj;
    auto* hdr = reinterpret_cast<HostObjHeader*>(reinterpret_cast<uint8_t*>(obj) - sizeof(HostObjHeader));
    if (hdr->magic != kHostObjMagic) return obj;  // constant / static object: nothing to release
    ObjcClass* cls = hdr->cls;
    if (!cls || !cls->pool_managed.load(std::memory_order_relaxed) || !autorelease_enabled()) {
        if (cls) cls->autorelease_ignored.fetch_add(1, std::memory_order_relaxed);
        g_ar_ignored.fetch_add(1, std::memory_order_relaxed);
        return obj;
    }
    PoolTls& t = pool_tls();
    t.objs.push_back(obj);
    g_ar_added.fetch_add(1, std::memory_order_relaxed);
    if (t.depth == 0) {
        // No pool on this thread: the object lives until the thread exits, as with objc4 (which logs "autoreleased
        // with no pool in place - just leaking"). Named once per thread so that a busy pool-less thread shows up.
        g_ar_no_pool.fetch_add(1, std::memory_order_relaxed);
        if (!t.warned && t.objs.size() >= 4096) {
            t.warned = true;
            CYP_LOGW(kTag, "Autorelease: this thread has released no pool for %zu autoreleased objects (latest "
                     "class %s): they stay alive until the thread exits", t.objs.size(), cls->name ? cls->name : "?");
        }
    }
    return obj;
}

void log_object_stats(double secs, uint64_t frames) {
    struct Row {
        const char* name;
        int64_t live;
        uint64_t created, ignored;
    };
    static std::unordered_map<const ObjcClass*, std::pair<uint64_t, uint64_t>> s_prev;  // created, ignored
    static uint64_t s_added = 0, s_released = 0, s_no_pool = 0, s_pushes = 0;
    std::vector<Row> rows;
    int64_t total_live = 0;
    {
        std::lock_guard lock(g_objc_mtx);
        for (const auto& [name, cls] : g_classes) {
            const int64_t live = cls->live.load(std::memory_order_relaxed);
            const uint64_t created = cls->created.load(std::memory_order_relaxed);
            const uint64_t ignored = cls->autorelease_ignored.load(std::memory_order_relaxed);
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
    const uint64_t added = g_ar_added.load(std::memory_order_relaxed);
    const uint64_t released = g_ar_released.load(std::memory_order_relaxed);
    const uint64_t no_pool = g_ar_no_pool.load(std::memory_order_relaxed);
    const uint64_t pushes = g_ar_pushes.load(std::memory_order_relaxed);
    CYP_LOGI(kTag, "ObjC objects %.1fs: %lld live | most live (created per frame):%s | autorelease%s: %.1f/frame "
             "added, %.1f/frame released by pools, %.1f pools/frame, %.1f/frame on threads without a pool, %llu "
             "waiting | not pool-managed (autorelease ignored):%s",
             secs, static_cast<long long>(total_live), by_live.c_str(), autorelease_enabled() ? "" : " (OFF)",
             static_cast<double>(added - s_added) / f, static_cast<double>(released - s_released) / f,
             static_cast<double>(pushes - s_pushes) / f, static_cast<double>(no_pool - s_no_pool) / f,
             static_cast<unsigned long long>(added - released), by_ignored.empty() ? " none" : by_ignored.c_str());
    s_added = added;
    s_released = released;
    s_no_pool = no_pool;
    s_pushes = pushes;
}

// Slow path of cyp_objc_msgSend (cache miss, or a receiver the assembly probe does not handle).
extern "C" IMP cyp_objc_lookup_imp(ObjcObject* self, SEL op) {
    if (!is_valid_heap_objc_ptr(self) || !op) return reinterpret_cast<IMP>(&unimplemented_sel_fallback);
    g_imp_slow_lookups.fetch_add(1, std::memory_order_relaxed);
    const uint64_t epoch = g_imp_epoch.load(std::memory_order_acquire);
    ObjcClass* cls = nullptr;
    {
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
    IMP found = reinterpret_cast<IMP>(&unimplemented_sel_fallback);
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

extern "C" IMP cyp_objc_lookup_super_imp(ObjcSuper* sup, SEL op) {
    if (!sup || !sup->receiver || !sup->super_class || !op) {
        return reinterpret_cast<IMP>(&unimplemented_sel_fallback);
    }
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
    return reinterpret_cast<IMP>(&unimplemented_sel_fallback);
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
    "1:\n"
    "  mov x0, #0\n"
    "  mov x1, #0\n"
    "  fmov d0, xzr\n"
    "  fmov d1, xzr\n"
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
    "  ret\n"
);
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
struct NSAutoreleasePoolObj : ObjcObject {
    void* token;
};
ObjcObject* nspool_init(NSAutoreleasePoolObj* self, SEL) {
    if (self) self->token = autorelease_pool_push();
    return self;
}
ObjcObject* nspool_new(ObjcClass* cls, SEL s) {
    return nspool_init(static_cast<NSAutoreleasePoolObj*>(ns_alloc(cls, s)), s);
}
void nspool_drain(NSAutoreleasePoolObj* self, SEL) {
    if (!self) return;
    void* token = self->token;
    self->token = nullptr;
    autorelease_pool_pop(token);
    release_object(self);
}
void nspool_add_object(NSAutoreleasePoolObj*, SEL, ObjcObject* obj) { autorelease_object(obj); }
ObjcClass* ns_class(ObjcObject* self, SEL) { return self ? self->isa : nullptr; }
bool ns_is_kind_of(ObjcObject* self, SEL, ObjcClass* cls) {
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
// The return-value pair is not elided (objc4 skips both when the caller carries the `mov x29, x29` marker): the
// callee's reference goes to the pool, the caller takes its own. Same net result, a pool pop later. For classes that
// are not pool-managed autorelease_object does nothing and the pair leaves one reference for ever, as before 0.1.96.
void* rt_objc_autorelease(void* obj) { return autorelease_object(static_cast<ObjcObject*>(obj)); }
void* rt_objc_autoreleaseReturnValue(void* obj) { return autorelease_object(static_cast<ObjcObject*>(obj)); }
void* rt_objc_retainAutoreleasedReturnValue(void* obj) { return rt_objc_retain(obj); }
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
ObjcClass* rt_objc_opt_class(void* obj) {
    return obj ? static_cast<ObjcObject*>(obj)->isa : nullptr;
}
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
void rt_objc_enumerationMutation(void* /*obj*/) { std::abort(); }
void* rt_objc_begin_catch(void* exc) { return exc; }
void rt_objc_end_catch() {}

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

void register_macho_objc_metadata(const loader::LoadedImage& img) {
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
                    std::unique_lock lock(g_raw_mtx);
                    g_raw_class_map[rc] = registered;
                    if (rc->isa && registered->isa) {
                        g_raw_class_map[reinterpret_cast<const void*>(rc->isa)] = registered->isa;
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
        pc.host->superclass = super_cls;
        if (pc.host->isa && super_cls && super_cls->isa) {
            pc.host->isa->superclass = super_cls->isa;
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
    reg("___objc_personality_v0", +[]() -> int { return 0; });
}

}  // namespace cyport::objc
