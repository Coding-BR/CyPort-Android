#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "../loader/macho_mapper.hpp"
#include "../loader/symbol_resolver.hpp"

namespace cyport::objc {

using SEL = const char*;
using IMP = void*;
struct ObjcClass;

struct ObjcObject {
    ObjcClass* isa = nullptr;
    // Host-managed objects carry refcount/magic; guest subclasses follow isa layout.
};

// Selector-name hash for the method tables: heterogeneous lookup (find(const char*) / find(string_view)) without
// building a std::string per lookup, which allocated for every selector longer than 22 characters.
struct SelNameHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
};
using MethodTable = std::unordered_map<std::string, IMP, SelNameHash, std::equal_to<>>;

struct ObjcClass {
    ObjcClass* isa = nullptr;         // metaclass
    ObjcClass* superclass = nullptr;
    void* cache_buckets = nullptr;
    uint64_t cache_mask = 0;
    const char* name = nullptr;
    size_t instance_size = sizeof(ObjcObject);
    MethodTable methods;
    bool is_metaclass = false;
    // Index of this class in the per-thread object counters (objc_runtime.cpp, ThreadStats; 0 = none, the shared
    // atomics below are used). Set once when the class is created.
    uint32_t stats_index = 0;
    // Host-allocated instances (alloc_object): alive now, created so far, and -autorelease / objc_autorelease calls
    // that were NOT honoured because the class is not pool-managed (see set_pool_managed). Logged by
    // log_object_stats. Since the runtime audit O4 these shared atomics are only written on the legacy paths (see
    // set_legacy_paths) or for a class without a stats_index; otherwise each thread counts into its own block and
    // log_object_stats adds both up.
    std::atomic<int64_t> live{0};
    std::atomic<uint64_t> created{0};
    std::atomic<uint64_t> autorelease_ignored{0};
    // true: an autoreleased instance is released when the thread's autorelease pool is popped (Cocoa semantics).
    // false: autorelease is a counted no-op, as before 0.1.96 -- the object keeps that reference for ever. Only
    // classes whose host code holds its references correctly (retains what it stores) are switched to true.
    std::atomic<bool> pool_managed{false};
};

// Method cache statistics of objc_msgSend (slow-path lookups = cache misses, entries = cached (isa, SEL) pairs).
struct ImpCacheStats {
    uint64_t slow_lookups = 0;
    uint64_t entries = 0;
    uint64_t capacity = 0;
    uint64_t invalidations = 0;
};
ImpCacheStats imp_cache_stats();

struct ObjcSuper {
    ObjcObject* receiver = nullptr;
    ObjcClass* super_class = nullptr;
};

// Registers a host shim Objective-C class and its metaclass (e.g. NSObject, NSString, NSWindow, MTLDevice).
ObjcClass* register_class(
    const char* name,
    ObjcClass* superclass,
    size_t instance_size = sizeof(ObjcObject));

void register_method(ObjcClass* cls, const char* sel_name, IMP imp);
void register_class_method(ObjcClass* cls, const char* sel_name, IMP imp);

ObjcClass* lookup_class(const char* name);
SEL register_selector(const char* name);

// Allocates a host ObjC object backed by an arbitrary C++ subclass of ObjcObject.
ObjcObject* alloc_object(ObjcClass* cls, size_t size_bytes);
void retain_object(ObjcObject* obj);
void release_object(ObjcObject* obj);
// Host objects only: `dtor` runs when the last reference is released, just before the memory is freed.
void set_object_dtor(ObjcObject* obj, void (*dtor)(ObjcObject*));

// A host object whose C++ part is really constructed and destroyed: alloc_object() returns calloc'ed memory, so
// without this the default member initializers never run and std::vector / std::string members are never freed.
// T's destructor runs when the last reference is released (it replaces set_object_dtor for the object).
template <typename T, typename... Args>
T* make_object(ObjcClass* cls, Args&&... args) {
    static_assert(std::is_base_of_v<ObjcObject, T>, "make_object<T>: T must derive from ObjcObject");
    ObjcObject* raw = alloc_object(cls, sizeof(T));
    ObjcClass* isa = raw->isa;
    T* obj = new (raw) T(std::forward<Args>(args)...);
    obj->isa = isa;
    set_object_dtor(obj, +[](ObjcObject* o) { static_cast<T*>(o)->~T(); });
    return obj;
}

// --- Autorelease pools --------------------------------------------------------------------------------------------
// Per-thread pool stack with objc4 semantics: objc_autoreleasePoolPush / Pop, NSAutoreleasePool (init = push,
// release / drain = pop) and -autorelease. An object autoreleased on a thread with no pool is released when the
// thread exits (objc4 does the same). Only instances of pool-managed classes take part (ObjcClass::pool_managed).
void* autorelease_pool_push();
void autorelease_pool_pop(void* token);
ObjcObject* autorelease_object(ObjcObject* obj);  // returns obj
class AutoreleasePoolScope {
public:
    AutoreleasePoolScope() : token_(autorelease_pool_push()) {}
    ~AutoreleasePoolScope() { autorelease_pool_pop(token_); }
    AutoreleasePoolScope(const AutoreleasePoolScope&) = delete;
    AutoreleasePoolScope& operator=(const AutoreleasePoolScope&) = delete;

private:
    void* token_;
};
// --- Autorelease checkpoint (workaround for a game bug, docs/workarounds.md) -------------------------------------
// The game's frame-generation present thread (vm 0x103a96518) sends -nextDrawable, -commandBuffer and
// -blitCommandEncoder in a loop without ever opening an autorelease pool, so on a pool-less thread every one of those
// +0 objects stayed alive until the thread exits (never). register_macho_objc_metadata arms a checkpoint at the
// loop's end-of-iteration std::mutex::lock call (return address vm 0x103a969c0) after checking the instruction bytes
// there; the libc++ bridge's mutex lock calls autorelease_checkpoint with its return address. On a hit with no pool
// open, the objects that thread autoreleased since the previous hit are released, like an @autoreleasepool around
// each iteration would.
extern std::atomic<uintptr_t> g_autorelease_checkpoint_ra;  // 0 = not armed
void autorelease_checkpoint_hit();
inline void autorelease_checkpoint(const void* return_address) {
    const uintptr_t ra = g_autorelease_checkpoint_ra.load(std::memory_order_relaxed);
    if (ra != 0 && reinterpret_cast<uintptr_t>(return_address) == ra) autorelease_checkpoint_hit();
}

// --- A/B switch for the runtime audit items O4 and O10 (docs/runtime-audit.md) ----------------------------------
// false (the default) = the new paths: lock-free raw-class map in normalize_class, per-thread object / autorelease
// counters, a per-thread free list of NSAutoreleasePool objects, -isKindOfClass: / objc_opt_isKindOfClass without
// g_objc_mtx, a lookup cache for objc_msgSendSuper2, and the objc_autoreleaseReturnValue ->
// objc_retainAutoreleasedReturnValue hand-off (the `mov x29, x29` return-value handshake).
// true = the paths as they were before (shared_mutex, shared atomics, calloc'ed pools, mutex, no handshake).
// Call it once at startup, before the game runs; it logs one "ObjC runtime paths" line with the mode. Without a
// call, register_objc_runtime logs the default.
void set_legacy_paths(bool legacy);
bool legacy_paths();

// Diagnostic switch (marker file cyport_no_autorelease): false = every autorelease is a no-op again.
void set_autorelease_enabled(bool enabled);
bool autorelease_enabled();
void set_pool_managed(ObjcClass* cls, bool managed);
// Marks every registered class whose name starts with one of `prefixes`; returns how many were marked.
size_t set_pool_managed_by_prefix(std::initializer_list<const char*> prefixes);
// One "ObjC objects" log line: live / created-per-frame counts of the busiest classes, autorelease pool activity,
// and the classes whose autoreleases were ignored; then one "ObjC paths" line: the O4 / O10 fast paths
// (NSAutoreleasePool objects reused, objc_msgSendSuper2 cache, isKindOfClass, return-value handshake).
// `frames` = frames presented in the window.
void log_object_stats(double secs, uint64_t frames);

// Context for log lines elsewhere in the runtime. game_vm_address: the game vm address of a host address inside the
// main executable, 0 outside it (or before register_macho_objc_metadata). object_class: the host class of an object
// (guest classes mapped to their host ObjcClass), nullptr for nil or a pointer that cannot be an object.
uint64_t game_vm_address(const void* host_addr);
const ObjcClass* object_class(const void* obj);

// Parses __objc_classlist and patches __objc_selrefs / __objc_imageinfo on a loaded Mach-O image. For the main
// executable it also records the image range (call sites in log lines are given as game vm addresses) and arms the
// autorelease checkpoint above.
void register_macho_objc_metadata(const loader::LoadedImage& img);

// Registers all 32 libobjc.A.dylib symbols (and NSObject class/metaclass) into SymbolResolver.
void register_objc_runtime(loader::SymbolResolver& resolver);

// Native ARM64 dispatchers
extern "C" void* cyp_objc_msgSend(void* self, SEL op, ...);
extern "C" void* cyp_objc_msgSendSuper2(ObjcSuper* sup, SEL op, ...);

}  // namespace cyport::objc
