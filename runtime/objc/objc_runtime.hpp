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
    // Host-allocated instances (alloc_object): alive now, created so far, and -autorelease / objc_autorelease calls
    // that were NOT honoured because the class is not pool-managed (see set_pool_managed). Logged by
    // log_object_stats.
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
// Diagnostic switch (marker file cyport_no_autorelease): false = every autorelease is a no-op again.
void set_autorelease_enabled(bool enabled);
bool autorelease_enabled();
void set_pool_managed(ObjcClass* cls, bool managed);
// Marks every registered class whose name starts with one of `prefixes`; returns how many were marked.
size_t set_pool_managed_by_prefix(std::initializer_list<const char*> prefixes);
// One "ObjC objects" log line: live / created-per-frame counts of the busiest classes, autorelease pool activity,
// and the classes whose autoreleases were ignored. `frames` = frames presented in the window.
void log_object_stats(double secs, uint64_t frames);

// Parses __objc_classlist and patches __objc_selrefs / __objc_imageinfo on a loaded Mach-O image.
void register_macho_objc_metadata(const loader::LoadedImage& img);

// Registers all 32 libobjc.A.dylib symbols (and NSObject class/metaclass) into SymbolResolver.
void register_objc_runtime(loader::SymbolResolver& resolver);

// Native ARM64 dispatchers
extern "C" void* cyp_objc_msgSend(void* self, SEL op, ...);
extern "C" void* cyp_objc_msgSendSuper2(ObjcSuper* sup, SEL op, ...);

}  // namespace cyport::objc
