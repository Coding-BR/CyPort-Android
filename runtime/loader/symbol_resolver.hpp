#pragma once

#include <pthread.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../core/thread_annotations.hpp"

namespace cyport::loader {

struct ResolvedSymbol {
    void* address = nullptr;
    bool is_stub = false;
};

using UnresolvedSymbolHandler = std::function<void*(const std::string& lib_name, const std::string& sym_name)>;
// May replace the address of an export of a loaded image (diagnostic wrappers); returns the address to bind.
using ExportInterceptor = std::function<void*(const std::string& image_basename, const std::string& name, void* addr)>;

// Thread safety: the symbol tables are read while the game runs (dlsym, dlopen of a bundled dylib, the C++ bridge's
// operator new lookup) from any thread, and written when an image is loaded. Lookups take a shared lock, writes an
// exclusive one (pthread_rwlock: a lookup is one atomic operation when no writer is active). The unresolved handler
// and the export interceptor are called without the lock held; set them before the first image is loaded.
class SymbolResolver {
public:
    SymbolResolver() = default;
    ~SymbolResolver();
    SymbolResolver(const SymbolResolver&) = delete;
    SymbolResolver& operator=(const SymbolResolver&) = delete;

    void register_host_symbol(const std::string& name, void* addr);
    void register_host_library_symbol(const std::string& lib_basename, const std::string& name, void* addr);

    // Registers an export from a loaded Mach-O image (e.g. main executable or bundled dylib). index_by_library =
    // false keeps it out of the per-library table (step 1 of resolve()): used for the main executable, which no
    // image names as a dependency. name_in_image = `name` lies in the image's mapped __LINKEDIT and stays readable
    // as long as this resolver is used: the flat tables keep a view of it instead of a copy (the game's 73 388
    // export names, ~100 bytes each, were ~10 MiB of heap strings). Other names are copied once.
    void register_macho_export(const std::string& image_basename, std::string_view name, void* addr, bool weak,
                               bool index_by_library = true, bool name_in_image = false);
    // Room for that many more strong / weak exports in the flat tables (no rehash while an image registers).
    void reserve_macho_exports(size_t strong, size_t weak);

    struct ExportNameStats {
        size_t in_image = 0;        // flat-table keys that are views into a mapped image
        size_t in_image_bytes = 0;  // their length: heap the tables did not allocate
        size_t copied = 0;          // keys copied into the resolver
        size_t copied_bytes = 0;
    };
    ExportNameStats export_name_stats() const;

    // Resolves an import symbol. Order:
    // 1. Exact library + symbol match (if lib_hint provided)
    // 2. Global host symbol table
    // 3. Loaded Mach-O exports (flat/weak lookup)
    // 4. Optional unresolved fallback (returns nullptr if strict)
    void* resolve(const std::string& lib_name, const std::string& sym_name, bool weak_import);

    void set_unresolved_handler(UnresolvedSymbolHandler handler) { unresolved_handler_ = std::move(handler); }
    void set_export_interceptor(ExportInterceptor interceptor) { export_interceptor_ = std::move(interceptor); }

    // Not synchronized (a reference into the list): for tests and reports while no image is being loaded.
    const std::vector<std::string>& unresolved_log() const CYP_NO_THREAD_SAFETY_ANALYSIS { return unresolved_symbols_; }

private:
    // Steps 1-3 of resolve() under the shared lock; false when no table has the symbol.
    bool lookup_tables(const std::string& base, const std::string& sym_name, void*& out) const;
    // A key for a new flat-table entry (exclusive lock held): the view itself, the equal key of the other flat table,
    // or a copy in interned_names_.
    std::string_view flat_key(std::string_view name, bool name_in_image,
                              const std::unordered_map<std::string_view, void*>& other);

    mutable pthread_rwlock_t tables_lock_ = PTHREAD_RWLOCK_INITIALIZER;  // the tables below
    std::unordered_map<std::string, void*> host_symbols_;
    std::unordered_map<std::string, std::unordered_map<std::string, void*>> lib_symbols_;
    // Keys are views: into a mapped image's __LINKEDIT (images are never unmapped while the game runs) or into
    // interned_names_ (a deque: its strings never move).
    std::unordered_map<std::string_view, void*> macho_strong_exports_;
    std::unordered_map<std::string_view, void*> macho_weak_exports_;
    std::deque<std::string> interned_names_;
    ExportNameStats name_stats_;
    UnresolvedSymbolHandler unresolved_handler_;
    ExportInterceptor export_interceptor_;
    mutable std::mutex unresolved_mtx_;
    std::vector<std::string> unresolved_symbols_ CYP_GUARDED_BY(unresolved_mtx_);
};

// Returns basename of a dylib/framework path (e.g. "/usr/lib/libSystem.B.dylib" -> "libSystem.B.dylib",
// "/System/Library/Frameworks/Metal.framework/Versions/A/Metal" -> "Metal").
std::string dylib_basename(const std::string& path);

}  // namespace cyport::loader
