#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyport::loader {

struct ResolvedSymbol {
    void* address = nullptr;
    bool is_stub = false;
};

using UnresolvedSymbolHandler = std::function<void*(const std::string& lib_name, const std::string& sym_name)>;
// May replace the address of an export of a loaded image (diagnostic wrappers); returns the address to bind.
using ExportInterceptor = std::function<void*(const std::string& image_basename, const std::string& name, void* addr)>;

class SymbolResolver {
public:
    void register_host_symbol(const std::string& name, void* addr);
    void register_host_library_symbol(const std::string& lib_basename, const std::string& name, void* addr);

    // Registers an export from a loaded Mach-O image (e.g. main executable or bundled dylib). index_by_library =
    // false keeps it out of the per-library table (step 1 of resolve()): used for the main executable, which no
    // image names as a dependency.
    void register_macho_export(const std::string& image_basename, const std::string& name, void* addr, bool weak,
                               bool index_by_library = true);
    void reserve_macho_exports(size_t more) { macho_strong_exports_.reserve(macho_strong_exports_.size() + more); }

    // Resolves an import symbol. Order:
    // 1. Exact library + symbol match (if lib_hint provided)
    // 2. Global host symbol table
    // 3. Loaded Mach-O exports (flat/weak lookup)
    // 4. Optional unresolved fallback (returns nullptr if strict)
    void* resolve(const std::string& lib_name, const std::string& sym_name, bool weak_import);

    void set_unresolved_handler(UnresolvedSymbolHandler handler) { unresolved_handler_ = std::move(handler); }
    void set_export_interceptor(ExportInterceptor interceptor) { export_interceptor_ = std::move(interceptor); }

    const std::vector<std::string>& unresolved_log() const { return unresolved_symbols_; }

private:
    std::unordered_map<std::string, void*> host_symbols_;
    std::unordered_map<std::string, std::unordered_map<std::string, void*>> lib_symbols_;
    std::unordered_map<std::string, void*> macho_strong_exports_;
    std::unordered_map<std::string, void*> macho_weak_exports_;
    UnresolvedSymbolHandler unresolved_handler_;
    ExportInterceptor export_interceptor_;
    std::vector<std::string> unresolved_symbols_;
};

// Returns basename of a dylib/framework path (e.g. "/usr/lib/libSystem.B.dylib" -> "libSystem.B.dylib",
// "/System/Library/Frameworks/Metal.framework/Versions/A/Metal" -> "Metal").
std::string dylib_basename(const std::string& path);

}  // namespace cyport::loader
