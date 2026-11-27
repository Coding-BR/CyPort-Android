#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "macho_mapper.hpp"
#include "symbol_resolver.hpp"

namespace cyport::loader {

class DyldRuntime {
public:
    explicit DyldRuntime(SymbolResolver& resolver);

    void set_executable_dir(const std::string& dir) { executable_dir_ = dir; }

    // Loads an image and recursively resolves its bundled @executable_path / @rpath dylibs.
    // Apple system frameworks/libs are satisfied by SymbolResolver host shims.
    LoadedImage* load_image(const std::string& path, std::string& out_error, bool run_inits = true);
    void run_all_initializers();

    LoadedImage* find_loaded(const std::string& path_or_name) const;
    void* lookup_symbol(LoadedImage* image, const std::string& name) const;

    uint32_t image_count() const;
    const void* image_header(uint32_t idx) const;
    intptr_t image_vmaddr_slide(uint32_t idx) const;
    const char* image_name(uint32_t idx) const;
    size_t image_span(uint32_t idx) const;

    const std::string& last_error() const { return last_error_; }
    SymbolResolver& resolver() { return resolver_; }

private:
    std::string resolve_dylib_path(const std::string& dylib_ref, const ParsedImage& parent) const;

    SymbolResolver& resolver_;
    std::string executable_dir_;
    std::vector<std::unique_ptr<LoadedImage>> images_;
    std::unordered_map<std::string, LoadedImage*> by_basename_;
    uint64_t next_image_id_ = 1;
    mutable std::string last_error_;
};

}  // namespace cyport::loader
