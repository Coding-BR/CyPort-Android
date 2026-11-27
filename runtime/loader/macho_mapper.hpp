#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "macho_image.hpp"
#include "symbol_resolver.hpp"
#include "tls_manager.hpp"

namespace cyport::loader {

struct MappedSegment {
    std::string segname;
    uintptr_t start = 0;
    size_t size = 0;
    uint32_t initprot = 0;
};

struct LoadedImage {
    uint64_t id = 0;
    ParsedImage parsed;
    uintptr_t base = 0;         // Actual mapped address of __TEXT
    uintptr_t span_start = 0;   // Base of mmap reservation
    size_t span_size = 0;
    uint64_t min_vm = 0;
    intptr_t slide = 0;
    bool initialized = false;
    std::vector<MappedSegment> mapped_segments;
    TlsTemplate tls_template{};

    ~LoadedImage();
    LoadedImage() = default;
    LoadedImage(const LoadedImage&) = delete;
    LoadedImage& operator=(const LoadedImage&) = delete;

    void* entry_point() const;
    void* vm_to_host(uint64_t vmaddr) const;
    void run_initializers();
};

// Maps a parsed Mach-O image into memory with W^X, applies fixups/bindings,
// registers its exports and TLS, and switches segments to final protections.
std::unique_ptr<LoadedImage> map_macho_image(
    uint64_t image_id,
    ParsedImage parsed,
    SymbolResolver& resolver,
    std::string& out_error);

}  // namespace cyport::loader
