#pragma once

#include <cstdint>
#include <string>

namespace cyport {

// Allocates unique executable ARM64 trampolines for unresolved Mach-O imports.
// Each call logs (lib, symbol, caller LR, args) once and safely returns 0.
//
// Stubs are written into pages that are writable and not yet executable; seal() makes them executable and closes
// them for good, so a page whose stubs may be running is never made writable again. allocate_stub hands out an
// address that becomes callable at the next seal(): the loader calls it before the initializers of the images
// those stubs were bound into (DyldRuntime::set_before_initializers_hook).
class TrampolinePool {
public:
    TrampolinePool() = default;
    ~TrampolinePool();

    TrampolinePool(const TrampolinePool&) = delete;
    TrampolinePool& operator=(const TrampolinePool&) = delete;

    void* allocate_stub(const std::string& lib_name, const std::string& sym_name);
    void seal();
    size_t stub_count() const;
};

}  // namespace cyport
