#pragma once

#include <cstdint>
#include <string>

namespace cyport {

// Allocates unique executable ARM64 trampolines for unresolved Mach-O imports.
// Each call logs (lib, symbol, caller LR, args) once and safely returns 0.
class TrampolinePool {
public:
    TrampolinePool() = default;
    ~TrampolinePool();

    TrampolinePool(const TrampolinePool&) = delete;
    TrampolinePool& operator=(const TrampolinePool&) = delete;

    void* allocate_stub(const std::string& lib_name, const std::string& sym_name);
    size_t stub_count() const;
};

}  // namespace cyport
