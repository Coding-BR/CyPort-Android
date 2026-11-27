#pragma once

#include <string>

#include "../loader/dyld_compat.hpp"
#include "../loader/symbol_resolver.hpp"

namespace cyport::darwin {

// Registers all Darwin libSystem.B.dylib & libc++.1.dylib compatibility symbols
// into the Mach-O SymbolResolver.
void register_darwin_symbols(
    loader::SymbolResolver& resolver,
    loader::DyldRuntime* dyld,
    const std::string& executable_path);

}  // namespace cyport::darwin
