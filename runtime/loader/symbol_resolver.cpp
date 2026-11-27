#include "symbol_resolver.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include "../core/logger.hpp"

namespace cyport::loader {
namespace {
constexpr const char* kTag = "CYP_SYM";

// CyPort MIT-inspired GOG Galaxy SignIn 1s timeout shim: avoids 15s stall waiting for absent desktop client.
using GalaxyUserFn = void* (*)();
using SignInGalaxyFn = void (*)(void*, bool, uint32_t, void*);
GalaxyUserFn g_real_galaxy_user = nullptr;
SignInGalaxyFn g_real_sign_in_galaxy = nullptr;

void cyp_sign_in_galaxy(void* self, bool require_online, uint32_t timeout, void* listener) {
    uint32_t t = timeout > 1u ? 1u : timeout;
    CYP_LOGI(kTag, "SignInGalaxy(timeout=%us -> %us)", timeout, t);
    g_real_sign_in_galaxy(self, require_online, t, listener);
}

void* cyp_galaxy_user() {
    void* user = g_real_galaxy_user ? g_real_galaxy_user() : nullptr;
    if (!user) return user;
    void** vtable = *reinterpret_cast<void***>(user);
    void** slot = &vtable[8];  // IUser::SignInGalaxy
    if (*slot == reinterpret_cast<void*>(&cyp_sign_in_galaxy)) return user;
    long page = sysconf(_SC_PAGESIZE);
    uintptr_t start = reinterpret_cast<uintptr_t>(slot) & ~(static_cast<uintptr_t>(page) - 1);
    if (mprotect(reinterpret_cast<void*>(start), static_cast<size_t>(page), PROT_READ | PROT_WRITE) == 0) {
        g_real_sign_in_galaxy = reinterpret_cast<SignInGalaxyFn>(*slot);
        *slot = reinterpret_cast<void*>(&cyp_sign_in_galaxy);
        CYP_LOGI(kTag, "Wrapped IUser(%p)::SignInGalaxy with 1s timeout", user);
    }
    return user;
}
}

std::string dylib_basename(const std::string& path) {
    if (path.empty()) return path;
    auto slash = path.find_last_of('/');
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

void SymbolResolver::register_host_symbol(const std::string& name, void* addr) {
    host_symbols_[name] = addr;
}

void SymbolResolver::register_host_library_symbol(
    const std::string& lib_basename,
    const std::string& name,
    void* addr) {
    lib_symbols_[lib_basename][name] = addr;
    // Also index in flat table if not already present
    host_symbols_.try_emplace(name, addr);
}

void SymbolResolver::register_macho_export(
    const std::string& image_basename,
    const std::string& name,
    void* addr,
    bool weak,
    bool index_by_library) {
    if (image_basename == "libGalaxy.dylib" && name == "__ZN6galaxy3api4UserEv" && addr) {
        g_real_galaxy_user = reinterpret_cast<GalaxyUserFn>(addr);
        addr = reinterpret_cast<void*>(&cyp_galaxy_user);
    }
    if (export_interceptor_ && addr) addr = export_interceptor_(image_basename, name, addr);
    if (index_by_library && !image_basename.empty()) {
        if (weak) {
            lib_symbols_[image_basename].try_emplace(name, addr);
        } else {
            lib_symbols_[image_basename][name] = addr;
        }
    }
    if (weak) {
        macho_weak_exports_.try_emplace(name, addr);
    } else {
        macho_strong_exports_[name] = addr;
    }
}

void* SymbolResolver::resolve(const std::string& lib_name, const std::string& sym_name, bool weak_import) {
    std::string base = dylib_basename(lib_name);

    // 1. Exact library match
    if (!base.empty() && base[0] != '<') {
        if (auto lit = lib_symbols_.find(base); lit != lib_symbols_.end()) {
            if (auto sit = lit->second.find(sym_name); sit != lit->second.end()) {
                return sit->second;
            }
        }
    }

    // 2. Host global table
    if (auto hit = host_symbols_.find(sym_name); hit != host_symbols_.end()) {
        return hit->second;
    }

    // 3. Mach-O strong then weak exports
    if (auto mit = macho_strong_exports_.find(sym_name); mit != macho_strong_exports_.end()) {
        return mit->second;
    }
    if (auto wit = macho_weak_exports_.find(sym_name); wit != macho_weak_exports_.end()) {
        return wit->second;
    }

    if (weak_import) {
        CYP_LOGD(kTag, "Weak import unresolved (set to nullptr): %s (%s)", sym_name.c_str(), lib_name.c_str());
        return nullptr;
    }

    unresolved_symbols_.push_back(base + ":" + sym_name);
    if (unresolved_handler_) {
        void* fallback = unresolved_handler_(lib_name, sym_name);
        if (fallback != nullptr) {
            return fallback;
        }
    }
    CYP_LOGW(kTag, "Unresolved import: %s (from %s)", sym_name.c_str(), lib_name.c_str());
    return nullptr;
}

}  // namespace cyport::loader
