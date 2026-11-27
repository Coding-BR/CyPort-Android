#include "dyld_compat.hpp"

#include <filesystem>

#include "../core/logger.hpp"

namespace cyport::loader {
namespace {

constexpr const char* kTag = "CYP_DYLD";

bool is_apple_system_path(const std::string& name) {
    return name.rfind("/System/Library/", 0) == 0 ||
           name.rfind("/usr/lib/", 0) == 0;
}

}  // namespace

DyldRuntime::DyldRuntime(SymbolResolver& resolver) : resolver_(resolver) {}

std::string DyldRuntime::resolve_dylib_path(const std::string& dylib_ref, const ParsedImage& parent) const {
    namespace fs = std::filesystem;
    if (dylib_ref.rfind("@executable_path/", 0) == 0 && !executable_dir_.empty()) {
        std::string rel = dylib_ref.substr(std::strlen("@executable_path/"));
        return (fs::path(executable_dir_) / rel).lexically_normal().string();
    }
    if (dylib_ref.rfind("@loader_path/", 0) == 0) {
        std::string rel = dylib_ref.substr(std::strlen("@loader_path/"));
        fs::path parent_dir = fs::path(parent.path).parent_path();
        return (parent_dir / rel).lexically_normal().string();
    }
    if (dylib_ref.rfind("@rpath/", 0) == 0) {
        std::string rel = dylib_ref.substr(std::strlen("@rpath/"));
        for (const auto& rp : parent.rpaths) {
            std::string expanded = rp;
            if (expanded.rfind("@executable_path", 0) == 0 && !executable_dir_.empty()) {
                expanded = executable_dir_ + expanded.substr(std::strlen("@executable_path"));
            }
            fs::path candidate = (fs::path(expanded) / rel).lexically_normal();
            if (fs::exists(candidate)) {
                return candidate.string();
            }
        }
        if (!executable_dir_.empty()) {
            fs::path fallback = (fs::path(executable_dir_) / ".." / "Frameworks" / rel).lexically_normal();
            if (fs::exists(fallback)) {
                return fallback.string();
            }
        }
    }
    return dylib_ref;
}

LoadedImage* DyldRuntime::load_image(const std::string& path, std::string& out_error, bool run_inits) {
    std::string base = dylib_basename(path);
    if (auto it = by_basename_.find(base); it != by_basename_.end()) {
        return it->second;
    }

    ParsedImage parsed;
    if (!parse_macho_file(path, parsed, out_error)) {
        last_error_ = out_error;
        return nullptr;
    }

    if (executable_dir_.empty() && parsed.header.filetype == macho::kMhExecute) {
        executable_dir_ = std::filesystem::path(path).parent_path().string();
    }

    // Recursively load bundled non-system dylib dependencies first
    for (const auto& dep : parsed.dylibs) {
        if (is_apple_system_path(dep.name)) {
            continue;
        }
        std::string dep_path = resolve_dylib_path(dep.name, parsed);
        if (!std::filesystem::exists(dep_path)) {
            if (dep.weak) {
                CYP_LOGW(kTag, "Optional weak dylib missing: %s", dep.name.c_str());
                continue;
            }
            CYP_LOGW(kTag, "Bundled dylib not found on disk: %s -> %s", dep.name.c_str(), dep_path.c_str());
            continue;
        }
        std::string dep_err;
        if (!load_image(dep_path, dep_err, run_inits) && !dep.weak) {
            CYP_LOGE(kTag, "Failed loading dependency %s: %s", dep_path.c_str(), dep_err.c_str());
        }
    }

    auto img = map_macho_image(next_image_id_++, std::move(parsed), resolver_, out_error);
    if (!img) {
        last_error_ = out_error;
        return nullptr;
    }

    LoadedImage* raw = img.get();
    by_basename_[base] = raw;
    images_.push_back(std::move(img));
    if (run_inits) {
        raw->run_initializers();
    }
    return raw;
}

void DyldRuntime::run_all_initializers() {
    for (auto& img : images_) {
        img->run_initializers();
    }
}

LoadedImage* DyldRuntime::find_loaded(const std::string& path_or_name) const {
    auto it = by_basename_.find(dylib_basename(path_or_name));
    return (it != by_basename_.end()) ? it->second : nullptr;
}

void* DyldRuntime::lookup_symbol(LoadedImage* image, const std::string& name) const {
    if (image) {
        uint64_t vm_off = 0;
        bool is_weak = false;
        // Mach-O C symbols are prefixed with '_'
        std::string mangled = (!name.empty() && name[0] == '_') ? name : ("_" + name);
        if (image->parsed.find_export(mangled, vm_off, is_weak)) {
            return reinterpret_cast<void*>(image->base + vm_off);
        }
        if (image->parsed.find_export(name, vm_off, is_weak)) {
            return reinterpret_cast<void*>(image->base + vm_off);
        }
    }
    return nullptr;
}

uint32_t DyldRuntime::image_count() const {
    return static_cast<uint32_t>(images_.size());
}

const void* DyldRuntime::image_header(uint32_t idx) const {
    if (idx >= images_.size()) return nullptr;
    return reinterpret_cast<const void*>(images_[idx]->base);
}

intptr_t DyldRuntime::image_vmaddr_slide(uint32_t idx) const {
    if (idx >= images_.size()) return 0;
    return images_[idx]->slide;
}

const char* DyldRuntime::image_name(uint32_t idx) const {
    if (idx >= images_.size()) return nullptr;
    return images_[idx]->parsed.path.c_str();
}

size_t DyldRuntime::image_span(uint32_t idx) const {
    if (idx >= images_.size()) return 0;
    return images_[idx]->span_size;
}

}  // namespace cyport::loader
