#include "dyld_compat.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>

#include "../core/logger.hpp"

namespace cyport::loader {
namespace {

constexpr const char* kTag = "CYP_DYLD";

bool is_apple_system_path(const std::string& name) {
    return name.rfind("/System/Library/", 0) == 0 ||
           name.rfind("/usr/lib/", 0) == 0;
}

// RssAnon / RssFile of this process from /proc/self/status, in KiB; false when it cannot be read.
bool read_rss_kib(long& anon_kib, long& file_kib) {
    anon_kib = file_kib = -1;
    FILE* f = std::fopen("/proc/self/status", "re");
    if (!f) return false;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long v = 0;
        if (std::sscanf(line, "RssAnon: %ld", &v) == 1) {
            anon_kib = v;
        } else if (std::sscanf(line, "RssFile: %ld", &v) == 1) {
            file_kib = v;
        }
    }
    std::fclose(f);
    return anon_kib >= 0 && file_kib >= 0;
}

constexpr double kMiB = 1024.0 * 1024.0;

}  // namespace

void DyldRuntime::log_image_memory(const std::string& path, size_t first_new_image,
                                   const SymbolResolver::ExportNameStats& names_before) const {
    size_t images = 0, file_mapped = 0, file_heap = 0, file_kept = 0, linkedit_file = 0, linkedit_anon = 0;
    for (size_t i = first_new_image; i < images_.size(); ++i) {
        const ImageMemoryStats& m = images_[i]->memory;
        ++images;
        (m.file_mapped ? file_mapped : file_heap) += m.file_size;
        if (!m.file_released) file_kept += m.file_size;
        linkedit_file += m.linkedit_file_backed;
        linkedit_anon += m.linkedit_size - m.linkedit_file_backed;
    }
    const SymbolResolver::ExportNameStats names = resolver_.export_name_stats();
    long anon_kib = -1, file_kib = -1;
    const bool rss = read_rss_kib(anon_kib, file_kib);
    if (!rss) CYP_LOGW(kTag, "/proc/self/status gives no RssAnon / RssFile: the image memory line has no RSS");
    CYP_LOGI(kTag, "Image memory after loading %s (%zu images): files read through file mappings %.1f MiB, not copied "
             "to the heap (heap reads %.1f MiB; files kept after mapping %.1f MiB); __LINKEDIT file-backed %.1f MiB "
             "instead of anonymous (copied %.1f MiB); %zu export names left in __LINKEDIT, %.1f MiB of strings not "
             "copied (%zu copied, %.1f MiB); RssAnon %.1f MiB, RssFile %.1f MiB",
             dylib_basename(path).c_str(), images, file_mapped / kMiB, file_heap / kMiB, file_kept / kMiB,
             linkedit_file / kMiB, linkedit_anon / kMiB, names.in_image - names_before.in_image,
             (names.in_image_bytes - names_before.in_image_bytes) / kMiB, names.copied - names_before.copied,
             (names.copied_bytes - names_before.copied_bytes) / kMiB, rss ? anon_kib / 1024.0 : -1.0,
             rss ? file_kib / 1024.0 : -1.0);
}

DyldRuntime::DyldRuntime(SymbolResolver& resolver) : resolver_(resolver) {}

void DyldRuntime::set_executable_dir(const std::string& dir) {
    std::lock_guard lock(mtx_);
    executable_dir_ = dir;
}

void DyldRuntime::set_before_initializers_hook(std::function<void()> hook) {
    std::lock_guard lock(mtx_);
    before_initializers_ = std::move(hook);
}

std::string DyldRuntime::last_error() const {
    std::lock_guard lock(mtx_);
    return last_error_;
}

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
    std::lock_guard lock(mtx_);
    const size_t images_before = images_.size();
    const SymbolResolver::ExportNameStats names_before = resolver_.export_name_stats();
    LoadedImage* img = load_image_locked(path, out_error, run_inits);
    if (images_.size() > images_before) log_image_memory(path, images_before, names_before);
    return img;
}

LoadedImage* DyldRuntime::load_image_locked(const std::string& path, std::string& out_error, bool run_inits) {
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
        if (!load_image_locked(dep_path, dep_err, run_inits) && !dep.weak) {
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
    if (const uint32_t n = range_count_.load(std::memory_order_relaxed); n < kMaxImageRanges) {
        ranges_[n] = ImageRange{static_cast<uintptr_t>(raw->base), raw->span_size, raw->parsed.path.c_str()};
        range_count_.store(n + 1, std::memory_order_release);
    } else {
        CYP_LOGW(kTag, "%s: more than %u images, crash reports and stall samples do not name its addresses",
                 base.c_str(), kMaxImageRanges);
    }
    if (run_inits) {
        if (before_initializers_) before_initializers_();
        raw->run_initializers();
    }
    return raw;
}

void DyldRuntime::run_all_initializers() {
    // The launch-time initializers (17 632 in the game) run without the lock, as dyld runs them before main: one
    // that starts a thread and waits for it while that thread calls dlsym would otherwise deadlock. Images that an
    // initializer dlopens run their own initializers inside load_image.
    std::vector<LoadedImage*> pending;
    {
        std::lock_guard lock(mtx_);
        if (before_initializers_) before_initializers_();
        pending.reserve(images_.size());
        for (const auto& img : images_) pending.push_back(img.get());
    }
    for (LoadedImage* img : pending) {
        img->run_initializers();
    }
}

LoadedImage* DyldRuntime::find_loaded(const std::string& path_or_name) const {
    std::lock_guard lock(mtx_);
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
    std::lock_guard lock(mtx_);
    return static_cast<uint32_t>(images_.size());
}

const void* DyldRuntime::image_header(uint32_t idx) const {
    std::lock_guard lock(mtx_);
    if (idx >= images_.size()) return nullptr;
    return reinterpret_cast<const void*>(images_[idx]->base);
}

intptr_t DyldRuntime::image_vmaddr_slide(uint32_t idx) const {
    std::lock_guard lock(mtx_);
    if (idx >= images_.size()) return 0;
    return images_[idx]->slide;
}

const char* DyldRuntime::image_name(uint32_t idx) const {
    std::lock_guard lock(mtx_);
    if (idx >= images_.size()) return nullptr;
    return images_[idx]->parsed.path.c_str();
}

size_t DyldRuntime::image_span(uint32_t idx) const {
    std::lock_guard lock(mtx_);
    if (idx >= images_.size()) return 0;
    return images_[idx]->span_size;
}

bool DyldRuntime::find_image_for_address(uintptr_t addr, uintptr_t& image_base, const char*& image_name) const {
    const uint32_t n = range_count_.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; ++i) {
        const ImageRange& r = ranges_[i];
        if (r.span > 0 && addr >= r.start && addr < r.start + r.span) {
            image_base = r.start;
            image_name = r.name;
            return true;
        }
    }
    return false;
}

}  // namespace cyport::loader
