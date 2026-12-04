// Host-side AIR -> SPIR-V corpus check.
//
// Runs lower_air_bitcode_to_spirv() over AIR bitcode files dumped by the runtime's shader debug mode
// (<log>_shaders/NNNN_<name>_<vs|fs|cs>_<hash>[_FALLBACK].air.bc) and writes one TSV line per file:
//   <file>\t<stage>\t<ok|fail>\t<reason>
// Successful translations are written as <out_dir>/<file stem>.spv for spirv-val (see run_air_corpus.py).

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "graphics/metal/metal_shaders.hpp"

#include "core/logger.hpp"

// Host stub for the runtime logger (core/logger.cpp is Android/POSIX-specific): translator
// diagnostics go to stderr only when CYP_CORPUS_VERBOSE is set.
namespace cyport {
void log_msg(LogLevel level, const char* tag, const char* fmt, ...) {
    static const bool verbose = std::getenv("CYP_CORPUS_VERBOSE") != nullptr;
    if (!verbose) return;
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "[%d/%s] ", static_cast<int>(level), tag);
    std::vfprintf(stderr, fmt, ap);
    std::fputc('\n', stderr);
    va_end(ap);
}
}  // namespace cyport

namespace fs = std::filesystem;
using cyport::gfx::metal::MetallibFunction;
using cyport::gfx::metal::ShaderStage;

static ShaderStage stage_from_name(const std::string& n) {
    if (n.find("_vs_") != std::string::npos) return ShaderStage::Vertex;
    if (n.find("_fs_") != std::string::npos) return ShaderStage::Fragment;
    if (n.find("_cs_") != std::string::npos) return ShaderStage::Compute;
    return ShaderStage::Unknown;
}

static const char* stage_tag(ShaderStage s) {
    switch (s) {
        case ShaderStage::Vertex: return "vs";
        case ShaderStage::Fragment: return "fs";
        case ShaderStage::Compute: return "cs";
        default: return "other";
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <dump_dir> <out_dir> [name_filter]\n", argv[0]);
        return 2;
    }
    // CYP_CORPUS_NO_CLUSTERED=1: translate as for a device without clustered subgroup operations (Qualcomm's driver).
    if (std::getenv("CYP_CORPUS_NO_CLUSTERED")) cyport::gfx::metal::set_subgroup_clustered_supported(false);
    // CYP_CORPUS_NO_U64_BITCAST=1: split 64-bit addresses with convert + shift (Qualcomm's OpBitcast defect).
    if (std::getenv("CYP_CORPUS_NO_U64_BITCAST")) cyport::gfx::metal::set_u64_split_by_bitcast_ok(false);
    // CYP_CORPUS_SG_ACTIVE_SOURCE=1: subgroup broadcasts never name a lane that is not running.
    if (std::getenv("CYP_CORPUS_SG_ACTIVE_SOURCE")) cyport::gfx::metal::set_subgroup_inactive_source_unsafe(true);
    // CYP_CORPUS_CLIP_EMUL=1: clip distances emulated (driver without shaderClipDistance, Mali).
    if (std::getenv("CYP_CORPUS_CLIP_EMUL")) cyport::gfx::metal::set_clip_distance_emulated(true);
    fs::path in_dir = argv[1];
    fs::path out_dir = argv[2];
    std::string filter = argc > 3 ? argv[3] : "";
    fs::create_directories(out_dir);

    // A regular file (e.g. the game's staticshadermetal_final.cache) is scanned for embedded MTLB
    // metallibs; every function of every metallib is translated.
    if (fs::is_regular_file(in_dir)) {
        std::ifstream f(in_dir, std::ios::binary);
        std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t libs = 0, ok = 0, fail = 0, idx = 0;
        std::vector<MetallibFunction> all;
        for (size_t off = 0; off + 4 <= blob.size(); ++off) {
            if (std::memcmp(blob.data() + off, "MTLB", 4) != 0) continue;
            cyport::gfx::metal::ParsedMetallib lib;
            std::string perr;
            if (!cyport::gfx::metal::parse_metallib(blob.data() + off, blob.size() - off, lib, perr)) continue;
            ++libs;
            for (auto& fn : lib.functions) all.push_back(std::move(fn));
        }
        // Ray tracing: a ray-generation kernel (rgs_*) is translated together with the functions its pipeline
        // links. Which ones the game links is not in the cache, so every kernel gets all the visible functions
        // (miss, closest hit, any hit) and one or two intersection wrappers. CYP_CORPUS_NO_RT_LINK=1: kernels alone.
        std::vector<std::string> callable_names;
        std::vector<std::vector<const MetallibFunction*>> callable_variants;
        size_t kernels = 0;
        const bool rt_link = std::getenv("CYP_CORPUS_NO_RT_LINK") == nullptr;
        for (const auto& fn : all) {
            if (fn.stage == ShaderStage::Compute && fn.name.rfind("rgs_", 0) == 0) ++kernels;
            if (fn.stage == ShaderStage::Vertex || fn.stage == ShaderStage::Fragment || fn.stage == ShaderStage::Compute) continue;
            size_t n = std::find(callable_names.begin(), callable_names.end(), fn.name) - callable_names.begin();
            if (n == callable_names.size()) {
                callable_names.push_back(fn.name);
                callable_variants.emplace_back();
            }
            callable_variants[n].push_back(&fn);
        }
        std::vector<const MetallibFunction*> linked_once;
        size_t kernel_no = 0;
        {
            for (const auto& fn : all) {
                const std::string hash = cyport::gfx::metal::shader_hash_hex(fn, 8);
                char stem[160];
                std::snprintf(stem, sizeof(stem), "%04zu_%s_%s_%s", idx++, fn.name.c_str(), stage_tag(fn.stage),
                              hash.c_str());
                std::vector<const MetallibFunction*> linked;
                if (rt_link && fn.stage == ShaderStage::Compute && fn.name.rfind("rgs_", 0) == 0) {
                    // Visible functions: every variant, so each meets every kernel whose payload it fits (a kernel
                    // only builds in the ones that fit). Intersection wrappers: in rotation, they all fit every
                    // kernel and 87 copies per trace would only inflate the module (17 MiB with
                    // CYP_CORPUS_RT_LINK_ALL=1, which links them all too).
                    const bool every = std::getenv("CYP_CORPUS_RT_LINK_ALL") != nullptr;
                    for (size_t n = 0; n < callable_variants.size(); ++n) {
                        const auto& variants = callable_variants[n];
                        const bool all = every || callable_names[n].find("intersection.function") == std::string::npos;
                        for (size_t v = all ? 0 : kernel_no % variants.size(); v < variants.size();
                             v += all ? 1 : std::max<size_t>(kernels, 1)) {
                            linked.push_back(variants[v]);
                        }
                    }
                    ++kernel_no;
                }
                if (!filter.empty() && std::string(stem).find(filter) == std::string::npos) continue;
                if (std::getenv("CYP_CORPUS_DUMP_BC")) {  // raw AIR bitcode next to the .spv (for llvm-dis)
                    std::ofstream b(out_dir / (std::string(stem) + ".air.bc"), std::ios::binary);
                    b.write(reinterpret_cast<const char*>(fn.bitcode.data()), static_cast<std::streamsize>(fn.bitcode.size()));
                }
                std::vector<uint32_t> words;
                std::string err;
                bool good = false;
                if (rt_link && fn.stage != ShaderStage::Vertex && fn.stage != ShaderStage::Fragment &&
                    fn.stage != ShaderStage::Compute) {
                    // Not a stage of its own: it is checked as part of the kernels it is linked into.
                    std::printf("%s\t%s\tlinked\t\n", stem, stage_tag(fn.stage));
                    continue;
                }
                std::vector<uint32_t> uses;
                try {
                    good = cyport::gfx::metal::lower_air_bitcode_to_spirv(fn, words, err, linked.empty() ? nullptr : &linked, &uses);
                } catch (const std::exception& ex) {
                    err = std::string("exception: ") + ex.what();
                }
                if (good) {
                    ++ok;
                    for (size_t l = 0; l < linked.size() && l < uses.size(); ++l) {  // only what really got built in
                        if (uses[l] != 0 && std::find(linked_once.begin(), linked_once.end(), linked[l]) == linked_once.end()) {
                            linked_once.push_back(linked[l]);
                        }
                    }
                    std::ofstream o(out_dir / (std::string(stem) + ".spv"), std::ios::binary);
                    o.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
                    std::printf("%s\t%s\tok\t%zu linked, %zu words\n", stem, stage_tag(fn.stage), linked.size(), words.size());
                } else {
                    ++fail;
                    for (char& c : err) {
                        if (c == '\t' || c == '\n') c = ' ';
                    }
                    std::printf("%s\t%s\tfail\t%s\n", stem, stage_tag(fn.stage), err.c_str());
                }
            }
        }
        size_t callables = 0;
        for (const auto& variants : callable_variants) callables += variants.size();
        std::fprintf(stderr, "metallibs=%zu translated=%zu failed=%zu | linked functions: %zu of %zu were built into a "
                             "translated kernel\n", libs, ok, fail, linked_once.size(), callables);
        if (std::getenv("CYP_CORPUS_VERBOSE")) {
            for (const auto& variants : callable_variants) {
                for (const MetallibFunction* f : variants) {
                    if (std::find(linked_once.begin(), linked_once.end(), f) == linked_once.end()) {
                        std::fprintf(stderr, "never built in: %s %s\n", f->name.c_str(),
                                     cyport::gfx::metal::shader_hash_hex(*f, 8).c_str());
                    }
                }
            }
        }
        return 0;
    }

    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(in_dir)) {
        if (!e.is_regular_file()) continue;
        std::string n = e.path().filename().string();
        if (n.size() < 7 || n.compare(n.size() - 7, 7, ".air.bc") != 0) continue;
        if (!filter.empty() && n.find(filter) == std::string::npos) continue;
        files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());

    size_t ok = 0, fail = 0;
    for (const auto& p : files) {
        std::string n = p.filename().string();
        std::ifstream f(p, std::ios::binary);
        MetallibFunction fn;
        fn.name = n;
        fn.stage = stage_from_name(n);
        fn.bitcode.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());

        std::vector<uint32_t> words;
        std::string err;
        bool good = false;
        try {
            good = cyport::gfx::metal::lower_air_bitcode_to_spirv(fn, words, err);
        } catch (const std::exception& ex) {
            err = std::string("exception: ") + ex.what();
        }
        if (good) {
            ++ok;
            std::string stem = n.substr(0, n.size() - 7);
            std::ofstream o(out_dir / (stem + ".spv"), std::ios::binary);
            o.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
            std::printf("%s\t%s\tok\t\n", n.c_str(), stage_tag(fn.stage));
        } else {
            ++fail;
            for (char& c : err) {
                if (c == '\t' || c == '\n') c = ' ';
            }
            std::printf("%s\t%s\tfail\t%s\n", n.c_str(), stage_tag(fn.stage), err.c_str());
        }
    }
    std::fprintf(stderr, "translated=%zu failed=%zu\n", ok, fail);
    return 0;
}
