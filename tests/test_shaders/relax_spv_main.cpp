// Host check of the RelaxedPrecision pass (runtime/graphics/metal/spirv_relaxed.cpp, experiment P3).
//
// Usage: relax_spv <in_dir> <out_dir> [name_filter]
// Runs relax_precision_spirv() over every fragment / compute module (*_fs_* / *_cs_* .spv, as written by
// run_air_corpus.py) and writes the decorated module to <out_dir>; one TSV line per file:
//   <file>\t<candidates>\t<relaxed>
// Run spirv-val on <out_dir> afterwards (run_relax_spv.py does both).

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/logger.hpp"
#include "graphics/metal/metal_shaders.hpp"
#include "graphics/metal/spirv_relaxed.hpp"

namespace cyport {
void log_msg(LogLevel, const char*, const char*, ...) {}
}  // namespace cyport

// spirv_relaxed.cpp's runtime hook names shaders with these (metal_shaders.cpp); the host check never calls it.
namespace cyport::gfx::metal {
const char* shader_stage_tag(ShaderStage) { return "?"; }
std::string shader_hash_hex(const MetallibFunction&, size_t) { return "?"; }
}  // namespace cyport::gfx::metal

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <in_dir> <out_dir> [name_filter]\n", argv[0]);
        return 2;
    }
    const fs::path in_dir = argv[1], out_dir = argv[2];
    const std::string filter = argc > 3 ? argv[3] : "";
    fs::create_directories(out_dir);
    unsigned long long files = 0, bad = 0, cand = 0, done = 0;
    for (const auto& e : fs::directory_iterator(in_dir)) {
        const std::string n = e.path().filename().string();
        if (e.path().extension() != ".spv") continue;
        if (n.find("_fs_") == std::string::npos && n.find("_cs_") == std::string::npos) continue;
        if (!filter.empty() && n.find(filter) == std::string::npos) continue;
        std::ifstream f(e.path(), std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (bytes.size() < 20 || bytes.size() % 4) continue;
        std::vector<uint32_t> words(bytes.size() / 4);
        std::memcpy(words.data(), bytes.data(), bytes.size());
        cyport::gfx::metal::RelaxStats st;
        ++files;
        if (!cyport::gfx::metal::relax_precision_spirv(words, &st)) {
            ++bad;
            std::printf("%s\tparse-fail\t\n", n.c_str());
            continue;
        }
        cand += st.candidates;
        done += st.relaxed;
        std::ofstream o(out_dir / n, std::ios::binary);
        o.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
        std::printf("%s\t%u\t%u\n", n.c_str(), st.candidates, st.relaxed);
    }
    std::fprintf(stderr, "%llu modules, %llu did not parse, %llu of %llu float operations relaxed\n", files, bad, done,
                 cand);
    return 0;
}
